"""Pipeline: runs a case through the agents, one stage after another.

The pipeline is a LangGraph graph with one node for each stage. The graph
carries only the case ID. Each node reads the case record from the state
manager, builds its agent's input from what earlier stages saved, runs the
agent, and hands the result back to the state manager to commit. Every step
leaves a trace, whether it succeeded or failed.

A step that fails is handled, never passed on as a crash. It is retried
when trying again can help, up to the retry policy's number of attempts.
When it still fails, or fails in a way a retry cannot fix, the case is
escalated to a person: it is marked in the case record with the stage, the
reason and the number of attempts, no later stage runs, and no
recommendation is produced.

Because every result is saved as soon as its stage finishes, a run that
stops part-way loses nothing: `resume` starts at the stage after the last
one saved.
"""

import logging
import time
from collections.abc import Callable, Mapping
from functools import partial
from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from agentic_underwriting.agents.enrichment import enrichment_agent
from agentic_underwriting.agents.intake import intake_agent
from agentic_underwriting.agents.recommendation import recommendation_agent
from agentic_underwriting.agents.risk_scoring import risk_scoring_agent
from agentic_underwriting.contracts import application as application_contract
from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import CaseRecord, CaseStatus, Stage
from agentic_underwriting.contracts.enrichment import EnrichmentInput
from agentic_underwriting.contracts.risk import RiskScoringInput
from agentic_underwriting.enrichment.lookups import Lookups
from agentic_underwriting.model.interface import Model, ModelUnavailableError
from agentic_underwriting.policy.rules import PolicyRules
from agentic_underwriting.retry import RetryPolicy, worth_retrying
from agentic_underwriting.state.manager import StateManager
from agentic_underwriting.tracing.sanitize import describe_error
from agentic_underwriting.tracing.spans import (
    pipeline_span,
    record_escalation,
    record_output,
)
from agentic_underwriting.tracing.tools import traced_lookups
from agentic_underwriting.tracing.tracer import TraceStore, trace_step

log = logging.getLogger(__name__)

# One stage, made ready for a case: the input its agent is given, and the
# agent's work on that input once it is handed a model.
Step = tuple[BaseModel, Callable[[Model], BaseModel]]


def _outcome(record: CaseRecord) -> dict[str, str | int]:
    """How a run left the case: how far it came, and its decision or escalation."""
    outcome: dict[str, str | int] = {"status": record.status.value}
    if record.recommendation is not None:
        outcome["decision"] = record.recommendation.decision.value
        outcome["colour"] = record.recommendation.colour.value
    if record.escalation is not None:
        outcome["escalated_at"] = record.escalation.stage.value
        outcome["attempts"] = record.escalation.attempts
        outcome["reason"] = record.escalation.reason
    return outcome


def _seconds(wait: float) -> str:
    return f"{wait:g} second{'' if wait == 1 else 's'}"


class PipelineState(TypedDict):
    """What travels along the graph: which case is being worked on."""

    case_id: str
    # Set by a stage that gave up on the case, so that no later stage runs.
    escalated: NotRequired[bool]


class Pipeline:
    """Runs one case at a time through the stages, saving after each one."""

    # The stages this pipeline runs, in order.
    STAGES: tuple[Stage, ...] = (
        Stage.INTAKE,
        Stage.ENRICHMENT,
        Stage.RISK_SCORING,
        Stage.RECOMMENDATION,
    )

    def __init__(
        self,
        *,
        state_manager: StateManager,
        trace_store: TraceStore,
        model: Model,
        lookups: Lookups,
        rules: PolicyRules,
        retry: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], object] = time.sleep,
        model_for: Mapping[Stage, Model] | None = None,
        fallback_model: Model | None = None,
    ) -> None:
        self._state_manager = state_manager
        self._trace_store = trace_store
        self._model = model
        # A stage named here calls this model, and every other stage calls
        # `model`. It is how one agent alone is made to fail on purpose.
        self._model_for = dict(model_for or {})
        # A second model, from another service. A step whose attempts were
        # all lost to the first model's service being unreachable gets one
        # more attempt on this one before its case is escalated.
        self._fallback_model = fallback_model
        self._lookups = traced_lookups(lookups)
        self._rules = rules
        self._retry = retry
        self._sleep = sleep
        self._steps: dict[Stage, Callable[[CaseRecord], Step]] = {
            Stage.INTAKE: self._intake,
            Stage.ENRICHMENT: self._enrichment,
            Stage.RISK_SCORING: self._risk_scoring,
            Stage.RECOMMENDATION: self._recommendation,
        }
        self._graph = self._build_graph()

    def submit(self, case_id: str, raw_application: RawApplication) -> CaseRecord:
        """Create a case and run it. Returns the record as it stands at the end."""
        self._state_manager.create_case(case_id, raw_application)
        return self.resume(case_id)

    def resume(self, case_id: str) -> CaseRecord:
        """Run the stages a case has not yet finished.

        A step that fails does not raise from here. The record that comes
        back either holds a recommendation, or says in `escalation` which
        stage could not be completed and why. Every stage that finished
        stays saved, and running an escalated case again tries its failed
        stage afresh.
        """
        with pipeline_span(case_id) as span:
            self._graph.invoke({"case_id": case_id})
            record = self._state_manager.get_case(case_id)
            if record.escalation is None:
                record_output(span, _outcome(record))
            else:
                record_escalation(
                    span,
                    _outcome(record),
                    f"escalated to human review at {record.escalation.stage.value}",
                )
        return record

    def _build_graph(
        self,
    ) -> CompiledStateGraph[PipelineState, None, PipelineState, PipelineState]:
        graph = StateGraph(PipelineState)
        for stage in self.STAGES:
            graph.add_node(stage.value, partial(self._run_stage, stage))
        # A run starts at the first stage the case has not finished. After
        # each stage it goes on to the next, or ends: when the case is
        # finished, or when the stage gave up and escalated it.
        for source in (START, *(stage.value for stage in self.STAGES)):
            graph.add_conditional_edges(source, self._next_stage)
        return graph.compile()

    def _next_stage(self, state: PipelineState) -> str:
        if state.get("escalated"):
            return END
        record = self._state_manager.get_case(state["case_id"])
        stages_done = list(CaseStatus).index(record.status)
        if stages_done >= len(self.STAGES):
            return END
        return self.STAGES[stages_done].value

    def _run_stage(self, stage: Stage, state: PipelineState) -> PipelineState:
        """One graph node: run the stage's agent and save its result, or escalate.

        This is the retry-then-escalate rule. The agent is tried, and each
        try leaves its own trace. A failure that another try can get past is
        retried after a wait, until the attempts are used up. If every one
        was lost to the model service being unreachable and there is a fallback
        model, the step gets one more attempt on that. Then, or at once for
        a failure a retry cannot fix, the case is escalated and the run
        ends. Nothing is committed for a failed attempt, so trying again
        cannot leave half a result behind.
        """
        record = self._state_manager.get_case(state["case_id"])
        allowed = self._retry.max_attempts
        attempt = 0
        on_fallback = False
        only_outages = True
        while True:
            attempt += 1
            attempted = f"case {record.case_id}: {stage.value} attempt {attempt}" + (
                ", with the fallback model," if on_fallback else f" of {allowed}"
            )
            try:
                agent_input, step = self._steps[stage](record)
                result = trace_step(
                    self._trace_store,
                    case_id=record.case_id,
                    agent=stage,
                    agent_input=agent_input,
                    model=self._fallback_model
                    if on_fallback and self._fallback_model is not None
                    else self._model_for.get(stage, self._model),
                    step=step,
                    attempt=attempt,
                )
            except Exception as error:
                # Every failure of a step ends up here, whatever raised it,
                # so a failing agent can never crash the run.
                reason = describe_error(error)
                only_outages = only_outages and isinstance(error, ModelUnavailableError)
                if worth_retrying(error) and attempt < allowed and not on_fallback:
                    wait = self._retry.wait_before(attempt + 1)
                    log.warning(
                        "%s failed: %s. Trying again in %s.",
                        attempted,
                        reason,
                        _seconds(wait),
                    )
                    self._sleep(wait)
                    continue
                if (
                    only_outages
                    and self._fallback_model is not None
                    and not on_fallback
                ):
                    # An outage is the one failure another service can get
                    # past. Anything else would fail there too, or would
                    # only be hidden by a second model. That holds for an
                    # earlier attempt as well as the last one: a model that
                    # answered badly once was reachable.
                    log.warning(
                        "%s failed: %s. Trying once more with the fallback model.",
                        attempted,
                        reason,
                    )
                    on_fallback = True
                    continue
                log.error(
                    "%s failed: %s. %sEscalating the case to human review.",
                    attempted,
                    reason,
                    ""
                    if worth_retrying(error) or on_fallback
                    else "This kind of failure is not retried. ",
                )
                self._state_manager.escalate_case(
                    record.case_id,
                    expected_version=record.version,
                    stage=stage,
                    reason=reason,
                    attempts=attempt,
                )
                return {"case_id": record.case_id, "escalated": True}

            if on_fallback:
                log.info(
                    "case %s: %s succeeded on attempt %d, with the fallback model.",
                    record.case_id,
                    stage.value,
                    attempt,
                )
            elif attempt > 1:
                log.info(
                    "case %s: %s succeeded on attempt %d of %d.",
                    record.case_id,
                    stage.value,
                    attempt,
                    allowed,
                )
            self._state_manager.commit_stage(
                record.case_id,
                expected_version=record.version,
                stage=stage,
                result=result,
            )
            return state

    def _intake(self, record: CaseRecord) -> Step:
        raw_application = record.raw_application
        return raw_application, lambda model: intake_agent(raw_application, model=model)

    def _enrichment(self, record: CaseRecord) -> Step:
        assert record.application is not None
        enrichment_input = EnrichmentInput(
            case_id=record.case_id, application=record.application
        )
        return enrichment_input, lambda model: enrichment_agent(
            enrichment_input, model=model, lookups=self._lookups
        )

    def _risk_scoring(self, record: CaseRecord) -> Step:
        assert record.application is not None and record.enrichment is not None
        risk_scoring_input = RiskScoringInput(
            case_id=record.case_id,
            application=record.application,
            enrichment=record.enrichment,
            assessment_year=application_contract.current_year(),
        )
        return risk_scoring_input, lambda model: risk_scoring_agent(
            risk_scoring_input, model=model, rules=self._rules
        )

    def _recommendation(self, record: CaseRecord) -> Step:
        assessment = record.assessment
        assert assessment is not None
        return assessment, lambda model: recommendation_agent(assessment, model=model)
