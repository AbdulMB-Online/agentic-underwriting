"""Pipeline: runs a case through the agents, one stage after another.

The pipeline is a LangGraph graph with one node for each stage. The graph
carries only the case ID. Each node reads the case record from the state
manager, builds its agent's input from what earlier stages saved, runs the
agent, and hands the result back to the state manager to commit. Every step
leaves a trace, whether it succeeded or failed.

Because every result is saved as soon as its stage finishes, a run that
stops part-way loses nothing: `resume` starts at the stage after the last
one saved.
"""

from collections.abc import Callable
from functools import partial
from typing import TypedDict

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
from agentic_underwriting.model.interface import Model
from agentic_underwriting.policy.rules import PolicyRules
from agentic_underwriting.state.manager import StateManager
from agentic_underwriting.tracing.spans import pipeline_span, record_output
from agentic_underwriting.tracing.tools import traced_lookups
from agentic_underwriting.tracing.tracer import TraceStore, trace_step

# One stage, made ready for a case: the input its agent is given, and the
# agent's work on that input once it is handed a model.
Step = tuple[BaseModel, Callable[[Model], BaseModel]]


def _outcome(record: CaseRecord) -> dict[str, str]:
    """How a run left the case: how far it came and, once decided, the decision."""
    outcome = {"status": record.status.value}
    if record.recommendation is not None:
        outcome["decision"] = record.recommendation.decision.value
        outcome["colour"] = record.recommendation.colour.value
    return outcome


class PipelineState(TypedDict):
    """What travels along the graph: which case is being worked on."""

    case_id: str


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
    ) -> None:
        self._state_manager = state_manager
        self._trace_store = trace_store
        self._model = model
        self._lookups = traced_lookups(lookups)
        self._rules = rules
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

        An agent's error is passed on. Every stage that finished before it
        stays saved.
        """
        with pipeline_span(case_id) as span:
            self._graph.invoke({"case_id": case_id})
            record = self._state_manager.get_case(case_id)
            record_output(span, _outcome(record))
        return record

    def _build_graph(
        self,
    ) -> CompiledStateGraph[PipelineState, None, PipelineState, PipelineState]:
        graph = StateGraph(PipelineState)
        for stage in self.STAGES:
            graph.add_node(stage.value, partial(self._run_stage, stage))
        # A run starts at the first stage the case has not finished.
        graph.add_conditional_edges(START, self._next_stage)
        for stage, following in zip(self.STAGES, self.STAGES[1:]):
            graph.add_edge(stage.value, following.value)
        graph.add_edge(self.STAGES[-1].value, END)
        return graph.compile()

    def _next_stage(self, state: PipelineState) -> str:
        record = self._state_manager.get_case(state["case_id"])
        stages_done = list(CaseStatus).index(record.status)
        if stages_done >= len(self.STAGES):
            return END
        return self.STAGES[stages_done].value

    def _run_stage(self, stage: Stage, state: PipelineState) -> PipelineState:
        """One graph node: read the case, run the stage's agent, save the result."""
        record = self._state_manager.get_case(state["case_id"])
        agent_input, step = self._steps[stage](record)
        result = trace_step(
            self._trace_store,
            case_id=record.case_id,
            agent=stage,
            agent_input=agent_input,
            model=self._model,
            step=step,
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
