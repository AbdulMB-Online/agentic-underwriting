"""A failure in one agent: retried, then escalated to a person.

Every test starts from a case that has finished intake and enrichment, so
the next step is risk scoring, and makes the risk scoring agent's model call
fail. The system must not crash, must retry what is worth retrying, and must
either recover or mark the case for human review. It must never produce a
recommendation for a case whose risk was not assessed.
"""

import json
import logging
from datetime import UTC, datetime
from typing import Any

import anthropic
import httpx2
import pytest
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from agentic_underwriting.agents.recommendation import RecommendationDraft
from agentic_underwriting.agents.risk_scoring import RiskExplanationDraft
from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import (
    CaseRecord,
    CaseStatus,
    Escalation,
    Stage,
)
from agentic_underwriting.contracts.risk import RiskFactor
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    load_mock_data,
    mock_lookups,
)
from agentic_underwriting.model.anthropic_adapter import AnthropicModel
from agentic_underwriting.model.fake import FakeModel
from agentic_underwriting.model.faults import SIMULATED_TIMEOUT, TimingOutModel
from agentic_underwriting.model.interface import (
    Model,
    ModelCutOffError,
    ModelInvalidOutputError,
    ModelRefusedError,
    ModelReply,
    ModelRequestRejectedError,
    ModelUnavailableError,
    ToolRunReply,
)
from agentic_underwriting.pipeline import Pipeline
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules
from agentic_underwriting.retry import RetryPolicy
from agentic_underwriting.state.memory import InMemoryStateManager
from agentic_underwriting.tracing.tracer import InMemoryTraceStore

CASE_ID = "case-001"
NOW = datetime(2026, 12, 5, 9, 0, tzinfo=UTC)
TIMED_OUT = "the model service could not be reached (APITimeoutError)"

# What a working model answers for risk scoring and for recommendation.
EXPLANATIONS = RiskExplanationDraft.model_validate(
    {
        "explanations": [
            {"factor": factor, "text": f"About the {factor.value} score."}
            for factor in RiskFactor
        ]
    }
)
RECOMMENDATION = RecommendationDraft.model_validate(
    {
        "decision": "approve",
        "rationale": "Nothing in the case calls for a closer look.",
        "next_actions": [],
    }
)


def _timeout() -> ModelUnavailableError:
    """What the adapter raises when a request to the model times out."""
    return ModelUnavailableError(TIMED_OUT)


@pytest.fixture
def state(make_application, make_enrichment):
    """A case that has finished intake and enrichment. Risk scoring runs next."""
    manager = InMemoryStateManager(clock=lambda: NOW)
    record = manager.create_case(CASE_ID, RawApplication(full_name="Alex Sample"))
    record = manager.commit_stage(
        CASE_ID,
        expected_version=record.version,
        stage=Stage.INTAKE,
        result=make_application(),
    )
    manager.commit_stage(
        CASE_ID,
        expected_version=record.version,
        stage=Stage.ENRICHMENT,
        result=make_enrichment(),
    )
    return manager


@pytest.fixture
def traces():
    return InMemoryTraceStore()


@pytest.fixture
def waits():
    """The seconds the pipeline asked to wait between attempts. Nothing sleeps."""
    return []


@pytest.fixture
def run(state, traces, waits):
    """Resume the case with a model that gives these replies, in order."""

    def _run(
        *replies: Any,
        model: Model | None = None,
        model_for: dict[Stage, Model] | None = None,
        retry: RetryPolicy = RetryPolicy(),
        fallback: Model | None = None,
    ) -> CaseRecord:
        pipeline = Pipeline(
            state_manager=state,
            trace_store=traces,
            model=model or FakeModel(*replies),
            model_for=model_for,
            fallback_model=fallback,
            lookups=mock_lookups(load_mock_data(MOCK_DATA_PATH)),
            rules=load_rules(HO3_V2_PATH),
            retry=retry,
            sleep=waits.append,
        )
        return pipeline.resume(CASE_ID)

    return _run


def _attempts(traces: InMemoryTraceStore) -> list[tuple[str, int, bool]]:
    """Each attempt that was traced: the agent, its number, and whether it failed."""
    return [
        (trace.agent.value, trace.attempt, trace.error is not None)
        for trace in traces.traces(CASE_ID)
    ]


# ---------- Retry, and recover ----------


def test_risk_scoring_that_times_out_once_is_retried_and_the_case_completes(run):
    record = run(_timeout(), EXPLANATIONS, RECOMMENDATION)

    assert (record.status, record.escalation, record.recommendation is None) == (
        CaseStatus.COMPLETED,
        None,
        False,
    )


def test_every_attempt_leaves_its_own_numbered_trace(run, traces):
    run(_timeout(), _timeout(), EXPLANATIONS, RECOMMENDATION)

    assert _attempts(traces) == [
        ("risk_scoring", 1, True),
        ("risk_scoring", 2, True),
        ("risk_scoring", 3, False),
        ("recommendation", 1, False),
    ]


def test_the_wait_doubles_between_attempts_and_follows_only_a_failed_one(run, waits):
    run(_timeout(), _timeout(), EXPLANATIONS, RECOMMENDATION)

    assert waits == [1.0, 2.0]


def test_a_failed_attempt_commits_nothing(run, state):
    run(_timeout(), EXPLANATIONS, RECOMMENDATION)

    # One audit event for each stage, and none for the attempt that failed.
    assert [event.stage for event in state.audit_trail(CASE_ID)] == [
        "created",
        "intake",
        "enrichment",
        "risk_scoring",
        "recommendation",
    ]


# ---------- Retry, then escalate ----------


def test_risk_scoring_that_keeps_timing_out_is_escalated_after_three_attempts(run):
    record = run(_timeout(), _timeout(), _timeout())

    assert record.escalation == Escalation(
        stage=Stage.RISK_SCORING,
        reason=f"ModelUnavailableError: {TIMED_OUT}",
        attempts=3,
        escalated_at=NOW,
    )


def test_an_escalated_case_has_no_assessment_and_no_recommendation(run):
    # A recommendation without a risk assessment would be a wrong answer
    # given silently. The case stays where it was.
    record = run(_timeout(), _timeout(), _timeout())

    assert (record.status, record.assessment, record.recommendation) == (
        CaseStatus.ENRICHMENT_DONE,
        None,
        None,
    )


def test_no_later_agent_runs_once_a_case_is_escalated(run, traces):
    run(_timeout(), _timeout(), _timeout())

    assert _attempts(traces) == [
        ("risk_scoring", 1, True),
        ("risk_scoring", 2, True),
        ("risk_scoring", 3, True),
    ]


def test_escalating_waits_between_attempts_and_not_after_the_last(run, waits):
    run(_timeout(), _timeout(), _timeout())

    assert waits == [1.0, 2.0]


def test_an_escalation_is_written_to_the_audit_trail(run, state):
    run(_timeout(), _timeout(), _timeout())

    assert state.audit_trail(CASE_ID)[-1].detail == {
        "stage": "risk_scoring",
        "attempts": 3,
        "reason": f"ModelUnavailableError: {TIMED_OUT}",
    }


# ---------- Which failures are retried ----------


@pytest.mark.parametrize(
    ("failure", "attempts"),
    [
        (ModelUnavailableError("the service is down"), 3),
        (ModelCutOffError("the answer was cut off"), 3),
        (ModelInvalidOutputError("the answer does not fit"), 3),
        (ModelRefusedError("the model declined to answer"), 1),
        (ModelRequestRejectedError("the request was rejected"), 1),
    ],
    ids=["unavailable", "cut_off", "invalid_output", "refused", "request_rejected"],
)
def test_a_failure_is_retried_only_when_trying_again_can_help(run, failure, attempts):
    record = run(failure, failure, failure)

    assert record.escalation.attempts == attempts


class _Broken:
    """A model with a fault of its own: an error no model call should raise."""

    def generate[Output: BaseModel](
        self, *, instructions: str, content: str, output_type: type[Output]
    ) -> ModelReply[Output]:
        raise RuntimeError("could not read the record for 100 Example Street")

    def run_tools(
        self,
        *,
        instructions: str,
        content: str,
        tools: Any,
        max_rounds: int,
        finished: Any,
    ) -> ToolRunReply:
        raise RuntimeError("could not read the record for 100 Example Street")


def test_an_unexpected_error_is_escalated_at_once_and_does_not_crash(run, waits):
    record = run(model=_Broken())

    assert (record.escalation.attempts, waits) == (1, [])


def test_an_unexpected_error_is_recorded_by_its_kind_and_not_its_message(
    run, state, traces, spans
):
    # Its message can quote the values it choked on.
    record = run(model=_Broken())

    recorded = json.dumps(
        [
            record.escalation.reason,
            [trace.error for trace in traces.traces(CASE_ID)],
            [event.detail for event in state.audit_trail(CASE_ID)],
            [dict(span.attributes) for span in spans()],
            [span.status.description for span in spans()],
            [dict(event.attributes or {}) for span in spans() for event in span.events],
        ]
    )
    assert (record.escalation.reason, "100 Example Street" in recorded) == (
        "RuntimeError (message withheld)",
        False,
    )


# ---------- A failure simulated in one agent only ----------


def test_a_stage_given_a_model_of_its_own_uses_it_and_the_others_do_not(run):
    for_risk_scoring = FakeModel(EXPLANATIONS)
    for_the_rest = FakeModel(RECOMMENDATION)

    run(model=for_the_rest, model_for={Stage.RISK_SCORING: for_risk_scoring})

    assert (
        [asked.output_type for asked in for_risk_scoring.requests],
        [asked.output_type for asked in for_the_rest.requests],
    ) == ([RiskExplanationDraft], [RecommendationDraft])


def test_a_simulated_timeout_in_risk_scoring_that_passes_is_recovered_from(
    run, traces
):
    times_out_twice = TimingOutModel(FakeModel(EXPLANATIONS), failures=2)

    record = run(RECOMMENDATION, model_for={Stage.RISK_SCORING: times_out_twice})

    assert (record.status, _attempts(traces)) == (
        CaseStatus.COMPLETED,
        [
            ("risk_scoring", 1, True),
            ("risk_scoring", 2, True),
            ("risk_scoring", 3, False),
            ("recommendation", 1, False),
        ],
    )


def test_a_simulated_timeout_in_risk_scoring_that_never_passes_is_escalated(run):
    always_times_out = TimingOutModel(FakeModel(EXPLANATIONS), failures=None)

    record = run(RECOMMENDATION, model_for={Stage.RISK_SCORING: always_times_out})

    assert (record.status, record.recommendation, record.escalation) == (
        CaseStatus.ENRICHMENT_DONE,
        None,
        Escalation(
            stage=Stage.RISK_SCORING,
            reason=f"ModelUnavailableError: {SIMULATED_TIMEOUT}",
            attempts=3,
            escalated_at=NOW,
        ),
    )


# ---------- A second model, for when the first cannot be reached ----------


def _models_used(traces: InMemoryTraceStore) -> list[tuple[str, int, str | None]]:
    return [
        (trace.agent.value, trace.attempt, trace.model)
        for trace in traces.traces(CASE_ID)
    ]


def test_fallback_model_is_tried_once_when_the_first_stays_unreachable(run, traces):
    second = FakeModel(EXPLANATIONS, model="second-model")

    record = run(_timeout(), _timeout(), _timeout(), RECOMMENDATION, fallback=second)

    # Three attempts on the first model, a fourth on the second, and the
    # next stage goes back to the first.
    assert (record.status, _models_used(traces)) == (
        CaseStatus.COMPLETED,
        [
            ("risk_scoring", 1, None),
            ("risk_scoring", 2, None),
            ("risk_scoring", 3, None),
            ("risk_scoring", 4, "second-model"),
            ("recommendation", 1, "fake-model"),
        ],
    )


def test_case_is_escalated_when_the_fallback_model_fails_too(run):
    second = FakeModel(ModelUnavailableError("the second service is down too"))

    record = run(_timeout(), _timeout(), _timeout(), fallback=second)

    assert (record.status, record.escalation.attempts, record.escalation.reason) == (
        CaseStatus.ENRICHMENT_DONE,
        4,
        "ModelUnavailableError: the second service is down too",
    )


def test_fallback_model_is_not_used_for_a_failure_that_is_not_an_outage(run):
    # A refusal or a rejected request is a problem with the case or the
    # setup. A second model would hide it.
    second = FakeModel(EXPLANATIONS)

    record = run(ModelRefusedError("the model declined to answer"), fallback=second)

    assert (record.escalation.attempts, second.requests) == (1, [])


def test_fallback_model_is_not_used_when_the_first_model_also_answered_badly(run):
    # The first model was reachable and gave an answer that could not be
    # used. An outage on the last attempt does not make that an outage.
    second = FakeModel(EXPLANATIONS)

    record = run(
        ModelInvalidOutputError("the model's answer did not fit the shape asked for"),
        _timeout(),
        _timeout(),
        fallback=second,
    )

    assert (record.status, record.escalation.attempts, second.requests) == (
        CaseStatus.ENRICHMENT_DONE,
        3,
        [],
    )


def test_fallback_model_is_tried_straight_after_the_last_attempt(run, waits):
    run(_timeout(), _timeout(), _timeout(), RECOMMENDATION, fallback=FakeModel(EXPLANATIONS))

    assert waits == [1.0, 2.0]


def test_falling_back_is_logged_as_it_happens(run, caplog):
    caplog.set_level(logging.INFO, logger="agentic_underwriting.pipeline")

    run(_timeout(), _timeout(), _timeout(), RECOMMENDATION, fallback=FakeModel(EXPLANATIONS))

    assert [record.getMessage() for record in caplog.records][2:] == [
        "case case-001: risk_scoring attempt 3 of 3 failed: ModelUnavailableError: "
        f"{TIMED_OUT}. Trying once more with the fallback model.",
        "case case-001: risk_scoring succeeded on attempt 4, with the fallback model.",
    ]


# ---------- The retry policy ----------


def test_a_policy_of_one_attempt_escalates_on_the_first_failure(run, waits):
    record = run(_timeout(), retry=RetryPolicy(max_attempts=1))

    assert (record.escalation.attempts, waits) == (1, [])


@pytest.mark.parametrize(
    "setting",
    [{"max_attempts": 0}, {"first_wait_seconds": -1.0}],
    ids=["no_attempts", "negative_wait"],
)
def test_a_policy_that_cannot_be_followed_is_refused_when_it_is_made(setting):
    # Found later, a negative wait would fail inside the very code that
    # handles a failure.
    with pytest.raises(ValueError):
        RetryPolicy(**setting)


# ---------- Coming back to an escalated case ----------


def test_resuming_an_escalated_case_finishes_it_and_clears_the_escalation(run, state):
    run(_timeout(), _timeout(), _timeout())

    record = run(EXPLANATIONS, RECOMMENDATION)

    assert (
        record.status,
        record.escalation,
        [event.stage for event in state.audit_trail(CASE_ID)][-3:],
    ) == (CaseStatus.COMPLETED, None, ["escalated", "risk_scoring", "recommendation"])


def test_resuming_an_escalated_case_that_fails_again_escalates_it_again(run, state):
    run(_timeout(), _timeout(), _timeout())

    record = run(_timeout(), _timeout(), _timeout())

    # A fresh run gets a fresh set of attempts, and a second audit event.
    assert (
        record.escalation.attempts,
        [event.stage for event in state.audit_trail(CASE_ID)][-2:],
    ) == (3, ["escalated", "escalated"])


# ---------- What is printed as it happens ----------


def test_each_failed_attempt_and_the_escalation_are_logged(run, caplog):
    caplog.set_level(logging.INFO, logger="agentic_underwriting.pipeline")

    run(_timeout(), _timeout(), _timeout())

    failed = f"failed: ModelUnavailableError: {TIMED_OUT}."
    assert [record.getMessage() for record in caplog.records] == [
        f"case case-001: risk_scoring attempt 1 of 3 {failed} "
        "Trying again in 1 second.",
        f"case case-001: risk_scoring attempt 2 of 3 {failed} "
        "Trying again in 2 seconds.",
        f"case case-001: risk_scoring attempt 3 of 3 {failed} "
        "Escalating the case to human review.",
    ]


def test_a_recovery_and_a_failure_that_is_not_retried_are_logged(run, caplog):
    caplog.set_level(logging.INFO, logger="agentic_underwriting.pipeline")

    run(_timeout(), EXPLANATIONS, ModelRefusedError("the model declined to answer"))

    assert [record.getMessage() for record in caplog.records][1:] == [
        "case case-001: risk_scoring succeeded on attempt 2 of 3.",
        "case case-001: recommendation attempt 1 of 3 failed: ModelRefusedError: "
        "the model declined to answer. This kind of failure is not retried. "
        "Escalating the case to human review.",
    ]


# ---------- What Phoenix is sent ----------


def test_the_span_of_an_escalated_run_is_marked_failed_and_says_why(run, spans):
    run(_timeout(), _timeout(), _timeout())

    pipeline_span = spans()[-1]
    assert (
        pipeline_span.status.status_code,
        json.loads(pipeline_span.attributes["output.value"]),
    ) == (
        StatusCode.ERROR,
        {
            "status": "enrichment_done",
            "escalated_at": "risk_scoring",
            "attempts": 3,
            "reason": f"ModelUnavailableError: {TIMED_OUT}",
        },
    )


# ---------- The real adapter, with a network that times out ----------
#
# These run the real Anthropic adapter and SDK over a fake network. Nothing
# leaves the machine: every request is answered by `_Network` below.


def _answer(reply: BaseModel) -> dict[str, Any]:
    """A response body as the service sends it, holding this reply as JSON."""
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": reply.model_dump_json()}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }


class _Network:
    """Stands in for the network to the model service.

    It gives each request the next reply. A reply of `None` is a request
    that never gets an answer: the underlying HTTP call times out. The last
    reply is repeated.
    """

    def __init__(self, *replies: dict[str, Any] | httpx2.Response | None) -> None:
        self._replies = list(replies)
        self.requests = 0

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests += 1
        reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if reply is None:
            raise httpx2.ReadTimeout("the read timed out", request=request)
        if isinstance(reply, httpx2.Response):
            return reply
        return httpx2.Response(200, json=reply)


def _real_adapter(network: _Network) -> AnthropicModel:
    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(network)),
    )
    return AnthropicModel(client, model="claude-sonnet-5-5")


def test_timeout_in_the_risk_scoring_model_call_is_retried_then_escalated(run):
    network = _Network(None)

    record = run(model=_real_adapter(network))

    assert (network.requests, record.status, record.escalation) == (
        3,
        CaseStatus.ENRICHMENT_DONE,
        Escalation(
            stage=Stage.RISK_SCORING,
            reason=f"ModelUnavailableError: {TIMED_OUT}",
            attempts=3,
            escalated_at=NOW,
        ),
    )


def test_timeout_in_the_risk_scoring_model_call_recovers_when_a_retry_answers(run):
    network = _Network(None, _answer(EXPLANATIONS), _answer(RECOMMENDATION))

    record = run(model=_real_adapter(network))

    assert (network.requests, record.status, record.escalation) == (
        3,
        CaseStatus.COMPLETED,
        None,
    )


def test_rejected_request_is_escalated_without_what_the_service_said_about_it(
    run, state, traces, spans, caplog
):
    # The service's own message can quote the request. Here it does.
    caplog.set_level(logging.INFO, logger="agentic_underwriting.pipeline")
    quoted = "the applicant lives at 100 Example Street"
    rejection = httpx2.Response(
        400,
        json={
            "type": "error",
            "error": {"type": "invalid_request_error", "message": quoted},
        },
    )

    record = run(model=_real_adapter(_Network(rejection)))

    recorded = json.dumps(
        [
            record.escalation.reason,
            [trace.error for trace in traces.traces(CASE_ID)],
            [event.detail for event in state.audit_trail(CASE_ID)],
            [dict(span.attributes) for span in spans()],
            [span.status.description for span in spans()],
            [logged.getMessage() for logged in caplog.records],
        ]
    )
    assert (record.escalation.reason, record.escalation.attempts, quoted in recorded) == (
        "ModelRequestRejectedError: the model service rejected the request "
        "(status 400, BadRequestError)",
        1,
        False,
    )

