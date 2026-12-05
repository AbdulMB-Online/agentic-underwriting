import json
from collections.abc import Callable
from datetime import UTC, datetime

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from agentic_underwriting.contracts.case import Stage
from agentic_underwriting.contracts.trace import StepTrace
from agentic_underwriting.model.fake import FakeModel, ToolCalls
from agentic_underwriting.model.interface import (
    Model,
    ModelCutOffError,
    ModelError,
    ModelUnavailableError,
    TokenUsage,
    Tool,
)
from agentic_underwriting.tracing import redaction
from agentic_underwriting.tracing.redaction import RedactingSpanProcessor
from agentic_underwriting.tracing.tracer import InMemoryTraceStore, trace_step

NOW = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
CASE_ID = "case-001"
USAGE = TokenUsage(input_tokens=100, output_tokens=20)


class _Note(BaseModel):
    text: str


def _ask(times: int) -> Callable[[Model], _Note]:
    """A step that asks the model this many times and returns the last answer."""

    def step(model: Model) -> _Note:
        for _ in range(times):
            reply = model.generate(instructions="i", content="c", output_type=_Note)
        return reply.output

    return step


def _trace_step(model: Model, step: Callable[[Model], _Note]) -> StepTrace:
    """Run one step with a fixed clock and a timer that reads 10.0 then 10.25."""
    store = InMemoryTraceStore()
    readings = iter((10.0, 10.25))
    try:
        trace_step(
            store,
            case_id=CASE_ID,
            agent=Stage.INTAKE,
            agent_input=_Note(text="asked"),
            model=model,
            step=step,
            clock=lambda: NOW,
            timer=lambda: next(readings),
        )
    except ModelError:
        pass
    (trace,) = store.traces(CASE_ID)
    return trace


def test_trace_step_records_the_agent_its_input_output_duration_and_tokens():
    model = FakeModel(_Note(text="answered"), usage=USAGE, model="some-model")

    trace = _trace_step(model, _ask(1))

    assert trace == StepTrace(
        case_id=CASE_ID,
        agent=Stage.INTAKE,
        started_at=NOW,
        duration_ms=250.0,
        input={"text": "asked"},
        output={"text": "answered"},
        error=None,
        model="some-model",
        model_calls=1,
        input_tokens=100,
        output_tokens=20,
    )


def test_trace_step_adds_up_the_tokens_of_every_model_call_in_the_step():
    model = FakeModel(_Note(text="first"), _Note(text="second"), usage=USAGE)

    trace = _trace_step(model, _ask(2))

    assert (trace.model_calls, trace.input_tokens, trace.output_tokens) == (2, 200, 40)


def test_trace_step_counts_every_request_of_a_run_with_tools():
    def step(model: Model) -> _Note:
        model.run_tools(
            instructions="i",
            content="c",
            tools=[Tool(name="lookup", description="d", run=lambda: "found")],
            max_rounds=4,
            finished=lambda: False,
        )
        return _Note(text="done")

    trace = _trace_step(FakeModel(ToolCalls(["lookup"], ["lookup"]), usage=USAGE), step)

    # Two rounds of tool calls, then one request in which the model stops.
    assert (trace.model_calls, trace.input_tokens, trace.output_tokens) == (3, 300, 60)


def test_trace_step_of_a_run_with_tools_that_fails_keeps_what_the_run_had_used():
    def step(model: Model) -> _Note:
        model.run_tools(
            instructions="i",
            content="c",
            tools=[Tool(name="lookup", description="d", run=lambda: "found")],
            max_rounds=4,
            finished=lambda: False,
        )
        return _Note(text="done")

    fails_in_round_two = ToolCalls(["lookup"], ModelUnavailableError("down"))

    trace = _trace_step(FakeModel(fails_in_round_two, usage=USAGE), step)

    assert (
        trace.error,
        trace.model_calls,
        trace.input_tokens,
        trace.output_tokens,
        trace.model,
    ) == ("ModelUnavailableError: down", 2, 100, 20, "fake-model")


def test_trace_step_counts_the_tokens_of_a_reply_that_could_not_be_used():
    # The adapter says what a reply cost even when it has to reject it.
    cut_off = ModelCutOffError("the answer was cut off (max_tokens)")
    cut_off.usage = USAGE
    cut_off.model = "some-model"

    trace = _trace_step(FakeModel(cut_off), _ask(1))

    assert (
        trace.error,
        trace.model_calls,
        trace.input_tokens,
        trace.output_tokens,
        trace.model,
    ) == (
        "ModelCutOffError: the answer was cut off (max_tokens)",
        1,
        100,
        20,
        "some-model",
    )


def test_trace_step_records_a_failed_step_with_its_error_and_what_it_had_used():
    model = FakeModel(_Note(text="first"), ModelUnavailableError("down"), usage=USAGE)

    trace = _trace_step(model, _ask(2))

    assert (trace.output, trace.error, trace.model_calls, trace.input_tokens) == (
        None,
        "ModelUnavailableError: down",
        2,
        100,
    )


def test_trace_step_passes_on_the_error_of_a_failed_step():
    model = FakeModel(ModelUnavailableError("down"))

    with pytest.raises(ModelUnavailableError):
        trace_step(
            InMemoryTraceStore(),
            case_id=CASE_ID,
            agent=Stage.INTAKE,
            agent_input=_Note(text="asked"),
            model=model,
            step=_ask(1),
        )


# ---------- The OpenTelemetry span of a step, which is what Phoenix shows ----------


def test_trace_step_span_carries_the_agent_the_case_and_the_input_and_output(spans):
    _trace_step(FakeModel(_Note(text="answered")), _ask(1))

    (span,) = spans()
    assert (
        span.name,
        span.attributes["openinference.span.kind"],
        span.attributes["session.id"],
        json.loads(span.attributes["input.value"]),
        json.loads(span.attributes["output.value"]),
    ) == ("intake", "AGENT", CASE_ID, {"text": "asked"}, {"text": "answered"})


def test_trace_step_span_of_a_failed_step_is_marked_as_an_error(spans):
    _trace_step(FakeModel(ModelUnavailableError("down")), _ask(1))

    (span,) = spans()
    assert span.status.status_code is StatusCode.ERROR


# ---------- What a step tells the redactor ----------


class _Person(BaseModel):
    full_name: str | None = None
    street: str | None = None


def test_trace_step_notes_the_name_and_street_it_meets_for_the_run_in_progress(spans):
    redactor = RedactingSpanProcessor(SimpleSpanProcessor(InMemorySpanExporter()))
    redaction.activate(redactor)
    model = FakeModel(_Person(full_name="Jamie Carter"))

    def step(model: Model) -> _Person:
        # The model's own reply names the applicant. The step returns nothing
        # that does, as intake does when it empties a conflicting answer.
        model.generate(instructions="i", content="{}", output_type=_Person)
        return _Person()

    try:
        trace_step(
            InMemoryTraceStore(),
            case_id=CASE_ID,
            agent=Stage.INTAKE,
            agent_input=_Person(street="18 Monument Avenue"),
            model=model,
            step=step,
        )
    finally:
        redaction.activate(None)

    (span,) = spans()
    assert redactor.remembered(span.context.trace_id) == {
        "full_name": {"Jamie Carter", "Jamie", "Carter"},
        "street": {"18 Monument Avenue"},
    }


# ---------- A step whose trace cannot be written, or whose error is not ours ----------


class _StoreThatIsDown(InMemoryTraceStore):
    def record(self, trace: StepTrace) -> None:
        raise ConnectionError("the trace store could not be reached")


def _step_with(store: InMemoryTraceStore, model: FakeModel) -> _Note:
    return trace_step(
        store,
        case_id=CASE_ID,
        agent=Stage.INTAKE,
        agent_input=_Note(text="asked"),
        model=model,
        step=_ask(1),
    )


def test_trace_step_whose_trace_cannot_be_written_still_returns_the_result():
    # Losing a trace must not lose the case.
    result = _step_with(_StoreThatIsDown(), FakeModel(_Note(text="answered")))

    assert result == _Note(text="answered")


def test_trace_step_whose_trace_cannot_be_written_still_raises_the_steps_own_error():
    # The step's failure decides what happens next, not the trace store's.
    with pytest.raises(ModelUnavailableError):
        _step_with(_StoreThatIsDown(), FakeModel(ModelUnavailableError("down")))


def test_trace_step_records_the_number_of_the_attempt():
    store = InMemoryTraceStore()

    trace_step(
        store,
        case_id=CASE_ID,
        agent=Stage.INTAKE,
        agent_input=_Note(text="asked"),
        model=FakeModel(_Note(text="answered")),
        step=_ask(1),
        attempt=2,
    )

    assert store.traces(CASE_ID)[0].attempt == 2

