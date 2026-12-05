import pytest
from pydantic import BaseModel

from agentic_underwriting.model.fake import FakeModel, ToolCalls
from agentic_underwriting.model.faults import SIMULATED_TIMEOUT, TimingOutModel
from agentic_underwriting.model.interface import (
    Model,
    ModelUnavailableError,
    Tool,
    ToolRunReply,
)


class Answer(BaseModel):
    text: str


def _ask(model: Model) -> str:
    """Ask once. Returns the answer, or the message of the failure."""
    try:
        reply = model.generate(instructions="i", content="c", output_type=Answer)
    except ModelUnavailableError as error:
        return str(error)
    return reply.output.text


def _run_tools(model: Model) -> ToolRunReply:
    return model.run_tools(
        instructions="i",
        content="c",
        tools=[Tool(name="lookup", description="d", run=lambda: "found")],
        max_rounds=4,
        finished=lambda: True,
    )


def test_timing_out_model_fails_the_set_number_of_calls_then_answers():
    model = TimingOutModel(FakeModel(Answer(text="yes")), failures=2)

    outcomes = [_ask(model), _ask(model), _ask(model)]

    assert outcomes == [SIMULATED_TIMEOUT, SIMULATED_TIMEOUT, "yes"]


def test_timing_out_model_told_to_fail_always_never_reaches_the_model():
    inner = FakeModel(Answer(text="yes"))
    model = TimingOutModel(inner, failures=None)

    outcomes = [_ask(model) for _ in range(5)]

    assert (set(outcomes), inner.requests) == ({SIMULATED_TIMEOUT}, [])


def test_timing_out_model_fails_a_run_with_tools_in_the_same_way():
    model = TimingOutModel(FakeModel(ToolCalls(["lookup"])), failures=1)
    with pytest.raises(ModelUnavailableError, match="simulated timeout"):
        _run_tools(model)

    reply = _run_tools(model)

    assert reply.requests == 1
