import pytest
from pydantic import BaseModel

from agentic_underwriting.model.fake import FakeModel, ModelRequest, ToolCalls
from agentic_underwriting.model.interface import (
    Model,
    ModelRefusedError,
    ModelReply,
    TokenUsage,
    Tool,
    ToolRunReply,
)


class Answer(BaseModel):
    text: str


class OtherAnswer(BaseModel):
    number: int


def _ask(
    model: Model, output_type: type[BaseModel] = Answer
) -> ModelReply[BaseModel]:
    return model.generate(
        instructions="Answer the question.",
        content="Is the roof new?",
        output_type=output_type,
    )


def test_fake_model_given_one_reply_returns_it_as_the_output():
    model = FakeModel(Answer(text="yes"))

    reply = _ask(model)

    assert reply.output == Answer(text="yes")


def test_fake_model_given_several_replies_returns_them_in_order():
    model = FakeModel(Answer(text="first"), Answer(text="second"))

    outputs = [_ask(model).output, _ask(model).output]

    assert outputs == [Answer(text="first"), Answer(text="second")]


def test_fake_model_generate_records_the_request():
    model = FakeModel(Answer(text="yes"))

    _ask(model)

    assert model.requests == [
        ModelRequest(
            instructions="Answer the question.",
            content="Is the roof new?",
            output_type=Answer,
        )
    ]


def test_fake_model_reply_reports_the_given_usage():
    usage = TokenUsage(input_tokens=120, output_tokens=30)
    model = FakeModel(Answer(text="yes"), usage=usage)

    reply = _ask(model)

    assert reply.usage == usage


def test_fake_model_reply_names_the_model():
    model = FakeModel(Answer(text="yes"), model="test-model")

    reply = _ask(model)

    assert reply.model == "test-model"


def test_fake_model_given_an_error_raises_it():
    model = FakeModel(ModelRefusedError("declined"))

    with pytest.raises(ModelRefusedError, match="declined"):
        _ask(model)


def test_fake_model_given_an_error_then_a_reply_returns_the_reply_second():
    model = FakeModel(ModelRefusedError("declined"), Answer(text="yes"))
    with pytest.raises(ModelRefusedError):
        _ask(model)

    reply = _ask(model)

    assert reply.output == Answer(text="yes")


def test_fake_model_asked_more_times_than_it_has_replies_raises():
    model = FakeModel(Answer(text="yes"))
    _ask(model)

    with pytest.raises(AssertionError, match="no reply left"):
        _ask(model)


def test_fake_model_reply_of_another_type_raises():
    model = FakeModel(OtherAnswer(number=1))

    with pytest.raises(TypeError, match="OtherAnswer"):
        _ask(model, output_type=Answer)


# ---------- A run with tools ----------


def _run_tools(model: FakeModel, *, done_after: int = 99, max_rounds: int = 4) -> ToolRunReply:
    """Offer two tools. The work counts as finished after `done_after` tool calls."""
    ran: list[str] = []

    def tool(name: str, result: str) -> Tool:
        def run() -> str:
            ran.append(name)
            return result

        return Tool(name=name, description=f"The {name} tool.", run=run)

    return model.run_tools(
        instructions="Gather the evidence.",
        content="{}",
        tools=[tool("address", "found"), tool("hazard", "not_found")],
        max_rounds=max_rounds,
        finished=lambda: len(ran) >= done_after,
    )


def test_fake_model_run_tools_runs_each_scripted_call_and_keeps_what_it_returned():
    model = FakeModel(ToolCalls(["address"], ["hazard"]))

    _run_tools(model)

    assert model.tool_runs[0].results == [("address", "found"), ("hazard", "not_found")]


def test_fake_model_run_tools_stops_as_soon_as_the_work_is_finished():
    model = FakeModel(ToolCalls(["address"], ["hazard"]))

    reply = _run_tools(model, done_after=1)

    assert (reply.requests, model.tool_runs[0].results) == (1, [("address", "found")])


def test_fake_model_run_tools_stops_at_the_round_limit():
    model = FakeModel(ToolCalls(["address"], ["address"], ["address"]))

    reply = _run_tools(model, max_rounds=2)

    assert (reply.requests, len(model.tool_runs[0].results)) == (2, 2)
