import pytest
from pydantic import BaseModel

from agentic_underwriting.model.fake import FakeModel, ModelRequest
from agentic_underwriting.model.interface import (
    Model,
    ModelRefusedError,
    ModelReply,
    TokenUsage,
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
