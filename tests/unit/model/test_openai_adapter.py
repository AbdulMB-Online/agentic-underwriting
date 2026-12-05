"""The OpenAI adapter is tested with the real SDK client over a fake network.

Nothing leaves the machine: every request is answered by `_Service` below.
"""

import json
from typing import Any

import httpx2
import openai
import pytest
from pydantic import BaseModel, ConfigDict

from agentic_underwriting.model.interface import (
    ModelCutOffError,
    ModelError,
    ModelInvalidOutputError,
    ModelRefusedError,
    ModelReply,
    ModelRequestRejectedError,
    ModelUnavailableError,
    TokenUsage,
    Tool,
    ToolRunReply,
)
from agentic_underwriting.model.openai_adapter import (
    OpenAIModel,
    openai_model_from_environment,
)

PLANTED = "the applicant lives at 100 Example Street"
USED = TokenUsage(input_tokens=120, output_tokens=30)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


def _response(*output: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """A response body as the service sends it."""
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 0,
        "model": "gpt-6.1-terra",
        "status": "completed",
        "output": list(output),
        "usage": {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
        **overrides,
    }


def _says(text: str) -> dict[str, Any]:
    """An output item in which the model writes this text."""
    return {
        "type": "message",
        "id": "msg_test",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _refuses(why: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_test",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "refusal", "refusal": why}],
    }


def _calls(tool: str, number: int = 1) -> dict[str, Any]:
    """An output item in which the model asks for a tool."""
    return {
        "type": "function_call",
        "id": f"fc_{number}",
        "call_id": f"call_{number}",
        "name": tool,
        "arguments": "{}",
        "status": "completed",
    }


ANSWERED = _response(_says('{"text": "yes"}'))


def _failure(status: int, words: str = "failed") -> httpx2.Response:
    body = {"error": {"message": words, "type": "invalid_request_error"}}
    return httpx2.Response(status, json=body)


class _Service:
    """Stands in for the OpenAI API and keeps each request body it received.

    Given several replies it sends them in order, and repeats the last one.
    """

    def __init__(self, *replies: dict[str, Any] | httpx2.Response | Exception) -> None:
        self._replies = list(replies)
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx2.Response):
            return reply
        return httpx2.Response(200, json=reply)


def _model(service: _Service) -> OpenAIModel:
    client = openai.OpenAI(
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(service)),
    )
    return OpenAIModel(client, model="gpt-6.1-terra")


def _ask(model: OpenAIModel) -> ModelReply[Answer]:
    return model.generate(
        instructions="Answer the question.",
        content="Is the roof new?",
        output_type=Answer,
    )


def _run_tools(
    model: OpenAIModel, *, done_after: int = 99, max_rounds: int = 4
) -> ToolRunReply:
    """Offer one tool. The work counts as finished after `done_after` calls to it."""
    ran: list[str] = []

    def run() -> str:
        ran.append("address_lookup")
        return "found"

    return model.run_tools(
        instructions="Gather the evidence.",
        content="{}",
        tools=[Tool(name="address_lookup", description="Finds the address.", run=run)],
        max_rounds=max_rounds,
        finished=lambda: len(ran) >= done_after,
    )


# ---------- One answer in a fixed shape ----------


def test_openai_model_sends_instructions_content_and_the_shape_to_answer_in():
    service = _Service(ANSWERED)

    _ask(_model(service))

    body = service.bodies[0]
    assert (
        body["model"],
        body["instructions"],
        body["input"],
        body["text"]["format"]["type"],
        body["text"]["format"]["strict"],
        body["text"]["format"]["schema"]["properties"],
    ) == (
        "gpt-6.1-terra",
        "Answer the question.",
        "Is the roof new?",
        "json_schema",
        True,
        {"text": {"title": "Text", "type": "string"}},
    )


def test_openai_model_asks_the_service_not_to_keep_the_request():
    # The request can hold an applicant's document.
    service = _Service(ANSWERED)

    _ask(_model(service))

    assert service.bodies[0]["store"] is False


def test_openai_model_returns_the_answer_with_what_it_cost_and_who_answered():
    reply = _ask(_model(_Service(ANSWERED)))

    assert reply == ModelReply(output=Answer(text="yes"), usage=USED, model="gpt-6.1-terra")


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (_response(_refuses("I cannot help with that")), ModelRefusedError),
        (
            _response(status="incomplete", incomplete_details={"reason": "content_filter"}),
            ModelRefusedError,
        ),
        (
            _response(
                status="incomplete", incomplete_details={"reason": "max_output_tokens"}
            ),
            ModelCutOffError,
        ),
        (_response(_says("not json at all")), ModelInvalidOutputError),
        (_response(_says('{"other": "shape"}')), ModelInvalidOutputError),
        (_response(), ModelInvalidOutputError),
    ],
    ids=["refused", "filtered", "cut_off", "not_json", "wrong_shape", "no_text"],
)
def test_openai_model_reply_that_cannot_be_used_raises_and_says_what_it_cost(
    reply, error
):
    with pytest.raises(error) as caught:
        _ask(_model(_Service(reply)))

    assert (caught.value.usage, caught.value.model) == (USED, "gpt-6.1-terra")


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (_failure(500), ModelUnavailableError),
        (_failure(429), ModelUnavailableError),
        (httpx2.ReadTimeout("too slow"), ModelUnavailableError),
        (httpx2.ConnectError("no route"), ModelUnavailableError),
        (_failure(400), ModelRequestRejectedError),
        (_failure(401), ModelRequestRejectedError),
    ],
    ids=["server_error", "rate_limited", "timed_out", "no_route", "bad_request", "bad_key"],
)
def test_openai_model_failed_request_is_an_outage_or_a_rejection(failure, error):
    with pytest.raises(error) as caught:
        _ask(_model(_Service(failure)))

    assert caught.value.usage is None


def test_openai_model_rejected_request_names_its_kind_not_the_services_words():
    service = _Service(_failure(400, PLANTED))

    with pytest.raises(ModelRequestRejectedError) as caught:
        _ask(_model(service))

    assert (str(caught.value), PLANTED in (caught.value.service_message or "")) == (
        "the model service rejected the request (status 400, BadRequestError)",
        True,
    )


@pytest.mark.parametrize(
    "reply",
    [
        _failure(400, PLANTED),
        _failure(500, PLANTED),
        _response(_says(PLANTED)),
        _response(_refuses(PLANTED)),
        _response(status="incomplete", incomplete_details={"reason": PLANTED}),
        _response(status=PLANTED),
    ],
    ids=[
        "rejected",
        "server_error",
        "reply_that_is_not_json",
        "refusal_in_its_own_words",
        "reason_never_seen_before",
        "status_never_seen_before",
    ],
)
def test_openai_model_error_message_never_repeats_what_the_service_wrote(reply):
    with pytest.raises(ModelError) as caught:
        _ask(_model(_Service(reply)))

    assert "100 Example Street" not in str(caught.value)


# ---------- A run with tools ----------


def test_openai_model_run_tools_offers_each_tool_with_no_input_to_fill_in():
    service = _Service(_response(_says("done")))

    _run_tools(_model(service))

    assert service.bodies[0]["tools"] == [
        {
            "type": "function",
            "name": "address_lookup",
            "description": "Finds the address.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            "strict": True,
        }
    ]


def test_openai_model_run_tools_sends_back_the_models_turn_and_each_tool_result():
    service = _Service(_response(_calls("address_lookup")), _response(_says("done")))

    _run_tools(_model(service))

    turn, result = service.bodies[1]["input"][1:]
    assert ((turn["type"], turn["call_id"]), result) == (
        ("function_call", "call_1"),
        {"type": "function_call_output", "call_id": "call_1", "output": "found"},
    )


def test_openai_model_run_tools_ends_when_the_model_stops_and_totals_the_usage():
    service = _Service(_response(_calls("address_lookup")), _response(_says("done")))

    reply = _run_tools(_model(service))

    assert reply == ToolRunReply(
        usage=TokenUsage(input_tokens=240, output_tokens=60),
        model="gpt-6.1-terra",
        requests=2,
    )


def test_openai_model_run_tools_asks_nothing_more_once_the_work_is_finished():
    service = _Service(_response(_calls("address_lookup")))

    _run_tools(_model(service), done_after=1)

    assert len(service.bodies) == 1


def test_openai_model_run_tools_stops_at_the_round_limit():
    service = _Service(_response(_calls("address_lookup")))

    reply = _run_tools(_model(service), max_rounds=3)

    assert reply.requests == 3


def test_openai_model_run_tools_tells_the_model_when_it_names_an_unknown_tool():
    service = _Service(_response(_calls("delete_everything")), _response(_says("done")))

    _run_tools(_model(service))

    assert service.bodies[1]["input"][2] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "there is no tool named delete_everything",
    }


def test_openai_model_run_tools_error_carries_what_the_run_had_used_so_far():
    service = _Service(_response(_calls("address_lookup")), _failure(503))

    with pytest.raises(ModelUnavailableError) as caught:
        _run_tools(_model(service))

    assert (caught.value.requests, caught.value.usage, caught.value.model) == (
        2,
        USED,
        "gpt-6.1-terra",
    )


# ---------- Building one from the environment ----------


def test_openai_model_from_environment_uses_the_model_named_there(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6.1-terra")

    model = openai_model_from_environment()

    # Like the first model's adapter, it leaves every retry to the pipeline.
    assert (model.model, model._client.max_retries) == ("gpt-6.1-terra", 0)


@pytest.mark.parametrize("setting", ["OPENAI_API_KEY", "OPENAI_MODEL"])
def test_openai_model_from_environment_missing_setting_raises_naming_it(
    monkeypatch, setting
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6.1-terra")
    monkeypatch.delenv(setting)

    with pytest.raises(RuntimeError, match=setting):
        openai_model_from_environment()
