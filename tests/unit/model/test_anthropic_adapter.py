"""The adapter is tested with the real SDK client over a fake network layer.

Nothing leaves the machine: every request is answered by `_Service` below.
"""

import json
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import BaseModel

from agentic_underwriting.model.anthropic_adapter import (
    AnthropicModel,
    anthropic_model_from_environment,
)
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


class Answer(BaseModel):
    text: str


def _message(**overrides: Any) -> dict[str, Any]:
    """A response body as the service sends it, thinking block first."""
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "signature"},
            {"type": "text", "text": '{"text": "yes"}'},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
        **overrides,
    }


def _text(text: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": text}]


def _failure(status: int) -> httpx2.Response:
    body = {"type": "error", "error": {"type": "error", "message": "failed"}}
    return httpx2.Response(status, json=body)


class _Service:
    """Stands in for the Anthropic API and keeps each request body it received.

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


def _model(service: _Service, **settings: Any) -> AnthropicModel:
    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(service)),
    )
    return AnthropicModel(client, **{"model": "claude-sonnet-5-5", **settings})


def _ask(model: AnthropicModel) -> ModelReply[Answer]:
    return model.generate(
        instructions="Answer the question.",
        content="Is the roof new?",
        output_type=Answer,
    )


# ---------- The request ----------


def test_anthropic_model_sends_the_instructions_as_the_system_prompt():
    service = _Service(_message())

    _ask(_model(service))

    assert service.bodies[0]["system"] == "Answer the question."


def test_anthropic_model_sends_the_content_as_the_one_user_message():
    service = _Service(_message())

    _ask(_model(service))

    assert service.bodies[0]["messages"] == [
        {"role": "user", "content": "Is the roof new?"}
    ]


def test_anthropic_model_asks_for_json_in_the_shape_of_the_output_type():
    service = _Service(_message())

    _ask(_model(service))

    wanted = service.bodies[0]["output_config"]["format"]
    assert (
        wanted["type"],
        list(wanted["schema"]["properties"]),
        wanted["schema"]["additionalProperties"],
    ) == ("json_schema", ["text"], False)


def test_anthropic_model_names_the_model_it_was_given():
    service = _Service(_message())

    _ask(_model(service, model="some-other-model"))

    assert service.bodies[0]["model"] == "some-other-model"


def test_anthropic_model_sends_the_effort_it_was_given():
    service = _Service(_message())

    _ask(_model(service, effort="high"))

    assert service.bodies[0]["output_config"]["effort"] == "high"


def test_anthropic_model_sends_the_token_limit_it_was_given():
    service = _Service(_message())

    _ask(_model(service, max_tokens=2000))

    assert service.bodies[0]["max_tokens"] == 2000


def test_anthropic_model_leaves_out_settings_the_model_rejects():
    rejected = {"temperature", "top_p", "top_k", "thinking", "tool_choice"}
    service = _Service(_message())

    _ask(_model(service))

    assert rejected.isdisjoint(service.bodies[0])


# ---------- A usable answer ----------


def test_anthropic_model_returns_the_answer_in_the_shape_asked_for():
    model = _model(_Service(_message()))

    reply = _ask(model)

    assert reply.output == Answer(text="yes")


def test_anthropic_model_reports_the_tokens_the_service_counted():
    model = _model(_Service(_message()))

    reply = _ask(model)

    assert reply.usage == TokenUsage(input_tokens=120, output_tokens=30)


def test_anthropic_model_reports_the_model_that_answered():
    model = _model(_Service(_message(model="claude-sonnet-5-5-served")))

    reply = _ask(model)

    assert reply.model == "claude-sonnet-5-5-served"


# ---------- No usable answer ----------


def test_anthropic_model_refusal_raises_refused_with_its_category():
    refusal = _message(
        content=[],
        stop_reason="refusal",
        stop_details={
            "type": "refusal",
            "category": "general_harms",
            "explanation": "declined",
        },
    )
    model = _model(_Service(refusal))

    with pytest.raises(ModelRefusedError, match="general_harms"):
        _ask(model)


@pytest.mark.parametrize(
    "stop_reason",
    ["max_tokens", "model_context_window_exceeded"],
)
def test_anthropic_model_answer_that_ran_out_of_room_raises_cut_off(stop_reason):
    cut_off = _message(content=_text('{"text": "ye'), stop_reason=stop_reason)
    model = _model(_Service(cut_off))

    with pytest.raises(ModelCutOffError, match=stop_reason):
        _ask(model)


@pytest.mark.parametrize(
    "response",
    [
        _message(stop_reason="pause_turn"),
        _message(content=[]),
        _message(content=_text("The roof is new.")),
        _message(content=_text('{"text": 5}')),
        _message(content=_text('{"other": "yes"}')),
    ],
    ids=[
        "unexpected_stop_reason",
        "no_text",
        "not_json",
        "wrong_type",
        "wrong_field",
    ],
)
def test_anthropic_model_answer_that_does_not_fit_raises_invalid_output(response):
    model = _model(_Service(response))

    with pytest.raises(ModelInvalidOutputError):
        _ask(model)


def test_anthropic_model_invalid_output_error_does_not_repeat_the_answer():
    model = _model(_Service(_message(content=_text('{"other": "Alex Sample"}'))))

    with pytest.raises(ModelInvalidOutputError) as raised:
        _ask(model)

    assert "Alex Sample" not in str(raised.value)


@pytest.mark.parametrize(
    "failure",
    [
        _failure(408),
        _failure(429),
        _failure(500),
        _failure(529),
        httpx2.ConnectError("no route"),
        httpx2.ReadTimeout("too slow"),
        httpx2.Response(200, html="<html>Gateway page</html>"),
    ],
    ids=[
        "request_timeout",
        "rate_limited",
        "server_fault",
        "overloaded",
        "no_connection",
        "timed_out",
        "reply_is_not_a_message",
    ],
)
def test_anthropic_model_service_fault_raises_unavailable(failure):
    model = _model(_Service(failure))

    with pytest.raises(ModelUnavailableError):
        _ask(model)


@pytest.mark.parametrize(
    "status",
    [400, 401, 403, 404],
    ids=["bad_request", "wrong_key", "not_permitted", "unknown_model"],
)
def test_anthropic_model_setup_fault_raises_request_rejected(status):
    model = _model(_Service(_failure(status)))

    with pytest.raises(ModelRequestRejectedError, match=str(status)):
        _ask(model)


# ---------- Building one from the environment ----------


def test_anthropic_model_from_environment_uses_the_model_named_there(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    model = anthropic_model_from_environment()

    assert model.model == "claude-sonnet-5-5"


def test_anthropic_model_from_environment_leaves_every_retry_to_the_pipeline(
    monkeypatch,
):
    # The SDK would otherwise retry each request twice by itself, out of
    # sight of the retry policy and of the traces.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    model = anthropic_model_from_environment()

    assert model._client.max_retries == 0


@pytest.mark.parametrize("setting", ["ANTHROPIC_API_KEY", "ANTHROPIC_MODEL"])
def test_anthropic_model_from_environment_missing_setting_raises_naming_it(
    monkeypatch, setting
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    monkeypatch.delenv(setting)

    with pytest.raises(RuntimeError, match=setting):
        anthropic_model_from_environment()


# ---------- A run with tools ----------

THINKING = {"type": "thinking", "thinking": "", "signature": "signature"}


def _asks_for(*tools: str) -> dict[str, Any]:
    """A response in which the model asks for these tools, thinking block first."""
    calls = [
        {"type": "tool_use", "id": f"toolu_{number}", "name": tool, "input": {}}
        for number, tool in enumerate(tools, start=1)
    ]
    return _message(content=[THINKING, *calls], stop_reason="tool_use")


def _run_tools(
    model: AnthropicModel, *, done_after: int = 99, max_rounds: int = 4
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


def test_anthropic_model_run_tools_offers_each_tool_with_no_input_to_fill_in():
    service = _Service(_message())

    _run_tools(_model(service))

    assert service.bodies[0]["tools"] == [
        {
            "name": "address_lookup",
            "description": "Finds the address.",
            "input_schema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        }
    ]


def test_anthropic_model_run_tools_sends_back_the_models_turn_and_each_tool_result():
    service = _Service(_asks_for("address_lookup"), _message())

    _run_tools(_model(service))

    turn, results = service.bodies[1]["messages"][1:]
    assert (
        turn["role"],
        [block["type"] for block in turn["content"]],
        results,
    ) == (
        "assistant",
        ["thinking", "tool_use"],
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "found"}
            ],
        },
    )


def test_anthropic_model_run_tools_ends_when_the_model_stops_and_totals_the_usage():
    service = _Service(_asks_for("address_lookup"), _message())

    reply = _run_tools(_model(service))

    assert reply == ToolRunReply(
        usage=TokenUsage(input_tokens=240, output_tokens=60),
        model="claude-sonnet-5-5",
        requests=2,
    )


def test_anthropic_model_run_tools_asks_nothing_more_once_the_work_is_finished():
    service = _Service(_asks_for("address_lookup"))

    _run_tools(_model(service), done_after=1)

    assert len(service.bodies) == 1


def test_anthropic_model_run_tools_stops_at_the_round_limit():
    service = _Service(_asks_for("address_lookup"))

    reply = _run_tools(_model(service), max_rounds=3)

    assert reply.requests == 3


def test_anthropic_model_run_tools_tells_the_model_when_it_names_an_unknown_tool():
    service = _Service(_asks_for("delete_everything"), _message())

    _run_tools(_model(service))

    assert service.bodies[1]["messages"][2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": "there is no tool named delete_everything",
            "is_error": True,
        }
    ]


@pytest.mark.parametrize(
    ("stop_reason", "error"),
    [("refusal", ModelRefusedError), ("max_tokens", ModelCutOffError)],
)
def test_anthropic_model_run_tools_response_that_cannot_be_trusted_raises(
    stop_reason, error
):
    service = _Service(_message(stop_reason=stop_reason, stop_details=None))

    with pytest.raises(error):
        _run_tools(_model(service))


def test_anthropic_model_run_tools_error_carries_what_the_run_had_used_so_far():
    service = _Service(_asks_for("address_lookup"), _failure(529))

    with pytest.raises(ModelUnavailableError) as caught:
        _run_tools(_model(service))

    # One request was answered and the second failed.
    assert (caught.value.requests, caught.value.usage, caught.value.model) == (
        2,
        TokenUsage(input_tokens=120, output_tokens=30),
        "claude-sonnet-5-5",
    )


# ---------- What a failed request cost ----------

USED = TokenUsage(input_tokens=120, output_tokens=30)


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (_message(stop_reason="refusal", stop_details=None), ModelRefusedError),
        (_message(stop_reason="max_tokens"), ModelCutOffError),
        (_message(content=_text("not json at all")), ModelInvalidOutputError),
        (_message(content=[THINKING]), ModelInvalidOutputError),
        (_message(stop_reason="tool_use"), ModelInvalidOutputError),
    ],
    ids=["refused", "cut_off", "wrong_shape", "no_text", "unexpected_stop"],
)
def test_anthropic_model_reply_that_cannot_be_used_still_says_what_it_cost(
    reply, error
):
    # The reply arrived and was paid for, whatever was wrong with it.
    service = _Service(reply)

    with pytest.raises(error) as caught:
        _ask(_model(service))

    assert (caught.value.usage, caught.value.model) == (USED, "claude-sonnet-5-5")


def test_anthropic_model_request_that_got_no_reply_reports_no_cost():
    service = _Service(_failure(529))

    with pytest.raises(ModelUnavailableError) as caught:
        _ask(_model(service))

    assert caught.value.usage is None


def test_anthropic_model_run_tools_counts_the_reply_that_failed_with_those_before_it():
    refused = _message(stop_reason="refusal", stop_details=None)
    service = _Service(_asks_for("address_lookup"), refused)

    with pytest.raises(ModelRefusedError) as caught:
        _run_tools(_model(service))

    # Two replies were paid for: the one that asked for a tool, and the refusal.
    assert (caught.value.requests, caught.value.usage) == (
        2,
        TokenUsage(input_tokens=240, output_tokens=60),
    )


def test_anthropic_model_run_tools_counts_a_reply_it_rejects_itself_only_once():
    # A reply that stops for a reason the run does not expect has already
    # been added to the totals when it is rejected.
    service = _Service(_message(stop_reason="stop_sequence"))

    with pytest.raises(ModelInvalidOutputError) as caught:
        _run_tools(_model(service))

    assert (caught.value.requests, caught.value.usage) == (1, USED)


# ---------- What the service wrote stays out of an error's message ----------
#
# An error's message is recorded: in the trace, in the case record when a
# case is escalated, and in Phoenix. So it may hold only what this code
# words itself. Anything the service wrote could quote the request, and for
# intake the request is the applicant's own document.

PLANTED = "the applicant lives at 100 Example Street"


def _says(status: int) -> httpx2.Response:
    """A failure in which the service's own message quotes the request."""
    body = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": PLANTED},
    }
    return httpx2.Response(status, json=body)


def test_anthropic_model_rejected_request_names_its_kind_not_the_services_words():
    service = _Service(_says(400))

    with pytest.raises(ModelRequestRejectedError) as caught:
        _ask(_model(service))

    # What the service said is still on the error for a developer to read.
    # It is kept apart from the message, which is what gets recorded.
    assert (str(caught.value), PLANTED in (caught.value.service_message or "")) == (
        "the model service rejected the request (status 400, BadRequestError)",
        True,
    )


def _rejects(words: str, request_id: str | None = None) -> httpx2.Response:
    """A rejection in which the service says these words, as it would word them."""
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": words}}
    headers = {} if request_id is None else {"request-id": request_id}
    return httpx2.Response(400, json=body, headers=headers)


def test_anthropic_model_rejected_request_says_which_field_and_which_request():
    # The service opens its message with the field it objects to. That name
    # is part of the request's own structure, so it is safe to keep, and so
    # is the ID the service gave the request.
    words = "max_tokens: 1000000000 > 128000, which is the maximum allowed"
    service = _Service(_rejects(words, request_id="req_011CTestRequest"))

    with pytest.raises(ModelRequestRejectedError) as caught:
        _ask(_model(service))

    assert str(caught.value) == (
        "the model service rejected the request (status 400, BadRequestError; "
        "field: max_tokens; request: req_011CTestRequest)"
    )


def test_anthropic_model_rejected_request_keeps_the_field_and_drops_what_follows_it():
    service = _Service(_rejects(f"messages.0.content: {PLANTED}"))

    with pytest.raises(ModelRequestRejectedError) as caught:
        _ask(_model(service))

    assert str(caught.value) == (
        "the model service rejected the request (status 400, BadRequestError; "
        "field: messages.0.content)"
    )


@pytest.mark.parametrize(
    ("opens_with", "field"),
    [
        ("messages.0.content.1.text", "messages.0.content.1.text"),
        ("output_config.format.schema", "output_config.format.schema"),
        ("messages.alice", "messages"),
        ("messages.0.content.sample", "messages.0.content"),
        ("messages.5551234567", "messages"),
        ("output_config.format.schema.properties.full_name",
         "output_config.format.schema.properties"),
    ],
    ids=[
        "every_part_known",
        "known_names_only",
        "a_word_that_is_not_a_request_part",
        "a_word_after_known_parts",
        "a_number_too_long_to_be_a_position",
        "a_name_of_our_own_that_is_not_listed",
    ],
)
def test_anthropic_model_rejected_request_keeps_a_path_only_as_far_as_it_knows_it(
    opens_with, field
):
    # The path is text the service wrote. Each part is kept only if it is a
    # known name of a request part or a small position in a list.
    service = _Service(_rejects(f"{opens_with}: that is not allowed"))

    with pytest.raises(ModelRequestRejectedError) as caught:
        _ask(_model(service))

    assert str(caught.value) == (
        "the model service rejected the request (status 400, BadRequestError; "
        f"field: {field})"
    )


@pytest.mark.parametrize(
    "reply",
    [
        _rejects(f"{PLANTED}: that is not allowed"),
        _rejects("alex.sample: that is not allowed"),
        _rejects("messages.0.content.100 Example Street: that is not allowed"),
        _rejects("no field is named here", request_id="100 Example Street"),
    ],
    ids=[
        "words_before_the_colon",
        "path_that_is_not_into_a_request",
        "path_with_text_in_it",
        "request_id_that_is_not_one",
    ],
)
def test_anthropic_model_rejected_request_keeps_nothing_it_cannot_recognise(reply):
    # Only a path into a request, and only an ID shaped like one, are kept.
    service = _Service(reply)

    with pytest.raises(ModelRequestRejectedError) as caught:
        _ask(_model(service))

    assert str(caught.value) == (
        "the model service rejected the request (status 400, BadRequestError)"
    )


@pytest.mark.parametrize(
    "reply",
    [
        _says(400),
        _says(401),
        _says(529),
        _message(content=_text(PLANTED)),
        _message(content=_text(json.dumps({"reply": PLANTED}))),
        _message(
            stop_reason="refusal",
            stop_details={"type": "refusal", "category": PLANTED},
        ),
        _message(stop_reason=PLANTED),
    ],
    ids=[
        "request_rejected",
        "key_rejected",
        "service_overloaded",
        "reply_that_is_not_json",
        "reply_of_the_wrong_shape",
        "refusal_with_an_odd_category",
        "stop_reason_never_seen_before",
    ],
)
def test_anthropic_model_error_message_never_repeats_what_the_service_wrote(reply):
    service = _Service(reply)

    with pytest.raises(ModelError) as caught:
        _ask(_model(service))

    assert "100 Example Street" not in str(caught.value)


def test_anthropic_model_run_tools_error_never_repeats_what_the_service_wrote():
    service = _Service(_message(stop_reason=PLANTED))

    with pytest.raises(ModelError) as caught:
        _run_tools(_model(service))

    assert "100 Example Street" not in str(caught.value)

