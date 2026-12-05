"""The Anthropic adapter: the only module that imports the `anthropic` SDK.

It turns one `generate` call into one request to the Messages API, and one
`run_tools` call into a conversation in which the model calls tools. It
turns each response, or failure, into what the model interface promises.
"""

import os
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal

import anthropic
from pydantic import BaseModel, ValidationError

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

Effort = Literal["low", "medium", "high", "xhigh", "max"]

API_KEY_SETTING = "ANTHROPIC_API_KEY"
MODEL_SETTING = "ANTHROPIC_MODEL"

DEFAULT_MAX_TOKENS = 16_000
REQUEST_TIMEOUT_SECONDS = 60.0

_RAN_OUT_OF_ROOM = ("max_tokens", "model_context_window_exceeded")
# What one of the service's fixed values looks like: a single plain word.
_PLAIN_WORD = re.compile(r"[a-z][a-z0-9_]{0,39}")
# The fields a request can have at its top level, and the shape of a path
# from one of them into the request, such as `messages.0.content`.
_REQUEST_FIELDS = frozenset(
    {
        "model",
        "max_tokens",
        "system",
        "messages",
        "tools",
        "tool_choice",
        "output_config",
        "thinking",
        "metadata",
        "stop_sequences",
        "stream",
    }
)
_FIELD_PATH = re.compile(r"[a-z_]+(?:\.[a-z0-9_]+){0,10}")
# The names the parts of a request have below its top level. A path may
# also hold a position in a list, which is a small number.
_REQUEST_PARTS = frozenset(
    {
        "role",
        "content",
        "type",
        "text",
        "id",
        "name",
        "input",
        "tool_use_id",
        "is_error",
        "signature",
        "source",
        "data",
        "cache_control",
        "description",
        "input_schema",
        "properties",
        "required",
        "items",
        "strict",
        "effort",
        "format",
        "schema",
    }
)
_LONGEST_POSITION = 3
# The shape of the ID the service gives each request.
_REQUEST_ID = re.compile(r"req_[A-Za-z0-9]{1,60}")
_WORTH_TRYING_AGAIN = (408, 409, 429)


class AnthropicModel:
    """A Claude model reached through the Anthropic API."""

    def __init__(
        self,
        client: anthropic.Anthropic,
        *,
        model: str,
        effort: Effort = "low",
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self._client = client
        self.model = model
        self._effort = effort
        self._max_tokens = max_tokens

    def generate[Output: BaseModel](
        self, *, instructions: str, content: str, output_type: type[Output]
    ) -> ModelReply[Output]:
        response = self._send(
            system=instructions,
            messages=[{"role": "user", "content": content}],
            output_config={
                "effort": self._effort,
                "format": {
                    "type": "json_schema",
                    "schema": anthropic.transform_schema(output_type),
                },
            },
        )
        try:
            if response.stop_reason != "end_turn":
                raise ModelInvalidOutputError(
                    "the model stopped for an unexpected reason "
                    f"({_plain_word(response.stop_reason)})"
                )

            # A response can open with a thinking block, so text is found by type.
            text = next(
                (block.text for block in response.content if block.type == "text"),
                None,
            )
            if text is None:
                raise ModelInvalidOutputError("the response held no text")
            output = _parsed(text, output_type)
        except ModelError as error:
            # The reply arrived and was paid for, whatever was wrong with it.
            _carry_cost(error, response)
            raise
        return ModelReply(output=output, usage=_usage(response), model=response.model)

    def run_tools(
        self,
        *,
        instructions: str,
        content: str,
        tools: Sequence[Tool],
        max_rounds: int,
        finished: Callable[[], bool],
    ) -> ToolRunReply:
        by_name = {tool.name: tool for tool in tools}
        # The model passes a tool nothing, so each tool has no input to fill in.
        offered = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            }
            for tool in tools
        ]
        messages: list[Any] = [{"role": "user", "content": content}]
        input_tokens = output_tokens = requests = 0
        answered_by: str | None = None

        try:
            for _ in range(max_rounds):
                requests += 1
                response = self._send(
                    system=instructions,
                    messages=messages,
                    tools=offered,
                    output_config={"effort": self._effort},
                )
                input_tokens += response.usage.input_tokens
                output_tokens += response.usage.output_tokens
                answered_by = response.model
                if response.stop_reason == "end_turn":
                    break
                if response.stop_reason != "tool_use":
                    raise ModelInvalidOutputError(
                        "the model stopped for an unexpected reason "
                        f"({_plain_word(response.stop_reason)})"
                    )

                # The model's whole turn goes back unchanged, thinking
                # included, followed by one result for each tool it asked for.
                messages.append({"role": "assistant", "content": response.content})
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            _tool_result(call.id, by_name.get(call.name), call.name)
                            for call in response.content
                            if call.type == "tool_use"
                        ],
                    }
                )
                if finished():
                    break
        except ModelError as error:
            # The replies before the failure were still paid for, and so was
            # the failed one if it was a reply that could not be used.
            failed = error.usage or TokenUsage(input_tokens=0, output_tokens=0)
            error.requests = requests
            error.usage = TokenUsage(
                input_tokens=input_tokens + failed.input_tokens,
                output_tokens=output_tokens + failed.output_tokens,
            )
            error.model = answered_by or error.model
            raise

        return ToolRunReply(
            usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            model=answered_by or self.model,
            requests=requests,
        )

    def _send(self, **request: Any) -> anthropic.types.Message:
        """Send one request. A response that cannot be trusted raises."""
        try:
            response = self._client.messages.create(
                model=self.model, max_tokens=self._max_tokens, **request
            )
        except anthropic.APIStatusError as error:
            status = error.status_code
            if status in _WORTH_TRYING_AGAIN or status >= 500:
                raise ModelUnavailableError(
                    f"the model service failed (status {status})"
                ) from error
            # The message names the kind of rejection, the field of the
            # request the service objected to and the ID it gave the request.
            # What the service wrote about it can quote the request, so it
            # stays off the message and is only carried alongside.
            said = _what_the_service_said(error)
            known = [f"status {status}, {type(error).__name__}"]
            field = _field_named(said)
            if field is not None:
                known.append(f"field: {field}")
            if isinstance(error.request_id, str) and _REQUEST_ID.fullmatch(
                error.request_id
            ):
                known.append(f"request: {error.request_id}")
            raise ModelRequestRejectedError(
                f"the model service rejected the request ({'; '.join(known)})",
                service_message=said,
            ) from error
        except anthropic.APIError as error:
            raise ModelUnavailableError(
                f"the model service could not be reached ({type(error).__name__})"
            ) from error
        # A proxy or gateway can answer 200 with a page of its own.
        if not isinstance(response, anthropic.types.Message):
            raise ModelUnavailableError("the model service did not send a message")

        # Why the model stopped is checked first: a refused or cut-off
        # response is a normal response whose content cannot be trusted.
        if response.stop_reason == "refusal":
            details = response.stop_details
            category = _plain_word(details.category) if details else None
            raise _carry_cost(
                ModelRefusedError(f"the model declined to answer ({category})"),
                response,
            )
        if response.stop_reason in _RAN_OUT_OF_ROOM:
            raise _carry_cost(
                ModelCutOffError(f"the answer was cut off ({response.stop_reason})"),
                response,
            )
        return response


def _plain_word(value: object) -> str:
    """A value the service sent, if it is one plain word, as its fixed values are.

    Such a value is repeated in an error's message. Anything else could be
    text of any kind, so it is not.
    """
    if isinstance(value, str) and _PLAIN_WORD.fullmatch(value):
        return value
    return "unrecognised"


def _what_the_service_said(error: anthropic.APIStatusError) -> str:
    """The service's own words about a request it turned down."""
    body = error.body
    inner = body.get("error") if isinstance(body, dict) else None
    words = inner.get("message") if isinstance(inner, dict) else None
    return words if isinstance(words, str) else error.message


def _field_named(said: str) -> str | None:
    """The field of the request a rejection points at, when the service names one.

    The service opens such a message with a path into the request and a
    colon, as in `messages.0.content: ...`. A path made of a request's own
    field names and positions is safe to repeat, but the path is still text
    the service wrote. So it must start at a field a request has, and it is
    kept only as far as every part is a known name of a request part or a
    position in a list. It is cut at the first part that is neither. What
    follows the colon is never taken: it can quote the request.
    """
    path, colon, _ = said.partition(":")
    if not colon or not _FIELD_PATH.fullmatch(path):
        return None
    first, *rest = path.split(".")
    if first not in _REQUEST_FIELDS:
        return None
    known = [first]
    for part in rest:
        is_position = part.isdecimal() and len(part) <= _LONGEST_POSITION
        if not (is_position or part in _REQUEST_PARTS):
            break
        known.append(part)
    return ".".join(known)


def _usage(response: anthropic.types.Message) -> TokenUsage:
    return TokenUsage(
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )


def _carry_cost[Error: ModelError](
    error: Error, response: anthropic.types.Message
) -> Error:
    """Put on an error what the reply behind it cost, and hand the error back."""
    error.usage = _usage(response)
    error.model = response.model
    return error


def _tool_result(call_id: str, tool: Tool | None, name: str) -> dict[str, Any]:
    """What the model is told about one tool it asked for."""
    if tool is None:
        return {
            "type": "tool_result",
            "tool_use_id": call_id,
            "content": f"there is no tool named {name}",
            "is_error": True,
        }
    return {"type": "tool_result", "tool_use_id": call_id, "content": tool.run()}


def _parsed[Output: BaseModel](text: str, output_type: type[Output]) -> Output:
    try:
        return output_type.model_validate_json(text)
    except ValidationError as error:
        # Only where and what kind of problem: the answer itself may hold
        # applicant data, so it is kept out of the message.
        problems = ", ".join(
            f"{'.'.join(str(part) for part in problem['loc']) or 'answer'} "
            f"({problem['type']})"
            for problem in error.errors()
        )
        raise ModelInvalidOutputError(
            f"the answer does not fit {output_type.__name__}: {problems}"
        ) from None


def anthropic_model_from_environment() -> AnthropicModel:
    """Build the adapter from the settings listed in `.env.example`."""
    missing = [
        setting
        for setting in (API_KEY_SETTING, MODEL_SETTING)
        if not os.environ.get(setting)
    ]
    if missing:
        raise RuntimeError(f"{' and '.join(missing)} must be set. See .env.example.")
    # The SDK would retry a failed request twice by itself. Retries belong to
    # the pipeline's retry policy, where each one is counted and traced.
    client = anthropic.Anthropic(timeout=REQUEST_TIMEOUT_SECONDS, max_retries=0)
    return AnthropicModel(client, model=os.environ[MODEL_SETTING])
