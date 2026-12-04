"""The Anthropic adapter: the only module that imports the `anthropic` SDK.

It turns one `generate` call into one request to the Messages API, and one
`run_tools` call into a conversation in which the model calls tools. It
turns each response, or failure, into what the model interface promises.
"""

import os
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
        if response.stop_reason != "end_turn":
            raise ModelInvalidOutputError(
                f"the model stopped for an unexpected reason ({response.stop_reason})"
            )

        # A response can open with a thinking block, so text is found by type.
        text = next(
            (block.text for block in response.content if block.type == "text"), None
        )
        if text is None:
            raise ModelInvalidOutputError("the response held no text")
        return ModelReply(
            output=_parsed(text, output_type),
            usage=TokenUsage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
            model=response.model,
        )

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
                        f"({response.stop_reason})"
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
            # The requests answered before the failure were still paid for.
            error.requests = requests
            error.usage = TokenUsage(
                input_tokens=input_tokens, output_tokens=output_tokens
            )
            error.model = answered_by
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
            raise ModelRequestRejectedError(
                f"the model service rejected the request (status {status}): "
                f"{error.message}"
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
            category = details.category if details else None
            raise ModelRefusedError(f"the model declined to answer ({category})")
        if response.stop_reason in _RAN_OUT_OF_ROOM:
            raise ModelCutOffError(f"the answer was cut off ({response.stop_reason})")
        return response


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
    client = anthropic.Anthropic(timeout=REQUEST_TIMEOUT_SECONDS)
    return AnthropicModel(client, model=os.environ[MODEL_SETTING])
