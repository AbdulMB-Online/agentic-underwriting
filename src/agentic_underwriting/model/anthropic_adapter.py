"""The Anthropic adapter: the only module that imports the `anthropic` SDK.

It turns one `generate` call into one request to the Messages API and turns
the response, or the failure, into what the model interface promises.
"""

import os
from typing import Literal

import anthropic
from pydantic import BaseModel, ValidationError

from agentic_underwriting.model.interface import (
    ModelCutOffError,
    ModelInvalidOutputError,
    ModelRefusedError,
    ModelReply,
    ModelRequestRejectedError,
    ModelUnavailableError,
    TokenUsage,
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
        response = self._send(instructions, content, output_type)

        # Why the model stopped is checked first: a refused or cut-off
        # response is a normal response whose content cannot be trusted.
        if response.stop_reason == "refusal":
            details = response.stop_details
            category = details.category if details else None
            raise ModelRefusedError(f"the model declined to answer ({category})")
        if response.stop_reason in _RAN_OUT_OF_ROOM:
            raise ModelCutOffError(f"the answer was cut off ({response.stop_reason})")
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

    def _send(
        self, instructions: str, content: str, output_type: type[BaseModel]
    ) -> anthropic.types.Message:
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=self._max_tokens,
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
        return response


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
