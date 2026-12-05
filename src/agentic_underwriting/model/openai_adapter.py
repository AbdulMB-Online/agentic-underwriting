"""The OpenAI adapter: the only module that imports the `openai` SDK.

It gives a second model, from another service, behind the same interface as
the first. It turns one `generate` call into one request to the Responses
API, and one `run_tools` call into a conversation in which the model calls
tools. It turns each response, or failure, into what the model interface
promises, under the same rule as the first adapter: an error's message holds
nothing the service wrote.
"""

import os
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal

import openai
from openai.types.responses import Response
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

Effort = Literal["none", "low", "medium", "high", "xhigh", "max"]

API_KEY_SETTING = "OPENAI_API_KEY"
MODEL_SETTING = "OPENAI_MODEL"

DEFAULT_MAX_OUTPUT_TOKENS = 16_000
REQUEST_TIMEOUT_SECONDS = 60.0

_WORTH_TRYING_AGAIN = (408, 409, 429)
# What one of the service's fixed values looks like: a single plain word.
_PLAIN_WORD = re.compile(r"[a-z][a-z0-9_]{0,39}")
# The shape of the ID the service gives each request.
_REQUEST_ID = re.compile(r"req_[A-Za-z0-9]{1,60}")


class OpenAIModel:
    """An OpenAI model reached through the Responses API."""

    def __init__(
        self,
        client: openai.OpenAI,
        *,
        model: str,
        effort: Effort = "low",
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> None:
        self._client = client
        self.model = model
        self._effort = effort
        self._max_output_tokens = max_output_tokens

    def generate[Output: BaseModel](
        self, *, instructions: str, content: str, output_type: type[Output]
    ) -> ModelReply[Output]:
        response = self._send(
            instructions=instructions,
            input=content,
            text={
                "format": {
                    "type": "json_schema",
                    "name": output_type.__name__,
                    "schema": output_type.model_json_schema(),
                    "strict": True,
                }
            },
        )
        try:
            text = _text(response)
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
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
                "strict": True,
            }
            for tool in tools
        ]
        conversation: list[Any] = [{"role": "user", "content": content}]
        input_tokens = output_tokens = requests = 0
        answered_by: str | None = None

        try:
            for _ in range(max_rounds):
                requests += 1
                response = self._send(
                    instructions=instructions,
                    input=conversation,
                    tools=offered,
                    # Nothing is kept on the service, so the model's reasoning
                    # has to travel back with the conversation.
                    include=["reasoning.encrypted_content"],
                )
                used = _usage(response)
                input_tokens += used.input_tokens
                output_tokens += used.output_tokens
                answered_by = response.model
                calls = [item for item in response.output if item.type == "function_call"]
                if not calls:
                    break

                # The model's whole turn goes back unchanged, followed by one
                # result for each tool it asked for.
                conversation += response.output
                for call in calls:
                    tool = by_name.get(call.name)
                    conversation.append(
                        {
                            "type": "function_call_output",
                            "call_id": call.call_id,
                            "output": f"there is no tool named {call.name}"
                            if tool is None
                            else tool.run(),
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

    def _send(self, **request: Any) -> Response:
        """Send one request. A response that cannot be trusted raises."""
        try:
            response = self._client.responses.create(
                model=self.model,
                max_output_tokens=self._max_output_tokens,
                reasoning={"effort": self._effort},
                # The request can hold an applicant's document, so the
                # service is asked not to keep it.
                store=False,
                **request,
            )
        except openai.APIStatusError as error:
            status = error.status_code
            if status in _WORTH_TRYING_AGAIN or status >= 500:
                raise ModelUnavailableError(
                    f"the model service failed (status {status})"
                ) from error
            # What the service wrote about it can quote the request, so it
            # stays off the message and is only carried alongside.
            known = [f"status {status}, {type(error).__name__}"]
            if isinstance(error.request_id, str) and _REQUEST_ID.fullmatch(
                error.request_id
            ):
                known.append(f"request: {error.request_id}")
            raise ModelRequestRejectedError(
                f"the model service rejected the request ({'; '.join(known)})",
                service_message=error.message,
            ) from error
        except openai.APIError as error:
            raise ModelUnavailableError(
                f"the model service could not be reached ({type(error).__name__})"
            ) from error
        # A proxy or gateway can answer 200 with a page of its own.
        if not isinstance(response, Response):
            raise ModelUnavailableError("the model service did not send a response")

        # Why the model stopped is checked first: a refused or cut-off
        # response is a normal response whose content cannot be trusted.
        if any(
            part.type == "refusal"
            for item in response.output
            if item.type == "message"
            for part in item.content
        ):
            raise _carry_cost(ModelRefusedError("the model declined to answer"), response)
        if response.status == "incomplete":
            details = response.incomplete_details
            reason = _plain_word(details.reason if details else None)
            if reason == "content_filter":
                raise _carry_cost(
                    ModelRefusedError("the model declined to answer (content_filter)"),
                    response,
                )
            raise _carry_cost(
                ModelCutOffError(f"the answer was cut off ({reason})"), response
            )
        if response.status != "completed":
            raise _carry_cost(
                ModelInvalidOutputError(
                    "the response did not complete "
                    f"({_plain_word(response.status)})"
                ),
                response,
            )
        return response


def _text(response: Response) -> str | None:
    """Everything the model wrote, or None if it wrote nothing."""
    written = [
        part.text
        for item in response.output
        if item.type == "message"
        for part in item.content
        if part.type == "output_text"
    ]
    return "".join(written) if written else None


def _plain_word(value: object) -> str:
    """A value the service sent, if it is one plain word, as its fixed values are.

    Such a value is repeated in an error's message. Anything else could be
    text of any kind, so it is not.
    """
    if isinstance(value, str) and _PLAIN_WORD.fullmatch(value):
        return value
    return "unrecognised"


def _usage(response: Response) -> TokenUsage:
    usage = response.usage
    return TokenUsage(
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
    )


def _carry_cost[Error: ModelError](error: Error, response: Response) -> Error:
    """Put on an error what the reply behind it cost, and hand the error back."""
    error.usage = _usage(response)
    error.model = response.model
    return error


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


def openai_model_from_environment() -> OpenAIModel:
    """Build the adapter from the settings listed in `.env.example`."""
    missing = [
        setting
        for setting in (API_KEY_SETTING, MODEL_SETTING)
        if not os.environ.get(setting)
    ]
    if missing:
        raise RuntimeError(f"{' and '.join(missing)} must be set. See .env.example.")
    # Retries belong to the pipeline's retry policy, where each is counted.
    client = openai.OpenAI(timeout=REQUEST_TIMEOUT_SECONDS, max_retries=0)
    return OpenAIModel(client, model=os.environ[MODEL_SETTING])
