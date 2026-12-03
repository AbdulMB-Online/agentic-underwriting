"""A stand-in model that gives the answers it was handed. It makes no calls."""

from dataclasses import dataclass

from pydantic import BaseModel

from agentic_underwriting.model.interface import ModelError, ModelReply, TokenUsage


@dataclass(frozen=True)
class ModelRequest:
    """One call the fake received."""

    instructions: str
    content: str
    output_type: type[BaseModel]


class FakeModel:
    """Answers each call with the next reply it was given, in order.

    A reply that is a `ModelError` is raised in place of being returned.
    Every call is kept in `requests`.
    """

    def __init__(
        self,
        *replies: BaseModel | ModelError,
        usage: TokenUsage = TokenUsage(input_tokens=0, output_tokens=0),
        model: str = "fake-model",
    ) -> None:
        self._replies = list(replies)
        self._usage = usage
        self._model = model
        self.requests: list[ModelRequest] = []

    def generate[Output: BaseModel](
        self, *, instructions: str, content: str, output_type: type[Output]
    ) -> ModelReply[Output]:
        self.requests.append(ModelRequest(instructions, content, output_type))
        if not self._replies:
            raise AssertionError("FakeModel has no reply left for this call")
        reply = self._replies.pop(0)
        if isinstance(reply, ModelError):
            raise reply
        if not isinstance(reply, output_type):
            raise TypeError(
                f"FakeModel was asked for {output_type.__name__} "
                f"but its next reply is {type(reply).__name__}"
            )
        return ModelReply(output=reply, usage=self._usage, model=self._model)
