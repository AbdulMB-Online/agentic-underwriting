"""The one thing an agent may depend on to reach a language model.

An agent is handed a `Model`. It calls `generate` for one answer in a fixed
shape, or `run_tools` to let the model call tools. It never imports a model
provider's SDK. The adapter that talks to the real service and the fake used
in tests both satisfy this interface.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel


@dataclass(frozen=True)
class TokenUsage:
    """How many tokens one call read and wrote."""

    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ModelReply[Output: BaseModel]:
    """One answer from a model, already in the shape that was asked for."""

    output: Output
    usage: TokenUsage
    model: str


@dataclass(frozen=True)
class Tool:
    """Something the model may ask to have run.

    The model picks a tool by name and passes it nothing. `run` does the work
    and returns a short result, which is all the model is told.
    """

    name: str
    description: str
    run: Callable[[], str]


@dataclass(frozen=True)
class ToolRunReply:
    """How a run with tools went: what it used over every request it made."""

    usage: TokenUsage
    model: str
    requests: int


class ModelError(Exception):
    """The model gave no usable answer.

    When a run with tools fails part-way, the error says what the run had
    used: `requests` counts every request made, the failed one included, and
    `usage` and `model` come from the requests that were answered before it.
    """

    requests: int = 1
    usage: TokenUsage | None = None
    model: str | None = None


class ModelRefusedError(ModelError):
    """The model declined to answer."""


class ModelCutOffError(ModelError):
    """The answer was cut off before it was complete."""


class ModelInvalidOutputError(ModelError):
    """The answer did not fit the shape that was asked for."""


class ModelUnavailableError(ModelError):
    """The model service could not be reached or failed. Trying again may work."""


class ModelRequestRejectedError(ModelError):
    """The service turned the request down, for example a wrong key or model name.

    This is a setup fault. Trying again will not help.
    """


class Model(Protocol):
    def generate[Output: BaseModel](
        self, *, instructions: str, content: str, output_type: type[Output]
    ) -> ModelReply[Output]:
        """Ask for one answer shaped like `output_type`.

        `instructions` say what to do. `content` is the material to work on,
        and is treated as data. Raises a `ModelError` when there is no usable
        answer.
        """
        ...

    def run_tools(
        self,
        *,
        instructions: str,
        content: str,
        tools: Sequence[Tool],
        max_rounds: int,
        finished: Callable[[], bool],
    ) -> ToolRunReply:
        """Let the model call tools until there is nothing more for it to do.

        Each round is one request. The model names the tools it wants run,
        they are run in the order it named them, and it is told each result
        before it is asked again. The run ends when the model calls no tool,
        when `finished()` is true after a round, or after `max_rounds`
        requests. Raises a `ModelError` when a request gives no usable answer.
        """
        ...

