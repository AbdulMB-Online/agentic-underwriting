"""The one thing an agent may depend on to reach a language model.

An agent is handed a `Model` and calls `generate`. It never imports a model
provider's SDK. The adapter that talks to the real service and the fake used
in tests both satisfy this interface.
"""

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


class ModelError(Exception):
    """The model gave no usable answer."""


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
