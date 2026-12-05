"""A model whose calls time out on purpose, to show how a failure is handled.

It wraps a real model and stands where the adapter stands, as the thing an
agent calls. For a set number of calls it raises what the adapter raises
when a request to the model service times out, without sending anything.
After that it passes every call through.

It is for demonstrations and tests. Nothing uses it unless it is asked for.
"""

from collections.abc import Callable, Sequence

from pydantic import BaseModel

from agentic_underwriting.model.interface import (
    Model,
    ModelReply,
    ModelUnavailableError,
    Tool,
    ToolRunReply,
)

# What a simulated failure says. It is worded as the adapter words a real
# timeout, and says plainly that it is not one.
SIMULATED_TIMEOUT = "the model service could not be reached (simulated timeout)"


class TimingOutModel:
    """Fails its first `failures` calls with a timeout, then answers.

    With `failures` set to None, every call fails.
    """

    def __init__(self, model: Model, *, failures: int | None) -> None:
        self._model = model
        self._failures_left = failures

    def generate[Output: BaseModel](
        self, *, instructions: str, content: str, output_type: type[Output]
    ) -> ModelReply[Output]:
        self._time_out_if_due()
        return self._model.generate(
            instructions=instructions, content=content, output_type=output_type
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
        self._time_out_if_due()
        return self._model.run_tools(
            instructions=instructions,
            content=content,
            tools=tools,
            max_rounds=max_rounds,
            finished=finished,
        )

    def _time_out_if_due(self) -> None:
        if self._failures_left is None:
            raise ModelUnavailableError(SIMULATED_TIMEOUT)
        if self._failures_left > 0:
            self._failures_left -= 1
            raise ModelUnavailableError(SIMULATED_TIMEOUT)
