"""A stand-in model that gives the answers it was handed. It makes no calls."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from agentic_underwriting.model.interface import (
    ModelError,
    ModelReply,
    TokenUsage,
    Tool,
    ToolRunReply,
)


@dataclass(frozen=True)
class ModelRequest:
    """One call the fake received."""

    instructions: str
    content: str
    output_type: type[BaseModel]


class ToolCalls:
    """A scripted run with tools: the tools the model asks for in each round.

    A round that is a `ModelError` is a request that fails: the run ends
    there and the error is raised.
    """

    def __init__(self, *rounds: Sequence[str] | ModelError) -> None:
        self.rounds = tuple(
            names if isinstance(names, ModelError) else tuple(names)
            for names in rounds
        )


@dataclass
class ToolRun:
    """One run with tools the fake received, and what each call returned."""

    instructions: str
    content: str
    tools: tuple[str, ...]
    results: list[tuple[str, str]] = field(default_factory=list)


class FakeModel:
    """Answers each call with the next reply it was given, in order.

    A reply that is a `ModelError` is raised in place of being returned.
    Every `generate` call is kept in `requests` and every run with tools in
    `tool_runs`.
    """

    def __init__(
        self,
        *replies: BaseModel | ToolCalls | ModelError,
        usage: TokenUsage = TokenUsage(input_tokens=0, output_tokens=0),
        model: str = "fake-model",
    ) -> None:
        self._replies = list(replies)
        self._usage = usage
        self._model = model
        self.requests: list[ModelRequest] = []
        self.tool_runs: list[ToolRun] = []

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

    def run_tools(
        self,
        *,
        instructions: str,
        content: str,
        tools: Sequence[Tool],
        max_rounds: int,
        finished: Callable[[], bool],
    ) -> ToolRunReply:
        run = ToolRun(instructions, content, tuple(tool.name for tool in tools))
        self.tool_runs.append(run)
        if not self._replies:
            raise AssertionError("FakeModel has no reply left for this call")
        script = self._replies.pop(0)
        if isinstance(script, ModelError):
            raise script
        if not isinstance(script, ToolCalls):
            raise TypeError(
                "FakeModel was asked to run tools but its next reply is "
                f"{type(script).__name__}"
            )

        by_name = {tool.name: tool for tool in tools}
        requests = 0
        for names in script.rounds[:max_rounds]:
            requests += 1
            if isinstance(names, ModelError):
                names.requests = requests
                names.usage = self._used(requests - 1)
                names.model = self._model if requests > 1 else None
                raise names
            for name in names:
                run.results.append((name, by_name[name].run()))
            if finished():
                break
        else:
            # The script ran out with work left, so the model is asked once
            # more and answers by calling nothing.
            requests = min(requests + 1, max_rounds)
        return ToolRunReply(
            usage=self._used(requests), model=self._model, requests=requests
        )

    def _used(self, answered: int) -> TokenUsage:
        """What this many answered requests used."""
        return TokenUsage(
            input_tokens=self._usage.input_tokens * answered,
            output_tokens=self._usage.output_tokens * answered,
        )

