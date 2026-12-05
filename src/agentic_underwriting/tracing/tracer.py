"""Tracing: records what each agent step did, how long it took and what it used.

`trace_step` runs one step and writes its trace. It knows nothing about any
one agent, so every stage is traced the same way. The step is handed a model
that counts its own calls and tokens, so no agent has to report usage.

The step also runs inside an OpenTelemetry span, which is what Phoenix shows.
The trace and the span both hold the sanitised input and output: the
applicant's name, street and free text are masked before either is written.
"""

import logging
import time
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Protocol

from pydantic import BaseModel

from agentic_underwriting.contracts.case import Stage
from agentic_underwriting.contracts.trace import StepTrace, ToolCall
from agentic_underwriting.model.interface import (
    Model,
    ModelError,
    ModelReply,
    Tool,
    ToolRunReply,
)
from agentic_underwriting.tracing.redaction import remember_identifying_values
from agentic_underwriting.tracing.sanitize import describe_error, sanitized
from agentic_underwriting.tracing.spans import agent_span, record_output

Clock = Callable[[], datetime]
Timer = Callable[[], float]

log = logging.getLogger(__name__)

# The tool calls of the step that is running now. It is empty outside a step.
_tool_calls: ContextVar[list[ToolCall] | None] = ContextVar("tool_calls", default=None)


def record_tool_call(call: ToolCall) -> None:
    """Add a tool call to the trace of the step that is running.

    A tool that is called outside a traced step records nothing.
    """
    calls = _tool_calls.get()
    if calls is not None:
        calls.append(call)


class TraceStore(Protocol):
    def record(self, trace: StepTrace) -> None: ...

    def traces(self, case_id: str) -> tuple[StepTrace, ...]:
        """Every trace of one case, in the order the steps ran."""
        ...


class InMemoryTraceStore:
    """Keeps traces in memory. Unit tests use it, so they need no database."""

    def __init__(self) -> None:
        self._traces: list[StepTrace] = []

    def record(self, trace: StepTrace) -> None:
        self._traces.append(trace)

    def traces(self, case_id: str) -> tuple[StepTrace, ...]:
        return tuple(trace for trace in self._traces if trace.case_id == case_id)


class MeteredModel:
    """A model that counts the calls made through it and the tokens they used.

    A call that fails is counted as a call, and adds whatever the error says
    it cost: a reply that could not be used was still paid for, and so was
    every reply of a run with tools before the one that failed.
    """

    def __init__(self, model: Model) -> None:
        self._model = model
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.model: str | None = None

    def generate[Output: BaseModel](
        self, *, instructions: str, content: str, output_type: type[Output]
    ) -> ModelReply[Output]:
        self.calls += 1
        try:
            reply = self._model.generate(
                instructions=instructions, content=content, output_type=output_type
            )
        except ModelError as error:
            self._count_what_a_failure_cost(error)
            raise
        # The prompt and the reply can name the applicant even when the step's
        # own result does not, so both are noted for masking.
        remember_identifying_values(content, reply.output.model_dump(mode="json"))
        self.input_tokens += reply.usage.input_tokens
        self.output_tokens += reply.usage.output_tokens
        self.model = reply.model
        return reply

    def run_tools(
        self,
        *,
        instructions: str,
        content: str,
        tools: Sequence[Tool],
        max_rounds: int,
        finished: Callable[[], bool],
    ) -> ToolRunReply:
        try:
            reply = self._model.run_tools(
                instructions=instructions,
                content=content,
                tools=tools,
                max_rounds=max_rounds,
                finished=finished,
            )
        except ModelError as error:
            self.calls += error.requests
            self._count_what_a_failure_cost(error)
            raise
        self.calls += reply.requests
        self.input_tokens += reply.usage.input_tokens
        self.output_tokens += reply.usage.output_tokens
        self.model = reply.model
        return reply

    def _count_what_a_failure_cost(self, error: ModelError) -> None:
        if error.usage is not None:
            self.input_tokens += error.usage.input_tokens
            self.output_tokens += error.usage.output_tokens
        self.model = error.model or self.model


def trace_step[Result: BaseModel](
    store: TraceStore,
    *,
    case_id: str,
    agent: Stage,
    agent_input: BaseModel,
    model: Model,
    step: Callable[[Model], Result],
    attempt: int = 1,
    clock: Clock = lambda: datetime.now(UTC),
    timer: Timer = time.perf_counter,
) -> Result:
    """Run one attempt at an agent step and record its trace.

    `step` is the agent's work, given the model to use. Its result is
    returned and its error is passed on. The trace is recorded either way,
    and a trace that cannot be written never changes what the step returns
    or raises.
    """
    metered = MeteredModel(model)
    given = agent_input.model_dump(mode="json")
    traced_input = sanitized(given)
    traced_output: dict[str, Any] | None = None
    tool_calls: list[ToolCall] = []
    collecting = _tool_calls.set(tool_calls)
    started_at = clock()
    started = timer()
    error: str | None = None
    with agent_span(case_id, agent.value, traced_input, attempt) as span:
        remember_identifying_values(given)
        try:
            result = step(metered)
            returned = result.model_dump(mode="json")
            remember_identifying_values(returned)
            traced_output = sanitized(returned)
            record_output(span, traced_output)
            return result
        except Exception as raised:
            error = describe_error(raised)
            raise
        finally:
            _tool_calls.reset(collecting)
            _record(
                store,
                StepTrace(
                    case_id=case_id,
                    agent=agent,
                    started_at=started_at,
                    duration_ms=round((timer() - started) * 1000, 3),
                    input=traced_input,
                    output=traced_output,
                    error=error,
                    model=metered.model,
                    model_calls=metered.calls,
                    input_tokens=metered.input_tokens,
                    output_tokens=metered.output_tokens,
                    tool_calls=tuple(tool_calls),
                    attempt=attempt,
                ),
            )


def _record(store: TraceStore, trace: StepTrace) -> None:
    """Write a trace, and let it go if it cannot be written.

    A trace is a record of the work, not the work. Losing one must not lose
    the case, and must not replace the step's own error with the store's.
    """
    try:
        store.record(trace)
    except Exception as error:
        log.warning(
            "case %s: the trace of %s attempt %d could not be written (%s).",
            trace.case_id,
            trace.agent.value,
            trace.attempt,
            type(error).__name__,
        )
