"""OpenTelemetry spans for a pipeline run and its agent steps.

These are what Arize Phoenix shows: one span for the run, one under it for
each agent step, and under each of those the model calls and tool calls that
step made.
The attribute names are the OpenInference ones, which Phoenix reads.

When nothing has been set up to receive spans, opening one does nothing, so
unit tests and runs without Phoenix behave the same.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

PIPELINE_SPAN = "underwriting_pipeline"

_KIND = "openinference.span.kind"
_CASE = "session.id"
_JSON = "application/json"

_tracer = trace.get_tracer("agentic_underwriting")


@contextmanager
def pipeline_span(case_id: str) -> Iterator[Span]:
    """The span for one run of a case. Agent spans opened inside it sit under it.

    An error that passes through marks the run failed.
    """
    with _tracer.start_as_current_span(
        PIPELINE_SPAN,
        attributes={_KIND: "CHAIN", _CASE: case_id, "input.value": case_id},
    ) as span:
        yield span


@contextmanager
def agent_span(
    case_id: str, agent: str, agent_input: dict[str, Any]
) -> Iterator[Span]:
    """The span for one agent step. An error that passes through marks it failed.

    `agent_input` is sent as it is given, so it must already be sanitised.
    """
    with _tracer.start_as_current_span(
        agent,
        attributes={
            _KIND: "AGENT",
            _CASE: case_id,
            "input.value": json.dumps(agent_input),
            "input.mime_type": _JSON,
        },
    ) as span:
        yield span


@contextmanager
def tool_span(
    tool: str, description: str, tool_input: dict[str, Any]
) -> Iterator[Span]:
    """The span for one tool call. Opened inside an agent's span, it sits under it.

    `tool_input` is sent as it is given, so it must already be sanitised. Its
    names are also shown as the parameters the tool takes.

    A tool that raises marks the span failed with the kind of error only.
    The error's message and stack trace are not sent, because a tool's error
    can quote the values it was given.
    """
    parameters = {
        "type": "object",
        "properties": {name: {"type": "string"} for name in tool_input},
        "required": list(tool_input),
    }
    with _tracer.start_as_current_span(
        tool,
        attributes={
            _KIND: "TOOL",
            "tool.name": tool,
            "tool.description": description,
            "tool.parameters": json.dumps(parameters),
            "input.value": json.dumps(tool_input),
            "input.mime_type": _JSON,
        },
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except Exception as error:
            span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            raise


def record_output(span: Span, output: dict[str, Any]) -> None:
    """Mark a span as succeeded, with an output that holds no applicant details."""
    span.set_attribute("output.value", json.dumps(output))
    span.set_attribute("output.mime_type", _JSON)
    span.set_status(StatusCode.OK)
