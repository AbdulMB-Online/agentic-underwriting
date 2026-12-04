"""OpenTelemetry spans for a pipeline run and its agent steps.

These are what Arize Phoenix shows: one span for the run, one under it for
each agent step, and under each of those the model calls that step made.
The attribute names are the OpenInference ones, which Phoenix reads.

When nothing has been set up to receive spans, opening one does nothing, so
unit tests and runs without Phoenix behave the same.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, StatusCode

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


def record_output(span: Span, output: dict[str, Any]) -> None:
    """Mark a span as succeeded, with an output that holds no applicant details."""
    span.set_attribute("output.value", json.dumps(output))
    span.set_attribute("output.mime_type", _JSON)
    span.set_status(StatusCode.OK)
