"""Redaction: masks the applicant's name and street in spans before they are sent.

A model call's span holds the prompt and the reply as text, and the intake
prompt is the applicant's own document. To show that text in Phoenix without
the name and street in it, the spans of a run are held back until the run
ends. By then the name and street are known, and every place they appear in
the run's spans is masked before anything is sent.

This matches text, so it is weaker than not sending the text at all: a
spelling of the name that differs from the one on record is not caught. The
content of a run's model calls is shown only when both the name and the
street are known. If either is not, it cannot be masked and may still be in
the text, so the content is hidden entirely.
"""

import json
import re
import threading
from collections.abc import Iterable, Mapping
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor

from agentic_underwriting.tracing.sanitize import (
    IDENTIFYING,
    MASK,
    identifying_values,
)
from agentic_underwriting.tracing.spans import PIPELINE_SPAN

# What stands in for the content of a model call that is not shown.
HIDDEN = "__REDACTED__"

_KIND = "openinference.span.kind"
# The attributes of a model call's span that hold the prompt and the reply.
_MODEL_CONTENT = ("input.", "output.", "llm.input_messages.", "llm.output_messages.")


class RedactingSpanProcessor(SpanProcessor):
    """Holds the spans of a run until it ends, masks them, then passes them on."""

    def __init__(self, send_on: SpanProcessor) -> None:
        self._send_on = send_on
        self._lock = threading.Lock()
        self._held: dict[int, list[ReadableSpan]] = {}
        # For each run, the text to mask, by the kind of answer it came from.
        self._known: dict[int, dict[str, set[str]]] = {}

    def remember(self, trace_id: int, values: Mapping[str, Iterable[str]]) -> None:
        """Note text to mask in every span of this run, by kind of answer."""
        with self._lock:
            known = self._known.setdefault(trace_id, {})
            for kind, texts in values.items():
                known.setdefault(kind, set()).update(texts)

    def remembered(self, trace_id: int) -> dict[str, set[str]]:
        with self._lock:
            return {
                kind: set(texts)
                for kind, texts in self._known.get(trace_id, {}).items()
            }

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        self._send_on.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        trace_id = span.context.trace_id
        with self._lock:
            self._held.setdefault(trace_id, []).append(span)
            # A run ends with its own span. That is also the span with no
            # parent, unless the run was started inside a longer one, and
            # then the run must not wait for it.
            if span.parent is not None and span.name != PIPELINE_SPAN:
                return
            spans = self._held.pop(trace_id)
            known = self._known.pop(trace_id, {})
        self._send(spans, known)

    def shutdown(self) -> None:
        with self._lock:
            unfinished = [
                (spans, self._known.get(trace_id, {}))
                for trace_id, spans in self._held.items()
            ]
            self._held.clear()
            self._known.clear()
        for spans, known in unfinished:
            self._send(spans, known)
        self._send_on.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._send_on.force_flush(timeout_millis)

    def _send(
        self, spans: Iterable[ReadableSpan], known: Mapping[str, set[str]]
    ) -> None:
        # An answer of a kind that was never found cannot be masked, and may
        # still be in a prompt. Only with every kind known is content shown.
        every_kind_known = all(known.get(kind) for kind in IDENTIFYING)
        mask = _mask_for({text for texts in known.values() for text in texts})
        for span in spans:
            attributes = dict(span.attributes or {})
            if not every_kind_known and attributes.get(_KIND) == "LLM":
                attributes = _without_model_content(attributes)
            if mask is not None:
                attributes = {
                    key: _masked(value, mask) for key, value in attributes.items()
                }
            self._send_on.on_end(_with_attributes(span, attributes))


def _mask_for(known: set[str]) -> re.Pattern[str] | None:
    """One pattern for every known value: any capitals, whole words only."""
    if not known:
        return None
    # Longest first, so a full name is masked as one piece and not word by word.
    longest_first = sorted(known, key=len, reverse=True)
    return re.compile(
        "|".join(rf"(?<!\w){re.escape(value)}(?!\w)" for value in longest_first),
        re.IGNORECASE,
    )


def _masked(value: Any, mask: re.Pattern[str]) -> Any:
    if isinstance(value, str):
        return mask.sub(MASK, value)
    if isinstance(value, (list, tuple)):
        return type(value)(_masked(item, mask) for item in value)
    return value


def _without_model_content(attributes: Mapping[str, Any]) -> dict[str, Any]:
    """A model call's attributes with the prompt and the reply taken out."""
    kept = {
        key: value
        for key, value in attributes.items()
        if not key.startswith(_MODEL_CONTENT)
    }
    for key in ("input.value", "output.value"):
        if key in attributes:
            kept[key] = HIDDEN
    return kept


def _with_attributes(span: ReadableSpan, attributes: Mapping[str, Any]) -> ReadableSpan:
    """The same finished span, with these attributes in place of its own."""
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=span.events,
        links=span.links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


# The redactor in use, if spans are being masked. It is None when model
# content is not sent at all, and then nothing is remembered.
_active: RedactingSpanProcessor | None = None


def activate(redactor: RedactingSpanProcessor | None) -> None:
    global _active
    _active = redactor


def remember_identifying_values(*documents: Any) -> None:
    """Note the name and street found in these documents, for the run in progress.

    A document is a JSON value, or text holding one. Anything else is ignored.
    """
    if _active is None:
        return
    context = trace.get_current_span().get_span_context()
    if not context.is_valid:
        return
    for document in documents:
        if isinstance(document, str):
            try:
                document = json.loads(document)
            except ValueError:
                continue
        _active.remember(context.trace_id, identifying_values(document))
