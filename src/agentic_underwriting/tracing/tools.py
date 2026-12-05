"""Tool calls: makes each lookup an agent runs show up in its trace.

`traced_lookups` wraps the four lookups. A wrapped lookup behaves exactly
like the one inside it, and the agent cannot tell the difference. Each call
is timed, recorded on the trace of the step that made it, and shown in
Phoenix as a tool call under that step's agent.
"""

import time
from typing import Any

from agentic_underwriting.contracts.enrichment import Lookup
from agentic_underwriting.contracts.trace import ToolCall, ToolOutcome
from agentic_underwriting.enrichment.lookups import Lookups
from agentic_underwriting.tracing.sanitize import sanitized
from agentic_underwriting.tracing.spans import record_output, tool_span
from agentic_underwriting.tracing.tracer import Timer, record_tool_call


class _TracedLookup:
    """One lookup, with every call to it recorded."""

    def __init__(self, tool: Lookup, lookup: Any, timer: Timer) -> None:
        self.source: str = lookup.source
        self._tool = tool
        self._lookup = lookup
        self._timer = timer

    def find(self, **inputs: str) -> Any:
        started = self._timer()
        # Anything but an answer means the source could not be used.
        outcome = ToolOutcome.UNAVAILABLE
        what_it_looks_up = self._tool.value.replace("_", " ")
        with tool_span(
            f"{self._tool.value}_lookup",
            f"Looks up {what_it_looks_up} evidence in {self.source}.",
            sanitized(inputs),
        ) as span:
            try:
                evidence = self._lookup.find(**inputs)
                outcome = (
                    ToolOutcome.NOT_FOUND if evidence is None else ToolOutcome.FOUND
                )
                found = {} if evidence is None else evidence.model_dump(mode="json")
                record_output(span, sanitized({"outcome": outcome.value, **found}))
                return evidence
            finally:
                record_tool_call(
                    ToolCall(
                        tool=self._tool.value,
                        source=self.source,
                        duration_ms=round((self._timer() - started) * 1000, 3),
                        outcome=outcome,
                    )
                )


def traced_lookups(lookups: Lookups, *, timer: Timer = time.perf_counter) -> Lookups:
    """The same four lookups, each recording the calls made to it."""
    return Lookups(
        address=_TracedLookup(Lookup.ADDRESS, lookups.address, timer),
        property_record=_TracedLookup(
            Lookup.PROPERTY_RECORD, lookups.property_record, timer
        ),
        hazard=_TracedLookup(Lookup.HAZARD, lookups.hazard, timer),
        claims=_TracedLookup(Lookup.CLAIMS, lookups.claims, timer),
    )
