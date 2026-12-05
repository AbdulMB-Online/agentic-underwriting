"""Trace report: the stored traces of one case as text a person can read."""

import json
from collections.abc import Sequence
from typing import Any

from agentic_underwriting.contracts.trace import StepTrace

# In a short report, text longer than this is cut to this length.
MAX_TEXT_CHARACTERS = 200


def format_trace(traces: Sequence[StepTrace], *, full: bool = False) -> str:
    """One block for each step, in order, then a line of totals.

    A short report leaves out empty values and cuts long text. A full report
    shows every input and output exactly as recorded, which is sanitised.
    """
    lines: list[str] = []
    for number, trace in enumerate(traces, start=1):
        lines += _step(number, trace, full=full)
        lines.append("")
    if not full:
        lines += ["Empty values are left out and long text is cut short.", ""]
    lines.append(
        f"Total: {_count(len(traces), 'step')}, "
        f"{sum(trace.duration_ms for trace in traces):,.0f} ms, "
        f"{_count(sum(trace.model_calls for trace in traces), 'model call')}, "
        f"{_tokens(traces)}"
    )
    return "\n".join(lines)


def _step(number: int, trace: StepTrace, *, full: bool) -> list[str]:
    lines = [
        f"[{number}] {trace.agent.value:<15}"
        f"{'ok' if trace.error is None else 'FAILED':<8}"
        f"{trace.duration_ms:>8,.0f} ms   "
        f"{_count(trace.model_calls, 'model call')}   "
        f"{_tokens([trace])}   "
        f"{trace.model or 'no answer'}",
        f"    started {trace.started_at:%Y-%m-%d %H:%M:%S %Z}",
    ]
    if trace.tool_calls:
        lines.append("    tool calls:")
        lines += [
            f"      {call.tool:<17}{call.outcome.value:<13}"
            f"{call.duration_ms:>8,.0f} ms   {call.source}"
            for call in trace.tool_calls
        ]
    lines += ["    input:", *_document(trace.input, full=full)]
    if trace.output is not None:
        lines += ["    output:", *_document(trace.output, full=full)]
    if trace.error is not None:
        lines.append(f"    error: {trace.error}")
    return lines


def _count(number: int, noun: str) -> str:
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def _tokens(traces: Sequence[StepTrace]) -> str:
    return (
        f"{sum(trace.input_tokens for trace in traces):,} in / "
        f"{sum(trace.output_tokens for trace in traces):,} out tokens"
    )


def _document(value: dict[str, Any], *, full: bool) -> list[str]:
    shown = value if full else _shortened(value)
    text = json.dumps(shown, indent=2, ensure_ascii=False)
    return [f"      {line}" for line in text.splitlines()]


def _shortened(value: Any) -> Any:
    """The value without its empty parts, and with long text cut."""
    if isinstance(value, dict):
        parts = {key: _shortened(part) for key, part in value.items()}
        return {key: part for key, part in parts.items() if part not in (None, [], {})}
    if isinstance(value, list):
        return [_shortened(part) for part in value]
    if isinstance(value, str) and len(value) > MAX_TEXT_CHARACTERS:
        return (
            f"{value[:MAX_TEXT_CHARACTERS]}... ({len(value):,} characters in all)"
        )
    return value
