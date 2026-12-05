"""Reports: stored traces, and what they add up to, as text a person can read."""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from agentic_underwriting.contracts.case import Stage
from agentic_underwriting.contracts.trace import StepTrace
from agentic_underwriting.tracing.cost import CaseUsage

# In a short report, text longer than this is cut to this length.
MAX_TEXT_CHARACTERS = 200


def format_trace(traces: Sequence[StepTrace], *, full: bool = False) -> str:
    """One block for each step, in order, then a line of totals.

    A short report leaves out empty values and cuts long text. A full report
    shows every input and output exactly as recorded, which is sanitised.

    A step that failed and was tried again has one block for each attempt,
    and each of those says which attempt it was.
    """
    tries = Counter(trace.agent for trace in traces)
    lines: list[str] = []
    for number, trace in enumerate(traces, start=1):
        lines += _step(number, trace, full=full, tried_again=tries[trace.agent] > 1)
        lines.append("")
    if not full:
        lines += ["Empty values are left out and long text is cut short.", ""]
    steps = _count(len(tries), "step")
    if len(traces) > len(tries):
        steps += f" in {_count(len(traces), 'attempt')}"
    lines.append(
        f"Total: {steps}, "
        f"{sum(trace.duration_ms for trace in traces):,.0f} ms, "
        f"{_count(sum(trace.model_calls for trace in traces), 'model call')}, "
        f"{_tokens(traces)}"
    )
    return "\n".join(lines)


def _step(
    number: int, trace: StepTrace, *, full: bool, tried_again: bool
) -> list[str]:
    started = f"started {trace.started_at:%Y-%m-%d %H:%M:%S %Z}"
    lines = [
        f"[{number}] {trace.agent.value:<15}"
        f"{'ok' if trace.error is None else 'FAILED':<8}"
        f"{trace.duration_ms:>8,.0f} ms   "
        f"{_count(trace.model_calls, 'model call')}   "
        f"{_tokens([trace])}   "
        f"{trace.model or 'no answer'}",
        f"    attempt {trace.attempt}, {started}" if tried_again else f"    {started}",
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


def format_cost_report(
    cases: Sequence[CaseUsage], *, decisions: Mapping[str, str]
) -> str:
    """Cost and latency of each case, their average, and where both go by agent.

    `decisions` gives the decision of each case that has one, by case ID.
    """
    lines = [
        "Per case",
        f"  {'case':<24}{'decision':<10}{'model calls':>11}{'tokens in':>11}"
        f"{'tokens out':>12}{'cost':>10}{'agent time':>13}{'end to end':>13}",
    ]
    for case in cases:
        lines.append(
            f"  {case.case_id:<24}{decisions.get(case.case_id, '-'):<10}"
            f"{case.model_calls:>11,}{case.input_tokens:>11,}"
            f"{case.output_tokens:>12,}{_dollars(case.cost):>10}"
            f"{_ms(case.agent_time_ms):>13}{_ms(case.elapsed_ms):>13}"
        )

    costs = [case.cost for case in cases]
    priced = [cost for cost in costs if cost is not None]
    average_cost = mean(priced) if len(priced) == len(cases) else None
    average_elapsed = mean(case.elapsed_ms for case in cases)
    lines.append(
        f"  {'average':<34}{mean(case.model_calls for case in cases):>11.1f}"
        f"{mean(case.input_tokens for case in cases):>11,.0f}"
        f"{mean(case.output_tokens for case in cases):>12,.0f}"
        f"{_dollars(average_cost):>10}"
        f"{_ms(mean(case.agent_time_ms for case in cases)):>13}"
        f"{_ms(average_elapsed):>13}"
    )
    for label, pick in (("lowest", min), ("highest", max)):
        lines.append(
            f"  {label:<68}"
            f"{_dollars(pick(priced) if average_cost is not None else None):>10}"
            f"{_ms(pick(case.agent_time_ms for case in cases)):>13}"
            f"{_ms(pick(case.elapsed_ms for case in cases)):>13}"
        )

    lines += ["", f"Per agent, average over {_count(len(cases), 'case')}"]
    lines.append(
        f"  {'agent':<16}{'model calls':>11}{'tool calls':>12}{'tokens in':>11}"
        f"{'tokens out':>12}{'cost':>10}{'of cost':>9}{'time':>12}{'of time':>9}"
    )
    total_time = mean(case.agent_time_ms for case in cases)
    for agent in _agents(cases):
        used = [
            usage for case in cases for usage in case.agents if usage.agent is agent
        ]
        agent_costs = [usage.cost for usage in used]
        # An agent that did not run on a case used nothing on it.
        cost = (
            None
            if None in agent_costs
            else sum(cost for cost in agent_costs if cost) / len(cases)
        )
        time = sum(usage.duration_ms for usage in used) / len(cases)
        lines.append(
            f"  {agent.value:<16}"
            f"{sum(usage.model_calls for usage in used) / len(cases):>11.1f}"
            f"{sum(usage.tool_calls for usage in used) / len(cases):>12.1f}"
            f"{sum(usage.input_tokens for usage in used) / len(cases):>11,.0f}"
            f"{sum(usage.output_tokens for usage in used) / len(cases):>12,.0f}"
            f"{_dollars(cost):>10}{_share(cost, average_cost):>9}"
            f"{_ms(time):>12}{_share(time, total_time):>9}"
        )

    lines.append("")
    if average_cost is not None:
        lines.append(
            "Cost at the average: "
            + ", ".join(
                f"{number:,} cases ${average_cost * number:,.2f}"
                for number in (100, 1_000, 10_000)
            )
        )
    lines.append(
        "One case at a time, at the average end-to-end time: "
        f"{3_600_000 / average_elapsed:,.0f} cases an hour"
    )
    return "\n".join(lines)


def _agents(cases: Sequence[CaseUsage]) -> list[Stage]:
    """Every agent that ran on any of the cases, in stage order."""
    ran = {usage.agent for case in cases for usage in case.agents}
    return [stage for stage in Stage if stage in ran]


def _dollars(amount: float | None) -> str:
    return "unpriced" if amount is None else f"${amount:,.4f}"


def _ms(duration: float) -> str:
    return f"{duration:,.0f} ms"


def _share(part: float | None, whole: float | None) -> str:
    if part is None or not whole:
        return "-"
    return f"{part / whole:.0%}"
