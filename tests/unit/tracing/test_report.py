from datetime import UTC, datetime
from typing import Any

from agentic_underwriting.contracts.case import Stage
from agentic_underwriting.contracts.trace import StepTrace
from agentic_underwriting.tracing.cost import CaseUsage, Price, case_usage
from agentic_underwriting.tracing.report import format_cost_report, format_trace


def _trace(**changes: Any) -> StepTrace:
    return StepTrace.model_validate(
        {
            "case_id": "case-001",
            "agent": Stage.INTAKE,
            "started_at": datetime(2026, 12, 4, 9, 0, tzinfo=UTC),
            "duration_ms": 1250.4,
            "input": {"state": "new jersey"},
            "output": {"state": "NJ"},
            "error": None,
            "model": "some-model",
            "model_calls": 1,
            "input_tokens": 1100,
            "output_tokens": 20,
            **changes,
        }
    )


FAILED = _trace(
    agent=Stage.ENRICHMENT,
    duration_ms=250.0,
    output=None,
    error="ModelUnavailableError: down",
    model=None,
    model_calls=2,
    input_tokens=300,
    output_tokens=0,
)


def _lines(text: str) -> list[str]:
    """The report's lines with runs of spaces closed up."""
    return [" ".join(line.split()) for line in text.splitlines()]


def test_format_trace_step_line_shows_agent_duration_calls_tokens_and_model():
    report = format_trace((_trace(),))

    assert (
        "[1] intake ok 1,250 ms 1 model call 1,100 in / 20 out tokens some-model"
        in _lines(report)
    )


def test_format_trace_failed_step_shows_its_error_in_place_of_an_output():
    report = format_trace((FAILED,))

    lines = _lines(report)
    assert (
        "[1] enrichment FAILED 250 ms 2 model calls 300 in / 0 out tokens no answer"
        in lines,
        "error: ModelUnavailableError: down" in lines,
        "output:" in lines,
    ) == (True, True, False)


def test_format_trace_last_line_totals_every_step():
    report = format_trace((_trace(), FAILED))

    assert _lines(report)[-1] == (
        "Total: 2 steps, 1,500 ms, 3 model calls, 1,400 in / 20 out tokens"
    )


def test_format_trace_shortens_long_text_and_leaves_out_empty_values():
    long_text = "x" * 500
    trace = _trace(input={"document_text": long_text, "notes": None, "issues": []})

    report = format_trace((trace,))

    assert (long_text in report, '"notes"' in report, '"issues"' in report) == (
        False,
        False,
        False,
    )


def test_format_trace_in_full_shows_every_value_as_recorded():
    long_text = "x" * 500
    trace = _trace(input={"document_text": long_text, "notes": None})

    report = format_trace((trace,), full=True)

    assert (long_text in report, '"notes": null' in report) == (True, True)


def test_format_trace_lists_the_tool_calls_of_a_step_and_how_each_ended():
    tool_calls = [
        {
            "tool": "address",
            "source": "mock_address_lookup",
            "duration_ms": 12.4,
            "outcome": "found",
        },
        {
            "tool": "hazard",
            "source": "mock_hazard_data",
            "duration_ms": 3000.0,
            "outcome": "unavailable",
        },
    ]

    report = format_trace((_trace(tool_calls=tool_calls),))

    lines = _lines(report)
    tools = lines.index("tool calls:")
    assert lines[tools + 1 : tools + 3] == [
        "address found 12 ms mock_address_lookup",
        "hazard unavailable 3,000 ms mock_hazard_data",
    ]


def test_format_trace_numbers_the_attempts_of_a_step_that_was_tried_again():
    first = _trace(agent=Stage.RISK_SCORING, output=None, error="timed out")
    second = _trace(agent=Stage.RISK_SCORING, attempt=2)

    report = format_trace((_trace(), first, second))

    lines = _lines(report)
    started = "started 2026-12-04 09:00:00 UTC"
    # A step that ran once says nothing about attempts.
    assert [line for line in lines if started in line] == [
        started,
        f"attempt 1, {started}",
        f"attempt 2, {started}",
    ]


def test_format_trace_totals_say_how_many_attempts_the_steps_took():
    first = _trace(agent=Stage.RISK_SCORING, output=None, error="timed out")
    second = _trace(agent=Stage.RISK_SCORING, attempt=2)

    report = format_trace((_trace(), first, second))

    assert _lines(report)[-1].startswith("Total: 2 steps in 3 attempts, ")


# ---------- The cost and latency report ----------

PRICES = {"some-model": Price(input=2.0, output=10.0)}


def _usage(case_id: str, **changes: Any) -> CaseUsage:
    return case_usage((_trace(case_id=case_id, **changes),), prices=PRICES)


def test_format_cost_report_case_line_shows_decision_tokens_cost_and_time():
    report = format_cost_report([_usage("case-001")], decisions={"case-001": "approve"})

    # 1,100 read at $2 a million and 20 written at $10 a million.
    assert "case-001 approve 1 1,100 20 $0.0024 1,250 ms 1,250 ms" in _lines(report)


def test_format_cost_report_averages_the_cases_and_projects_the_cost():
    cheap = _usage("case-001", input_tokens=1000, output_tokens=0)
    dear = _usage("case-002", input_tokens=3000, output_tokens=0)

    report = format_cost_report([cheap, dear], decisions={})

    lines = _lines(report)
    assert (
        "average 1.0 2,000 0 $0.0040 1,250 ms 1,250 ms" in lines,
        "Cost at the average: 100 cases $0.40, 1,000 cases $4.00, "
        "10,000 cases $40.00" in lines,
    ) == (True, True)


def test_format_cost_report_shows_each_agents_share_of_cost_and_time():
    intake = _trace(input_tokens=3000, output_tokens=0, duration_ms=3000.0)
    enrichment = _trace(
        agent=Stage.ENRICHMENT, input_tokens=1000, output_tokens=0, duration_ms=1000.0
    )

    report = format_cost_report(
        [case_usage((intake, enrichment), prices=PRICES)], decisions={}
    )

    lines = _lines(report)
    assert (
        "intake 1.0 0.0 3,000 0 $0.0060 75% 3,000 ms 75%" in lines,
        "enrichment 1.0 0.0 1,000 0 $0.0020 25% 1,000 ms 25%" in lines,
    ) == (True, True)


def test_format_cost_report_case_with_no_price_is_shown_as_unpriced():
    unlisted = _usage("case-001", model="unlisted-model")

    report = format_cost_report([unlisted], decisions={})

    assert "case-001 - 1 1,100 20 unpriced 1,250 ms 1,250 ms" in _lines(report)
