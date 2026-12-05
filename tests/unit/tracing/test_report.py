from datetime import UTC, datetime
from typing import Any

from agentic_underwriting.contracts.case import Stage
from agentic_underwriting.contracts.trace import StepTrace
from agentic_underwriting.tracing.report import format_trace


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
