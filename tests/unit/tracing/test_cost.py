from datetime import UTC, datetime
from typing import Any

import pytest

from agentic_underwriting.contracts.case import Stage
from agentic_underwriting.contracts.trace import StepTrace
from agentic_underwriting.tracing.cost import Price, case_usage

# Two dollars for a million tokens read, ten for a million written.
PRICES = {"some-model": Price(input=2.0, output=10.0)}
NINE = datetime(2026, 12, 4, 9, 0, 0, tzinfo=UTC)


def _trace(**changes: Any) -> StepTrace:
    return StepTrace.model_validate(
        {
            "case_id": "case-001",
            "agent": Stage.INTAKE,
            "started_at": NINE,
            "duration_ms": 1000.0,
            "input": {},
            "output": {},
            "error": None,
            "model": "some-model",
            "model_calls": 1,
            "input_tokens": 4000,
            "output_tokens": 800,
            **changes,
        }
    )


def test_case_usage_costs_the_tokens_at_the_models_price():
    usage = case_usage((_trace(),), prices=PRICES)

    # 4,000 read at $2 a million and 800 written at $10 a million.
    assert usage.cost == pytest.approx(0.008 + 0.008)


def test_case_usage_with_a_model_that_has_no_price_is_unpriced_not_free():
    usage = case_usage((_trace(), _trace(model="unlisted-model")), prices=PRICES)

    assert usage.cost is None


def test_case_usage_step_that_never_got_an_answer_costs_nothing():
    no_answer = _trace(
        agent=Stage.ENRICHMENT,
        output=None,
        error="ModelUnavailableError: down",
        model=None,
        input_tokens=0,
        output_tokens=0,
    )

    usage = case_usage((_trace(), no_answer), prices=PRICES)

    assert usage.cost == pytest.approx(0.016)


def test_case_usage_adds_together_every_attempt_an_agent_made():
    failed = _trace(agent=Stage.ENRICHMENT, output=None, error="down", model_calls=2)
    retried = _trace(agent=Stage.ENRICHMENT, model_calls=3, duration_ms=500.0)

    usage = case_usage((_trace(), failed, retried), prices=PRICES)

    enrichment = usage.agents[1]
    assert (
        [agent.agent for agent in usage.agents],
        enrichment.attempts,
        enrichment.model_calls,
        enrichment.input_tokens,
        enrichment.duration_ms,
    ) == ([Stage.INTAKE, Stage.ENRICHMENT], 2, 5, 8000, 1500.0)


def test_case_usage_elapsed_time_runs_from_the_first_start_to_the_last_end():
    first = _trace(duration_ms=1000.0)
    second = _trace(
        agent=Stage.ENRICHMENT,
        started_at=NINE.replace(second=3),
        duration_ms=2000.0,
    )

    usage = case_usage((first, second), prices=PRICES)

    # Three seconds of agent work, inside five seconds from start to finish.
    assert (usage.agent_time_ms, usage.elapsed_ms) == (3000.0, 5000.0)
