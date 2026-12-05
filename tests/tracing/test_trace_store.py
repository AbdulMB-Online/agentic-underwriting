"""One suite for every trace store."""

import os
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from agentic_underwriting.contracts.case import Stage
from agentic_underwriting.contracts.trace import StepTrace
from agentic_underwriting.state.postgres import create_tables
from agentic_underwriting.tracing.postgres import PostgresTraceStore
from agentic_underwriting.tracing.tracer import InMemoryTraceStore

CASE_ID = "case-001"


@pytest.fixture(
    params=["memory", pytest.param("postgres", marks=pytest.mark.integration)]
)
def store(request):
    """Each kind of trace store in turn. The PostgreSQL one starts empty."""
    if request.param == "memory":
        return InMemoryTraceStore()

    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL not set")
    create_tables(database_url)
    with psycopg.connect(database_url) as connection:
        connection.execute("TRUNCATE step_traces")
    return PostgresTraceStore(database_url)


def _trace(**changes: Any) -> StepTrace:
    return StepTrace.model_validate(
        {
            "case_id": CASE_ID,
            "agent": Stage.INTAKE,
            "started_at": datetime(2026, 12, 4, 9, 0, tzinfo=UTC),
            "duration_ms": 1234.5,
            "input": {"state": "new jersey", "year_built": None},
            "output": {"state": "NJ", "issues": ["year_built is blank"]},
            "error": None,
            "model": "some-model",
            "model_calls": 1,
            "input_tokens": 100,
            "output_tokens": 20,
            **changes,
        }
    )


def test_trace_store_returns_a_cases_traces_as_recorded_and_in_order(store):
    succeeded = _trace(
        agent=Stage.ENRICHMENT,
        tool_calls=[
            {
                "tool": "address",
                "source": "mock_address_lookup",
                "duration_ms": 12.5,
                "outcome": "found",
            }
        ],
    )
    failed = _trace(
        agent=Stage.ENRICHMENT,
        attempt=2,
        output=None,
        error="ModelUnavailableError: down",
        model=None,
    )
    store.record(succeeded)
    store.record(failed)

    traces = store.traces(CASE_ID)

    assert traces == (succeeded, failed)


def test_trace_store_keeps_the_traces_of_each_case_apart(store):
    mine = _trace()
    store.record(_trace(case_id="case-002"))
    store.record(mine)

    traces = store.traces(CASE_ID)

    assert traces == (mine,)
