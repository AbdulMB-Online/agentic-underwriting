"""A controlled run of a whole case on the fallback model.

Never part of the required CI checks. Each run makes a few small billable
requests to OpenAI:

    uv run --env-file .env pytest -m "live and paid" tests/live/test_real_fallback.py

The first model is made to time out on every call, so every stage falls back.
That puts all four agents, and the enrichment agent's tool calls, through the
fallback model's adapter against the real service.
"""

import os
from pathlib import Path

import pytest

from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import CaseRecord, CaseStatus
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    load_mock_data,
    mock_lookups,
)
from agentic_underwriting.model.fake import FakeModel
from agentic_underwriting.model.faults import TimingOutModel
from agentic_underwriting.model.openai_adapter import (
    API_KEY_SETTING,
    MODEL_SETTING,
    openai_model_from_environment,
)
from agentic_underwriting.pipeline import Pipeline
from agentic_underwriting.policy.decision import Decision
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules
from agentic_underwriting.state.memory import InMemoryStateManager
from agentic_underwriting.tracing.tracer import InMemoryTraceStore

pytestmark = [pytest.mark.live, pytest.mark.slow, pytest.mark.paid]

CASE_ID = "live-fallback"
SAMPLE = Path("playground/samples/approve_clean_application.txt")


@pytest.fixture(scope="module")
def run() -> tuple[CaseRecord, InMemoryTraceStore]:
    """The clean sample application, with every stage answered by the fallback."""
    missing = [
        setting
        for setting in (API_KEY_SETTING, MODEL_SETTING)
        if not os.environ.get(setting)
    ]
    if missing:
        pytest.skip(f"{' and '.join(missing)} not set")
    traces = InMemoryTraceStore()
    pipeline = Pipeline(
        state_manager=InMemoryStateManager(),
        trace_store=traces,
        model=TimingOutModel(FakeModel(), failures=None),
        lookups=mock_lookups(load_mock_data(MOCK_DATA_PATH)),
        rules=load_rules(HO3_V2_PATH),
        sleep=lambda seconds: None,
        fallback_model=openai_model_from_environment(),
    )
    record = pipeline.submit(
        CASE_ID, RawApplication(document_text=SAMPLE.read_text(encoding="utf-8"))
    )
    for trace in traces.traces(CASE_ID):
        print(
            f"{trace.agent.value} attempt {trace.attempt}: "
            f"{'failed' if trace.error else 'ok'}, model {trace.model}, "
            f"tokens in {trace.input_tokens}, out {trace.output_tokens}, "
            f"tool calls {len(trace.tool_calls)}"
        )
    return record, traces


def test_real_fallback_model_takes_a_clean_case_to_an_approval(run):
    record, _ = run

    assert (record.status, record.escalation, record.recommendation.decision) == (
        CaseStatus.COMPLETED,
        None,
        Decision.APPROVE,
    )


def test_real_fallback_model_answers_every_stage_and_runs_every_lookup(run):
    _, traces = run

    answered = [trace for trace in traces.traces(CASE_ID) if trace.error is None]
    assert (
        [trace.agent.value for trace in answered],
        {trace.model for trace in answered},
        [call.outcome.value for call in answered[1].tool_calls],
    ) == (
        ["intake", "enrichment", "risk_scoring", "recommendation"],
        {os.environ[MODEL_SETTING]},
        ["found", "found", "found", "found"],
    )
