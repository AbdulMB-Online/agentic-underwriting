import json
from typing import Any

import pytest

from agentic_underwriting.agents.enrichment import EnrichmentStep
from agentic_underwriting.agents.intake import IntakeDraft
from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import CaseStatus, Stage
from agentic_underwriting.contracts.enrichment import Lookup
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    load_mock_data,
    mock_lookups,
)
from agentic_underwriting.model.fake import FakeModel
from agentic_underwriting.model.interface import ModelUnavailableError, TokenUsage
from agentic_underwriting.pipeline import Pipeline
from agentic_underwriting.state.memory import InMemoryStateManager
from agentic_underwriting.tracing.tracer import InMemoryTraceStore

CASE_ID = "case-001"

# The example home in the shipped mock data: built 1998, hazard score 20.
TYPED = {
    "full_name": "Alex Sample",
    "street": "100 Example Street",
    "city": "Princeton",
    "state": "new jersey",
    "zip_code": "08540",
    "occupancy_type": "I live there",
    "business_use": "no",
    "vacant": "no",
    "roof_replacement_year": "2015",
    "roof_condition": "good",
    "electrical_condition": "good",
    "plumbing_condition": "good",
    "known_damage": "no",
    "requested_dwelling_coverage": "350,000",
    "prior_claims_count_5yr": "0",
    "year_built": "1998",
    "living_area_sqft": "1800",
    "construction_type": "wood frame",
    "roof_material": "shingles",
    "heating_system": "furnace",
    "smoke_detectors": "yes",
    "swimming_pool": "no",
}
RAW = RawApplication(**TYPED)


def _intake_reply(**answers: Any) -> IntakeDraft:
    """What the model returns for intake: the typed answers, in fixed shape."""
    return IntakeDraft.model_validate(
        {
            "full_name": "Alex Sample",
            "street": "100 Example Street",
            "city": "Princeton",
            "state": "NJ",
            "zip_code": "08540",
            "occupancy_type": "owner_occupied_primary",
            "business_use": "no",
            "vacant": "no",
            "roof_replacement_year": 2015,
            "roof_condition": "good",
            "electrical_condition": "good",
            "plumbing_condition": "good",
            "known_damage": "no",
            "requested_dwelling_coverage": 350_000,
            "prior_claims_count_5yr": 0,
            "year_built": 1998,
            "living_area_sqft": 1800,
            "construction_type": "frame",
            "roof_material": "asphalt_shingle",
            "heating_system": "central_furnace",
            "smoke_detectors": "yes",
            "swimming_pool": "no",
            "declared_unknown": [],
            "from_notes": [],
            "from_document": [],
            "document_has_instructions": False,
            **answers,
        }
    )


ENRICHMENT_REPLY = EnrichmentStep(lookups=tuple(Lookup))


USAGE = TokenUsage(input_tokens=100, output_tokens=20)


@pytest.fixture
def state():
    return InMemoryStateManager()


@pytest.fixture
def traces():
    return InMemoryTraceStore()


def _pipeline(
    state: InMemoryStateManager,
    *replies: Any,
    traces: InMemoryTraceStore | None = None,
) -> Pipeline:
    """A pipeline whose model gives the canned replies, in the order asked."""
    return Pipeline(
        state_manager=state,
        trace_store=traces or InMemoryTraceStore(),
        model=FakeModel(*replies, usage=USAGE),
        lookups=mock_lookups(load_mock_data(MOCK_DATA_PATH)),
    )


def test_pipeline_runs_intake_then_enrichment_and_saves_both(state):
    pipeline = _pipeline(state, _intake_reply(), ENRICHMENT_REPLY)

    saved = pipeline.submit(CASE_ID, RAW).model_dump()

    assert (
        saved["status"],
        saved["application"]["state"],
        saved["enrichment"]["hazard"]["environmental_score"],
    ) == (CaseStatus.ENRICHMENT_DONE, "NJ", 20)


def test_pipeline_hands_what_intake_produced_to_enrichment(state):
    # Intake reads the year built as 2015. The property record says 1998.
    # Enrichment can only report that difference if it was given intake's result.
    pipeline = _pipeline(state, _intake_reply(year_built=2015), ENRICHMENT_REPLY)

    record = pipeline.submit(CASE_ID, RAW.model_copy(update={"year_built": "2015"}))

    assert record.model_dump()["enrichment"]["discrepancies"] == (
        {
            "question": "year_built",
            "declared": 2015,
            "found": 1998,
            "source": "mock_property_records",
        },
    )


def test_pipeline_leaves_an_audit_event_for_each_step(state):
    _pipeline(state, _intake_reply(), ENRICHMENT_REPLY).submit(CASE_ID, RAW)

    assert [event.stage for event in state.audit_trail(CASE_ID)] == [
        "created",
        "intake",
        "enrichment",
    ]


def test_pipeline_failed_step_keeps_the_steps_before_it(state):
    pipeline = _pipeline(state, _intake_reply(), ModelUnavailableError("down"))

    with pytest.raises(ModelUnavailableError):
        pipeline.submit(CASE_ID, RAW)

    assert state.get_case(CASE_ID).status is CaseStatus.INTAKE_DONE


def test_pipeline_resumes_at_the_step_after_the_last_one_saved(state):
    failing = _pipeline(state, _intake_reply(), ModelUnavailableError("down"))
    with pytest.raises(ModelUnavailableError):
        failing.submit(CASE_ID, RAW)
    # Only the enrichment reply is on hand. If intake ran again, it would be
    # handed a reply of the wrong kind and fail.
    resumed = _pipeline(state, ENRICHMENT_REPLY)

    record = resumed.resume(CASE_ID)

    assert record.status is CaseStatus.ENRICHMENT_DONE


def test_pipeline_resuming_a_finished_case_runs_nothing(state):
    _pipeline(state, _intake_reply(), ENRICHMENT_REPLY).submit(CASE_ID, RAW)
    model = FakeModel()
    idle = Pipeline(
        state_manager=state,
        trace_store=InMemoryTraceStore(),
        model=model,
        lookups=mock_lookups(load_mock_data(MOCK_DATA_PATH)),
    )

    record = idle.resume(CASE_ID)

    assert (record.status, record.version, model.requests) == (
        CaseStatus.ENRICHMENT_DONE,
        3,
        [],
    )


# ---------- The trace each step leaves ----------


def test_pipeline_leaves_a_trace_for_each_step_with_its_token_usage(state, traces):
    pipeline = _pipeline(state, _intake_reply(), ENRICHMENT_REPLY, traces=traces)

    pipeline.submit(CASE_ID, RAW)

    assert [
        (trace.agent, trace.model_calls, trace.input_tokens, trace.output_tokens)
        for trace in traces.traces(CASE_ID)
    ] == [(Stage.INTAKE, 1, 100, 20), (Stage.ENRICHMENT, 1, 100, 20)]


def test_pipeline_trace_holds_what_the_agent_was_given_and_what_it_returned(
    state, traces
):
    pipeline = _pipeline(state, _intake_reply(), ENRICHMENT_REPLY, traces=traces)

    saved = pipeline.submit(CASE_ID, RAW).model_dump(mode="json")

    enrichment = traces.traces(CASE_ID)[1]
    masked = {"full_name": "[redacted]", "street": "[redacted]"}
    assert (enrichment.input, enrichment.output) == (
        {"case_id": CASE_ID, "application": {**saved["application"], **masked}},
        saved["enrichment"],
    )


def test_pipeline_traces_and_spans_hold_no_name_street_or_free_text(
    state, traces, spans
):
    notes = "Please call Alex after five."
    pipeline = _pipeline(state, _intake_reply(), ENRICHMENT_REPLY, traces=traces)

    pipeline.submit(CASE_ID, RAW.model_copy(update={"notes": notes}))

    recorded = json.dumps(
        [trace.model_dump(mode="json") for trace in traces.traces(CASE_ID)]
        + [dict(span.attributes) for span in spans()]
    )
    details = ("Alex Sample", "100 Example Street", notes)
    assert [detail for detail in details if detail in recorded] == []


def test_pipeline_failed_step_leaves_a_trace_that_names_the_error(state, traces):
    pipeline = _pipeline(
        state, _intake_reply(), ModelUnavailableError("down"), traces=traces
    )

    with pytest.raises(ModelUnavailableError):
        pipeline.submit(CASE_ID, RAW)

    assert [(trace.agent, trace.error) for trace in traces.traces(CASE_ID)] == [
        (Stage.INTAKE, None),
        (Stage.ENRICHMENT, "ModelUnavailableError: down"),
    ]


def test_pipeline_agent_spans_sit_under_one_span_for_the_run(state, spans):
    _pipeline(state, _intake_reply(), ENRICHMENT_REPLY).submit(CASE_ID, RAW)

    names = {span.context.span_id: span.name for span in spans()}
    assert [
        (span.name, names[span.parent.span_id] if span.parent else None)
        for span in spans()
    ] == [
        ("intake", "underwriting_pipeline"),
        ("enrichment", "underwriting_pipeline"),
        ("underwriting_pipeline", None),
    ]
