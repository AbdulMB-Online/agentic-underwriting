from typing import Any

import pytest

from agentic_underwriting.agents.enrichment import EnrichmentStep
from agentic_underwriting.agents.intake import IntakeDraft
from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import CaseStatus
from agentic_underwriting.contracts.enrichment import Lookup
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    load_mock_data,
    mock_lookups,
)
from agentic_underwriting.model.fake import FakeModel
from agentic_underwriting.model.interface import ModelUnavailableError
from agentic_underwriting.pipeline import Pipeline
from agentic_underwriting.state.memory import InMemoryStateManager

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


@pytest.fixture
def state():
    return InMemoryStateManager()


def _pipeline(state: InMemoryStateManager, *replies: Any) -> Pipeline:
    """A pipeline whose model gives the canned replies, in the order asked."""
    return Pipeline(
        state_manager=state,
        model=FakeModel(*replies),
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
        model=model,
        lookups=mock_lookups(load_mock_data(MOCK_DATA_PATH)),
    )

    record = idle.resume(CASE_ID)

    assert (record.status, record.version, model.requests) == (
        CaseStatus.ENRICHMENT_DONE,
        3,
        [],
    )
