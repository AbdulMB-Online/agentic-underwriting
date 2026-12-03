"""Controlled calls to the real model, planning lookups for two cases.

Never part of CI. Each run makes a few small billable requests:

    uv run --env-file .env pytest -m "live and paid" -rP

The lookups are the mocked sources with their shipped data, so only the
model's planning is real here. The checks are on the structured result.
"""

from typing import Any

import pytest

from agentic_underwriting.agents.enrichment import enrichment_agent
from agentic_underwriting.contracts.application import (
    Condition,
    ConstructionType,
    HeatingSystem,
    NormalizedApplication,
    OccupancyType,
    RoofMaterial,
    TriState,
)
from agentic_underwriting.contracts.enrichment import (
    Discrepancy,
    EnrichmentInput,
    EnrichmentResult,
    GapReason,
    Lookup,
)
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    load_mock_data,
    mock_lookups,
)

pytestmark = [pytest.mark.live, pytest.mark.slow, pytest.mark.paid]


def _application(**answers: Any) -> NormalizedApplication:
    """The example home, declared the way its records hold it."""
    fields: dict[str, Any] = {
        "full_name": "Alex Sample",
        "street": "100 Example Street",
        "city": "Princeton",
        "state": "NJ",
        "zip_code": "08540",
        "occupancy_type": OccupancyType.OWNER_OCCUPIED_PRIMARY,
        "business_use": TriState.NO,
        "vacant": TriState.NO,
        "roof_replacement_year": 2015,
        "roof_condition": Condition.GOOD,
        "electrical_condition": Condition.GOOD,
        "plumbing_condition": Condition.GOOD,
        "known_damage": TriState.NO,
        "requested_dwelling_coverage": 350_000,
        "prior_claims_count_5yr": 0,
        "year_built": 1998,
        "living_area_sqft": 1800,
        "construction_type": ConstructionType.FRAME,
        "roof_material": RoofMaterial.ASPHALT_SHINGLE,
        "heating_system": HeatingSystem.CENTRAL_FURNACE,
        "smoke_detectors": TriState.YES,
        "swimming_pool": TriState.NO,
    }
    return NormalizedApplication(**{**fields, **answers})


def _enriched(
    application: NormalizedApplication, real_model: Any
) -> tuple[EnrichmentResult, int]:
    """Run the agent and return its result with the number of model calls made."""
    calls_before = len(real_model.replies)
    lookups = mock_lookups(load_mock_data(MOCK_DATA_PATH))

    result = enrichment_agent(
        EnrichmentInput(case_id="live-check", application=application),
        model=real_model,
        lookups=lookups,
    )

    steps = real_model.replies[calls_before:]
    for number, reply in enumerate(steps, start=1):
        chosen = [lookup.value for lookup in reply.output.lookups]
        usage = reply.usage
        print(
            f"step {number}: {chosen} "
            f"(tokens in {usage.input_tokens}, out {usage.output_tokens})"
        )
    print(result.model_dump_json(indent=2))
    return result, len(steps)


@pytest.fixture(scope="module")
def complete_case(real_model):
    """A case where every lookup can run and every source has a record."""
    return _enriched(_application(), real_model)


@pytest.fixture(scope="module")
def case_without_a_name(real_model):
    """A case where the claims lookup cannot run, and one answer disagrees."""
    application = _application(
        full_name=None,
        street="9 Harbor Road",
        city="Newark",
        zip_code="07102",
        year_built=2015,
        roof_replacement_year=2015,
        living_area_sqft=1450,
        construction_type=ConstructionType.MASONRY,
    )
    return _enriched(application, real_model)


# ---------- Every lookup can run ----------


def test_real_enrichment_agent_runs_every_lookup_that_can_run(complete_case):
    result, _ = complete_case

    assert result.gaps == ()


def test_real_enrichment_agent_reports_no_discrepancy_for_matching_answers(
    complete_case,
):
    result, _ = complete_case

    assert result.discrepancies == ()


def test_real_enrichment_agent_finishes_within_two_model_calls(complete_case):
    _, model_calls = complete_case

    assert model_calls <= 2


# ---------- One lookup cannot run ----------


def test_real_enrichment_agent_lookup_that_cannot_run_is_the_only_gap(
    case_without_a_name,
):
    result, _ = case_without_a_name

    assert [(gap.lookup, gap.reason) for gap in result.gaps] == [
        (Lookup.CLAIMS, GapReason.MISSING_INPUT)
    ]


def test_real_enrichment_agent_declared_year_that_differs_is_reported(
    case_without_a_name,
):
    result, _ = case_without_a_name

    assert result.discrepancies == (
        Discrepancy(
            question="year_built",
            declared=2015,
            found=1962,
            source="mock_property_records",
        ),
    )
