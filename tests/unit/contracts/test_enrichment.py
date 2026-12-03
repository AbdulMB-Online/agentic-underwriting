from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_underwriting.contracts.application import ConstructionType
from agentic_underwriting.contracts.enrichment import (
    AddressEvidence,
    ClaimsEvidence,
    Discrepancy,
    EnrichmentInput,
    EnrichmentResult,
    EvidenceGap,
    GapReason,
    HazardEvidence,
    Lookup,
    PropertyEvidence,
    PropertyType,
)

FOUND_AT = datetime(2026, 12, 3, 14, 0, tzinfo=UTC)

ADDRESS = AddressEvidence(
    source="mock_address_lookup",
    retrieved_at=FOUND_AT,
    city="Princeton",
    county="Mercer County",
    state="NJ",
    zip_code="08540",
    region_id="NJ-MERCER",
)
PROPERTY = PropertyEvidence(
    source="mock_property_records",
    retrieved_at=FOUND_AT,
    property_type=PropertyType.SINGLE_FAMILY,
    year_built=1998,
    living_area_sqft=1800,
    construction_type=ConstructionType.FRAME,
)
HAZARD = HazardEvidence(
    source="mock_hazard_data", retrieved_at=FOUND_AT, environmental_score=35
)
CLAIMS = ClaimsEvidence(
    source="mock_claims_history", retrieved_at=FOUND_AT, prior_claims_count_5yr=1
)
NO_PROPERTY_RECORD = EvidenceGap(
    lookup=Lookup.PROPERTY_RECORD,
    reason=GapReason.NOT_FOUND,
    message="no property record for this address",
)
YEAR_BUILT_DIFFERS = Discrepancy(
    question="year_built", declared=1998, found=1985, source="mock_property_records"
)


def _result(**changes: Any) -> EnrichmentResult:
    """A result with evidence from all four lookups and nothing else."""
    fields: dict[str, Any] = {
        "case_id": "case-001",
        "address": ADDRESS,
        "property_record": PROPERTY,
        "hazard": HAZARD,
        "claims": CLAIMS,
        "discrepancies": (),
        "gaps": (),
    }
    return EnrichmentResult(**{**fields, **changes})


# ---------- EnrichmentInput ----------


def test_enrichment_input_blank_case_id_raises_validation_error(make_application):
    with pytest.raises(ValidationError):
        EnrichmentInput(case_id=" ", application=make_application())


# ---------- Evidence ----------


def test_evidence_blank_source_raises_validation_error():
    with pytest.raises(ValidationError):
        HazardEvidence(source=" ", retrieved_at=FOUND_AT, environmental_score=35)


def test_evidence_time_without_a_timezone_raises_validation_error():
    with pytest.raises(ValidationError):
        HazardEvidence(
            source="mock_hazard_data",
            retrieved_at=datetime(2026, 12, 3, 14, 0),
            environmental_score=35,
        )


@pytest.mark.parametrize("score", [-1, 101], ids=["below_zero", "above_100"])
def test_hazard_evidence_score_outside_0_to_100_raises_validation_error(score):
    with pytest.raises(ValidationError):
        HazardEvidence(
            source="mock_hazard_data", retrieved_at=FOUND_AT, environmental_score=score
        )


def test_claims_evidence_negative_count_raises_validation_error():
    with pytest.raises(ValidationError):
        ClaimsEvidence(
            source="mock_claims_history",
            retrieved_at=FOUND_AT,
            prior_claims_count_5yr=-1,
        )


def test_address_evidence_malformed_state_raises_validation_error():
    with pytest.raises(ValidationError):
        AddressEvidence(
            source="mock_address_lookup",
            retrieved_at=FOUND_AT,
            city="Princeton",
            county="Mercer County",
            state="New Jersey",
            zip_code="08540",
            region_id="NJ-MERCER",
        )


# ---------- Discrepancy ----------


def test_discrepancy_between_equal_values_raises_validation_error():
    with pytest.raises(ValidationError):
        Discrepancy(
            question="year_built",
            declared=1998,
            found=1998,
            source="mock_property_records",
        )


# ---------- EnrichmentResult ----------


def test_enrichment_result_gap_in_place_of_evidence_is_accepted():
    result = _result(property_record=None, gaps=(NO_PROPERTY_RECORD,))

    assert result.gaps == (NO_PROPERTY_RECORD,)


@pytest.mark.parametrize(
    "lookup_field", ["address", "property_record", "hazard", "claims"]
)
def test_enrichment_result_missing_evidence_without_a_gap_raises_validation_error(
    lookup_field,
):
    with pytest.raises(ValidationError, match="neither evidence nor a gap"):
        _result(**{lookup_field: None})


def test_enrichment_result_evidence_and_a_gap_together_raises_validation_error():
    with pytest.raises(ValidationError, match="both evidence and a gap"):
        _result(gaps=(NO_PROPERTY_RECORD,))


def test_enrichment_result_two_gaps_for_one_lookup_raises_validation_error():
    with pytest.raises(ValidationError, match="more than one gap"):
        _result(property_record=None, gaps=(NO_PROPERTY_RECORD, NO_PROPERTY_RECORD))


def test_enrichment_result_has_a_field_for_every_lookup():
    lookup_fields = {lookup.value for lookup in Lookup}

    assert lookup_fields <= set(EnrichmentResult.model_fields)


def test_enrichment_result_unlisted_field_raises_validation_error():
    with pytest.raises(ValidationError):
        _result(verdict="approve")


def test_enrichment_result_is_immutable():
    result = _result()

    with pytest.raises(ValidationError):
        setattr(result, "hazard", None)


def test_enrichment_result_survives_json_round_trip():
    result = _result(
        property_record=None,
        gaps=(NO_PROPERTY_RECORD,),
        discrepancies=(YEAR_BUILT_DIFFERS,),
    )

    restored = EnrichmentResult.model_validate_json(result.model_dump_json())

    assert restored == result
