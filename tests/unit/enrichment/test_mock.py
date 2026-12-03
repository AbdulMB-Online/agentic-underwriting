import json
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_underwriting.contracts.application import ConstructionType
from agentic_underwriting.contracts.enrichment import (
    AddressEvidence,
    ClaimsEvidence,
    HazardEvidence,
    Lookup,
    PropertyEvidence,
    PropertyType,
)
from agentic_underwriting.enrichment.lookups import LookupUnavailableError, Lookups
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    MockData,
    load_mock_data,
    mock_lookups,
)

LOOKED_UP_AT = datetime(2026, 12, 3, 14, 0, tzinfo=UTC)

# Each mocked source holds its own records. What one source knows about an
# address says nothing about what another source knows.
HOME_ADDRESS: dict[str, Any] = {
    "street": "100 Example Street",
    "city": "Princeton",
    "state": "NJ",
    "zip_code": "08540",
    "county": "Mercer County",
    "region_id": "NJ-MERCER",
}
# An address only the address source knows.
BARE_ADDRESS: dict[str, Any] = {
    "street": "200 Sample Avenue",
    "city": "Chicago",
    "state": "IL",
    "zip_code": "60601",
    "county": "Cook County",
    "region_id": "IL-COOK",
}
HOME_PROPERTY: dict[str, Any] = {
    "street": "100 Example Street",
    "zip_code": "08540",
    "property_type": "single_family",
    "year_built": 1998,
    "living_area_sqft": 1800,
    "construction_type": "frame",
}
# A property only the property source knows.
UNLISTED_PROPERTY: dict[str, Any] = {**HOME_PROPERTY, "street": "7 Hidden Lane"}
REGION = {"region_id": "NJ-MERCER", "environmental_score": 20}
HOME_CLAIMS: dict[str, Any] = {
    "full_name": "Alex Sample",
    "street": "100 Example Street",
    "zip_code": "08540",
    "prior_claims_count_5yr": 1,
}


def _data(**changes: Any) -> dict[str, Any]:
    """The records of the four mocked sources, one list per source."""
    return {
        "address_lookup": [HOME_ADDRESS, BARE_ADDRESS],
        "property_records": [HOME_PROPERTY, UNLISTED_PROPERTY],
        "hazard_data": [REGION],
        "claims_history": [HOME_CLAIMS],
        **changes,
    }


def _lookups(*unavailable: Lookup) -> Lookups:
    return mock_lookups(
        MockData.model_validate(_data()),
        clock=lambda: LOOKED_UP_AT,
        unavailable=unavailable,
    )


def _home_address(**changes: str) -> dict[str, str]:
    address = {
        "street": "100 Example Street",
        "city": "Princeton",
        "state": "NJ",
        "zip_code": "08540",
    }
    return {**address, **changes}


# ---------- Address ----------


def test_mock_address_lookup_known_address_returns_its_evidence():
    found = _lookups().address.find(**_home_address())

    assert found == AddressEvidence(
        source="mock_address_lookup",
        retrieved_at=LOOKED_UP_AT,
        city="Princeton",
        county="Mercer County",
        state="NJ",
        zip_code="08540",
        region_id="NJ-MERCER",
    )


def test_mock_address_lookup_matches_whatever_the_case_and_spacing():
    found = _lookups().address.find(**_home_address(street="  100 example  STREET "))

    assert found is not None


def test_mock_address_lookup_returns_the_city_on_record_not_the_one_submitted():
    found = _lookups().address.find(**_home_address(city="Trenton"))

    assert found is not None and found.city == "Princeton"


@pytest.mark.parametrize(
    "changes",
    [{"street": "1 Unknown Road"}, {"zip_code": "08541"}],
    ids=["other_street", "other_zip"],
)
def test_mock_address_lookup_unknown_address_returns_nothing(changes):
    found = _lookups().address.find(**_home_address(**changes))

    assert found is None


# ---------- Property record ----------


def test_mock_property_lookup_known_property_returns_its_record():
    found = _lookups().property_record.find(
        street="100 Example Street", zip_code="08540"
    )

    assert found == PropertyEvidence(
        source="mock_property_records",
        retrieved_at=LOOKED_UP_AT,
        property_type=PropertyType.SINGLE_FAMILY,
        year_built=1998,
        living_area_sqft=1800,
        construction_type=ConstructionType.FRAME,
    )


@pytest.mark.parametrize(
    ("street", "zip_code"),
    [("200 Sample Avenue", "60601"), ("1 Unknown Road", "08540")],
    ids=["address_with_no_record", "unknown_address"],
)
def test_mock_property_lookup_without_a_record_returns_nothing(street, zip_code):
    found = _lookups().property_record.find(street=street, zip_code=zip_code)

    assert found is None


def test_mock_property_lookup_answers_from_its_own_records_only():
    lookups = _lookups()

    found = (
        lookups.address.find(**_home_address(street="7 Hidden Lane")),
        lookups.property_record.find(street="7 Hidden Lane", zip_code="08540"),
    )

    assert (found[0] is None, found[1] is None) == (True, False)


# ---------- Hazard ----------


def test_mock_hazard_lookup_known_region_returns_its_score():
    found = _lookups().hazard.find(region_id="NJ-MERCER")

    assert found == HazardEvidence(
        source="mock_hazard_data", retrieved_at=LOOKED_UP_AT, environmental_score=20
    )


def test_mock_hazard_lookup_region_without_data_returns_nothing():
    found = _lookups().hazard.find(region_id="IL-COOK")

    assert found is None


# ---------- Claims ----------


def test_mock_claims_lookup_known_applicant_returns_the_count_on_record():
    found = _lookups().claims.find(
        full_name="Alex Sample", street="100 Example Street", zip_code="08540"
    )

    assert found == ClaimsEvidence(
        source="mock_claims_history",
        retrieved_at=LOOKED_UP_AT,
        prior_claims_count_5yr=1,
    )


def test_mock_claims_lookup_matches_the_name_whatever_its_case_and_spacing():
    found = _lookups().claims.find(
        full_name=" alex   SAMPLE ", street="100 Example Street", zip_code="08540"
    )

    assert found is not None


@pytest.mark.parametrize(
    ("full_name", "street", "zip_code"),
    [
        ("Someone Else", "100 Example Street", "08540"),
        ("Alex Sample", "200 Sample Avenue", "60601"),
        ("Alex Sample", "100 Example Street", "08541"),
    ],
    ids=["other_applicant", "other_address", "other_zip"],
)
def test_mock_claims_lookup_without_a_record_returns_nothing(
    full_name, street, zip_code
):
    found = _lookups().claims.find(
        full_name=full_name, street=street, zip_code=zip_code
    )

    assert found is None


# ---------- A source that is down ----------


def test_mock_lookup_set_as_unavailable_leaves_the_other_lookups_working():
    lookups = _lookups(Lookup.HAZARD)

    found = lookups.address.find(**_home_address())

    assert found is not None


@pytest.mark.parametrize(
    ("lookup", "arguments"),
    [
        (Lookup.ADDRESS, _home_address()),
        (Lookup.PROPERTY_RECORD, {"street": "100 Example Street", "zip_code": "08540"}),
        (Lookup.HAZARD, {"region_id": "NJ-MERCER"}),
        (
            Lookup.CLAIMS,
            {
                "full_name": "Alex Sample",
                "street": "100 Example Street",
                "zip_code": "08540",
            },
        ),
    ],
    ids=[lookup.value for lookup in Lookup],
)
def test_mock_lookup_every_kind_can_be_set_as_unavailable(lookup, arguments):
    lookups = _lookups(lookup)

    with pytest.raises(LookupUnavailableError):
        getattr(lookups, lookup.value).find(**arguments)


# ---------- The data files ----------

SAME_ADDRESS_TYPED_DIFFERENTLY = {**HOME_ADDRESS, "street": "100  EXAMPLE street"}
SAME_APPLICANT_TYPED_DIFFERENTLY = {**HOME_CLAIMS, "full_name": "alex sample"}

@pytest.mark.parametrize(
    "data",
    [
        _data(address_lookup=[HOME_ADDRESS, SAME_ADDRESS_TYPED_DIFFERENTLY]),
        _data(property_records=[HOME_PROPERTY, HOME_PROPERTY]),
        _data(hazard_data=[REGION, REGION]),
        _data(claims_history=[HOME_CLAIMS, SAME_APPLICANT_TYPED_DIFFERENTLY]),
        _data(address_lookup=[{**HOME_ADDRESS, "owner": "Alex Sample"}]),
        _data(address_lookup=[{**HOME_ADDRESS, "state": "New Jersey"}]),
        _data(hazard_data=[{"region_id": "NJ-MERCER", "environmental_score": 101}]),
    ],
    ids=[
        "same_address_twice",
        "same_property_twice",
        "same_region_twice",
        "same_applicant_twice",
        "unlisted_field",
        "malformed_state",
        "score_above_100",
    ],
)
def test_mock_data_malformed_records_raise_validation_error(data):
    with pytest.raises(ValidationError):
        MockData.model_validate(data)


def test_load_mock_data_reads_one_file_per_source(tmp_path):
    for source, records in _data().items():
        (tmp_path / f"{source}.json").write_text(
            json.dumps(records), encoding="utf-8"
        )

    data = load_mock_data(tmp_path)

    assert data == MockData.model_validate(_data())


def test_load_mock_data_shipped_files_know_the_example_home():
    lookups = mock_lookups(load_mock_data(MOCK_DATA_PATH), clock=lambda: LOOKED_UP_AT)

    found = lookups.address.find(**_home_address())

    assert found is not None
