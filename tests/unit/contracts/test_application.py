from typing import Any

import pytest
from pydantic import ValidationError

from agentic_underwriting.contracts.application import (
    Condition,
    ConstructionType,
    HeatingSystem,
    IssueCode,
    NormalizedApplication,
    OccupancyType,
    RawApplication,
    RoofMaterial,
    TriState,
    ValidationIssue,
    impossible_years,
)

MISSING_ZIP = ValidationIssue(
    field="zip_code", code=IssueCode.MISSING, message="ZIP code is missing"
)


def _valid_fields() -> dict[str, Any]:
    return {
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
        "plumbing_condition": Condition.FAIR,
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


def _application(**overrides: Any) -> NormalizedApplication:
    return NormalizedApplication(**{**_valid_fields(), **overrides})


# ---------- RawApplication ----------


def test_raw_application_empty_submission_leaves_fields_unset():
    raw = RawApplication()

    assert raw.zip_code is None


def test_raw_application_free_text_is_preserved():
    raw = RawApplication(state="new jersey")

    assert raw.state == "new jersey"


def test_raw_application_keeps_the_text_of_an_uploaded_document():
    raw = RawApplication(document_text="Year built: 1998")

    assert raw.document_text == "Year built: 1998"


def test_raw_application_unlisted_field_raises_validation_error():
    with pytest.raises(ValidationError):
        RawApplication(**{"favourite_colour": "blue"})


def test_raw_application_is_immutable():
    raw = RawApplication(state="NJ")

    with pytest.raises(ValidationError):
        setattr(raw, "state", "NY")


# ---------- NormalizedApplication: accepted values ----------


def test_normalized_application_well_formed_fields_are_accepted():
    application = _application()

    assert application.state == "NJ"


def test_normalized_application_unknown_condition_is_accepted():
    application = _application(roof_condition=Condition.UNKNOWN)

    assert application.roof_condition is Condition.UNKNOWN


@pytest.mark.parametrize(
    "field",
    [
        "full_name",
        "zip_code",
        "roof_replacement_year",
        "requested_dwelling_coverage",
        "prior_claims_count_5yr",
        "year_built",
        "living_area_sqft",
    ],
)
def test_normalized_application_missing_value_stays_missing(field):
    application = _application(**{field: None})

    assert getattr(application, field) is None


def test_normalized_application_omitted_field_raises_validation_error():
    fields = _valid_fields()
    del fields["zip_code"]

    with pytest.raises(ValidationError):
        NormalizedApplication(**fields)


def test_normalized_application_unlisted_field_raises_validation_error():
    with pytest.raises(ValidationError):
        _application(favourite_colour="blue")


def test_normalized_application_is_immutable():
    application = _application()

    with pytest.raises(ValidationError):
        setattr(application, "state", "NY")


def test_normalized_application_has_the_same_questions_as_raw_application():
    normalized_questions = set(NormalizedApplication.model_fields) - {"issues"}

    assert normalized_questions == set(RawApplication.model_fields) - {
        "notes",
        "document_text",
    }


def test_normalized_application_survives_json_round_trip():
    application = _application(zip_code=None, issues=(MISSING_ZIP,))

    restored = NormalizedApplication.model_validate_json(application.model_dump_json())

    assert restored == application


def test_normalized_application_zip_plus_four_is_accepted():
    application = _application(zip_code="08540-1234")

    assert application.zip_code == "08540-1234"


def test_normalized_application_surrounding_whitespace_is_removed():
    application = _application(full_name="  Alex Sample ")

    assert application.full_name == "Alex Sample"


# ---------- NormalizedApplication: rejected values ----------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("full_name", "   "),
        ("state", "nj"),
        ("state", "New Jersey"),
        ("zip_code", "8540"),
        ("zip_code", "08540-12"),
        ("roof_replacement_year", 15),
        ("roof_condition", "excellent"),
        ("business_use", True),
        ("requested_dwelling_coverage", 0),
        ("prior_claims_count_5yr", -1),
        ("year_built", 1599),
        ("year_built", 2101),
        ("living_area_sqft", 0),
        ("living_area_sqft", 1800.5),
        ("living_area_sqft", "1800"),
    ],
    ids=[
        "blank_name",
        "lowercase_state",
        "state_spelled_out",
        "four_digit_zip",
        "malformed_zip_plus_four",
        "two_digit_roof_year",
        "unlisted_condition",
        "boolean_for_yes_no_unknown",
        "zero_coverage",
        "negative_claims_count",
        "year_built_before_1600",
        "year_built_after_2100",
        "zero_living_area",
        "fractional_living_area",
        "living_area_as_text",
    ],
)
def test_normalized_application_malformed_value_raises_validation_error(field, value):
    with pytest.raises(ValidationError):
        _application(**{field: value})


# ---------- NormalizedApplication: answers that contradict each other ----------


def test_normalized_application_roof_year_before_year_built_raises_validation_error():
    with pytest.raises(ValidationError):
        _application(roof_replacement_year=2005, year_built=2012)


def test_normalized_application_roof_year_equal_to_year_built_is_accepted():
    application = _application(roof_replacement_year=2012, year_built=2012)

    assert application.roof_replacement_year == 2012


@pytest.mark.parametrize(
    ("roof_replacement_year", "year_built"),
    [(None, 2012), (2005, None)],
    ids=["roof_year_missing", "year_built_missing"],
)
def test_normalized_application_one_year_missing_is_accepted(
    roof_replacement_year, year_built
):
    application = _application(
        roof_replacement_year=roof_replacement_year, year_built=year_built
    )

    assert application.year_built == year_built


# ---------- NormalizedApplication: years in the future ----------


@pytest.mark.parametrize(
    "years",
    [
        {"year_built": 2027, "roof_replacement_year": None},
        {"year_built": 1998, "roof_replacement_year": 2027},
    ],
    ids=["year_built", "roof_replacement_year"],
)
def test_normalized_application_year_after_this_year_raises_validation_error(
    current_year_is_2026, years
):
    with pytest.raises(ValidationError):
        _application(**years)


def test_normalized_application_year_equal_to_this_year_is_accepted(
    current_year_is_2026,
):
    application = _application(year_built=2026, roof_replacement_year=2026)

    assert application.year_built == 2026


# ---------- impossible_years ----------


@pytest.mark.parametrize(
    ("year_built", "roof_replacement_year", "questions"),
    [
        (1998, 2015, set()),
        (None, None, set()),
        (2027, None, {"year_built"}),
        (1998, 2027, {"roof_replacement_year"}),
        (2012, 2005, {"year_built", "roof_replacement_year"}),
        (2027, 2015, {"year_built"}),
    ],
    ids=[
        "possible_years",
        "no_years",
        "year_built_in_the_future",
        "roof_year_in_the_future",
        "roof_before_the_home",
        "future_year_built_is_not_also_a_roof_conflict",
    ],
)
def test_impossible_years_names_each_question_with_an_impossible_year(
    current_year_is_2026, year_built, roof_replacement_year, questions
):
    problems = impossible_years(
        year_built=year_built, roof_replacement_year=roof_replacement_year
    )

    assert set(problems) == questions


# ---------- Validation issues ----------


def test_normalized_application_defaults_to_no_issues():
    application = _application()

    assert application.issues == ()


def test_normalized_application_carries_its_validation_issues():
    application = _application(zip_code=None, issues=(MISSING_ZIP,))

    assert application.issues == (MISSING_ZIP,)


def test_validation_issue_keeps_its_code():
    assert MISSING_ZIP.code is IssueCode.MISSING


def test_validation_issue_blank_field_raises_validation_error():
    with pytest.raises(ValidationError):
        ValidationIssue(field=" ", code=IssueCode.MISSING, message="ZIP code is missing")
