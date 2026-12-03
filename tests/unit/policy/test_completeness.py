import pytest

from agentic_underwriting.contracts.application import (
    Condition,
    ConstructionType,
    HeatingSystem,
    OccupancyType,
    RoofMaterial,
    TriState,
)
from agentic_underwriting.policy.completeness import check_completeness


def test_check_completeness_fully_answered_application_has_nothing_unanswered(
    rules, make_application
):
    application = make_application()

    result = check_completeness(application, rules)

    assert result.unanswered == ()


def test_check_completeness_result_records_the_rules_version(rules, make_application):
    application = make_application()

    result = check_completeness(application, rules)

    assert result.rules_version == "test_rules"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("full_name", None),
        ("street", None),
        ("city", None),
        ("state", None),
        ("zip_code", None),
        ("occupancy_type", OccupancyType.UNKNOWN),
        ("business_use", TriState.UNKNOWN),
        ("vacant", TriState.UNKNOWN),
        ("roof_condition", Condition.UNKNOWN),
        ("electrical_condition", Condition.UNKNOWN),
        ("plumbing_condition", Condition.UNKNOWN),
        ("known_damage", TriState.UNKNOWN),
        ("requested_dwelling_coverage", None),
        ("prior_claims_count_5yr", None),
        ("year_built", None),
        ("living_area_sqft", None),
        ("construction_type", ConstructionType.UNKNOWN),
        ("roof_material", RoofMaterial.UNKNOWN),
        ("heating_system", HeatingSystem.UNKNOWN),
        ("smoke_detectors", TriState.UNKNOWN),
        ("swimming_pool", TriState.UNKNOWN),
    ],
)
def test_check_completeness_unanswered_question_is_reported(
    rules, make_application, field, value
):
    application = make_application(**{field: value})

    result = check_completeness(application, rules)

    assert result.unanswered == (field,)


def test_check_completeness_several_unanswered_questions_are_all_reported(
    rules, make_application
):
    application = make_application(
        heating_system=HeatingSystem.UNKNOWN, full_name=None
    )

    result = check_completeness(application, rules)

    assert result.unanswered == ("full_name", "heating_system")


def test_check_completeness_blank_roof_year_is_not_reported(rules, make_application):
    application = make_application(roof_replacement_year=None)

    result = check_completeness(application, rules)

    assert result.unanswered == ()


def test_check_completeness_no_heating_counts_as_an_answer(rules, make_application):
    application = make_application(heating_system=HeatingSystem.NONE)

    result = check_completeness(application, rules)

    assert result.unanswered == ()


def test_check_completeness_required_questions_come_from_the_rules(
    make_rules, make_application
):
    name_only_rules = make_rules(required_answers=["full_name"])
    application = make_application(zip_code=None)

    result = check_completeness(application, name_only_rules)

    assert result.unanswered == ()
