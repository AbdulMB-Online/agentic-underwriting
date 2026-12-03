import pytest

from agentic_underwriting.contracts.application import OccupancyType, TriState
from agentic_underwriting.policy.eligibility import (
    EligibilityFinding,
    EligibilityRule,
    check_eligibility,
)
from agentic_underwriting.policy.rules import EligibilityOutcome


def test_check_eligibility_eligible_application_has_no_findings(
    rules, make_application
):
    application = make_application()

    result = check_eligibility(application, rules)

    assert result.findings == ()


def test_check_eligibility_result_records_the_rules_version(rules, make_application):
    application = make_application()

    result = check_eligibility(application, rules)

    assert result.rules_version == "test_rules"


@pytest.mark.parametrize(
    ("field", "value", "rule", "outcome"),
    [
        (
            "state",
            "WA",
            EligibilityRule.UNSUPPORTED_STATE,
            EligibilityOutcome.REFER,
        ),
        (
            "occupancy_type",
            OccupancyType.RENTAL,
            EligibilityRule.NOT_OWNER_OCCUPIED,
            EligibilityOutcome.DENY,
        ),
        (
            "occupancy_type",
            OccupancyType.SECONDARY_HOME,
            EligibilityRule.NOT_OWNER_OCCUPIED,
            EligibilityOutcome.DENY,
        ),
        ("vacant", TriState.YES, EligibilityRule.VACANT, EligibilityOutcome.DENY),
        (
            "business_use",
            TriState.YES,
            EligibilityRule.BUSINESS_USE,
            EligibilityOutcome.REFER,
        ),
        (
            "known_damage",
            TriState.YES,
            EligibilityRule.KNOWN_DAMAGE,
            EligibilityOutcome.REFER,
        ),
    ],
    ids=[
        "unsupported_state",
        "rental",
        "secondary_home",
        "vacant",
        "business_use",
        "known_damage",
    ],
)
def test_check_eligibility_condition_met_reports_its_finding(
    rules, make_application, field, value, rule, outcome
):
    application = make_application(**{field: value})

    result = check_eligibility(application, rules)

    assert result.findings == (
        EligibilityFinding(rule=rule, outcome=outcome, field=field),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("state", None),
        ("occupancy_type", OccupancyType.UNKNOWN),
        ("vacant", TriState.UNKNOWN),
        ("business_use", TriState.UNKNOWN),
        ("known_damage", TriState.UNKNOWN),
    ],
    ids=[
        "missing_state",
        "unknown_occupancy",
        "unknown_vacancy",
        "unknown_business_use",
        "unknown_damage",
    ],
)
def test_check_eligibility_missing_answer_reports_missing_information(
    rules, make_application, field, value
):
    application = make_application(**{field: value})

    result = check_eligibility(application, rules)

    assert result.findings == (
        EligibilityFinding(
            rule=EligibilityRule.MISSING_INFORMATION,
            outcome=EligibilityOutcome.REFER,
            field=field,
        ),
    )


def test_check_eligibility_several_conditions_reports_every_finding(
    rules, make_application
):
    application = make_application(vacant=TriState.YES, business_use=TriState.YES)

    result = check_eligibility(application, rules)

    assert [finding.rule for finding in result.findings] == [
        EligibilityRule.VACANT,
        EligibilityRule.BUSINESS_USE,
    ]


def test_check_eligibility_outcome_comes_from_the_rules(make_rules, make_application):
    referring_rules = make_rules(
        eligibility={
            "supported_states": ["NJ", "NY"],
            "outcomes": {
                "unsupported_state": "refer",
                "not_owner_occupied": "refer",
                "vacant": "refer",
                "business_use": "refer",
                "known_damage": "refer",
                "missing_information": "refer",
            },
        }
    )
    application = make_application(vacant=TriState.YES)

    result = check_eligibility(application, referring_rules)

    assert result.findings[0].outcome is EligibilityOutcome.REFER
