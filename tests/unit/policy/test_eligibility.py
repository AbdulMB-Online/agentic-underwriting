import pytest

from agentic_underwriting.contracts.application import OccupancyType, TriState
from agentic_underwriting.policy.eligibility import (
    EligibilityFinding,
    EligibilityRule,
    check_eligibility,
)
from agentic_underwriting.policy.rules import EligibilityOutcome, EligibilityRules


def _rules(**outcome_overrides: str) -> EligibilityRules:
    outcomes = {
        "unsupported_state": "refer",
        "not_owner_occupied": "deny",
        "vacant": "deny",
        "business_use": "refer",
        "known_damage": "refer",
        "missing_information": "refer",
    }
    return EligibilityRules.model_validate(
        {
            "supported_states": ["NJ", "NY"],
            "outcomes": {**outcomes, **outcome_overrides},
        }
    )


RULES = _rules()


def test_check_eligibility_eligible_application_has_no_findings(make_application):
    application = make_application()

    findings = check_eligibility(application, RULES)

    assert findings == ()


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
    make_application, field, value, rule, outcome
):
    application = make_application(**{field: value})

    findings = check_eligibility(application, RULES)

    assert findings == (EligibilityFinding(rule=rule, outcome=outcome, field=field),)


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
    make_application, field, value
):
    application = make_application(**{field: value})

    findings = check_eligibility(application, RULES)

    assert findings == (
        EligibilityFinding(
            rule=EligibilityRule.MISSING_INFORMATION,
            outcome=EligibilityOutcome.REFER,
            field=field,
        ),
    )


def test_check_eligibility_several_conditions_reports_every_finding(make_application):
    application = make_application(vacant=TriState.YES, business_use=TriState.YES)

    findings = check_eligibility(application, RULES)

    assert [finding.rule for finding in findings] == [
        EligibilityRule.VACANT,
        EligibilityRule.BUSINESS_USE,
    ]


def test_check_eligibility_outcome_comes_from_the_rules(make_application):
    rules = _rules(vacant="refer")
    application = make_application(vacant=TriState.YES)

    findings = check_eligibility(application, rules)

    assert findings[0].outcome is EligibilityOutcome.REFER
