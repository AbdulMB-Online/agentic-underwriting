import pytest
from pydantic import ValidationError

from agentic_underwriting.contracts.risk import (
    FactorExplanation,
    RiskAssessment,
    RiskFactor,
    RiskScoringInput,
)
from agentic_underwriting.policy.assessment import assess
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules

EXPLANATIONS = tuple(
    FactorExplanation(factor=factor, text=f"What drove the {factor.value} score.")
    for factor in RiskFactor
)


@pytest.fixture
def make_assessment(make_application, make_enrichment):
    """Build a valid assessment, with any fields changed."""

    def _make(**changes):
        policy = assess(
            make_application(),
            make_enrichment(),
            assessment_year=2026,
            rules=load_rules(HO3_V2_PATH),
        )
        fields = {
            **policy.model_dump(),
            "case_id": "case-001",
            "discrepancies": (),
            "gaps": (),
            "explanations": EXPLANATIONS,
        }
        return RiskAssessment.model_validate({**fields, **changes})

    return _make


def test_risk_scoring_input_evidence_from_another_case_raises_validation_error(
    make_application, make_enrichment
):
    with pytest.raises(ValidationError, match="another case"):
        RiskScoringInput(
            case_id="case-001",
            application=make_application(),
            enrichment=make_enrichment(case_id="case-002"),
            assessment_year=2026,
        )


@pytest.mark.parametrize(
    "explanations",
    [
        EXPLANATIONS[:3],
        (*EXPLANATIONS[:3], EXPLANATIONS[0]),
        (*EXPLANATIONS, EXPLANATIONS[0]),
    ],
    ids=["one_factor_missing", "one_factor_twice_another_missing", "one_factor_twice"],
)
def test_risk_assessment_without_one_explanation_per_factor_raises_validation_error(
    make_assessment, explanations
):
    with pytest.raises(ValidationError, match="one explanation for each"):
        make_assessment(explanations=explanations)


def test_risk_assessment_survives_json_round_trip(make_assessment):
    assessment = make_assessment()

    restored = RiskAssessment.model_validate_json(assessment.model_dump_json())

    assert restored == assessment
