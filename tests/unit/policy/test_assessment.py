from datetime import UTC, datetime
from typing import Any

import pytest

from agentic_underwriting.contracts.application import (
    Condition,
    ConstructionType,
    TriState,
)
from agentic_underwriting.contracts.enrichment import (
    AddressEvidence,
    ClaimsEvidence,
    EnrichmentResult,
    EvidenceGap,
    GapReason,
    HazardEvidence,
    Lookup,
    PropertyEvidence,
    PropertyType,
)
from pydantic import ValidationError

from agentic_underwriting.policy.assessment import (
    Adjustment,
    AdjustmentReason,
    PolicyAssessment,
    assess,
)
from agentic_underwriting.policy.eligibility import EligibilityRule
from agentic_underwriting.policy.rules import EligibilityOutcome

FOUND_AT = datetime(2026, 12, 3, 14, 0, tzinfo=UTC)
ASSESSMENT_YEAR = 2026

EVIDENCE_RULES = {
    "score_higher_risk_on_disagreement": True,
    "fill_blank_from_record": True,
}
ELIGIBILITY_WITH_PROPERTY_TYPES = {
    "supported_states": ["NJ", "NY"],
    "supported_property_types": ["single_family"],
    "outcomes": {
        "unsupported_state": "refer",
        "not_owner_occupied": "deny",
        "vacant": "deny",
        "business_use": "refer",
        "known_damage": "refer",
        "missing_information": "refer",
        "unsupported_property_type": "refer",
        "unverified_property_type": "refer",
    },
}


def _property(**facts: Any) -> PropertyEvidence:
    """A record that agrees with the shared application fixture."""
    return PropertyEvidence(
        **{
            "source": "mock_property_records",
            "retrieved_at": FOUND_AT,
            "property_type": PropertyType.SINGLE_FAMILY,
            "year_built": 2015,
            "living_area_sqft": 1800,
            "construction_type": ConstructionType.FRAME,
            **facts,
        }
    )


def _claims(count: int) -> ClaimsEvidence:
    return ClaimsEvidence(
        source="mock_claims_history",
        retrieved_at=FOUND_AT,
        prior_claims_count_5yr=count,
    )


def _enrichment(**evidence: Any) -> EnrichmentResult:
    """Evidence from every lookup, agreeing with the shared application fixture.

    Pass None for a lookup to leave it out; its gap is added.
    """
    found: dict[str, Any] = {
        "address": AddressEvidence(
            source="mock_address_lookup",
            retrieved_at=FOUND_AT,
            city="Princeton",
            county="Mercer County",
            state="NJ",
            zip_code="08540",
            region_id="NJ-MERCER",
        ),
        "property_record": _property(),
        "hazard": HazardEvidence(
            source="mock_hazard_data", retrieved_at=FOUND_AT, environmental_score=20
        ),
        "claims": _claims(0),
        **evidence,
    }
    gaps = tuple(
        EvidenceGap(lookup=lookup, reason=GapReason.NOT_FOUND, message="no record")
        for lookup in Lookup
        if found[lookup.value] is None
    )
    return EnrichmentResult(case_id="case-001", discrepancies=(), gaps=gaps, **found)


@pytest.fixture
def rules(make_rules):
    """The test rule set, with the evidence rules switched on."""
    return make_rules(
        evidence=EVIDENCE_RULES, eligibility=ELIGIBILITY_WITH_PROPERTY_TYPES
    )


@pytest.fixture
def assessed(make_application, rules):
    """Assess the shared application against the given evidence and rules."""

    def _assess(enrichment=None, rules=rules, **answers):
        return assess(
            make_application(**answers),
            enrichment or _enrichment(),
            assessment_year=ASSESSMENT_YEAR,
            rules=rules,
        )

    return _assess


# ---------- Evidence that agrees ----------


def test_assess_evidence_that_agrees_changes_nothing(assessed):
    assessment = assessed()

    assert (assessment.adjustments, assessment.score) == (
        (),
        assessment.score_as_declared,
    )


# ---------- A record that disagrees with the applicant ----------


@pytest.mark.parametrize(
    ("declared", "enrichment", "adjustment"),
    [
        (
            {"year_built": 2015},
            _enrichment(property_record=_property(year_built=1962)),
            Adjustment(
                question="year_built",
                declared=2015,
                scored=1962,
                source="mock_property_records",
                reason=AdjustmentReason.HIGHER_RISK_THAN_DECLARED,
            ),
        ),
        (
            {"prior_claims_count_5yr": 1},
            _enrichment(claims=_claims(3)),
            Adjustment(
                question="prior_claims_count_5yr",
                declared=1,
                scored=3,
                source="mock_claims_history",
                reason=AdjustmentReason.HIGHER_RISK_THAN_DECLARED,
            ),
        ),
    ],
    ids=["older_year_built", "more_claims"],
)
def test_assess_record_with_the_higher_risk_is_scored_and_reported(
    assessed, declared, enrichment, adjustment
):
    assessment = assessed(enrichment, **declared)

    assert assessment.adjustments == (adjustment,)


def test_assess_record_with_the_higher_risk_raises_the_score(assessed):
    assessment = assessed(_enrichment(property_record=_property(year_built=1962)))

    assert assessment.score.structural > assessment.score_as_declared.structural


@pytest.mark.parametrize(
    ("declared", "enrichment"),
    [
        (
            {"year_built": 1962, "roof_replacement_year": 2020},
            _enrichment(property_record=_property(year_built=2015)),
        ),
        ({"prior_claims_count_5yr": 3}, _enrichment(claims=_claims(1))),
        ({"year_built": 2018}, _enrichment(property_record=_property(year_built=2010))),
    ],
    ids=["newer_year_built", "fewer_claims", "same_risk_either_way"],
)
def test_assess_record_without_a_higher_risk_leaves_the_declared_answer(
    assessed, declared, enrichment
):
    assessment = assessed(enrichment, **declared)

    assert assessment.adjustments == ()


def test_policy_assessment_changed_score_without_an_adjustment_raises(assessed):
    changed = assessed(_enrichment(property_record=_property(year_built=1962)))

    with pytest.raises(ValidationError, match="no adjustment explains"):
        PolicyAssessment.model_validate({**changed.model_dump(), "adjustments": ()})


# ---------- An answer the applicant left empty ----------


@pytest.mark.parametrize(
    ("blank", "adjustment"),
    [
        (
            {"year_built": None},
            Adjustment(
                question="year_built",
                declared=None,
                scored=2015,
                source="mock_property_records",
                reason=AdjustmentReason.FILLED_BLANK,
            ),
        ),
        (
            {"prior_claims_count_5yr": None},
            Adjustment(
                question="prior_claims_count_5yr",
                declared=None,
                scored=0,
                source="mock_claims_history",
                reason=AdjustmentReason.FILLED_BLANK,
            ),
        ),
    ],
    ids=["year_built", "claims_count"],
)
def test_assess_blank_answer_is_filled_from_the_record_and_reported(
    assessed, blank, adjustment
):
    assessment = assessed(**blank)

    assert assessment.adjustments == (adjustment,)


def test_assess_blank_filled_from_the_record_makes_a_score_possible(assessed):
    assessment = assessed(year_built=None)

    assert (assessment.score_as_declared.total, assessment.score.total is None) == (
        None,
        False,
    )


def test_assess_blank_filled_from_the_record_counts_as_answered(assessed):
    assessment = assessed(year_built=None)

    assert assessment.completeness.unanswered == ()


@pytest.mark.parametrize(
    "enrichment",
    [
        _enrichment(property_record=None),
        _enrichment(property_record=_property(year_built=None)),
    ],
    ids=["no_record", "record_lacks_the_fact"],
)
def test_assess_blank_answer_with_nothing_on_record_stays_unanswered(
    assessed, enrichment
):
    assessment = assessed(enrichment, year_built=None)

    assert (assessment.adjustments, assessment.completeness.unanswered) == (
        (),
        ("year_built",),
    )


def test_assess_without_claims_evidence_scores_the_declared_count(assessed):
    assessment = assessed(_enrichment(claims=None), prior_claims_count_5yr=2)

    assert (assessment.adjustments, assessment.score.claims) == ((), 70)


# ---------- The blank roof year rule ----------


def test_assess_blank_roof_year_taken_from_the_year_built_is_reported(assessed):
    assessment = assessed(roof_replacement_year=None)

    assert assessment.adjustments == (
        Adjustment(
            question="roof_replacement_year",
            declared=None,
            scored=2015,
            source="test_rules",
            reason=AdjustmentReason.ROOF_YEAR_FROM_YEAR_BUILT,
        ),
    )


def test_assess_older_year_on_record_wins_when_it_also_ages_a_blank_roof_year(
    assessed,
):
    # Built 2018 or 2010 gives the same building-age score in 2026. With the
    # roof year blank, the older year also means an older roof.
    enrichment = _enrichment(property_record=_property(year_built=2010))

    assessment = assessed(enrichment, year_built=2018, roof_replacement_year=None)

    assert [(change.question, change.scored) for change in assessment.adjustments] == [
        ("year_built", 2010),
        ("roof_replacement_year", 2010),
    ]


def test_assess_blank_roof_year_follows_the_year_built_that_is_scored(assessed):
    enrichment = _enrichment(property_record=_property(year_built=1962))

    assessment = assessed(enrichment, roof_replacement_year=None)

    assert [(change.question, change.scored) for change in assessment.adjustments] == [
        ("year_built", 1962),
        ("roof_replacement_year", 1962),
    ]


# ---------- Rules that do not use evidence ----------

OLDER_ON_RECORD = _enrichment(property_record=_property(year_built=1962))


def test_assess_rules_without_an_evidence_section_ignore_the_evidence(
    assessed, make_rules
):
    assessment = assessed(OLDER_ON_RECORD, make_rules())

    assert assessment.adjustments == ()


@pytest.mark.parametrize(
    ("evidence_rules", "answers"),
    [
        (
            {**EVIDENCE_RULES, "score_higher_risk_on_disagreement": False},
            {"year_built": 2015},
        ),
        (
            {**EVIDENCE_RULES, "fill_blank_from_record": False},
            {"year_built": None, "roof_replacement_year": 2020},
        ),
    ],
    ids=["disagreement_rule_off", "blank_rule_off"],
)
def test_assess_evidence_rule_switched_off_is_not_applied(
    assessed, make_rules, evidence_rules, answers
):
    rules = make_rules(evidence=evidence_rules)

    assessment = assessed(OLDER_ON_RECORD, rules, **answers)

    assert assessment.adjustments == ()


# ---------- A part that could not be scored ----------


def test_assess_part_scored_at_an_assumed_value_is_reported(
    assessed, make_provisional_rules
):
    rules = make_provisional_rules(evidence=EVIDENCE_RULES)

    assessment = assessed(None, rules, roof_condition=Condition.UNKNOWN)

    assert assessment.adjustments == (
        Adjustment(
            question="roof",
            declared=None,
            scored=50,
            source="test_rules",
            reason=AdjustmentReason.ASSUMED_FOR_MISSING,
        ),
    )


def test_assess_provisional_score_is_an_eligibility_finding(
    assessed, make_provisional_rules
):
    assessment = assessed(
        None, make_provisional_rules(), roof_condition=Condition.UNKNOWN
    )

    assert [
        (finding.rule, finding.outcome, finding.field)
        for finding in assessment.eligibility.findings
    ] == [(EligibilityRule.PROVISIONAL_SCORE, EligibilityOutcome.REFER, "score")]


def test_assess_complete_score_is_not_a_provisional_finding(
    assessed, make_provisional_rules
):
    assessment = assessed(None, make_provisional_rules())

    assert assessment.eligibility.findings == ()


# ---------- The hazard score ----------


def test_assess_environmental_score_comes_from_the_hazard_evidence(assessed):
    assessment = assessed()

    assert assessment.score.environmental == 20


def test_assess_without_hazard_evidence_has_no_total(assessed):
    assessment = assessed(_enrichment(hazard=None))

    assert (assessment.score.total, assessment.score.unscored) == (
        None,
        ("environmental",),
    )


# ---------- Property type ----------


@pytest.mark.parametrize(
    ("enrichment", "rule"),
    [
        (
            _enrichment(property_record=_property(property_type=PropertyType.CONDO)),
            EligibilityRule.UNSUPPORTED_PROPERTY_TYPE,
        ),
        (
            _enrichment(property_record=_property(property_type=PropertyType.UNKNOWN)),
            EligibilityRule.UNVERIFIED_PROPERTY_TYPE,
        ),
        (
            _enrichment(property_record=None),
            EligibilityRule.UNVERIFIED_PROPERTY_TYPE,
        ),
    ],
    ids=["condo", "type_unknown_on_record", "no_record"],
)
def test_assess_property_type_that_is_not_confirmed_as_supported_is_a_finding(
    assessed, enrichment, rule
):
    assessment = assessed(enrichment)

    assert [
        (finding.rule, finding.field) for finding in assessment.eligibility.findings
    ] == [(rule, "property_type")]


def test_assess_property_type_is_not_checked_by_rules_that_do_not_list_types(
    assessed, make_rules
):
    condo = _enrichment(property_record=_property(property_type=PropertyType.CONDO))

    assessment = assessed(condo, make_rules(evidence=EVIDENCE_RULES))

    assert assessment.eligibility.findings == ()


def test_assess_property_type_finding_is_added_to_the_application_findings(assessed):
    condo = _enrichment(property_record=_property(property_type=PropertyType.CONDO))

    assessment = assessed(condo, vacant=TriState.YES)

    assert [finding.rule for finding in assessment.eligibility.findings] == [
        EligibilityRule.VACANT,
        EligibilityRule.UNSUPPORTED_PROPERTY_TYPE,
    ]
