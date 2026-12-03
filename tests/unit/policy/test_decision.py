from datetime import UTC, datetime

import pytest

from agentic_underwriting.contracts.application import Condition, TriState
from agentic_underwriting.contracts.enrichment import (
    ClaimsEvidence,
    Discrepancy,
    HazardEvidence,
)
from agentic_underwriting.policy.assessment import assess
from agentic_underwriting.policy.decision import (
    COLOURS,
    Colour,
    Decision,
    DecisionReason,
    ReasonCode,
    decide,
)

FOUND_AT = datetime(2026, 12, 3, 14, 0, tzinfo=UTC)

CITY_DIFFERS = Discrepancy(
    question="city", declared="Trenton", found="Princeton", source="mock_address_lookup"
)
WORST_HAZARD = HazardEvidence(
    source="mock_hazard_data", retrieved_at=FOUND_AT, environmental_score=100
)
THREE_CLAIMS = ClaimsEvidence(
    source="mock_claims_history", retrieved_at=FOUND_AT, prior_claims_count_5yr=3
)
# Poor roof, wiring and pipes, three claims and the worst hazard: a high band,
# with nothing that is an eligibility finding by itself.
HIGH_RISK_ANSWERS = {
    "roof_condition": Condition.POOR,
    "electrical_condition": Condition.POOR,
    "plumbing_condition": Condition.POOR,
    "prior_claims_count_5yr": 3,
}


# An old home in poor condition with no smoke detectors and a pool, on top of
# the above: a very high band, still with no eligibility finding.
VERY_HIGH_RISK_EVIDENCE = {"hazard": WORST_HAZARD, "claims": THREE_CLAIMS}
VERY_HIGH_RISK_ANSWERS = {
    **HIGH_RISK_ANSWERS,
    "year_built": 1940,
    "smoke_detectors": TriState.NO,
    "swimming_pool": TriState.YES,
}


@pytest.fixture
def decided(make_application, make_enrichment, rules):
    """Assess the shared application and decide, with answers or evidence changed.

    The test rule set declines a vacant home and refers the other findings.
    """

    def _decided(evidence=None, **answers):
        enrichment = make_enrichment(**(evidence or {}))
        assessment = assess(
            make_application(**answers), enrichment, assessment_year=2026, rules=rules
        )
        return decide(assessment, enrichment.discrepancies, enrichment.gaps)

    return _decided


def test_colours_are_green_for_approve_yellow_for_refer_and_red_for_decline():
    assert COLOURS == {
        Decision.APPROVE: Colour.GREEN,
        Decision.REFER: Colour.YELLOW,
        Decision.DECLINE: Colour.RED,
    }


def test_decide_case_with_nothing_against_it_is_approved(decided):
    assert decided() == (Decision.APPROVE, ())


@pytest.mark.parametrize(
    ("evidence", "answers", "decision", "reason"),
    [
        (
            {},
            {"vacant": TriState.YES},
            Decision.DECLINE,
            DecisionReason(code=ReasonCode.ELIGIBILITY_FINDING, detail="ELIG-VACANT"),
        ),
        (
            {},
            {"business_use": TriState.YES},
            Decision.REFER,
            DecisionReason(
                code=ReasonCode.ELIGIBILITY_FINDING, detail="ELIG-BUSINESS-USE"
            ),
        ),
        (
            {},
            {"living_area_sqft": None},
            Decision.REFER,
            DecisionReason(
                code=ReasonCode.UNANSWERED_QUESTION, detail="living_area_sqft"
            ),
        ),
        (
            {"claims": None},
            {},
            Decision.REFER,
            DecisionReason(code=ReasonCode.EVIDENCE_GAP, detail="claims: not_found"),
        ),
        (
            {"discrepancies": (CITY_DIFFERS,)},
            {},
            Decision.REFER,
            DecisionReason(code=ReasonCode.DISCREPANCY, detail="city"),
        ),
        (
            {"hazard": WORST_HAZARD, "claims": THREE_CLAIMS},
            HIGH_RISK_ANSWERS,
            Decision.REFER,
            DecisionReason(code=ReasonCode.HIGH_RISK_BAND, detail="high"),
        ),
    ],
    ids=[
        "finding_that_declines",
        "finding_that_refers",
        "unanswered_question",
        "evidence_gap",
        "discrepancy",
        "high_risk_band",
    ],
)
def test_decide_one_thing_against_the_case_sets_the_decision_and_is_the_reason(
    decided, evidence, answers, decision, reason
):
    assert decided(evidence, **answers) == (decision, (reason,))


def test_decide_case_that_could_not_be_scored_is_referred(decided):
    decision, reasons = decided(roof_condition=Condition.UNKNOWN)

    assert (decision, reasons[-1]) == (
        Decision.REFER,
        DecisionReason(code=ReasonCode.NO_SCORE, detail="roof"),
    )


def test_decide_several_things_against_the_case_are_all_reasons(decided):
    _, reasons = decided({"claims": None}, business_use=TriState.YES)

    assert [reason.code for reason in reasons] == [
        ReasonCode.ELIGIBILITY_FINDING,
        ReasonCode.EVIDENCE_GAP,
    ]


def test_decide_a_finding_that_declines_outranks_a_referral(decided):
    decision, _ = decided({"claims": None}, vacant=TriState.YES)

    assert decision is Decision.DECLINE


def test_decide_very_high_risk_with_every_detail_confirmed_is_declined(decided):
    assert decided(VERY_HIGH_RISK_EVIDENCE, **VERY_HIGH_RISK_ANSWERS) == (
        Decision.DECLINE,
        (DecisionReason(code=ReasonCode.HIGH_RISK_BAND, detail="very_high"),),
    )


def test_decide_very_high_risk_resting_on_an_assumed_roof_year_is_referred(decided):
    answers = {**VERY_HIGH_RISK_ANSWERS, "roof_replacement_year": None}

    assert decided(VERY_HIGH_RISK_EVIDENCE, **answers) == (
        Decision.REFER,
        (
            DecisionReason(
                code=ReasonCode.ASSUMED_VALUE, detail="roof_year_from_year_built"
            ),
            DecisionReason(code=ReasonCode.HIGH_RISK_BAND, detail="very_high"),
        ),
    )


def test_decide_low_risk_resting_on_an_assumed_roof_year_is_still_approved(decided):
    # The assumed roof year is the oldest the roof can be. A case that is low
    # risk even then is low risk.
    assert decided(roof_replacement_year=None) == (Decision.APPROVE, ())


@pytest.mark.parametrize(
    ("evidence", "answers"),
    [
        ({**VERY_HIGH_RISK_EVIDENCE, "discrepancies": (CITY_DIFFERS,)}, {}),
        (VERY_HIGH_RISK_EVIDENCE, {"living_area_sqft": None}),
    ],
    ids=["a_discrepancy", "an_unanswered_question"],
)
def test_decide_very_high_risk_with_a_detail_in_doubt_is_referred_not_declined(
    decided, evidence, answers
):
    decision, _ = decided(evidence, **{**VERY_HIGH_RISK_ANSWERS, **answers})

    assert decision is Decision.REFER
