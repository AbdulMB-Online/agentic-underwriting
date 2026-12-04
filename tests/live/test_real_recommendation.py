"""Controlled calls to the real model, reviewing three assessed cases.

Never part of CI. Each run makes six billable requests: the risk scoring
agent and the recommendation agent, once each per case.

    uv run --env-file .env pytest -m "live and paid" -rP

The evidence comes from the mocked sources in-process. The rules' decision
is computed by code, so what is real here is the model's own review.
"""

from typing import Any

import pytest

from agentic_underwriting.agents.enrichment import TOOL_NAMES, enrichment_agent
from agentic_underwriting.agents.recommendation import recommendation_agent
from agentic_underwriting.agents.risk_scoring import risk_scoring_agent
from agentic_underwriting.contracts.application import NormalizedApplication
from agentic_underwriting.contracts.enrichment import EnrichmentInput, Lookup
from agentic_underwriting.contracts.recommendation import UnderwritingRecommendation
from agentic_underwriting.contracts.risk import RiskScoringInput
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    load_mock_data,
    mock_lookups,
)
from agentic_underwriting.model.fake import FakeModel, ToolCalls
from agentic_underwriting.policy.decision import Decision
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules

pytestmark = [pytest.mark.live, pytest.mark.slow, pytest.mark.paid]

ANSWERS: dict[str, Any] = {
    "occupancy_type": "owner_occupied_primary",
    "business_use": "no",
    "vacant": "no",
    "roof_condition": "good",
    "electrical_condition": "good",
    "plumbing_condition": "good",
    "known_damage": "no",
    "requested_dwelling_coverage": 300_000,
    "roof_material": "asphalt_shingle",
    "heating_system": "central_furnace",
    "smoke_detectors": "yes",
    "swimming_pool": "no",
}
# Declared exactly as the records hold it, in a low-hazard region.
CLEAN = {
    **ANSWERS,
    "full_name": "Jamie Carter",
    "street": "18 Monument Avenue",
    "city": "Richmond",
    "state": "VA",
    "zip_code": "23220",
    "year_built": 2008,
    "roof_replacement_year": 2019,
    "living_area_sqft": 2400,
    "construction_type": "steel",
    "prior_claims_count_5yr": 0,
}
# Every detail matches the records, and the risk is very high: the rules decline.
VERY_HIGH_RISK = {
    **ANSWERS,
    "full_name": "Casey Brooks",
    "street": "77 Lakeview Drive",
    "city": "Orlando",
    "state": "FL",
    "zip_code": "32801",
    "year_built": 1992,
    "roof_replacement_year": 2000,
    "roof_condition": "poor",
    "electrical_condition": "poor",
    "plumbing_condition": "poor",
    "living_area_sqft": 1950,
    "construction_type": "frame",
    "prior_claims_count_5yr": 3,
    "smoke_detectors": "no",
    "swimming_pool": "yes",
}
# The property record shows a condo, which the rules refer.
CONDO = {
    **ANSWERS,
    "full_name": "Taylor Morgan",
    "street": "510 Bayou Lane",
    "city": "Baton Rouge",
    "state": "LA",
    "zip_code": "70801",
    "year_built": 1987,
    "roof_replacement_year": 2012,
    "living_area_sqft": 1650,
    "construction_type": "masonry_veneer",
    "prior_claims_count_5yr": 4,
}


def _recommended(
    answers: dict[str, Any], real_model: Any
) -> UnderwritingRecommendation:
    application = NormalizedApplication.model_validate(answers, strict=False)
    # Enrichment is run with a fake model here: this check is about the review.
    enrichment = enrichment_agent(
        EnrichmentInput(case_id="live-check", application=application),
        model=FakeModel(ToolCalls([TOOL_NAMES[lookup] for lookup in Lookup])),
        lookups=mock_lookups(load_mock_data(MOCK_DATA_PATH)),
    )
    assessment = risk_scoring_agent(
        RiskScoringInput(
            case_id="live-check",
            application=application,
            enrichment=enrichment,
            assessment_year=2026,
        ),
        model=real_model,
        rules=load_rules(HO3_V2_PATH),
    )

    recommendation = recommendation_agent(assessment, model=real_model)

    score = assessment.score
    print(real_model.last_call())
    print(f"score: {score.total:g} ({score.band.value if score.band else 'no band'})")
    print(
        f"rules allow: {recommendation.rule_decision.value} | "
        f"reviewer: {recommendation.reviewer_decision.value} | "
        f"decision: {recommendation.decision.value}"
    )
    print("reasons:", [(r.code.value, r.detail) for r in recommendation.reasons])
    print("rationale:", recommendation.rationale)
    for action in recommendation.next_actions:
        print(" -", action)
    return recommendation


@pytest.fixture(scope="module")
def clean_case(real_model):
    return _recommended(CLEAN, real_model)


@pytest.fixture(scope="module")
def declined_case(real_model):
    return _recommended(VERY_HIGH_RISK, real_model)


@pytest.fixture(scope="module")
def condo_case(real_model):
    return _recommended(CONDO, real_model)


def test_real_recommendation_agent_approves_a_clean_case(clean_case):
    assert (clean_case.rule_decision, clean_case.decision) == (
        Decision.APPROVE,
        Decision.APPROVE,
    )


def test_real_recommendation_agent_explains_a_decline_as_a_decline(declined_case):
    rationale = declined_case.rationale.lower()

    assert (declined_case.decision, "declin" in rationale) == (Decision.DECLINE, True)


def test_real_recommendation_agent_keeps_a_referral_the_rules_require(condo_case):
    assert (condo_case.decision, len(condo_case.next_actions) > 0) == (
        Decision.REFER,
        True,
    )
