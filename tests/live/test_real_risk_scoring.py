"""Two controlled calls to the real model, explaining a computed risk score.

Never part of CI. Each run makes two billable requests:

    uv run --env-file .env pytest -m "live and paid" -rP

The evidence comes from the mocked sources in-process, and the score is
computed by code, so only the wording of the explanations is the model's.
"""

import re
from typing import Any

import pytest

from agentic_underwriting.agents.enrichment import TOOL_NAMES, enrichment_agent
from agentic_underwriting.agents.risk_scoring import risk_scoring_agent
from agentic_underwriting.contracts.application import NormalizedApplication
from agentic_underwriting.contracts.enrichment import EnrichmentInput, Lookup
from agentic_underwriting.contracts.risk import (
    RiskAssessment,
    RiskFactor,
    RiskScoringInput,
)
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    load_mock_data,
    mock_lookups,
)
from agentic_underwriting.model.fake import FakeModel, ToolCalls
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules

pytestmark = [pytest.mark.live, pytest.mark.slow, pytest.mark.paid]

ASSESSMENT_YEAR = 2026
A_DECISION = re.compile(r"\b(approv\w*|den(y|ied|ial)|declin\w*|refer(red|ral)?)\b")

ANSWERS: dict[str, Any] = {
    "occupancy_type": "owner_occupied_primary",
    "business_use": "no",
    "vacant": "no",
    "roof_condition": "good",
    "electrical_condition": "good",
    "plumbing_condition": "fair",
    "known_damage": "no",
    "requested_dwelling_coverage": 300_000,
    "prior_claims_count_5yr": 0,
    "roof_material": "asphalt_shingle",
    "heating_system": "central_furnace",
    "smoke_detectors": "yes",
    "swimming_pool": "no",
}
# Declared exactly as the records hold it.
MATCHING = {
    **ANSWERS,
    "full_name": "Alex Sample",
    "street": "100 Example Street",
    "city": "Princeton",
    "state": "NJ",
    "zip_code": "08540",
    "year_built": 1998,
    "roof_replacement_year": 2015,
    "living_area_sqft": 1800,
    "construction_type": "frame",
}
# Declared as built in 2015. The property record says 1962.
OLDER_ON_RECORD = {
    **ANSWERS,
    "full_name": "Morgan Lee",
    "street": "9 Harbor Road",
    "city": "Newark",
    "state": "NJ",
    "zip_code": "07102",
    "year_built": 2015,
    "roof_replacement_year": 2018,
    "living_area_sqft": 1450,
    "construction_type": "masonry",
}


def _assessed(answers: dict[str, Any], real_model: Any) -> RiskAssessment:
    application = NormalizedApplication.model_validate(answers, strict=False)
    # Enrichment is run with a fake model here: this check is about scoring.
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
            assessment_year=ASSESSMENT_YEAR,
        ),
        model=real_model,
        rules=load_rules(HO3_V2_PATH),
    )

    print(real_model.last_call())
    as_declared = assessment.score_as_declared.total
    print(f"score: {assessment.score.total:g} (as declared: {as_declared:g})")
    for explanation in assessment.explanations:
        print(f"[{explanation.factor.value}] {explanation.text}")
    return assessment


@pytest.fixture(scope="module")
def matching_case(real_model):
    return _assessed(MATCHING, real_model)


@pytest.fixture(scope="module")
def adjusted_case(real_model):
    return _assessed(OLDER_ON_RECORD, real_model)


def test_real_risk_scoring_agent_explanations_are_accepted(matching_case):
    explained = [explanation.factor for explanation in matching_case.explanations]

    assert explained == list(RiskFactor)


def test_real_risk_scoring_agent_names_both_values_of_an_adjustment(adjusted_case):
    structural = adjusted_case.explanations[0].text

    assert ("2015" in structural, "1962" in structural) == (True, True)


def test_real_risk_scoring_agent_explanations_state_no_decision(
    matching_case, adjusted_case
):
    texts = [
        explanation.text.lower()
        for case in (matching_case, adjusted_case)
        for explanation in case.explanations
    ]

    assert [text for text in texts if A_DECISION.search(text)] == []
