from collections.abc import Callable
from typing import Any

import pytest

from agentic_underwriting.policy.rules import PolicyRules


@pytest.fixture
def make_rules() -> Callable[..., PolicyRules]:
    """Build the rule set the policy tests use.

    A test passes only the sections it changes.
    """

    def _make(**section_overrides: Any) -> PolicyRules:
        sections: dict[str, Any] = {
            "version": "test_rules",
            "condition_scores": {"good": 0, "fair": 50, "poor": 100},
            "roof_age": {
                "bands": [
                    {"up_to_years": 10, "score": 0},
                    {"up_to_years": 20, "score": 40},
                    {"up_to_years": 30, "score": 70},
                ],
                "older_score": 100,
            },
            "building_age": {
                "bands": [
                    {"up_to_years": 19, "score": 0},
                    {"up_to_years": 49, "score": 30},
                    {"up_to_years": 79, "score": 60},
                ],
                "older_score": 100,
            },
            "known_damage_score": 100,
            "prior_claims_scores": [0, 40, 70, 100],
            "missing_roof_year_uses_year_built": True,
            "required_answers": [
                "full_name",
                "street",
                "city",
                "state",
                "zip_code",
                "occupancy_type",
                "business_use",
                "vacant",
                "roof_condition",
                "electrical_condition",
                "plumbing_condition",
                "known_damage",
                "requested_dwelling_coverage",
                "prior_claims_count_5yr",
                "year_built",
                "living_area_sqft",
                "construction_type",
                "roof_material",
                "heating_system",
                "smoke_detectors",
                "swimming_pool",
            ],
            "structural_weights": {
                "roof": 35,
                "electrical": 15,
                "plumbing": 15,
                "building_age": 15,
                "known_damage": 20,
            },
            "no_smoke_detectors_score": 100,
            "swimming_pool_score": 50,
            "safety_weights": {"smoke_detectors": 40, "swimming_pool": 60},
            "total_weights": {
                "structural": 40,
                "environmental": 30,
                "claims": 20,
                "safety": 10,
            },
            "risk_bands": {
                "bands": [
                    {"below": 35, "band": "low"},
                    {"below": 60, "band": "moderate"},
                    {"below": 80, "band": "high"},
                ],
                "highest": "very_high",
            },
            "eligibility": {
                "supported_states": ["NJ", "NY"],
                "outcomes": {
                    "unsupported_state": "refer",
                    "not_owner_occupied": "deny",
                    "vacant": "deny",
                    "business_use": "refer",
                    "known_damage": "refer",
                    "missing_information": "refer",
                },
            },
        }
        return PolicyRules.model_validate({**sections, **section_overrides})

    return _make


@pytest.fixture
def rules(make_rules: Callable[..., PolicyRules]) -> PolicyRules:
    return make_rules()


@pytest.fixture
def make_provisional_rules(
    make_rules: Callable[..., PolicyRules],
) -> Callable[..., PolicyRules]:
    """The test rule set, with a score for a missing part and its referral."""

    def _make(**section_overrides: Any) -> PolicyRules:
        sections = make_rules().model_dump(mode="json", exclude_none=True)
        sections["missing_part_score"] = 50
        sections["eligibility"]["outcomes"]["provisional_score"] = "refer"
        return PolicyRules.model_validate({**sections, **section_overrides})

    return _make
