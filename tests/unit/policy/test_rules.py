from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from agentic_underwriting.policy.rules import (
    HO3_V1_PATH,
    HO3_V2_PATH,
    PolicyRules,
    load_rules,
)


def _valid_eligibility() -> dict[str, Any]:
    return {
        "supported_states": ["NJ", "NY"],
        "outcomes": {
            "unsupported_state": "refer",
            "not_owner_occupied": "deny",
            "vacant": "deny",
            "business_use": "refer",
            "known_damage": "refer",
            "missing_information": "refer",
        },
    }


def _valid_rules() -> dict[str, Any]:
    return {
        "version": "test_rules",
        "condition_scores": {"good": 0, "fair": 50, "poor": 100},
        "roof_age": {
            "bands": [
                {"up_to_years": 10, "score": 0},
                {"up_to_years": 20, "score": 40},
            ],
            "older_score": 100,
        },
        "building_age": {
            "bands": [
                {"up_to_years": 19, "score": 0},
                {"up_to_years": 49, "score": 30},
            ],
            "older_score": 100,
        },
        "known_damage_score": 100,
        "prior_claims_scores": [0, 40, 70, 100],
        "missing_roof_year_uses_year_built": True,
        "required_answers": ["full_name", "zip_code"],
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
        "eligibility": _valid_eligibility(),
        "structural_weights": {
            "roof": 35,
            "electrical": 15,
            "plumbing": 15,
            "building_age": 15,
            "known_damage": 20,
        },
    }


def _rules(**overrides: Any) -> PolicyRules:
    return PolicyRules.model_validate({**_valid_rules(), **overrides})


# ---------- PolicyRules ----------


def test_policy_rules_well_formed_rules_are_accepted():
    rules = _rules()

    assert rules.version == "test_rules"


def test_policy_rules_is_immutable():
    rules = _rules()

    with pytest.raises(ValidationError):
        setattr(rules, "version", "changed")


def test_policy_rules_condition_scores_cannot_be_changed():
    rules = _rules()

    with pytest.raises(ValidationError):
        setattr(rules.condition_scores, "good", 99)


def test_policy_rules_missing_section_raises_validation_error():
    fields = _valid_rules()
    del fields["structural_weights"]

    with pytest.raises(ValidationError):
        PolicyRules.model_validate(fields)


def test_policy_rules_unlisted_section_raises_validation_error():
    with pytest.raises(ValidationError):
        _rules(favourite_colour="blue")


@pytest.mark.parametrize(
    ("section", "value"),
    [
        ("version", "   "),
        ("condition_scores", {"good": 0, "fair": 50}),
        ("condition_scores", {"good": 0, "fair": 50, "poor": 100, "unknown": 100}),
        ("condition_scores", {"good": 0, "fair": "50", "poor": 100}),
        ("condition_scores", {"good": 0, "fair": 50.5, "poor": 100}),
        ("condition_scores", {"good": 0, "fair": 50, "poor": 101}),
        ("prior_claims_scores", []),
        ("missing_roof_year_uses_year_built", "yes"),
        ("required_answers", ["favourite_colour"]),
        ("required_answers", ["zip_code", "zip_code"]),
        (
            "roof_age",
            {
                "bands": [
                    {"up_to_years": 20, "score": 40},
                    {"up_to_years": 10, "score": 0},
                ],
                "older_score": 100,
            },
        ),
        (
            "roof_age",
            {"bands": [{"up_to_years": -1, "score": 0}], "older_score": 100},
        ),
        (
            "structural_weights",
            {
                "roof": 40,
                "electrical": 15,
                "plumbing": 15,
                "building_age": 15,
                "known_damage": 20,
            },
        ),
        ("safety_weights", {"smoke_detectors": 50, "swimming_pool": 60}),
        (
            "total_weights",
            {"structural": 50, "environmental": 30, "claims": 20, "safety": 10},
        ),
        (
            "risk_bands",
            {
                "bands": [
                    {"below": 60, "band": "moderate"},
                    {"below": 35, "band": "low"},
                ],
                "highest": "very_high",
            },
        ),
        (
            "risk_bands",
            {"bands": [{"below": 35, "band": "low"}], "highest": "extreme"},
        ),
        ("eligibility", {**_valid_eligibility(), "supported_states": []}),
        ("eligibility", {**_valid_eligibility(), "supported_states": ["nj"]}),
        (
            "eligibility",
            {
                **_valid_eligibility(),
                "outcomes": {**_valid_eligibility()["outcomes"], "vacant": "approve"},
            },
        ),
    ],
    ids=[
        "blank_version",
        "condition_without_a_score",
        "score_for_unknown_condition",
        "score_as_text",
        "fractional_score",
        "score_above_100",
        "no_claims_scores",
        "roof_year_switch_as_text",
        "unlisted_required_answer",
        "repeated_required_answer",
        "age_bands_out_of_order",
        "negative_band_age",
        "structural_weights_not_adding_up_to_100",
        "safety_weights_not_adding_up_to_100",
        "total_weights_not_adding_up_to_100",
        "risk_bands_out_of_order",
        "unlisted_risk_band",
        "no_supported_states",
        "malformed_state_code",
        "unlisted_eligibility_outcome",
    ],
)
def test_policy_rules_malformed_section_raises_validation_error(section, value):
    with pytest.raises(ValidationError):
        _rules(**{section: value})


# ---------- load_rules ----------


def _approved_ho3_v1_rules() -> dict[str, Any]:
    return {
        "version": "ho3_v1",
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
            "supported_states": [
                "CA", "CO", "FL", "IL", "LA", "NJ", "NY", "OK", "TX", "VA",
            ],
            "outcomes": {
                "unsupported_state": "refer",
                "not_owner_occupied": "refer",
                "vacant": "refer",
                "business_use": "refer",
                "known_damage": "refer",
                "missing_information": "refer",
            },
        },
        "structural_weights": {
            "roof": 35,
            "electrical": 15,
            "plumbing": 15,
            "building_age": 15,
            "known_damage": 20,
        },
    }


def test_load_rules_shipped_ho3_v1_file_holds_the_approved_rules():
    rules = load_rules(HO3_V1_PATH)

    # Sections added in later rule versions are absent from version 1.
    assert rules.model_dump(mode="json", exclude_none=True) == _approved_ho3_v1_rules()


def test_load_rules_shipped_ho3_v2_file_adds_only_the_evidence_rules_to_ho3_v1():
    v1 = load_rules(HO3_V1_PATH).model_dump(mode="json")
    expected = {
        **v1,
        "version": "ho3_v2",
        "missing_part_score": 50,
        "evidence": {
            "score_higher_risk_on_disagreement": True,
            "fill_blank_from_record": True,
        },
        "eligibility": {
            **v1["eligibility"],
            "supported_property_types": ["single_family"],
            "outcomes": {
                **v1["eligibility"]["outcomes"],
                "unsupported_property_type": "refer",
                "unverified_property_type": "refer",
                "provisional_score": "refer",
            },
        },
    }

    v2 = load_rules(HO3_V2_PATH).model_dump(mode="json")

    assert v2 == expected


PROPERTY_TYPE_OUTCOMES = {
    "unsupported_property_type": "refer",
    "unverified_property_type": "refer",
}


@pytest.mark.parametrize(
    "eligibility_changes",
    [
        {"supported_property_types": ["single_family"]},
        {"supported_property_types": [], "outcomes": PROPERTY_TYPE_OUTCOMES},
        {"outcomes": PROPERTY_TYPE_OUTCOMES},
        {
            "supported_property_types": ["single_family"],
            "outcomes": {"unsupported_property_type": "refer"},
        },
    ],
    ids=[
        "types_without_their_outcomes",
        "no_type_supported",
        "outcomes_without_any_types",
        "one_outcome_missing",
    ],
)
def test_policy_rules_incomplete_property_type_rules_raise_validation_error(
    eligibility_changes,
):
    eligibility = _valid_eligibility()
    eligibility["outcomes"] = {
        **eligibility["outcomes"],
        **eligibility_changes.get("outcomes", {}),
    }
    if "supported_property_types" in eligibility_changes:
        eligibility["supported_property_types"] = eligibility_changes[
            "supported_property_types"
        ]

    with pytest.raises(ValidationError):
        _rules(eligibility=eligibility)


@pytest.mark.parametrize(
    ("missing_part_score", "provisional_outcome"),
    [(50, None), (None, "refer")],
    ids=["score_without_its_outcome", "outcome_without_a_score"],
)
def test_policy_rules_provisional_score_without_its_referral_raises_validation_error(
    missing_part_score, provisional_outcome
):
    rules = _valid_rules()
    if missing_part_score is not None:
        rules["missing_part_score"] = missing_part_score
    if provisional_outcome is not None:
        rules["eligibility"]["outcomes"]["provisional_score"] = provisional_outcome

    with pytest.raises(ValidationError, match="must be given together"):
        PolicyRules.model_validate(rules)


def test_load_rules_empty_file_raises_validation_error(tmp_path):
    rule_file = tmp_path / "empty.yaml"
    rule_file.write_text("", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_rules(rule_file)


@pytest.mark.parametrize(
    "text",
    [
        "version: ho3_v1\nversion: ho3_v2\n",
        "condition_scores:\n  fair: 50\n  fair: 5\n",
        "roof_age:\n  bands:\n    - {up_to_years: 10, up_to_years: 20, score: 0}\n",
    ],
    ids=["top_level_key", "nested_key", "key_inside_a_band"],
)
def test_load_rules_repeated_key_raises_yaml_error(tmp_path, text):
    rule_file = tmp_path / "repeated.yaml"
    rule_file.write_text(text, encoding="utf-8")

    with pytest.raises(yaml.YAMLError):
        load_rules(rule_file)
