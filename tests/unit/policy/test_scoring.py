from typing import Any

import pytest

from agentic_underwriting.contracts.application import (
    Condition,
    ConstructionType,
    HeatingSystem,
    NormalizedApplication,
    OccupancyType,
    RoofMaterial,
    TriState,
)
from agentic_underwriting.policy.rules import RiskBand, ScoringRules
from agentic_underwriting.policy.scoring import (
    RiskScore,
    building_age_score,
    claims_score,
    condition_score,
    known_damage_score,
    risk_band,
    roof_age_score,
    roof_score,
    safety_score,
    score_risk,
    smoke_detector_score,
    structural_score,
    swimming_pool_score,
    total_score,
)

ASSESSMENT_YEAR = 2026
RULES = ScoringRules.model_validate(
    {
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
        "structural_weights": {
            "roof": 35,
            "electrical": 15,
            "plumbing": 15,
            "building_age": 15,
            "known_damage": 20,
        },
    }
)


def _structural_parts(**overrides: int | None) -> dict[str, int | None]:
    parts: dict[str, int | None] = {
        "roof": 0,
        "electrical": 0,
        "plumbing": 0,
        "building_age": 0,
        "known_damage": 0,
    }
    return {**parts, **overrides}


def _safety_parts(**overrides: int | None) -> dict[str, int | None]:
    parts: dict[str, int | None] = {"smoke_detectors": 0, "swimming_pool": 0}
    return {**parts, **overrides}


def _application(**overrides: Any) -> NormalizedApplication:
    # Every answer scores 0 in ASSESSMENT_YEAR, so a test changes only what it checks.
    fields: dict[str, Any] = {
        "full_name": "Alex Sample",
        "street": "100 Example Street",
        "city": "Princeton",
        "state": "NJ",
        "zip_code": "08540",
        "occupancy_type": OccupancyType.OWNER_OCCUPIED_PRIMARY,
        "business_use": TriState.NO,
        "vacant": TriState.NO,
        "roof_replacement_year": 2020,
        "roof_condition": Condition.GOOD,
        "electrical_condition": Condition.GOOD,
        "plumbing_condition": Condition.GOOD,
        "known_damage": TriState.NO,
        "requested_dwelling_coverage": 350_000,
        "prior_claims_count_5yr": 0,
        "year_built": 2015,
        "living_area_sqft": 1800,
        "construction_type": ConstructionType.FRAME,
        "roof_material": RoofMaterial.ASPHALT_SHINGLE,
        "heating_system": HeatingSystem.CENTRAL_FURNACE,
        "smoke_detectors": TriState.YES,
        "swimming_pool": TriState.NO,
    }
    return NormalizedApplication(**{**fields, **overrides})


def _total_parts(**overrides: float | None) -> dict[str, float | None]:
    parts: dict[str, float | None] = {
        "structural": 0,
        "environmental": 0,
        "claims": 0,
        "safety": 0,
    }
    return {**parts, **overrides}


def test_condition_score_good_scores_zero():
    score = condition_score(Condition.GOOD, RULES)

    assert score == 0


def test_condition_score_fair_scores_fifty():
    score = condition_score(Condition.FAIR, RULES)

    assert score == 50


def test_condition_score_poor_scores_hundred():
    score = condition_score(Condition.POOR, RULES)

    assert score == 100


def test_condition_score_unknown_gives_no_score():
    score = condition_score(Condition.UNKNOWN, RULES)

    assert score is None


@pytest.mark.parametrize(
    ("age_years", "expected"),
    [(0, 0), (10, 0), (11, 40), (20, 40), (21, 70), (30, 70), (31, 100)],
    ids=[
        "brand_new",
        "ten_years",
        "eleven_years",
        "twenty_years",
        "twenty_one_years",
        "thirty_years",
        "thirty_one_years",
    ],
)
def test_roof_age_score_age_scores_by_band(age_years, expected):
    score = roof_age_score(age_years, RULES)

    assert score == expected


def test_roof_age_score_negative_age_gives_no_score():
    score = roof_age_score(-1, RULES)

    assert score is None


def test_roof_score_old_roof_in_good_condition_scores_by_age():
    score = roof_score(
        roof_replacement_year=2000,
        roof_condition=Condition.GOOD,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert score == 70


def test_roof_score_new_roof_in_poor_condition_scores_by_condition():
    score = roof_score(
        roof_replacement_year=2020,
        roof_condition=Condition.POOR,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert score == 100


def test_roof_score_unknown_condition_gives_no_score():
    score = roof_score(
        roof_replacement_year=2020,
        roof_condition=Condition.UNKNOWN,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert score is None


def test_roof_score_missing_roof_year_gives_no_score():
    score = roof_score(
        roof_replacement_year=None,
        roof_condition=Condition.GOOD,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert score is None


def test_roof_score_future_roof_year_gives_no_score():
    score = roof_score(
        roof_replacement_year=2030,
        roof_condition=Condition.GOOD,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert score is None


@pytest.mark.parametrize(
    ("age_years", "expected"),
    [(0, 0), (19, 0), (20, 30), (49, 30), (50, 60), (79, 60), (80, 100)],
    ids=[
        "brand_new",
        "nineteen_years",
        "twenty_years",
        "forty_nine_years",
        "fifty_years",
        "seventy_nine_years",
        "eighty_years",
    ],
)
def test_building_age_score_age_scores_by_band(age_years, expected):
    year_built = ASSESSMENT_YEAR - age_years

    score = building_age_score(
        year_built=year_built, assessment_year=ASSESSMENT_YEAR, rules=RULES
    )

    assert score == expected


def test_building_age_score_future_year_built_gives_no_score():
    score = building_age_score(
        year_built=2030, assessment_year=ASSESSMENT_YEAR, rules=RULES
    )

    assert score is None


def test_building_age_score_missing_year_built_gives_no_score():
    score = building_age_score(
        year_built=None, assessment_year=ASSESSMENT_YEAR, rules=RULES
    )

    assert score is None


def test_known_damage_score_no_damage_scores_zero():
    score = known_damage_score(TriState.NO, RULES)

    assert score == 0


def test_known_damage_score_damage_scores_hundred():
    score = known_damage_score(TriState.YES, RULES)

    assert score == 100


def test_known_damage_score_unknown_gives_no_score():
    score = known_damage_score(TriState.UNKNOWN, RULES)

    assert score is None


def test_structural_score_every_part_at_worst_scores_hundred():
    parts = _structural_parts(
        roof=100, electrical=100, plumbing=100, building_age=100, known_damage=100
    )

    score = structural_score(**parts, rules=RULES)

    assert score == 100


@pytest.mark.parametrize(
    ("part", "weight"),
    [
        ("roof", 35),
        ("electrical", 15),
        ("plumbing", 15),
        ("building_age", 15),
        ("known_damage", 20),
    ],
)
def test_structural_score_single_part_at_worst_scores_its_weight(part, weight):
    parts = _structural_parts(**{part: 100})

    score = structural_score(**parts, rules=RULES)

    assert score == weight


def test_structural_score_mixed_parts_keeps_the_decimal():
    parts = _structural_parts(roof=70, electrical=50, building_age=30)

    score = structural_score(**parts, rules=RULES)

    assert score == 36.5


@pytest.mark.parametrize(
    "part", ["roof", "electrical", "plumbing", "building_age", "known_damage"]
)
def test_structural_score_part_without_score_gives_no_score(part):
    parts = _structural_parts(**{part: None})

    score = structural_score(**parts, rules=RULES)

    assert score is None


@pytest.mark.parametrize(
    ("prior_claims_count", "expected"),
    [(0, 0), (1, 40), (2, 70), (3, 100), (4, 100)],
    ids=["no_claims", "one_claim", "two_claims", "three_claims", "four_claims"],
)
def test_claims_score_count_scores_by_number_of_claims(prior_claims_count, expected):
    score = claims_score(prior_claims_count, RULES)

    assert score == expected


def test_claims_score_missing_count_gives_no_score():
    score = claims_score(None, RULES)

    assert score is None


def test_claims_score_negative_count_gives_no_score():
    score = claims_score(-1, RULES)

    assert score is None


def test_smoke_detector_score_detectors_present_scores_zero():
    score = smoke_detector_score(TriState.YES, RULES)

    assert score == 0


def test_smoke_detector_score_no_detectors_scores_hundred():
    score = smoke_detector_score(TriState.NO, RULES)

    assert score == 100


def test_smoke_detector_score_unknown_gives_no_score():
    score = smoke_detector_score(TriState.UNKNOWN, RULES)

    assert score is None


def test_swimming_pool_score_no_pool_scores_zero():
    score = swimming_pool_score(TriState.NO, RULES)

    assert score == 0


def test_swimming_pool_score_pool_scores_fifty():
    score = swimming_pool_score(TriState.YES, RULES)

    assert score == 50


def test_swimming_pool_score_unknown_gives_no_score():
    score = swimming_pool_score(TriState.UNKNOWN, RULES)

    assert score is None


def test_safety_score_every_part_at_worst_scores_hundred():
    parts = _safety_parts(smoke_detectors=100, swimming_pool=100)

    score = safety_score(**parts, rules=RULES)

    assert score == 100


@pytest.mark.parametrize(
    ("part", "weight"), [("smoke_detectors", 40), ("swimming_pool", 60)]
)
def test_safety_score_single_part_at_worst_scores_its_weight(part, weight):
    parts = _safety_parts(**{part: 100})

    score = safety_score(**parts, rules=RULES)

    assert score == weight


def test_safety_score_no_detectors_and_a_pool_scores_seventy():
    parts = _safety_parts(smoke_detectors=100, swimming_pool=50)

    score = safety_score(**parts, rules=RULES)

    assert score == 70


@pytest.mark.parametrize("part", ["smoke_detectors", "swimming_pool"])
def test_safety_score_part_without_score_gives_no_score(part):
    parts = _safety_parts(**{part: None})

    score = safety_score(**parts, rules=RULES)

    assert score is None


def test_total_score_every_category_at_worst_scores_hundred():
    parts = _total_parts(structural=100, environmental=100, claims=100, safety=100)

    score = total_score(**parts, rules=RULES)

    assert score == 100


@pytest.mark.parametrize(
    ("category", "weight"),
    [("structural", 40), ("environmental", 30), ("claims", 20), ("safety", 10)],
)
def test_total_score_single_category_at_worst_scores_its_weight(category, weight):
    parts = _total_parts(**{category: 100})

    score = total_score(**parts, rules=RULES)

    assert score == weight


@pytest.mark.parametrize(
    "category", ["structural", "environmental", "claims", "safety"]
)
def test_total_score_category_without_score_gives_no_score(category):
    parts = _total_parts(**{category: None})

    score = total_score(**parts, rules=RULES)

    assert score is None


@pytest.mark.parametrize(
    ("total", "expected"),
    [
        (0, RiskBand.LOW),
        (34.9, RiskBand.LOW),
        (35, RiskBand.MODERATE),
        (59.9, RiskBand.MODERATE),
        (60, RiskBand.HIGH),
        (79.9, RiskBand.HIGH),
        (80, RiskBand.VERY_HIGH),
        (100, RiskBand.VERY_HIGH),
    ],
    ids=[
        "zero",
        "just_under_35",
        "exactly_35",
        "just_under_60",
        "exactly_60",
        "just_under_80",
        "exactly_80",
        "one_hundred",
    ],
)
def test_risk_band_total_falls_in_its_band(total, expected):
    band = risk_band(total, RULES)

    assert band is expected


def test_score_risk_lowest_risk_application_totals_zero():
    application = _application()

    result = score_risk(
        application,
        environmental_score=0,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert result.total == 0


def test_score_risk_mixed_application_reports_every_score():
    application = _application(
        roof_replacement_year=2000,
        electrical_condition=Condition.FAIR,
        year_built=1990,
        prior_claims_count_5yr=1,
        swimming_pool=TriState.YES,
    )

    result = score_risk(
        application,
        environmental_score=50,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert result == RiskScore(
        rules_version="test_rules",
        total=40.6,
        band=RiskBand.MODERATE,
        structural=36.5,
        environmental=50,
        claims=40,
        safety=30,
        unscored=(),
    )


@pytest.mark.parametrize(
    ("field", "value", "expected_total"),
    [
        ("roof_replacement_year", 1990, 14),
        ("roof_condition", Condition.POOR, 14),
        ("electrical_condition", Condition.POOR, 6),
        ("plumbing_condition", Condition.POOR, 6),
        ("year_built", 1900, 6),
        ("known_damage", TriState.YES, 8),
        ("prior_claims_count_5yr", 3, 20),
        ("smoke_detectors", TriState.NO, 4),
        ("swimming_pool", TriState.YES, 3),
    ],
    ids=[
        "old_roof",
        "poor_roof",
        "poor_electrical",
        "poor_plumbing",
        "old_building",
        "known_damage",
        "three_claims",
        "no_smoke_detectors",
        "swimming_pool",
    ],
)
def test_score_risk_single_risky_answer_adds_its_share_to_the_total(
    field, value, expected_total
):
    application = _application(**{field: value})

    result = score_risk(
        application,
        environmental_score=0,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert result.total == expected_total


def test_score_risk_environmental_score_adds_its_share_to_the_total():
    application = _application()

    result = score_risk(
        application,
        environmental_score=100,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert result.total == 30


@pytest.mark.parametrize(
    ("field", "value", "part"),
    [
        ("roof_replacement_year", None, "roof"),
        ("roof_condition", Condition.UNKNOWN, "roof"),
        ("electrical_condition", Condition.UNKNOWN, "electrical"),
        ("plumbing_condition", Condition.UNKNOWN, "plumbing"),
        ("year_built", None, "building_age"),
        ("known_damage", TriState.UNKNOWN, "known_damage"),
        ("prior_claims_count_5yr", None, "claims"),
        ("smoke_detectors", TriState.UNKNOWN, "smoke_detectors"),
        ("swimming_pool", TriState.UNKNOWN, "swimming_pool"),
    ],
    ids=[
        "missing_roof_year",
        "unknown_roof_condition",
        "unknown_electrical",
        "unknown_plumbing",
        "missing_year_built",
        "unknown_damage",
        "missing_claims_count",
        "unknown_smoke_detectors",
        "unknown_pool",
    ],
)
def test_score_risk_missing_fact_names_the_unscored_part(field, value, part):
    application = _application(**{field: value})

    result = score_risk(
        application,
        environmental_score=0,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert result.unscored == (part,)


def test_score_risk_several_missing_facts_names_every_unscored_part():
    application = _application(roof_replacement_year=None, prior_claims_count_5yr=None)

    result = score_risk(
        application,
        environmental_score=0,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert result.unscored == ("roof", "claims")


def test_score_risk_missing_fact_gives_no_total():
    application = _application(roof_replacement_year=None)

    result = score_risk(
        application,
        environmental_score=0,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert result.total is None


def test_score_risk_missing_fact_gives_no_band():
    application = _application(roof_replacement_year=None)

    result = score_risk(
        application,
        environmental_score=0,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert result.band is None


def test_score_risk_missing_fact_still_reports_the_scored_categories():
    application = _application(roof_replacement_year=None, prior_claims_count_5yr=1)

    result = score_risk(
        application,
        environmental_score=0,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert result.claims == 40


@pytest.mark.parametrize(
    "environmental_score", [None, -1, 101], ids=["missing", "below_0", "above_100"]
)
def test_score_risk_unusable_environmental_score_is_named_as_unscored(
    environmental_score,
):
    application = _application()

    result = score_risk(
        application,
        environmental_score=environmental_score,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assert result.unscored == ("environmental",)
