"""Risk scoring. Same facts and same rules in, same score out."""

from agentic_underwriting.contracts.application import Condition, TriState
from agentic_underwriting.policy.rules import AgeBands, ScoringRules


def condition_score(condition: Condition, rules: ScoringRules) -> int | None:
    return rules.condition_scores.get(condition)


def _age_band_score(age_years: int, age_bands: AgeBands) -> int | None:
    if age_years < 0:
        return None
    for band in age_bands.bands:
        if age_years <= band.up_to_years:
            return band.score
    return age_bands.older_score


def roof_age_score(age_years: int, rules: ScoringRules) -> int | None:
    return _age_band_score(age_years, rules.roof_age)


def roof_score(
    *,
    roof_replacement_year: int | None,
    roof_condition: Condition,
    assessment_year: int,
    rules: ScoringRules,
) -> int | None:
    if roof_replacement_year is None:
        return None
    age_score = roof_age_score(assessment_year - roof_replacement_year, rules)
    roof_condition_score = condition_score(roof_condition, rules)
    if age_score is None or roof_condition_score is None:
        return None
    return max(age_score, roof_condition_score)


def building_age_score(
    *, year_built: int | None, assessment_year: int, rules: ScoringRules
) -> int | None:
    if year_built is None:
        return None
    return _age_band_score(assessment_year - year_built, rules.building_age)


def known_damage_score(known_damage: TriState, rules: ScoringRules) -> int | None:
    if known_damage is TriState.YES:
        return rules.known_damage_score
    if known_damage is TriState.NO:
        return 0
    return None


def smoke_detector_score(smoke_detectors: TriState, rules: ScoringRules) -> int | None:
    if smoke_detectors is TriState.YES:
        return 0
    if smoke_detectors is TriState.NO:
        return rules.no_smoke_detectors_score
    return None


def swimming_pool_score(swimming_pool: TriState, rules: ScoringRules) -> int | None:
    if swimming_pool is TriState.YES:
        return rules.swimming_pool_score
    if swimming_pool is TriState.NO:
        return 0
    return None


def claims_score(prior_claims_count: int | None, rules: ScoringRules) -> int | None:
    if prior_claims_count is None or prior_claims_count < 0:
        return None
    scores = rules.prior_claims_scores
    return scores[min(prior_claims_count, len(scores) - 1)]


def structural_score(
    *,
    roof: int | None,
    electrical: int | None,
    plumbing: int | None,
    building_age: int | None,
    known_damage: int | None,
    rules: ScoringRules,
) -> float | None:
    weights = rules.structural_weights
    weighted_parts = (
        (roof, weights.roof),
        (electrical, weights.electrical),
        (plumbing, weights.plumbing),
        (building_age, weights.building_age),
        (known_damage, weights.known_damage),
    )
    weighted_sum = 0
    for score, weight in weighted_parts:
        if score is None:
            return None
        weighted_sum += score * weight
    return weighted_sum / 100


def safety_score(
    *,
    smoke_detectors: int | None,
    swimming_pool: int | None,
    rules: ScoringRules,
) -> float | None:
    weights = rules.safety_weights
    weighted_parts = (
        (smoke_detectors, weights.smoke_detectors),
        (swimming_pool, weights.swimming_pool),
    )
    weighted_sum = 0
    for score, weight in weighted_parts:
        if score is None:
            return None
        weighted_sum += score * weight
    return weighted_sum / 100
