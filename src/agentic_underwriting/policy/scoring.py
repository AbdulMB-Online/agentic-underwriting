"""Risk scoring. Same facts and same rules in, same score out."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from agentic_underwriting.contracts.application import (
    Condition,
    NormalizedApplication,
    TriState,
)
from agentic_underwriting.policy.rules import AgeBands, RiskBand, PolicyRules


class ScoringAssumption(StrEnum):
    ROOF_YEAR_FROM_YEAR_BUILT = "roof_year_from_year_built"


class RiskScore(BaseModel):
    """The scores for one application under one version of the rules.

    unscored names every part that could not be worked out. Under rules
    that give a score for a missing part, each of those parts was scored at
    that assumed value and provisional is True. Under other rules their
    scores are None, and so are the total and band, which need every part.
    assumptions names every rule that stood in for an answer the applicant
    did not give.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rules_version: str
    total: float | None
    band: RiskBand | None
    structural: float | None
    environmental: float | None
    claims: float | None
    safety: float | None
    unscored: tuple[str, ...]
    assumptions: tuple[ScoringAssumption, ...]
    provisional: bool = False


def condition_score(condition: Condition, rules: PolicyRules) -> int | None:
    scores = rules.condition_scores
    known_conditions = {
        Condition.GOOD: scores.good,
        Condition.FAIR: scores.fair,
        Condition.POOR: scores.poor,
    }
    return known_conditions.get(condition)


def _age_band_score(age_years: int, age_bands: AgeBands) -> int | None:
    if age_years < 0:
        return None
    for band in age_bands.bands:
        if age_years <= band.up_to_years:
            return band.score
    return age_bands.older_score


def roof_age_score(age_years: int, rules: PolicyRules) -> int | None:
    return _age_band_score(age_years, rules.roof_age)


def roof_score(
    *,
    roof_replacement_year: int | None,
    roof_condition: Condition,
    assessment_year: int,
    rules: PolicyRules,
) -> int | None:
    if roof_replacement_year is None:
        return None
    age_score = roof_age_score(assessment_year - roof_replacement_year, rules)
    roof_condition_score = condition_score(roof_condition, rules)
    if age_score is None or roof_condition_score is None:
        return None
    return max(age_score, roof_condition_score)


def building_age_score(
    *, year_built: int | None, assessment_year: int, rules: PolicyRules
) -> int | None:
    if year_built is None:
        return None
    return _age_band_score(assessment_year - year_built, rules.building_age)


def _yes_no_score(answer: TriState, *, yes: int, no: int) -> int | None:
    if answer is TriState.YES:
        return yes
    if answer is TriState.NO:
        return no
    return None


def known_damage_score(known_damage: TriState, rules: PolicyRules) -> int | None:
    return _yes_no_score(known_damage, yes=rules.known_damage_score, no=0)


def smoke_detector_score(smoke_detectors: TriState, rules: PolicyRules) -> int | None:
    return _yes_no_score(smoke_detectors, yes=0, no=rules.no_smoke_detectors_score)


def swimming_pool_score(swimming_pool: TriState, rules: PolicyRules) -> int | None:
    return _yes_no_score(swimming_pool, yes=rules.swimming_pool_score, no=0)


def claims_score(prior_claims_count: int | None, rules: PolicyRules) -> int | None:
    if prior_claims_count is None or prior_claims_count < 0:
        return None
    scores = rules.prior_claims_scores
    return scores[min(prior_claims_count, len(scores) - 1)]


def _weighted_mix(*weighted_parts: tuple[float | None, int]) -> float | None:
    """Mix (score, percent weight) pairs. One missing score means no result."""
    weighted_sum: float = 0
    for score, weight in weighted_parts:
        if score is None:
            return None
        weighted_sum += score * weight
    return weighted_sum / 100


def structural_score(
    *,
    roof: float | None,
    electrical: float | None,
    plumbing: float | None,
    building_age: float | None,
    known_damage: float | None,
    rules: PolicyRules,
) -> float | None:
    weights = rules.structural_weights
    return _weighted_mix(
        (roof, weights.roof),
        (electrical, weights.electrical),
        (plumbing, weights.plumbing),
        (building_age, weights.building_age),
        (known_damage, weights.known_damage),
    )


def safety_score(
    *,
    smoke_detectors: float | None,
    swimming_pool: float | None,
    rules: PolicyRules,
) -> float | None:
    weights = rules.safety_weights
    return _weighted_mix(
        (smoke_detectors, weights.smoke_detectors),
        (swimming_pool, weights.swimming_pool),
    )


def total_score(
    *,
    structural: float | None,
    environmental: float | None,
    claims: float | None,
    safety: float | None,
    rules: PolicyRules,
) -> float | None:
    weights = rules.total_weights
    return _weighted_mix(
        (structural, weights.structural),
        (environmental, weights.environmental),
        (claims, weights.claims),
        (safety, weights.safety),
    )


def risk_band(total: float, rules: PolicyRules) -> RiskBand:
    for limit in rules.risk_bands.bands:
        if total < limit.below:
            return limit.band
    return rules.risk_bands.highest


def score_risk(
    application: NormalizedApplication,
    *,
    environmental_score: float | None,
    assessment_year: int,
    rules: PolicyRules,
) -> RiskScore:
    assumptions: list[ScoringAssumption] = []
    roof_year = application.roof_replacement_year
    year_built = application.year_built
    if (
        roof_year is None
        and year_built is not None
        and rules.missing_roof_year_uses_year_built
    ):
        roof_year = year_built
        assumptions.append(ScoringAssumption.ROOF_YEAR_FROM_YEAR_BUILT)

    roof = roof_score(
        roof_replacement_year=roof_year,
        roof_condition=application.roof_condition,
        assessment_year=assessment_year,
        rules=rules,
    )
    electrical = condition_score(application.electrical_condition, rules)
    plumbing = condition_score(application.plumbing_condition, rules)
    building_age = building_age_score(
        year_built=application.year_built,
        assessment_year=assessment_year,
        rules=rules,
    )
    known_damage = known_damage_score(application.known_damage, rules)
    environmental = (
        environmental_score
        if environmental_score is not None and 0 <= environmental_score <= 100
        else None
    )
    claims = claims_score(application.prior_claims_count_5yr, rules)
    smoke_detectors = smoke_detector_score(application.smoke_detectors, rules)
    swimming_pool = swimming_pool_score(application.swimming_pool, rules)

    parts: dict[str, float | None] = {
        "roof": roof,
        "electrical": electrical,
        "plumbing": plumbing,
        "building_age": building_age,
        "known_damage": known_damage,
        "environmental": environmental,
        "claims": claims,
        "smoke_detectors": smoke_detectors,
        "swimming_pool": swimming_pool,
    }
    unscored = tuple(name for name, score in parts.items() if score is None)
    # Under rules that say so, a part that could not be scored takes a stated
    # middle value. The score is then provisional, and unscored still names
    # every part that was assumed.
    assumed = rules.missing_part_score
    provisional = bool(unscored) and assumed is not None
    if provisional:
        parts = {
            name: assumed if score is None else score for name, score in parts.items()
        }

    structural = structural_score(
        roof=parts["roof"],
        electrical=parts["electrical"],
        plumbing=parts["plumbing"],
        building_age=parts["building_age"],
        known_damage=parts["known_damage"],
        rules=rules,
    )
    safety = safety_score(
        smoke_detectors=parts["smoke_detectors"],
        swimming_pool=parts["swimming_pool"],
        rules=rules,
    )
    total = total_score(
        structural=structural,
        environmental=parts["environmental"],
        claims=parts["claims"],
        safety=safety,
        rules=rules,
    )
    return RiskScore(
        rules_version=rules.version,
        total=total,
        band=None if total is None else risk_band(total, rules),
        structural=structural,
        environmental=parts["environmental"],
        claims=parts["claims"],
        safety=safety,
        unscored=unscored,
        assumptions=tuple(assumptions),
        provisional=provisional,
    )
