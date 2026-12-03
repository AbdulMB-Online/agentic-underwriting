"""Assessment: what the policy engine concludes from an application and its evidence.

Plain code, no model. The applicant's answers are never changed. Where the
rules say a record's value is scored in place of an answer, the assessment
says so in an adjustment, and it also carries the score as the applicant
declared things, so the effect of every adjustment can be seen.
"""

from collections.abc import Callable
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from agentic_underwriting.contracts.application import NormalizedApplication
from agentic_underwriting.contracts.enrichment import EnrichmentResult
from agentic_underwriting.policy.completeness import (
    CompletenessResult,
    check_completeness,
)
from agentic_underwriting.policy.eligibility import (
    EligibilityFinding,
    EligibilityResult,
    EligibilityRule,
    check_eligibility,
    check_property_type,
)
from agentic_underwriting.policy.rules import PolicyRules
from agentic_underwriting.policy.scoring import (
    RiskScore,
    ScoringAssumption,
    building_age_score,
    claims_score,
    roof_score,
    score_risk,
)


class AdjustmentReason(StrEnum):
    FILLED_BLANK = "filled_blank"
    HIGHER_RISK_THAN_DECLARED = "higher_risk_than_declared"
    ROOF_YEAR_FROM_YEAR_BUILT = "roof_year_from_year_built"
    ASSUMED_FOR_MISSING = "assumed_for_missing"


class Adjustment(BaseModel):
    """One value that was scored in place of what the applicant entered."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str
    declared: int | str | None
    scored: int | str
    source: str
    reason: AdjustmentReason


class PolicyAssessment(BaseModel):
    """The policy engine's findings for one application under one rule version.

    `score` is the score that stands. `score_as_declared` uses only the
    applicant's own answers, with the same hazard score, for comparison.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    score: RiskScore
    score_as_declared: RiskScore
    eligibility: EligibilityResult
    completeness: CompletenessResult
    adjustments: tuple[Adjustment, ...]

    @model_validator(mode="after")
    def _a_changed_score_is_explained(self) -> Self:
        if self.score != self.score_as_declared and not self.adjustments:
            raise ValueError(
                "the score differs from the score as declared, "
                "and no adjustment explains why"
            )
        return self


def assess(
    application: NormalizedApplication,
    enrichment: EnrichmentResult,
    *,
    assessment_year: int,
    rules: PolicyRules,
) -> PolicyAssessment:
    hazard = enrichment.hazard
    environmental_score = None if hazard is None else hazard.environmental_score

    adjustments = _evidence_adjustments(application, enrichment, assessment_year, rules)
    to_score = application.model_copy(
        update={change.question: change.scored for change in adjustments}
    )
    score = score_risk(
        to_score,
        environmental_score=environmental_score,
        assessment_year=assessment_year,
        rules=rules,
    )
    if ScoringAssumption.ROOF_YEAR_FROM_YEAR_BUILT in score.assumptions:
        # The blank roof year rule is reported with the other adjustments,
        # so there is one list of everything not taken at face value.
        assert to_score.year_built is not None
        adjustments.append(
            Adjustment(
                question="roof_replacement_year",
                declared=None,
                scored=to_score.year_built,
                source=rules.version,
                reason=AdjustmentReason.ROOF_YEAR_FROM_YEAR_BUILT,
            )
        )

    if score.provisional and rules.missing_part_score is not None:
        # Each part that could not be scored was given the rules' middle
        # value. A reviewer should check it before deciding.
        adjustments.extend(
            Adjustment(
                question=part,
                declared=None,
                scored=rules.missing_part_score,
                source=rules.version,
                reason=AdjustmentReason.ASSUMED_FOR_MISSING,
            )
            for part in score.unscored
        )

    findings = check_eligibility(application, rules).findings
    findings += check_property_type(enrichment.property_record, rules)
    provisional_outcome = rules.eligibility.outcomes.provisional_score
    if score.provisional and provisional_outcome is not None:
        # A score that rests on an assumed value cannot support an approval.
        findings += (
            EligibilityFinding(
                rule=EligibilityRule.PROVISIONAL_SCORE,
                outcome=provisional_outcome,
                field="score",
            ),
        )
    return PolicyAssessment(
        score=score,
        score_as_declared=score_risk(
            application,
            environmental_score=environmental_score,
            assessment_year=assessment_year,
            rules=rules,
        ),
        eligibility=EligibilityResult(rules_version=rules.version, findings=findings),
        # An answer filled from a record counts as answered.
        completeness=check_completeness(to_score, rules),
        adjustments=tuple(adjustments),
    )


def _evidence_adjustments(
    application: NormalizedApplication,
    enrichment: EnrichmentResult,
    assessment_year: int,
    rules: PolicyRules,
) -> list[Adjustment]:
    """Each answer for which the rules say a record's value is scored."""
    evidence_rules = rules.evidence
    if evidence_rules is None:
        return []

    def choose(
        question: str,
        declared: int | None,
        found: int | None,
        source: str,
        risk_of: Callable[[int], float | None],
    ) -> Adjustment | None:
        if found is None or found == declared:
            return None
        if declared is None:
            reason = AdjustmentReason.FILLED_BLANK
            applies = evidence_rules.fill_blank_from_record
        else:
            # The record is scored only when it gives the higher risk. When
            # both give the same risk, the applicant's answer stands.
            reason = AdjustmentReason.HIGHER_RISK_THAN_DECLARED
            applies = evidence_rules.score_higher_risk_on_disagreement and _higher(
                risk_of(found), risk_of(declared)
            )
        if not applies:
            return None
        return Adjustment(
            question=question,
            declared=declared,
            scored=found,
            source=source,
            reason=reason,
        )

    def year_built_risk(year: int) -> float | None:
        """What a year built adds to the structural score."""
        weights = rules.structural_weights
        building_age = building_age_score(
            year_built=year, assessment_year=assessment_year, rules=rules
        )
        if building_age is None:
            return None
        risk: float = building_age * weights.building_age
        if (
            application.roof_replacement_year is None
            and rules.missing_roof_year_uses_year_built
        ):
            # A blank roof year is taken from the year built, so an older
            # home also means an older roof.
            roof = roof_score(
                roof_replacement_year=year,
                roof_condition=application.roof_condition,
                assessment_year=assessment_year,
                rules=rules,
            )
            risk += (roof or 0) * weights.roof
        return risk

    candidates: list[Adjustment | None] = []
    record = enrichment.property_record
    if record is not None:
        candidates.append(
            choose(
                "year_built",
                application.year_built,
                record.year_built,
                record.source,
                year_built_risk,
            )
        )
    claims = enrichment.claims
    if claims is not None:
        candidates.append(
            choose(
                "prior_claims_count_5yr",
                application.prior_claims_count_5yr,
                claims.prior_claims_count_5yr,
                claims.source,
                lambda count: claims_score(count, rules),
            )
        )
    return [change for change in candidates if change is not None]


def _higher(found_risk: float | None, declared_risk: float | None) -> bool:
    if found_risk is None:
        return False
    return declared_risk is None or found_risk > declared_risk
