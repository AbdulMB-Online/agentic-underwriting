"""Risk scoring contracts: what the risk scoring agent receives and hands back.

The assessment is the policy engine's findings for one case, together with
what enrichment could not settle and a plain-language explanation of each
part of the score. Only the explanations are written by a model.
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from agentic_underwriting.contracts.application import (
    NormalizedApplication,
    Text,
    Year,
)
from agentic_underwriting.contracts.enrichment import (
    Discrepancy,
    EnrichmentResult,
    EvidenceGap,
)
from agentic_underwriting.policy.assessment import PolicyAssessment


class RiskFactor(StrEnum):
    """The four parts of the total score."""

    STRUCTURAL = "structural"
    ENVIRONMENTAL = "environmental"
    CLAIMS = "claims"
    SAFETY = "safety"


class RiskScoringInput(BaseModel):
    """One case for the risk scoring agent: its application and its evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    case_id: Text
    application: NormalizedApplication
    enrichment: EnrichmentResult
    assessment_year: Year

    @model_validator(mode="after")
    def _evidence_belongs_to_this_case(self) -> Self:
        if self.enrichment.case_id != self.case_id:
            raise ValueError(
                f"the evidence is for another case ({self.enrichment.case_id})"
            )
        return self


class FactorExplanation(BaseModel):
    """What drove one part of the score, in plain words. Written by a model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factor: RiskFactor
    text: Text


class RiskAssessment(PolicyAssessment):
    """Everything the risk scoring agent concluded for one case.

    The score, eligibility findings, completeness and adjustments come from
    the policy engine. The discrepancies and gaps are passed on from
    enrichment, so the next agent has them in one place.
    """

    case_id: Text
    discrepancies: tuple[Discrepancy, ...]
    gaps: tuple[EvidenceGap, ...]
    explanations: tuple[FactorExplanation, ...]

    @model_validator(mode="after")
    def _every_factor_is_explained_once(self) -> Self:
        explained = [explanation.factor for explanation in self.explanations]
        if explained != list(RiskFactor):
            raise ValueError(
                "there must be one explanation for each of "
                f"{', '.join(RiskFactor)}, in that order"
            )
        return self
