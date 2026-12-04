"""Case record: the durable state of one case as it moves through the stages.

The record is the single source of truth. Each agent's result is added to it
once, in order, and nothing in it is changed afterwards.
"""

from enum import StrEnum
from typing import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, PositiveInt, model_validator

from agentic_underwriting.contracts.application import (
    NormalizedApplication,
    RawApplication,
    Text,
)
from agentic_underwriting.contracts.enrichment import EnrichmentResult
from agentic_underwriting.contracts.recommendation import UnderwritingRecommendation
from agentic_underwriting.contracts.risk import RiskAssessment


# A short summary of a write: a few plain values, never applicant details.
Detail = dict[str, str | int | float | bool | None]


class Stage(StrEnum):
    """The four stages, in the order they run."""

    INTAKE = "intake"
    ENRICHMENT = "enrichment"
    RISK_SCORING = "risk_scoring"
    RECOMMENDATION = "recommendation"


class CaseStatus(StrEnum):
    """How far a case has come. The members run in order."""

    RECEIVED = "received"
    INTAKE_DONE = "intake_done"
    ENRICHMENT_DONE = "enrichment_done"
    RISK_SCORING_DONE = "risk_scoring_done"
    COMPLETED = "completed"


class CaseRecord(BaseModel):
    """Everything known about one case.

    `version` goes up by one on every write. A writer names the version it
    read, so two writers cannot silently overwrite each other.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: Text
    version: PositiveInt
    status: CaseStatus
    raw_application: RawApplication
    application: NormalizedApplication | None = None
    enrichment: EnrichmentResult | None = None
    assessment: RiskAssessment | None = None
    recommendation: UnderwritingRecommendation | None = None

    @model_validator(mode="after")
    def _status_matches_the_results_held(self) -> Self:
        results = (
            self.application,
            self.enrichment,
            self.assessment,
            self.recommendation,
        )
        held = [result is not None for result in results]
        stages_done = list(CaseStatus).index(self.status)
        if held != [position < stages_done for position in range(len(results))]:
            raise ValueError(f"status {self.status} does not match the results held")
        return self


class AuditEvent(BaseModel):
    """One thing that happened to a case: it was created, or a stage was committed.

    `detail` is a short summary of what was recorded. It holds no applicant
    details.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: Text
    stage: Text
    case_version: PositiveInt
    occurred_at: AwareDatetime
    detail: Detail
