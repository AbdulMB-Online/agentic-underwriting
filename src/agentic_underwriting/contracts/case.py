"""Case record: the durable state of one case as it moves through the stages.

The record is the single source of truth. Each agent's result is added to it
once, in order, and nothing in it is changed afterwards.

A case whose next stage could not be completed is escalated: the record says
which stage, why, and after how many attempts, and it holds no result for
that stage. Escalating a case hands it to a person. It is never a decision.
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


class Escalation(BaseModel):
    """Why a case was handed to a person before the pipeline finished it.

    `stage` is the stage that could not be completed. `reason` is the kind of
    failure, with its message when that is safe to keep. `attempts` is how
    many times the stage was tried.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: Stage
    reason: Text
    attempts: PositiveInt
    escalated_at: AwareDatetime


class CaseRecord(BaseModel):
    """Everything known about one case.

    `version` goes up by one on every write. A writer names the version it
    read, so two writers cannot silently overwrite each other.

    `escalation` is set while the case is waiting on a person because its
    next stage failed. It is cleared when that stage is completed.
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
    escalation: Escalation | None = None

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

    @model_validator(mode="after")
    def _escalated_at_the_stage_the_case_is_waiting_on(self) -> Self:
        if self.escalation is None:
            return self
        stages = list(Stage)
        stages_done = list(CaseStatus).index(self.status)
        if stages_done >= len(stages) or self.escalation.stage is not stages[stages_done]:
            raise ValueError(
                f"{self.escalation.stage.value} is not the stage a case that is "
                f"{self.status.value} is waiting on"
            )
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
