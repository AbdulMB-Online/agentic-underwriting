"""State manager: the only component that writes a case record.

Agents never touch storage. The orchestrator hands each result to a state
manager, which checks it and commits it together with an audit event. When a
stage cannot be completed, the orchestrator has the state manager mark the
case as escalated, in the same way and with its own audit event.

The checks live here, in plain functions, so every implementation applies
the same rules whatever it stores the record in.
"""

from collections.abc import Callable
from datetime import datetime
from typing import Protocol

from pydantic import BaseModel

from agentic_underwriting.contracts.application import (
    NormalizedApplication,
    RawApplication,
)
from agentic_underwriting.contracts.case import (
    AuditEvent,
    CaseRecord,
    CaseStatus,
    Detail,
    Escalation,
    Stage,
)
from agentic_underwriting.contracts.enrichment import EnrichmentResult
from agentic_underwriting.contracts.recommendation import UnderwritingRecommendation
from agentic_underwriting.contracts.risk import RiskAssessment

Clock = Callable[[], datetime]

# The audit event written when a case is created.
CREATED = "created"
# The audit event written when a case is escalated to a person.
ESCALATED = "escalated"


class StateError(Exception):
    """A case could not be read or written as asked."""


class CaseNotFoundError(StateError):
    """No case has this ID."""


class CaseExistsError(StateError):
    """A case with this ID already exists."""


class StaleVersionError(StateError):
    """The case has changed since the writer read it."""


class StageOrderError(StateError):
    """The stage is not the next one for this case."""


class WrongResultError(StateError):
    """The result is not the kind this stage produces, or is for another case."""


# For each stage: the record field that holds its result, the kind of result
# it produces, and the status the case has once it is committed.
STAGE_RESULTS: dict[Stage, tuple[str, type[BaseModel], CaseStatus]] = {
    Stage.INTAKE: ("application", NormalizedApplication, CaseStatus.INTAKE_DONE),
    Stage.ENRICHMENT: ("enrichment", EnrichmentResult, CaseStatus.ENRICHMENT_DONE),
    Stage.RISK_SCORING: ("assessment", RiskAssessment, CaseStatus.RISK_SCORING_DONE),
    Stage.RECOMMENDATION: (
        "recommendation",
        UnderwritingRecommendation,
        CaseStatus.COMPLETED,
    ),
}


class StateManager(Protocol):
    def create_case(
        self, case_id: str, raw_application: RawApplication
    ) -> CaseRecord: ...

    def get_case(self, case_id: str) -> CaseRecord: ...

    def commit_stage(
        self, case_id: str, *, expected_version: int, stage: Stage, result: BaseModel
    ) -> CaseRecord:
        """Add one stage's result to the case, with its audit event.

        Both are saved, or neither is. Raises a `StateError` when the write
        is refused, and then nothing has changed.
        """
        ...

    def escalate_case(
        self,
        case_id: str,
        *,
        expected_version: int,
        stage: Stage,
        reason: str,
        attempts: int,
    ) -> CaseRecord:
        """Mark a case as handed to a person because `stage` could not be completed.

        `stage` must be the stage the case is waiting on. The escalation and
        its audit event are saved together, or neither is. Raises a
        `StateError` when the write is refused, and then nothing has changed.
        """
        ...

    def escalated_cases(self) -> tuple[CaseRecord, ...]:
        """Every case waiting on a person, the one that has waited longest first."""
        ...

    def audit_trail(self, case_id: str) -> tuple[AuditEvent, ...]: ...


def new_case(case_id: str, raw_application: RawApplication) -> CaseRecord:
    return CaseRecord(
        case_id=case_id,
        version=1,
        status=CaseStatus.RECEIVED,
        raw_application=raw_application,
    )


def with_stage_committed(
    record: CaseRecord, *, expected_version: int, stage: Stage, result: BaseModel
) -> CaseRecord:
    """The record as it stands after one more stage. Raises if the write is refused."""
    if record.version != expected_version:
        raise StaleVersionError(
            f"case {record.case_id} is at version {record.version}, "
            f"not {expected_version}"
        )
    field, result_type, status_after = STAGE_RESULTS[stage]
    statuses = list(CaseStatus)
    if statuses.index(record.status) != statuses.index(status_after) - 1:
        raise StageOrderError(
            f"{stage.value} is not the next stage for a case that is "
            f"{record.status.value}"
        )
    if not isinstance(result, result_type):
        raise WrongResultError(
            f"{stage.value} produces a {result_type.__name__}, "
            f"not a {type(result).__name__}"
        )
    # A result that names its case must name this one.
    result_case = getattr(result, "case_id", record.case_id)
    if result_case != record.case_id:
        raise WrongResultError(f"the result is for another case ({result_case})")

    return CaseRecord.model_validate(
        {
            **{name: getattr(record, name) for name in CaseRecord.model_fields},
            "version": record.version + 1,
            "status": status_after,
            field: result,
            # The stage the case was waiting on is done, so it is no longer
            # waiting on a person. The audit trail keeps that it was.
            "escalation": None,
        }
    )


def with_escalation(
    record: CaseRecord,
    *,
    expected_version: int,
    stage: Stage,
    reason: str,
    attempts: int,
    escalated_at: datetime,
) -> CaseRecord:
    """The record as it stands once escalated. Raises if the write is refused."""
    if record.version != expected_version:
        raise StaleVersionError(
            f"case {record.case_id} is at version {record.version}, "
            f"not {expected_version}"
        )
    stages = list(Stage)
    stages_done = list(CaseStatus).index(record.status)
    if stages_done >= len(stages) or stage is not stages[stages_done]:
        raise StageOrderError(
            f"{stage.value} is not the stage a case that is "
            f"{record.status.value} is waiting on"
        )
    return CaseRecord.model_validate(
        {
            **{name: getattr(record, name) for name in CaseRecord.model_fields},
            "version": record.version + 1,
            "escalation": Escalation(
                stage=stage,
                reason=reason,
                attempts=attempts,
                escalated_at=escalated_at,
            ),
        }
    )


def audit_event(record: CaseRecord, stage: str, occurred_at: datetime) -> AuditEvent:
    """The event for the write that produced this version of the record."""
    return AuditEvent(
        case_id=record.case_id,
        stage=stage,
        case_version=record.version,
        occurred_at=occurred_at,
        detail=_summary(record, stage),
    )


def _summary(record: CaseRecord, stage: str) -> Detail:
    """What a write recorded, in a few plain values and no applicant details."""
    if stage == ESCALATED and record.escalation is not None:
        return {
            "stage": record.escalation.stage.value,
            "attempts": record.escalation.attempts,
            "reason": record.escalation.reason,
        }
    if stage == Stage.INTAKE and record.application is not None:
        return {"issues": len(record.application.issues)}
    if stage == Stage.ENRICHMENT and record.enrichment is not None:
        return {
            "gaps": len(record.enrichment.gaps),
            "discrepancies": len(record.enrichment.discrepancies),
        }
    if stage == Stage.RISK_SCORING and record.assessment is not None:
        score = record.assessment.score
        return {
            "rules_version": score.rules_version,
            "total": score.total,
            "band": None if score.band is None else score.band.value,
            "provisional": score.provisional,
        }
    if stage == Stage.RECOMMENDATION and record.recommendation is not None:
        return {
            "decision": record.recommendation.decision.value,
            "colour": record.recommendation.colour.value,
            "reasons": len(record.recommendation.reasons),
        }
    return {}
