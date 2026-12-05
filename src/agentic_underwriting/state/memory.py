"""A state manager that keeps cases in memory. It is lost when the process ends.

Unit tests use it, so they need no database. It is for tests only: it is not
safe for use from several threads at once, and it hands out the audit events
it holds. The PostgreSQL state manager is the one that guards against both.
"""

from datetime import UTC, datetime

from pydantic import BaseModel

from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import AuditEvent, CaseRecord, Stage
from agentic_underwriting.state.manager import (
    CREATED,
    ESCALATED,
    CaseExistsError,
    CaseNotFoundError,
    Clock,
    audit_event,
    new_case,
    with_escalation,
    with_stage_committed,
)


class InMemoryStateManager:
    def __init__(self, *, clock: Clock = lambda: datetime.now(UTC)) -> None:
        self._clock = clock
        self._cases: dict[str, CaseRecord] = {}
        self._events: dict[str, list[AuditEvent]] = {}

    def create_case(self, case_id: str, raw_application: RawApplication) -> CaseRecord:
        record = new_case(case_id, raw_application)
        # The event is built before anything is stored, so a failure here
        # leaves nothing behind. The case is kept under the ID its record
        # carries, which the record has tidied.
        event = audit_event(record, CREATED, self._clock())
        if record.case_id in self._cases:
            raise CaseExistsError(f"case {record.case_id} already exists")
        self._cases[record.case_id] = record
        self._events[record.case_id] = [event]
        return record

    def get_case(self, case_id: str) -> CaseRecord:
        try:
            return self._cases[case_id]
        except KeyError:
            raise CaseNotFoundError(f"no case {case_id}") from None

    def commit_stage(
        self, case_id: str, *, expected_version: int, stage: Stage, result: BaseModel
    ) -> CaseRecord:
        record = with_stage_committed(
            self.get_case(case_id),
            expected_version=expected_version,
            stage=stage,
            result=result,
        )
        # Built before anything is stored: the result and its event are both
        # saved, or neither is.
        event = audit_event(record, stage.value, self._clock())
        self._cases[case_id] = record
        self._events[case_id].append(event)
        return record

    def escalate_case(
        self,
        case_id: str,
        *,
        expected_version: int,
        stage: Stage,
        reason: str,
        attempts: int,
    ) -> CaseRecord:
        now = self._clock()
        record = with_escalation(
            self.get_case(case_id),
            expected_version=expected_version,
            stage=stage,
            reason=reason,
            attempts=attempts,
            escalated_at=now,
        )
        # Built before anything is stored: the escalation and its event are
        # both saved, or neither is.
        event = audit_event(record, ESCALATED, now)
        self._cases[case_id] = record
        self._events[case_id].append(event)
        return record

    def escalated_cases(self) -> tuple[CaseRecord, ...]:
        waiting = [
            (record.escalation.escalated_at, record.case_id, record)
            for record in self._cases.values()
            if record.escalation is not None
        ]
        return tuple(record for _, _, record in sorted(waiting, key=lambda w: w[:2]))

    def audit_trail(self, case_id: str) -> tuple[AuditEvent, ...]:
        self.get_case(case_id)
        return tuple(self._events[case_id])
