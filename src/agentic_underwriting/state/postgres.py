"""A state manager that keeps cases in PostgreSQL.

Each stage's result is stored as a JSON document in its own column and read
back into the same typed object. A result and its audit event are written
in one transaction, so both are saved or neither is.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from pydantic import BaseModel

from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import AuditEvent, CaseRecord, Stage
from agentic_underwriting.state.manager import (
    CREATED,
    ESCALATED,
    STAGE_RESULTS,
    CaseExistsError,
    CaseNotFoundError,
    Clock,
    audit_event,
    new_case,
    with_escalation,
    with_stage_committed,
)

DATABASE_URL_SETTING = "DATABASE_URL"

_SCHEMA = Path(__file__).with_name("schema.sql")
_RESULT_COLUMNS = ("application", "enrichment", "assessment", "recommendation")
_CASE_COLUMNS = (
    "case_id",
    "version",
    "status",
    "raw_application",
    *_RESULT_COLUMNS,
    "escalation",
)


def create_tables(database_url: str) -> None:
    """Create the tables if they are not there yet."""
    with psycopg.connect(database_url) as connection:
        connection.execute(_SCHEMA.read_text(encoding="utf-8"))


class PostgresStateManager:
    def __init__(
        self, database_url: str, *, clock: Clock = lambda: datetime.now(UTC)
    ) -> None:
        self._database_url = database_url
        self._clock = clock

    def _connect(self) -> psycopg.Connection[Any]:
        # Used as a context manager: it commits on a clean exit and rolls
        # everything back if an error is raised inside it.
        return psycopg.connect(self._database_url)

    def create_case(self, case_id: str, raw_application: RawApplication) -> CaseRecord:
        record = new_case(case_id, raw_application)
        now = self._clock()
        with self._connect() as connection:
            try:
                connection.execute(
                    "INSERT INTO cases (case_id, version, status, raw_application,"
                    " created_at, updated_at) VALUES (%s, %s, %s, %s::jsonb, %s, %s)",
                    (
                        record.case_id,
                        record.version,
                        record.status.value,
                        record.raw_application.model_dump_json(),
                        now,
                        now,
                    ),
                )
            except psycopg.errors.UniqueViolation:
                raise CaseExistsError(f"case {case_id} already exists") from None
            _insert_event(connection, audit_event(record, CREATED, now))
        return record

    def get_case(self, case_id: str) -> CaseRecord:
        with self._connect() as connection:
            return _read_case(connection, case_id)

    def commit_stage(
        self, case_id: str, *, expected_version: int, stage: Stage, result: BaseModel
    ) -> CaseRecord:
        column, _, _ = STAGE_RESULTS[stage]
        now = self._clock()
        with self._connect() as connection:
            # The row is locked until this transaction ends, so no other
            # writer can change the case between the check and the write.
            current = _read_case(connection, case_id, lock=True)
            record = with_stage_committed(
                current, expected_version=expected_version, stage=stage, result=result
            )
            connection.execute(
                # Completing the stage a case was waiting on ends its
                # escalation, in the same write.
                sql.SQL(
                    "UPDATE cases SET version = %s, status = %s, {} = %s::jsonb,"
                    " escalation = NULL, updated_at = %s WHERE case_id = %s"
                ).format(sql.Identifier(column)),
                (
                    record.version,
                    record.status.value,
                    result.model_dump_json(),
                    now,
                    case_id,
                ),
            )
            _insert_event(connection, audit_event(record, stage.value, now))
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
        with self._connect() as connection:
            # The row is locked until this transaction ends, as for a stage.
            current = _read_case(connection, case_id, lock=True)
            record = with_escalation(
                current,
                expected_version=expected_version,
                stage=stage,
                reason=reason,
                attempts=attempts,
                escalated_at=now,
            )
            assert record.escalation is not None
            connection.execute(
                "UPDATE cases SET version = %s, escalation = %s::jsonb,"
                " updated_at = %s WHERE case_id = %s",
                (record.version, record.escalation.model_dump_json(), now, case_id),
            )
            _insert_event(connection, audit_event(record, ESCALATED, now))
        return record

    def escalated_cases(self) -> tuple[CaseRecord, ...]:
        # A case's last write is its escalation for as long as it is
        # escalated, so `updated_at` is when it began to wait.
        query = sql.SQL(
            "SELECT {} FROM cases WHERE escalation IS NOT NULL"
            " ORDER BY updated_at, case_id"
        ).format(sql.SQL(", ").join(sql.Identifier(column) for column in _CASE_COLUMNS))
        with self._connect() as connection:
            rows = connection.execute(query).fetchall()
        return tuple(_as_record(row) for row in rows)

    def audit_trail(self, case_id: str) -> tuple[AuditEvent, ...]:
        with self._connect() as connection:
            _read_case(connection, case_id)
            rows = connection.execute(
                "SELECT case_id, stage, case_version, occurred_at, detail"
                " FROM audit_events WHERE case_id = %s ORDER BY event_id",
                (case_id,),
            ).fetchall()
        return tuple(
            AuditEvent(
                case_id=row[0],
                stage=row[1],
                case_version=row[2],
                occurred_at=row[3],
                detail=row[4],
            )
            for row in rows
        )


def _read_case(
    connection: psycopg.Connection[Any], case_id: str, *, lock: bool = False
) -> CaseRecord:
    query = sql.SQL("SELECT {} FROM cases WHERE case_id = %s{}").format(
        sql.SQL(", ").join(sql.Identifier(column) for column in _CASE_COLUMNS),
        sql.SQL(" FOR UPDATE" if lock else ""),
    )
    row = connection.execute(query, (case_id,)).fetchone()
    if row is None:
        raise CaseNotFoundError(f"no case {case_id}")
    return _as_record(row)


def _as_record(row: tuple[Any, ...]) -> CaseRecord:
    # Read through JSON, so text for a choice or a time becomes the typed
    # value again, exactly as it was written.
    return CaseRecord.model_validate_json(json.dumps(dict(zip(_CASE_COLUMNS, row))))


def _insert_event(connection: psycopg.Connection[Any], event: AuditEvent) -> None:
    connection.execute(
        "INSERT INTO audit_events (case_id, stage, case_version, occurred_at, detail)"
        " VALUES (%s, %s, %s, %s, %s::jsonb)",
        (
            event.case_id,
            event.stage,
            event.case_version,
            event.occurred_at,
            json.dumps(event.detail),
        ),
    )


def postgres_state_manager_from_environment() -> PostgresStateManager:
    """Build the state manager from the database address in the environment."""
    database_url = os.environ.get(DATABASE_URL_SETTING)
    if not database_url:
        raise RuntimeError(f"{DATABASE_URL_SETTING} must be set. See .env.example.")
    create_tables(database_url)
    return PostgresStateManager(database_url)
