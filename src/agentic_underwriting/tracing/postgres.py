"""A trace store that keeps step traces in PostgreSQL."""

import json

import psycopg
from psycopg import sql

from agentic_underwriting.contracts.trace import StepTrace

_COLUMNS = tuple(StepTrace.model_fields)
_JSON_COLUMNS = ("input", "output", "tool_calls")


class PostgresTraceStore:
    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def record(self, trace: StepTrace) -> None:
        values = trace.model_dump()
        for column in _JSON_COLUMNS:
            if values[column] is not None:
                values[column] = json.dumps(values[column])
        query = sql.SQL("INSERT INTO step_traces ({}) VALUES ({})").format(
            sql.SQL(", ").join(sql.Identifier(column) for column in _COLUMNS),
            sql.SQL(", ").join(sql.Placeholder() for _ in _COLUMNS),
        )
        with psycopg.connect(self._database_url) as connection:
            connection.execute(query, [values[column] for column in _COLUMNS])

    def traces(self, case_id: str) -> tuple[StepTrace, ...]:
        query = sql.SQL(
            "SELECT {} FROM step_traces WHERE case_id = %s ORDER BY trace_id"
        ).format(sql.SQL(", ").join(sql.Identifier(column) for column in _COLUMNS))
        with psycopg.connect(self._database_url) as connection:
            rows = connection.execute(query, (case_id,)).fetchall()
        return tuple(StepTrace.model_validate(dict(zip(_COLUMNS, row))) for row in rows)
