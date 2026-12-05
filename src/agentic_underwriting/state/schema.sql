-- The case record, its audit trail and the trace of each agent step.
-- Safe to run more than once.

CREATE TABLE IF NOT EXISTS cases (
    case_id          TEXT PRIMARY KEY,
    -- Goes up by one on every write. A writer names the version it read.
    version          INTEGER NOT NULL,
    status           TEXT NOT NULL,
    raw_application  JSONB NOT NULL,
    -- One column per stage. Each is empty until that stage is committed.
    application      JSONB,
    enrichment       JSONB,
    assessment       JSONB,
    recommendation   JSONB,
    created_at       TIMESTAMPTZ NOT NULL,
    updated_at       TIMESTAMPTZ NOT NULL
);

-- Set while a case is waiting on a person because its next stage failed:
-- the stage, the reason and the number of attempts. Added after the table
-- was first created, so it is added here to a table that may already exist.
ALTER TABLE cases
    ADD COLUMN IF NOT EXISTS escalation JSONB;

CREATE TABLE IF NOT EXISTS audit_events (
    event_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    case_id       TEXT NOT NULL REFERENCES cases (case_id),
    stage         TEXT NOT NULL,
    case_version  INTEGER NOT NULL,
    occurred_at   TIMESTAMPTZ NOT NULL,
    detail        JSONB NOT NULL,
    -- One event per version of a case.
    UNIQUE (case_id, case_version)
);

-- One row for each agent step that ran, in the order the steps ran.
CREATE TABLE IF NOT EXISTS step_traces (
    trace_id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    case_id        TEXT NOT NULL,
    agent          TEXT NOT NULL,
    started_at     TIMESTAMPTZ NOT NULL,
    duration_ms    DOUBLE PRECISION NOT NULL,
    -- JSON, not JSONB: it keeps the fields in the order they were written,
    -- which is the order a person reads them in a trace.
    input          JSON NOT NULL,
    -- A step has an output when it succeeded and an error when it failed.
    output         JSON,
    error          TEXT,
    model          TEXT,
    model_calls    INTEGER NOT NULL,
    input_tokens   INTEGER NOT NULL,
    output_tokens  INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS step_traces_by_case ON step_traces (case_id, trace_id);

-- The tool calls a step made, such as lookups. Added after the table was
-- first created, so it is added here to a table that may already exist.
ALTER TABLE step_traces
    ADD COLUMN IF NOT EXISTS tool_calls JSON NOT NULL DEFAULT '[]';

-- Which try at the step a trace is for. A failed step may be tried again.
ALTER TABLE step_traces
    ADD COLUMN IF NOT EXISTS attempt INTEGER NOT NULL DEFAULT 1;
