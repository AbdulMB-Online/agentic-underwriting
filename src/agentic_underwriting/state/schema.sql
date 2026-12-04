-- The case record and its audit trail. Safe to run more than once.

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
