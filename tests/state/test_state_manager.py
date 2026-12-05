"""One suite for every state manager.

Each test runs against each implementation, so they cannot drift apart.
"""

import os
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from pydantic import BaseModel, ValidationError

from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import (
    AuditEvent,
    CaseRecord,
    CaseStatus,
    Escalation,
    Stage,
)
from agentic_underwriting.contracts.recommendation import UnderwritingRecommendation
from agentic_underwriting.policy.decision import Colour, Decision
from agentic_underwriting.state.manager import (
    CaseExistsError,
    CaseNotFoundError,
    StageOrderError,
    StaleVersionError,
    StateManager,
    WrongResultError,
)
from agentic_underwriting.state import postgres
from agentic_underwriting.state.memory import InMemoryStateManager
from agentic_underwriting.state.postgres import PostgresStateManager, create_tables

NOW = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
CASE_ID = "case-001"
# Why a step was given up on, as the pipeline words it.
TIMED_OUT = "ModelUnavailableError: the model service could not be reached"
RAW = RawApplication(full_name="alex sample", state="new jersey")


class _Clock:
    """A clock that tells the time it is set to, and can be told to break."""

    def __init__(self) -> None:
        self.broken = False
        self.now = NOW

    def __call__(self) -> datetime:
        if self.broken:
            raise RuntimeError("the clock is broken")
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture(
    params=["memory", pytest.param("postgres", marks=pytest.mark.integration)]
)
def manager(request, clock):
    """Each kind of state manager in turn, with a fixed clock.

    The PostgreSQL one needs a database, so it runs with the integration
    tests. It uses a database of its own and starts each test with it empty.
    """
    if request.param == "memory":
        return InMemoryStateManager(clock=clock)

    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL not set")
    create_tables(database_url)
    with psycopg.connect(database_url) as connection:
        connection.execute("TRUNCATE audit_events, cases")
    return PostgresStateManager(database_url, clock=clock)


@pytest.fixture
def results(make_application, make_enrichment, make_risk_assessment):
    """A valid result for each stage of one case, in stage order."""
    assessment = make_risk_assessment()
    return {
        Stage.INTAKE: make_application(),
        Stage.ENRICHMENT: make_enrichment(),
        Stage.RISK_SCORING: assessment,
        Stage.RECOMMENDATION: UnderwritingRecommendation(
            case_id=CASE_ID,
            rules_version="ho3_v2",
            decision=Decision.APPROVE,
            colour=Colour.GREEN,
            rule_decision=Decision.APPROVE,
            reviewer_decision=Decision.APPROVE,
            reasons=(),
            rationale="Nothing stands in the way.",
            next_actions=("Issue the quote.",),
        ),
    }


def _run(
    manager: StateManager, results: dict[Stage, BaseModel], *stages: Stage
) -> CaseRecord:
    """Create the case and commit the given stages, each on the latest version."""
    record = manager.create_case(CASE_ID, RAW)
    for stage in stages:
        record = manager.commit_stage(
            CASE_ID,
            expected_version=record.version,
            stage=stage,
            result=results[stage],
        )
    return record


# ---------- Creating and reading a case ----------


def test_state_manager_new_case_is_stored_as_received(manager):
    created = manager.create_case(CASE_ID, RAW)

    assert manager.get_case(CASE_ID) == created == CaseRecord(
        case_id=CASE_ID,
        version=1,
        status=CaseStatus.RECEIVED,
        raw_application=RAW,
    )


def test_state_manager_case_is_found_by_the_id_its_record_carries(manager):
    # The record tidies stray spaces off the ID. The case must be stored
    # under the tidied ID, the one every later step will use.
    created = manager.create_case("  case-001  ", RAW)

    assert manager.get_case(created.case_id) == created


def test_state_manager_case_id_already_in_use_raises(manager):
    manager.create_case(CASE_ID, RAW)

    with pytest.raises(CaseExistsError):
        manager.create_case(CASE_ID, RAW)


def test_state_manager_unknown_case_raises(manager):
    with pytest.raises(CaseNotFoundError):
        manager.get_case("no-such-case")


# ---------- Committing a stage ----------


def test_state_manager_every_stage_committed_reads_back_unchanged(manager, results):
    final = _run(manager, results, *Stage)

    assert manager.get_case(CASE_ID) == final == CaseRecord(
        case_id=CASE_ID,
        version=5,
        status=CaseStatus.COMPLETED,
        raw_application=RAW,
        application=results[Stage.INTAKE],
        enrichment=results[Stage.ENRICHMENT],
        assessment=results[Stage.RISK_SCORING],
        recommendation=results[Stage.RECOMMENDATION],
    )


def test_state_manager_write_from_a_stale_version_is_refused(manager, results):
    _run(manager, results, Stage.INTAKE)

    with pytest.raises(StaleVersionError):
        manager.commit_stage(
            CASE_ID,
            expected_version=1,
            stage=Stage.ENRICHMENT,
            result=results[Stage.ENRICHMENT],
        )


@pytest.mark.parametrize(
    ("done", "attempted"),
    [
        ((), Stage.ENRICHMENT),
        ((Stage.INTAKE,), Stage.INTAKE),
        ((Stage.INTAKE,), Stage.RECOMMENDATION),
    ],
    ids=["before_its_turn", "a_second_time", "skipping_ahead"],
)
def test_state_manager_stage_out_of_order_is_refused(manager, results, done, attempted):
    record = _run(manager, results, *done)

    with pytest.raises(StageOrderError):
        manager.commit_stage(
            CASE_ID,
            expected_version=record.version,
            stage=attempted,
            result=results[attempted],
        )


def test_state_manager_result_of_the_wrong_kind_is_refused(manager, results):
    record = _run(manager, results)

    with pytest.raises(WrongResultError, match="NormalizedApplication"):
        manager.commit_stage(
            CASE_ID,
            expected_version=record.version,
            stage=Stage.INTAKE,
            result=results[Stage.ENRICHMENT],
        )


def test_state_manager_result_from_another_case_is_refused(
    manager, results, make_enrichment
):
    record = _run(manager, results, Stage.INTAKE)

    with pytest.raises(WrongResultError, match="case-002"):
        manager.commit_stage(
            CASE_ID,
            expected_version=record.version,
            stage=Stage.ENRICHMENT,
            result=make_enrichment(case_id="case-002"),
        )


def test_state_manager_refused_write_leaves_the_case_and_its_trail_untouched(
    manager, results
):
    record = _run(manager, results, Stage.INTAKE)
    trail = manager.audit_trail(CASE_ID)

    with pytest.raises(StageOrderError):
        manager.commit_stage(
            CASE_ID,
            expected_version=record.version,
            stage=Stage.RISK_SCORING,
            result=results[Stage.RISK_SCORING],
        )

    assert (manager.get_case(CASE_ID), manager.audit_trail(CASE_ID)) == (record, trail)


def test_state_manager_write_that_fails_part_way_changes_nothing(
    manager, results, clock
):
    record = _run(manager, results)
    clock.broken = True

    with pytest.raises(RuntimeError, match="clock is broken"):
        manager.commit_stage(
            CASE_ID,
            expected_version=record.version,
            stage=Stage.INTAKE,
            result=results[Stage.INTAKE],
        )

    clock.broken = False
    assert (manager.get_case(CASE_ID), len(manager.audit_trail(CASE_ID))) == (record, 1)


# ---------- Escalating a case to a person ----------


def _escalate(
    manager: StateManager, record: CaseRecord, stage: Stage, attempts: int = 3
) -> CaseRecord:
    return manager.escalate_case(
        CASE_ID,
        expected_version=record.version,
        stage=stage,
        reason=TIMED_OUT,
        attempts=attempts,
    )


def test_state_manager_escalated_case_says_where_why_and_after_how_many_attempts(
    manager, results
):
    record = _run(manager, results, Stage.INTAKE)

    escalated = _escalate(manager, record, Stage.ENRICHMENT)

    # Everything the case already held is kept, and nothing is added for the
    # stage that failed.
    assert manager.get_case(CASE_ID) == escalated == CaseRecord(
        case_id=CASE_ID,
        version=3,
        status=CaseStatus.INTAKE_DONE,
        raw_application=RAW,
        application=results[Stage.INTAKE],
        escalation=Escalation(
            stage=Stage.ENRICHMENT, reason=TIMED_OUT, attempts=3, escalated_at=NOW
        ),
    )


def test_state_manager_escalation_adds_an_audit_event_that_says_why(manager, results):
    record = _run(manager, results, Stage.INTAKE)

    _escalate(manager, record, Stage.ENRICHMENT)

    assert manager.audit_trail(CASE_ID)[-1] == AuditEvent(
        case_id=CASE_ID,
        stage="escalated",
        case_version=3,
        occurred_at=NOW,
        detail={"stage": "enrichment", "attempts": 3, "reason": TIMED_OUT},
    )


def test_state_manager_escalation_from_a_stale_version_is_refused(manager, results):
    _run(manager, results, Stage.INTAKE)

    with pytest.raises(StaleVersionError):
        manager.escalate_case(
            CASE_ID,
            expected_version=1,
            stage=Stage.ENRICHMENT,
            reason=TIMED_OUT,
            attempts=3,
        )


@pytest.mark.parametrize(
    ("done", "failed"),
    [
        ((Stage.INTAKE,), Stage.INTAKE),
        ((Stage.INTAKE,), Stage.RISK_SCORING),
        (tuple(Stage), Stage.RECOMMENDATION),
    ],
    ids=["stage_already_done", "stage_not_reached", "case_already_finished"],
)
def test_state_manager_escalation_at_a_stage_that_is_not_next_is_refused(
    manager, results, done, failed
):
    # Only the stage a case is waiting on can have failed.
    record = _run(manager, results, *done)

    with pytest.raises(StageOrderError):
        _escalate(manager, record, failed)


def test_state_manager_escalation_that_fails_part_way_changes_nothing(
    manager, results, clock
):
    record = _run(manager, results, Stage.INTAKE)
    clock.broken = True

    with pytest.raises(RuntimeError, match="clock is broken"):
        _escalate(manager, record, Stage.ENRICHMENT)

    clock.broken = False
    assert (manager.get_case(CASE_ID), len(manager.audit_trail(CASE_ID))) == (record, 2)


def test_state_manager_stage_committed_after_an_escalation_clears_it(manager, results):
    # A person, or a later run, got the failed stage through. The case is no
    # longer waiting on anyone, and the trail still shows that it was.
    record = _run(manager, results, Stage.INTAKE)
    escalated = _escalate(manager, record, Stage.ENRICHMENT)

    committed = manager.commit_stage(
        CASE_ID,
        expected_version=escalated.version,
        stage=Stage.ENRICHMENT,
        result=results[Stage.ENRICHMENT],
    )

    # Read back from the store, not only from what the write returned.
    stored = manager.get_case(CASE_ID)
    assert (
        committed.escalation,
        stored.escalation,
        stored.status,
        [event.stage for event in manager.audit_trail(CASE_ID)],
    ) == (
        None,
        None,
        CaseStatus.ENRICHMENT_DONE,
        ["created", "intake", "escalated", "enrichment"],
    )


def test_state_manager_case_escalated_again_holds_the_latest_escalation(
    manager, results
):
    record = _run(manager, results, Stage.INTAKE)
    first = _escalate(manager, record, Stage.ENRICHMENT, attempts=3)

    _escalate(manager, first, Stage.ENRICHMENT, attempts=1)

    stored = manager.get_case(CASE_ID)
    assert (stored.version, stored.escalation) == (
        4,
        Escalation(
            stage=Stage.ENRICHMENT, reason=TIMED_OUT, attempts=1, escalated_at=NOW
        ),
    )


def test_state_manager_lists_the_cases_waiting_on_a_person_longest_wait_first(
    manager, clock
):
    # Three cases. The second is escalated first, the first an hour later,
    # and the third is not escalated at all.
    for case_id in ("case-001", "case-002", "case-003"):
        manager.create_case(case_id, RAW)
    for case_id, minutes_later in (("case-002", 0), ("case-001", 60)):
        clock.now = NOW + timedelta(minutes=minutes_later)
        manager.escalate_case(
            case_id,
            expected_version=1,
            stage=Stage.INTAKE,
            reason=TIMED_OUT,
            attempts=3,
        )

    waiting = manager.escalated_cases()

    assert [record.case_id for record in waiting] == ["case-002", "case-001"]


def test_state_manager_case_that_gets_past_its_failed_stage_is_no_longer_waiting(
    manager, results
):
    record = _run(manager, results)
    escalated = _escalate(manager, record, Stage.INTAKE)
    manager.commit_stage(
        CASE_ID,
        expected_version=escalated.version,
        stage=Stage.INTAKE,
        result=results[Stage.INTAKE],
    )

    assert manager.escalated_cases() == ()


# ---------- The audit trail ----------


def test_state_manager_every_write_adds_one_audit_event(manager, results):
    _run(manager, results, Stage.INTAKE, Stage.ENRICHMENT)

    assert [
        (event.stage, event.case_version, event.occurred_at)
        for event in manager.audit_trail(CASE_ID)
    ] == [("created", 1, NOW), ("intake", 2, NOW), ("enrichment", 3, NOW)]


def test_state_manager_audit_event_summarises_the_result_it_recorded(manager, results):
    _run(manager, results, *Stage)

    assert manager.audit_trail(CASE_ID)[-1] == AuditEvent(
        case_id=CASE_ID,
        stage="recommendation",
        case_version=5,
        occurred_at=NOW,
        detail={"decision": "approve", "colour": "green", "reasons": 0},
    )


# ---------- The case record itself ----------


def test_case_record_status_ahead_of_its_results_raises_validation_error():
    with pytest.raises(ValidationError, match="does not match"):
        CaseRecord(
            case_id=CASE_ID,
            version=2,
            status=CaseStatus.INTAKE_DONE,
            raw_application=RAW,
        )


def test_case_record_escalated_at_a_stage_it_is_not_waiting_on_raises_validation_error():
    with pytest.raises(ValidationError, match="not the stage"):
        CaseRecord(
            case_id=CASE_ID,
            version=2,
            status=CaseStatus.RECEIVED,
            raw_application=RAW,
            escalation=Escalation(
                stage=Stage.RISK_SCORING,
                reason=TIMED_OUT,
                attempts=3,
                escalated_at=NOW,
            ),
        )


# ---------- PostgreSQL only: one transaction ----------


@pytest.mark.integration
def test_postgres_state_manager_failed_audit_write_undoes_the_result(
    results, monkeypatch
):
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL not set")
    create_tables(database_url)
    with psycopg.connect(database_url) as connection:
        connection.execute("TRUNCATE audit_events, cases")
    manager = PostgresStateManager(database_url, clock=lambda: NOW)
    created = manager.create_case(CASE_ID, RAW)

    def audit_store_is_down(connection, event):
        raise RuntimeError("the audit event could not be written")

    monkeypatch.setattr(postgres, "_insert_event", audit_store_is_down)
    with pytest.raises(RuntimeError):
        manager.commit_stage(
            CASE_ID,
            expected_version=1,
            stage=Stage.INTAKE,
            result=results[Stage.INTAKE],
        )

    # The result was written first, then the audit write failed. The case
    # must be exactly as it was: both are saved, or neither is.
    assert manager.get_case(CASE_ID) == created


@pytest.mark.integration
def test_postgres_state_manager_failed_audit_write_undoes_the_escalation(monkeypatch):
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL not set")
    create_tables(database_url)
    with psycopg.connect(database_url) as connection:
        connection.execute("TRUNCATE audit_events, cases")
    manager = PostgresStateManager(database_url, clock=lambda: NOW)
    created = manager.create_case(CASE_ID, RAW)

    def audit_store_is_down(connection, event):
        raise RuntimeError("the audit event could not be written")

    monkeypatch.setattr(postgres, "_insert_event", audit_store_is_down)
    with pytest.raises(RuntimeError):
        manager.escalate_case(
            CASE_ID,
            expected_version=1,
            stage=Stage.INTAKE,
            reason=TIMED_OUT,
            attempts=3,
        )

    # A case must never be marked as escalated without the audit event that
    # says so, nor the other way round.
    assert manager.get_case(CASE_ID) == created

