"""The command line, run in memory: no database, no model service, no waiting.

The stores and the model the command would build from the environment are
replaced by in-memory ones. Everything else is the real command.
"""

from datetime import UTC, datetime

import psycopg
import pytest

from agentic_underwriting import cli
from agentic_underwriting.agents.recommendation import RecommendationDraft
from agentic_underwriting.agents.risk_scoring import RiskExplanationDraft
from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import Stage
from agentic_underwriting.contracts.risk import RiskFactor
from agentic_underwriting.model.fake import FakeModel
from agentic_underwriting.state.memory import InMemoryStateManager
from agentic_underwriting.tracing.tracer import InMemoryTraceStore

CASE_ID = "case-001"
NOW = datetime(2026, 12, 5, 9, 0, tzinfo=UTC)

# The command's own builders, kept before the tests below replace them.
OPEN_REAL_STORES = cli._open_stores
BUILD_REAL_MODEL = cli._real_model

EXPLANATIONS = RiskExplanationDraft.model_validate(
    {
        "explanations": [
            {"factor": factor, "text": f"About the {factor.value} score."}
            for factor in RiskFactor
        ]
    }
)
RECOMMENDATION = RecommendationDraft.model_validate(
    {
        "decision": "approve",
        "rationale": "Nothing in the case calls for a closer look.",
        "next_actions": [],
    }
)


@pytest.fixture
def state(make_application, make_enrichment):
    """A case that has finished intake and enrichment. Risk scoring runs next."""
    manager = InMemoryStateManager(clock=lambda: NOW)
    record = manager.create_case(CASE_ID, RawApplication(full_name="Alex Sample"))
    record = manager.commit_stage(
        CASE_ID,
        expected_version=record.version,
        stage=Stage.INTAKE,
        result=make_application(),
    )
    manager.commit_stage(
        CASE_ID,
        expected_version=record.version,
        stage=Stage.ENRICHMENT,
        result=make_enrichment(),
    )
    return manager


@pytest.fixture
def waits():
    """The seconds the command asked to wait between attempts. Nothing sleeps."""
    return []


@pytest.fixture(autouse=True)
def in_memory(monkeypatch, state, waits):
    """Hand the command in-memory stores and a model that answers at once."""
    traces = InMemoryTraceStore()
    monkeypatch.setattr(cli, "_open_stores", lambda: (state, traces))
    monkeypatch.setattr(
        cli, "_real_model", lambda: FakeModel(EXPLANATIONS, RECOMMENDATION)
    )
    monkeypatch.setattr(cli, "_wait", waits.append)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PHOENIX_COLLECTOR_ENDPOINT", raising=False)
    monkeypatch.delenv("MOCK_SERVICES_URL", raising=False)


def _printed(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """What the command printed, line by line, without the time of day.

    A line of progress starts with the time, then two spaces.
    """
    output = capsys.readouterr()
    lines = (output.out + output.err).splitlines()
    return [
        line[10:] if line[2:3] == ":" and line[8:10] == "  " else line
        for line in lines
    ]


# ---------- A simulated failure that never passes ----------


def test_cli_failure_that_never_passes_is_retried_then_escalated_and_exits_cleanly(
    capsys,
):
    exit_code = cli.main(
        ["resume", CASE_ID, "--simulate-failure", "risk_scoring:always"]
    )

    failed = (
        "failed: ModelUnavailableError: the model service could not be reached "
        "(simulated timeout)."
    )
    assert (exit_code, _printed(capsys)[:11]) == (
        0,
        [
            "Simulating a failure: every model call of risk_scoring will time out.",
            "",
            f"case case-001: risk_scoring attempt 1 of 3 {failed} "
            "Trying again in 1 second.",
            f"case case-001: risk_scoring attempt 2 of 3 {failed} "
            "Trying again in 2 seconds.",
            f"case case-001: risk_scoring attempt 3 of 3 {failed} "
            "Escalating the case to human review.",
            "",
            "Case case-001   status: enrichment_done",
            "ESCALATED TO HUMAN REVIEW",
            "  failed stage:  risk_scoring",
            "  attempts:      3",
            "  reason:        ModelUnavailableError: the model service could not be "
            "reached (simulated timeout)",
        ],
    )


def test_cli_escalated_case_says_no_recommendation_was_produced_and_how_to_retry(
    capsys,
):
    cli.main(["resume", CASE_ID, "--simulate-failure", "risk_scoring:always"])

    printed = _printed(capsys)
    assert (
        "  No recommendation was produced for this case." in printed,
        "  To try the failed stage again: "
        "python -m agentic_underwriting.cli resume case-001" in printed,
        [line for line in printed if line.startswith("Decision:")],
    ) == (True, True, [])


def test_cli_waits_between_the_attempts_of_a_failing_step(waits):
    cli.main(["resume", CASE_ID, "--simulate-failure", "risk_scoring:always"])

    assert waits == [1.0, 2.0]


# ---------- A simulated failure that passes ----------


@pytest.mark.parametrize(
    ("times", "which_calls", "passed_on"),
    [("2", "the first 2 model calls", 3), ("1", "the first model call", 2)],
    ids=["two_failures", "one_failure"],
)
def test_cli_failure_that_passes_on_a_retry_ends_in_a_decision(
    capsys, times, which_calls, passed_on
):
    exit_code = cli.main(
        ["resume", CASE_ID, "--simulate-failure", f"risk_scoring:{times}"]
    )

    printed = _printed(capsys)
    succeeded = f"case case-001: risk_scoring succeeded on attempt {passed_on} of 3."
    assert (
        exit_code,
        printed[0],
        succeeded in printed,
        "Decision: APPROVE (green)" in printed,
        "ESCALATED TO HUMAN REVIEW" in printed,
    ) == (
        0,
        f"Simulating a failure: {which_calls} of risk_scoring will time out.",
        True,
        True,
        False,
    )


def test_cli_new_case_whose_first_step_fails_is_created_then_escalated(
    capsys, tmp_path
):
    document = tmp_path / "application.txt"
    document.write_text("Applicant: Alex Sample")

    exit_code = cli.main(
        [
            "run",
            str(document),
            "--case-id",
            "case-002",
            "--simulate-failure",
            "intake:always",
        ]
    )

    printed = _printed(capsys)
    assert (exit_code, printed[6:9]) == (
        0,
        [
            "Case case-002   status: received",
            "ESCALATED TO HUMAN REVIEW",
            "  failed stage:  intake",
        ],
    )


def test_cli_with_a_fallback_model_finishes_a_case_the_first_model_cannot(
    capsys, monkeypatch
):
    # The first model never gets to answer for risk scoring, so the one reply
    # it holds is for the recommendation that follows.
    monkeypatch.setattr(cli, "_real_model", lambda: FakeModel(RECOMMENDATION))
    second = FakeModel(EXPLANATIONS, model="second-model")
    monkeypatch.setattr(cli, "_fallback_model", lambda: second)

    cli.main(["resume", CASE_ID, "--simulate-failure", "risk_scoring:always"])

    printed = _printed(capsys)
    assert (
        "case case-001: risk_scoring succeeded on attempt 4, with the fallback model."
        in printed,
        "Decision: APPROVE (green)" in printed,
        "ESCALATED TO HUMAN REVIEW" in printed,
    ) == (True, True, False)


def test_cli_has_no_fallback_model_without_its_key():
    assert cli._fallback_model() is None


# ---------- Coming back to a case ----------


def test_cli_trace_of_an_escalated_case_still_says_it_is_escalated(capsys):
    cli.main(["resume", CASE_ID, "--simulate-failure", "risk_scoring:always"])
    capsys.readouterr()

    cli.main(["trace", CASE_ID])

    assert _printed(capsys)[:2] == [
        "Case case-001   status: enrichment_done",
        "ESCALATED TO HUMAN REVIEW",
    ]


def test_cli_resuming_an_escalated_case_without_the_failure_finishes_it(capsys):
    cli.main(["resume", CASE_ID, "--simulate-failure", "risk_scoring:always"])
    capsys.readouterr()

    cli.main(["resume", CASE_ID])

    printed = _printed(capsys)
    assert (
        "Case case-001   status: completed" in printed,
        "Decision: APPROVE (green)" in printed,
        "ESCALATED TO HUMAN REVIEW" in printed,
    ) == (True, True, False)


# ---------- The cases waiting on a person ----------


def test_cli_escalated_lists_each_case_waiting_on_a_person_and_why(capsys):
    cli.main(["resume", CASE_ID, "--simulate-failure", "risk_scoring:always"])
    capsys.readouterr()

    exit_code = cli.main(["escalated"])

    printed = [" ".join(line.split()) for line in _printed(capsys)]
    assert (exit_code, printed) == (
        0,
        [
            "Cases waiting on a person: 1",
            "case failed stage attempts since reason",
            "case-001 risk_scoring 3 2026-12-05 09:00 UTC ModelUnavailableError: "
            "the model service could not be reached (simulated timeout)",
        ],
    )


def test_cli_escalated_says_so_when_no_case_is_waiting(capsys):
    cli.main(["escalated"])

    assert _printed(capsys) == ["No case is waiting on a person."]


def test_cli_report_prints_what_a_finished_case_cost(capsys):
    cli.main(["resume", CASE_ID])
    capsys.readouterr()

    exit_code = cli.main(["report", CASE_ID])

    printed = [" ".join(line.split()) for line in _printed(capsys)]
    assert (exit_code, "Per case" in printed, printed[-1][:19]) == (
        0,
        True,
        "One case at a time,",
    )


# ---------- Asking for a simulated failure ----------


@pytest.mark.parametrize(
    ("asked", "meaning"),
    [
        ("risk_scoring:2", (Stage.RISK_SCORING, 2)),
        ("intake:always", (Stage.INTAKE, None)),
    ],
)
def test_cli_simulated_failure_names_a_stage_and_how_often_it_fails(asked, meaning):
    assert cli.parse_simulated_failure(asked) == meaning


@pytest.mark.parametrize(
    "asked",
    ["risk_scoring", "underwriting:2", "risk_scoring:0", "risk_scoring:-1", "intake:x"],
    ids=["no_count", "unknown_stage", "zero", "negative", "not_a_number"],
)
def test_cli_simulated_failure_that_makes_no_sense_is_turned_down_before_anything_runs(
    asked, state
):
    with pytest.raises(SystemExit):
        cli.main(["resume", CASE_ID, "--simulate-failure", asked])

    assert state.get_case(CASE_ID).escalation is None


# ---------- What cannot be done ends with one line, not a traceback ----------


def _database_is_down():
    raise psycopg.OperationalError("connection refused")


def _bug():
    raise ZeroDivisionError("while reading 100 Example Street")


@pytest.mark.parametrize(
    ("builder", "real", "setting"),
    [
        ("_open_stores", OPEN_REAL_STORES, "DATABASE_URL"),
        ("_real_model", BUILD_REAL_MODEL, "ANTHROPIC_API_KEY"),
    ],
    ids=["no_database_address", "no_key"],
)
def test_cli_missing_setting_is_reported_in_one_line_and_nothing_is_run(
    capsys, monkeypatch, state, builder, real, setting
):
    monkeypatch.setattr(cli, builder, real)
    monkeypatch.delenv(setting, raising=False)

    exit_code = cli.main(["resume", CASE_ID])

    printed = _printed(capsys)
    assert (
        exit_code,
        len(printed),
        printed[0].startswith(f"error: {setting}"),
        state.get_case(CASE_ID).escalation,
    ) == (1, 1, True, None)


def test_cli_unknown_case_is_reported_in_one_line(capsys):
    exit_code = cli.main(["trace", "no-such-case"])

    assert (exit_code, _printed(capsys)) == (1, ["error: no case no-such-case"])


def test_cli_case_id_already_in_use_is_reported_in_one_line(capsys, tmp_path):
    document = tmp_path / "application.txt"
    document.write_text("Applicant: Alex Sample")

    exit_code = cli.main(["run", str(document), "--case-id", CASE_ID])

    assert (exit_code, _printed(capsys)) == (1, ["error: case case-001 already exists"])


def test_cli_document_that_is_not_there_is_reported_in_one_line(capsys, tmp_path):
    missing = tmp_path / "nowhere.txt"

    exit_code = cli.main(["run", str(missing)])

    assert (exit_code, _printed(capsys)) == (
        1,
        [f"error: the document could not be read: {missing}"],
    )


def test_cli_document_that_cannot_be_used_is_reported_in_one_line(capsys, tmp_path):
    picture = tmp_path / "application.png"
    picture.write_bytes(b"not a document")

    exit_code = cli.main(["run", str(picture)])

    printed = _printed(capsys)
    assert (
        exit_code,
        len(printed),
        printed[0].startswith("error: the document cannot be used: "),
    ) == (1, 1, True)


def test_cli_database_that_cannot_be_reached_is_reported_in_one_line(
    capsys, monkeypatch
):
    monkeypatch.setattr(cli, "_open_stores", _database_is_down)

    exit_code = cli.main(["trace", CASE_ID])

    assert (exit_code, _printed(capsys)) == (
        1,
        [
            "error: the database could not be reached. "
            "Start it with: docker compose up -d"
        ],
    )


def test_cli_unexpected_failure_is_one_line_that_names_its_kind_only(
    capsys, monkeypatch
):
    monkeypatch.setattr(cli, "_open_stores", _bug)

    exit_code = cli.main(["trace", CASE_ID])

    assert (exit_code, _printed(capsys)) == (
        1,
        [
            "error: unexpected failure (ZeroDivisionError). "
            "Run again with --debug to see where it happened."
        ],
    )


def _interrupted():
    raise KeyboardInterrupt


def test_cli_stopped_from_the_keyboard_ends_in_one_line_that_says_what_to_do(
    capsys, monkeypatch
):
    monkeypatch.setattr(cli, "_real_model", _interrupted)

    exit_code = cli.main(["resume", CASE_ID])

    assert (exit_code, _printed(capsys)) == (
        130,
        [
            "stopped. Every stage that had finished is saved. "
            "To carry on: python -m agentic_underwriting.cli resume CASE_ID"
        ],
    )


def test_cli_asked_to_debug_lets_an_unexpected_failure_through(monkeypatch):
    monkeypatch.setattr(cli, "_open_stores", _bug)

    with pytest.raises(ZeroDivisionError):
        cli.main(["--debug", "trace", CASE_ID])
