"""Command line: run an application through the pipeline and print its trace.

    python -m agentic_underwriting.cli run playground/samples/application.txt
    python -m agentic_underwriting.cli resume CASE_ID
    python -m agentic_underwriting.cli trace CASE_ID
    python -m agentic_underwriting.cli report CASE_ID [CASE_ID ...]
    python -m agentic_underwriting.cli escalated

`run` and `resume` call the real model, which costs money. The others only
read what is stored. All of them need the settings in `.env.example`. When
the Phoenix address is set, `run` and `resume` also send their spans there.

A step that fails is retried and, if it keeps failing, its case is escalated
to a person. Each failed attempt and the escalation are printed as they
happen. To see that without waiting for a real outage, make one agent's
model calls time out on purpose:

    ... cli run application.txt --simulate-failure risk_scoring:2
    ... cli run application.txt --simulate-failure risk_scoring:always

The command ends with status 0 when the case was handled, whether it was
decided or escalated, with status 1 when it could not be run at all, and
with status 130 when it was stopped from the keyboard. It does not end with
a traceback unless `--debug` asks for one.
"""

import argparse
import logging
import os
import sys
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import CaseRecord, Stage
from agentic_underwriting.documents.reader import (
    DocumentRejectedError,
    read_document,
)
from agentic_underwriting.enrichment.http_lookups import (
    SERVICES_URL_SETTING,
    mock_service_lookups_from_environment,
)
from agentic_underwriting.enrichment.lookups import Lookups
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    load_mock_data,
    mock_lookups,
)
from agentic_underwriting.model.anthropic_adapter import (
    anthropic_model_from_environment,
)
from agentic_underwriting.model.faults import TimingOutModel
from agentic_underwriting.model.interface import Model
from agentic_underwriting.model.openai_adapter import (
    API_KEY_SETTING as FALLBACK_KEY_SETTING,
)
from agentic_underwriting.model.openai_adapter import openai_model_from_environment
from agentic_underwriting.pipeline import Pipeline
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules
from agentic_underwriting.state.manager import StateError, StateManager
from agentic_underwriting.state.postgres import (
    DATABASE_URL_SETTING,
    postgres_state_manager_from_environment,
)
from agentic_underwriting.tracing.cost import PRICES, PRICES_CHECKED_ON, case_usage
from agentic_underwriting.tracing.phoenix import send_spans_to_phoenix_from_environment
from agentic_underwriting.tracing.postgres import PostgresTraceStore
from agentic_underwriting.tracing.report import format_cost_report, format_trace
from agentic_underwriting.tracing.tracer import TraceStore

_PACKAGE = "agentic_underwriting"
_COMMAND = "python -m agentic_underwriting.cli"

# A failure to simulate: the stage whose model calls time out, and how many
# of them do. None means every one.
SimulatedFailure = tuple[Stage, int | None]


class _CannotRun(Exception):
    """The command cannot do what was asked. The message says why, in one line."""


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command. Returns its exit status and never ends in a traceback."""
    options = _parser().parse_args(arguments)
    progress = _Progress()
    package_log = logging.getLogger(_PACKAGE)
    level_before = package_log.level
    package_log.addHandler(progress)
    package_log.setLevel(logging.INFO)
    try:
        return _handle(options, progress)
    except (_CannotRun, StateError) as error:
        return _could_not_run(str(error))
    except psycopg.OperationalError:
        return _could_not_run(
            "the database could not be reached. Start it with: docker compose up -d"
        )
    except KeyboardInterrupt:
        # Stopped by hand, for example during a long wait for the model.
        print(
            "stopped. Every stage that had finished is saved. "
            f"To carry on: {_COMMAND} resume CASE_ID",
            file=sys.stderr,
        )
        return 130
    except Exception as error:
        if options.debug:
            raise
        # Only its kind is shown: its message was written elsewhere and can
        # quote an applicant's details.
        return _could_not_run(
            f"unexpected failure ({type(error).__name__}). "
            "Run again with --debug to see where it happened."
        )
    finally:
        package_log.removeHandler(progress)
        package_log.setLevel(level_before)


def _handle(options: argparse.Namespace, progress: "_Progress") -> int:
    state_manager, trace_store = _open_stores()

    if options.command == "report":
        print(_cost_report(options.case_ids, state_manager, trace_store))
        return 0
    if options.command == "escalated":
        print(_review_queue(state_manager.escalated_cases()))
        return 0

    # The time makes a default ID easy to find. The random ending keeps two
    # runs started in the same second apart.
    case_id: str = options.case_id or (
        f"case-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    )
    phoenix: str | None = None
    if options.command in ("run", "resume"):
        # The document is read before anything is created or paid for.
        text = _document_text(options.document) if options.command == "run" else None
        model = _real_model()
        phoenix = send_spans_to_phoenix_from_environment()

        model_for: dict[Stage, Model] = {}
        simulated: SimulatedFailure | None = options.simulate_failure
        if simulated is not None:
            stage, failures = simulated
            model_for[stage] = TimingOutModel(model, failures=failures)
            print(_announcement(stage, failures))
            print()

        pipeline = Pipeline(
            state_manager=state_manager,
            trace_store=trace_store,
            model=model,
            lookups=_lookups(),
            rules=load_rules(HO3_V2_PATH),
            sleep=_wait,
            model_for=model_for,
            fallback_model=_fallback_model(),
        )
        if text is not None:
            pipeline.submit(case_id, RawApplication(document_text=text))
        else:
            pipeline.resume(case_id)
        if progress.lines_shown:
            print()

    print(describe_case(state_manager.get_case(case_id)))
    print()
    print(format_trace(trace_store.traces(case_id), full=options.full))
    if phoenix is not None:
        print(f"\nThis run can also be browsed in Phoenix. It was sent to {phoenix}")
    return 0


def describe_case(record: CaseRecord) -> str:
    """Where a case stands: its status, and its decision or its escalation.

    An escalated case has no decision, and this says so in as many words: a
    reader must never take the absence of a decision for an approval.
    """
    lines = [f"Case {record.case_id}   status: {record.status.value}"]
    if record.recommendation is not None:
        decision = record.recommendation.decision.value.upper()
        lines.append(f"Decision: {decision} ({record.recommendation.colour.value})")
    if record.escalation is not None:
        escalation = record.escalation
        lines += [
            "ESCALATED TO HUMAN REVIEW",
            f"  failed stage:  {escalation.stage.value}",
            f"  attempts:      {escalation.attempts}",
            f"  reason:        {escalation.reason}",
            f"  since:         {escalation.escalated_at:%Y-%m-%d %H:%M %Z}",
            "  No recommendation was produced for this case.",
            f"  To try the failed stage again: {_COMMAND} resume {record.case_id}",
        ]
    return "\n".join(lines)


def parse_simulated_failure(asked: str) -> SimulatedFailure:
    """Read `STAGE:TIMES`, such as `risk_scoring:2` or `risk_scoring:always`."""
    stages = ", ".join(stage.value for stage in Stage)
    stage_name, colon, times = asked.partition(":")
    if not colon or stage_name not in {stage.value for stage in Stage}:
        raise argparse.ArgumentTypeError(
            f"expected STAGE:TIMES, for example risk_scoring:2 or "
            f"risk_scoring:always. The stages are {stages}."
        )
    if times == "always":
        return Stage(stage_name), None
    if not times.isdecimal() or int(times) < 1:
        raise argparse.ArgumentTypeError(
            f"{times!r} is not a number of failures. Give 1 or more, or 'always'."
        )
    return Stage(stage_name), int(times)


def _announcement(stage: Stage, failures: int | None) -> str:
    if failures is None:
        which = "every model call"
    elif failures == 1:
        which = "the first model call"
    else:
        which = f"the first {failures} model calls"
    return f"Simulating a failure: {which} of {stage.value} will time out."


def _review_queue(waiting: Sequence[CaseRecord]) -> str:
    """The cases waiting on a person, the one that has waited longest first."""
    if not waiting:
        return "No case is waiting on a person."
    lines = [
        f"Cases waiting on a person: {len(waiting)}",
        f"  {'case':<28}{'failed stage':<16}{'attempts':>8}  {'since':<22}reason",
    ]
    for record in waiting:
        escalation = record.escalation
        assert escalation is not None
        since = f"{escalation.escalated_at:%Y-%m-%d %H:%M %Z}"
        lines.append(
            f"  {record.case_id:<28}{escalation.stage.value:<16}"
            f"{escalation.attempts:>8}  {since:<22}{escalation.reason}"
        )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_COMMAND,
        description="Run an application through the pipeline and print its trace.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="show the full traceback if the command fails unexpectedly",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run an application document as a new case")
    run.add_argument("document", type=Path, help="the application, a .txt or .pdf file")
    run.add_argument("--case-id", help="the ID for the new case (default: from the time)")

    resume = commands.add_parser("resume", help="run the stages a case has not finished")
    resume.add_argument("case_id")

    trace = commands.add_parser("trace", help="print the stored trace of a case")
    trace.add_argument("case_id")

    report = commands.add_parser(
        "report", help="print the cost and latency of one or more cases"
    )
    report.add_argument("case_ids", nargs="+", metavar="CASE_ID")

    commands.add_parser(
        "escalated", help="list the cases that are waiting on a person, and why"
    )

    for command in (run, resume):
        command.add_argument(
            "--simulate-failure",
            type=parse_simulated_failure,
            metavar="STAGE:TIMES",
            help="make that agent's model calls time out TIMES times, or 'always', "
            "to show a failure being retried and escalated",
        )
    for command in (run, resume, trace):
        command.add_argument(
            "--full",
            action="store_true",
            help="show every input and output exactly as recorded",
        )
    return parser


def _cost_report(
    case_ids: Sequence[str], state_manager: StateManager, trace_store: TraceStore
) -> str:
    """The prices used, then the cost and latency of the cases from their traces."""
    records = [state_manager.get_case(case_id) for case_id in case_ids]
    prices = [
        f"  {model}: ${price.input:.2f} in, ${price.output:.2f} out"
        for model, price in PRICES.items()
    ]
    report = format_cost_report(
        [case_usage(trace_store.traces(record.case_id)) for record in records],
        decisions={
            record.case_id: record.recommendation.decision.value
            for record in records
            if record.recommendation is not None
        },
    )
    return "\n".join(
        [
            "Prices in US dollars for a million tokens, "
            f"checked {PRICES_CHECKED_ON:%Y-%m-%d}",
            *prices,
            "",
            report,
        ]
    )


# ---------- What the command builds from the environment ----------


def _open_stores() -> tuple[StateManager, TraceStore]:
    try:
        state_manager = postgres_state_manager_from_environment()
    except RuntimeError as error:
        # A setting is missing. The message names it.
        raise _CannotRun(str(error)) from None
    return state_manager, PostgresTraceStore(os.environ[DATABASE_URL_SETTING])


def _real_model() -> Model:
    try:
        return anthropic_model_from_environment()
    except RuntimeError as error:
        raise _CannotRun(str(error)) from None


def _fallback_model() -> Model | None:
    """The second model, from another service, when its key is set.

    Without the key there is no fallback, and a step that cannot reach the
    first model is escalated once its attempts run out.
    """
    if not os.environ.get(FALLBACK_KEY_SETTING):
        return None
    try:
        return openai_model_from_environment()
    except RuntimeError as error:
        raise _CannotRun(str(error)) from None


def _lookups() -> Lookups:
    """Over HTTP when the mock server's address is set, in-process otherwise."""
    if os.environ.get(SERVICES_URL_SETTING):
        return mock_service_lookups_from_environment()
    return mock_lookups(load_mock_data(MOCK_DATA_PATH))


def _wait(seconds: float) -> None:
    """The wait between two attempts at a step."""
    time.sleep(seconds)


def _document_text(document: Path) -> str:
    try:
        data = document.read_bytes()
    except OSError:
        raise _CannotRun(f"the document could not be read: {document}") from None
    try:
        return read_document(document.name, data)
    except DocumentRejectedError as error:
        raise _CannotRun(f"the document cannot be used: {error}") from None


# ---------- What the command prints while it works ----------


class _Progress(logging.Handler):
    """Prints what the pipeline reports as it happens, with the time of day.

    A failed attempt, the wait before the next one, and an escalation are
    each logged by the pipeline at the moment they happen.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        formatter = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
        # The same clock as the trace below it, which is in UTC.
        formatter.converter = time.gmtime
        self.setFormatter(formatter)
        self.lines_shown = 0

    def emit(self, record: logging.LogRecord) -> None:
        print(self.format(record), flush=True)
        self.lines_shown += 1


def _could_not_run(reason: str) -> int:
    print(f"error: {reason}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
