"""Command line: run an application through the pipeline and print its trace.

    python -m agentic_underwriting.cli run playground/samples/application.txt
    python -m agentic_underwriting.cli resume CASE_ID
    python -m agentic_underwriting.cli trace CASE_ID
    python -m agentic_underwriting.cli report CASE_ID [CASE_ID ...]

`run` and `resume` call the real model, which costs money. `trace` and
`report` only read what is stored. All four need the settings in
`.env.example`. When the Phoenix address is set, `run` and `resume` also
send their spans there.
"""

import argparse
import os
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.documents.reader import read_document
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
from agentic_underwriting.model.interface import ModelError
from agentic_underwriting.pipeline import Pipeline
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules
from agentic_underwriting.state.manager import StateManager
from agentic_underwriting.state.postgres import (
    DATABASE_URL_SETTING,
    postgres_state_manager_from_environment,
)
from agentic_underwriting.tracing.phoenix import send_spans_to_phoenix_from_environment
from agentic_underwriting.tracing.postgres import PostgresTraceStore
from agentic_underwriting.tracing.cost import PRICES, PRICES_CHECKED_ON, case_usage
from agentic_underwriting.tracing.report import format_cost_report, format_trace
from agentic_underwriting.tracing.tracer import TraceStore


def main(arguments: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(arguments)
    state_manager = postgres_state_manager_from_environment()
    trace_store = PostgresTraceStore(os.environ[DATABASE_URL_SETTING])

    if options.command == "report":
        print(_cost_report(options.case_ids, state_manager, trace_store))
        return 0

    stopped_by: ModelError | None = None
    # The time makes a default ID easy to find. The random ending keeps two
    # runs started in the same second apart.
    case_id: str = options.case_id or (
        f"case-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    )
    phoenix: str | None = None
    if options.command != "trace":
        phoenix = send_spans_to_phoenix_from_environment()
        pipeline = Pipeline(
            state_manager=state_manager,
            trace_store=trace_store,
            model=anthropic_model_from_environment(),
            lookups=_lookups(),
            rules=load_rules(HO3_V2_PATH),
        )
        try:
            if options.command == "run":
                document: Path = options.document
                text = read_document(document.name, document.read_bytes())
                pipeline.submit(case_id, RawApplication(document_text=text))
            else:
                pipeline.resume(case_id)
        except ModelError as error:
            # The case keeps every stage that finished, and the trace below
            # shows the step that failed.
            stopped_by = error

    record = state_manager.get_case(case_id)
    print(f"Case {record.case_id}   status: {record.status.value}")
    if record.recommendation is not None:
        decision = record.recommendation.decision.value.upper()
        print(f"Decision: {decision} ({record.recommendation.colour.value})")
    if stopped_by is not None:
        print(f"Stopped by {type(stopped_by).__name__}: {stopped_by}")
    print()
    print(format_trace(trace_store.traces(case_id), full=options.full))
    if phoenix is not None:
        print(f"\nThis run can also be browsed in Phoenix. It was sent to {phoenix}")
    return 0 if stopped_by is None else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agentic_underwriting.cli",
        description="Run an application through the pipeline and print its trace.",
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


def _lookups() -> Lookups:
    """Over HTTP when the mock server's address is set, in-process otherwise."""
    if os.environ.get(SERVICES_URL_SETTING):
        return mock_service_lookups_from_environment()
    return mock_lookups(load_mock_data(MOCK_DATA_PATH))


if __name__ == "__main__":
    raise SystemExit(main())
