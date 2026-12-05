"""The enrichment agent against the mock server over real HTTP.

The server is started on a local port for these tests. No key is needed
and nothing leaves the machine.
"""

import socket
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import uvicorn

from agentic_underwriting.agents.enrichment import TOOL_NAMES, enrichment_agent
from agentic_underwriting.contracts.enrichment import (
    EnrichmentInput,
    EnrichmentResult,
    GapReason,
    Lookup,
)
from agentic_underwriting.enrichment import http_lookups
from agentic_underwriting.enrichment.http_lookups import (
    mock_service_lookups_from_environment,
)
from agentic_underwriting.enrichment.mock import MOCK_DATA_PATH, load_mock_data
from agentic_underwriting.enrichment.mock_server import create_app
from agentic_underwriting.model.fake import FakeModel, ToolCalls

pytestmark = pytest.mark.integration

# The shipped record for this address: built 1998, 1,800 sq ft, no claims.
RECORDED_ANSWERS = {"year_built": 1998, "roof_replacement_year": 2015}


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port: int = listener.getsockname()[1]
        return port


@pytest.fixture
def serve() -> Iterator[Callable[..., str]]:
    """Start the mock server with the given settings and return its address."""
    running: list[tuple[uvicorn.Server, threading.Thread]] = []

    def _serve(**settings: Any) -> str:
        port = _free_port()
        app = create_app(load_mock_data(MOCK_DATA_PATH), **settings)
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("the mock server did not start")
            time.sleep(0.01)
        running.append((server, thread))
        return f"http://127.0.0.1:{port}"

    yield _serve

    for server, thread in running:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture
def enrich(make_application, monkeypatch):
    """Run the agent with HTTP lookups pointed at the given address."""

    def _enrich(services_url: str) -> EnrichmentResult:
        monkeypatch.setenv("MOCK_SERVICES_URL", services_url)
        return enrichment_agent(
            EnrichmentInput(
                case_id="case-001", application=make_application(**RECORDED_ANSWERS)
            ),
            model=FakeModel(ToolCalls([TOOL_NAMES[lookup] for lookup in Lookup])),
            lookups=mock_service_lookups_from_environment(),
        )

    return _enrich


def test_enrichment_agent_over_http_finds_evidence_from_every_source(serve, enrich):
    result = enrich(serve())

    assert (result.gaps, result.discrepancies) == ((), ())


def test_enrichment_agent_over_http_reads_the_hazard_score_for_the_region(
    serve, enrich
):
    result = enrich(serve())

    assert result.hazard is not None and result.hazard.environmental_score == 20


def test_enrichment_agent_over_http_source_answering_503_is_a_gap(serve, enrich):
    result = enrich(serve(unavailable=[Lookup.CLAIMS]))

    assert [(gap.lookup, gap.reason) for gap in result.gaps] == [
        (Lookup.CLAIMS, GapReason.UNAVAILABLE)
    ]


def test_enrichment_agent_over_http_source_too_slow_to_answer_is_a_gap(
    serve, enrich, monkeypatch
):
    monkeypatch.setattr(http_lookups, "REQUEST_TIMEOUT_SECONDS", 0.2)

    result = enrich(serve(slow=[Lookup.PROPERTY_RECORD], delay_seconds=1.0))

    assert [(gap.lookup, gap.reason) for gap in result.gaps] == [
        (Lookup.PROPERTY_RECORD, GapReason.UNAVAILABLE)
    ]


def test_enrichment_agent_over_http_server_not_running_is_a_gap_for_every_source(
    enrich,
):
    result = enrich(f"http://127.0.0.1:{_free_port()}")

    assert {gap.reason for gap in result.gaps} == {
        GapReason.UNAVAILABLE,
        GapReason.MISSING_INPUT,
    }
