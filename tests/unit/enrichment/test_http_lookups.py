"""The HTTP lookups, tested without opening a port.

Most tests send real requests through the mock server's app in-process, so
the lookups and the server are checked against each other. Failures the
server cannot produce are answered by a small stand-in network layer.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient

from agentic_underwriting.agents.enrichment import TOOL_NAMES, enrichment_agent
from agentic_underwriting.contracts.application import ConstructionType
from agentic_underwriting.contracts.enrichment import (
    AddressEvidence,
    ClaimsEvidence,
    EnrichmentInput,
    HazardEvidence,
    Lookup,
    PropertyEvidence,
    PropertyType,
)
from agentic_underwriting.enrichment.http_lookups import (
    mock_service_lookups,
    mock_service_lookups_from_environment,
)
from agentic_underwriting.enrichment.lookups import LookupUnavailableError, Lookups
from agentic_underwriting.enrichment.mock import MockData
from agentic_underwriting.enrichment.mock_server import create_app
from agentic_underwriting.model.fake import FakeModel, ToolCalls

LOOKED_UP_AT = datetime(2026, 12, 3, 14, 0, tzinfo=UTC)

DATA: dict[str, Any] = {
    "address_lookup": [
        {
            "street": "100 Example Street",
            "city": "Princeton",
            "state": "NJ",
            "zip_code": "08540",
            "county": "Mercer County",
            "region_id": "NJ-MERCER",
        }
    ],
    "property_records": [
        {
            "street": "100 Example Street",
            "zip_code": "08540",
            "property_type": "single_family",
            "year_built": 2015,
            "living_area_sqft": 1800,
            "construction_type": "frame",
        }
    ],
    "hazard_data": [{"region_id": "NJ-MERCER", "environmental_score": 20}],
    "claims_history": [
        {
            "full_name": "Alex Sample",
            "street": "100 Example Street",
            "zip_code": "08540",
            "prior_claims_count_5yr": 0,
        }
    ],
}

HOME = {"street": "100 Example Street", "zip_code": "08540"}

# What each lookup is asked for the example home, and what it should find.
ASKED = {
    Lookup.ADDRESS: {**HOME, "city": "Princeton", "state": "NJ"},
    Lookup.PROPERTY_RECORD: HOME,
    Lookup.HAZARD: {"region_id": "NJ-MERCER"},
    Lookup.CLAIMS: {**HOME, "full_name": "Alex Sample"},
}
FOUND = {
    Lookup.ADDRESS: AddressEvidence(
        source="mock_address_lookup",
        retrieved_at=LOOKED_UP_AT,
        city="Princeton",
        county="Mercer County",
        state="NJ",
        zip_code="08540",
        region_id="NJ-MERCER",
    ),
    Lookup.PROPERTY_RECORD: PropertyEvidence(
        source="mock_property_records",
        retrieved_at=LOOKED_UP_AT,
        property_type=PropertyType.SINGLE_FAMILY,
        year_built=2015,
        living_area_sqft=1800,
        construction_type=ConstructionType.FRAME,
    ),
    Lookup.HAZARD: HazardEvidence(
        source="mock_hazard_data", retrieved_at=LOOKED_UP_AT, environmental_score=20
    ),
    Lookup.CLAIMS: ClaimsEvidence(
        source="mock_claims_history",
        retrieved_at=LOOKED_UP_AT,
        prior_claims_count_5yr=0,
    ),
}
UNKNOWN = {
    Lookup.ADDRESS: {**ASKED[Lookup.ADDRESS], "street": "1 Unknown Road"},
    Lookup.PROPERTY_RECORD: {**HOME, "street": "1 Unknown Road"},
    Lookup.HAZARD: {"region_id": "XX-NOWHERE"},
    Lookup.CLAIMS: {**ASKED[Lookup.CLAIMS], "full_name": "Someone Else"},
}

EVERY_LOOKUP = pytest.mark.parametrize(
    "lookup", list(Lookup), ids=[item.value for item in Lookup]
)


def _through_the_server(**server_settings: Any) -> Lookups:
    """HTTP lookups whose requests go to the mock server's app, in-process."""
    app = create_app(MockData.model_validate(DATA), **server_settings)
    return mock_service_lookups(TestClient(app), clock=lambda: LOOKED_UP_AT)


def _answered_by(
    answer: Callable[[httpx2.Request], httpx2.Response],
) -> Lookups:
    """HTTP lookups whose requests are answered by the given function."""
    client = httpx2.Client(
        base_url="http://mock-services", transport=httpx2.MockTransport(answer)
    )
    return mock_service_lookups(client, clock=lambda: LOOKED_UP_AT)


def _find(lookups: Lookups, lookup: Lookup, arguments: dict[str, str]) -> Any:
    return getattr(lookups, lookup.value).find(**arguments)


# ---------- Against the mock server ----------


@EVERY_LOOKUP
def test_http_lookup_known_record_returns_its_evidence(lookup):
    found = _find(_through_the_server(), lookup, ASKED[lookup])

    assert found == FOUND[lookup]


@EVERY_LOOKUP
def test_http_lookup_unknown_record_returns_nothing(lookup):
    found = _find(_through_the_server(), lookup, UNKNOWN[lookup])

    assert found is None


@EVERY_LOOKUP
def test_http_lookup_source_that_is_down_raises_unavailable(lookup):
    lookups = _through_the_server(unavailable=[lookup])

    with pytest.raises(LookupUnavailableError, match="status 503"):
        _find(lookups, lookup, ASKED[lookup])


def test_http_lookups_give_the_agent_the_same_evidence_as_the_in_process_mocks(
    make_application,
):
    model = FakeModel(ToolCalls([TOOL_NAMES[lookup] for lookup in Lookup]))
    enrichment_input = EnrichmentInput(
        case_id="case-001", application=make_application()
    )

    result = enrichment_agent(
        enrichment_input, model=model, lookups=_through_the_server()
    )

    assert (
        result.address,
        result.property_record,
        result.hazard,
        result.claims,
        result.gaps,
    ) == (
        FOUND[Lookup.ADDRESS],
        FOUND[Lookup.PROPERTY_RECORD],
        FOUND[Lookup.HAZARD],
        FOUND[Lookup.CLAIMS],
        (),
    )


# ---------- Answers the mock server would not give ----------


def _refused(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("connection refused", request=request)


def _timed_out(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("timed out", request=request)


@pytest.mark.parametrize(
    "answer",
    [
        _refused,
        _timed_out,
        lambda request: httpx2.Response(500, json={"detail": "server fault"}),
        lambda request: httpx2.Response(200, html="<html>Gateway page</html>"),
        lambda request: httpx2.Response(200, json=["not", "a", "record"]),
        lambda request: httpx2.Response(200, json={"environmental_score": 500}),
        lambda request: httpx2.Response(200, json={"score": 20}),
        lambda request: httpx2.Response(404, json={"detail": "Not Found"}),
    ],
    ids=[
        "no_connection",
        "timed_out",
        "server_fault",
        "answer_is_not_json",
        "answer_is_not_a_record",
        "record_with_an_impossible_value",
        "record_with_other_fields",
        "address_of_the_service_is_wrong",
    ],
)
def test_http_lookup_answer_that_cannot_be_used_raises_unavailable(answer):
    lookups = _answered_by(answer)

    with pytest.raises(LookupUnavailableError, match="mock_hazard_data"):
        lookups.hazard.find(region_id="NJ-MERCER")


# ---------- What goes over the wire ----------


@pytest.mark.parametrize(
    ("lookup", "path"),
    [
        (Lookup.ADDRESS, "/address/lookup"),
        (Lookup.PROPERTY_RECORD, "/property-records/lookup"),
        (Lookup.CLAIMS, "/claims/lookup"),
    ],
    ids=["address", "property_record", "claims"],
)
def test_http_lookup_sends_applicant_details_in_the_body_not_the_address(lookup, path):
    urls: list[str] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        urls.append(str(request.url))
        return httpx2.Response(404, json={"detail": "no record"})

    _find(_answered_by(record), lookup, ASKED[lookup])

    assert urls == [f"http://mock-services{path}"]


def test_http_hazard_lookup_escapes_the_region_in_the_address():
    paths: list[bytes] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.raw_path)
        return httpx2.Response(404, json={"detail": "no record"})

    _answered_by(record).hazard.find(region_id="NJ MERCER/1")

    assert paths == [b"/hazard/regions/NJ%20MERCER%2F1"]


# ---------- Built from the environment ----------


def test_mock_service_lookups_from_environment_without_the_address_raises(
    monkeypatch,
):
    monkeypatch.delenv("MOCK_SERVICES_URL", raising=False)

    with pytest.raises(RuntimeError, match="MOCK_SERVICES_URL"):
        mock_service_lookups_from_environment()
