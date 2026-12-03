"""The mock server is tested in-process: requests go straight to the app.

No port is opened and nothing leaves the machine.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentic_underwriting.contracts.enrichment import Lookup
from agentic_underwriting.enrichment.mock import MockData
from agentic_underwriting.enrichment.mock_server import (
    create_app,
    create_app_from_environment,
)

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
            "year_built": 1998,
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
            "prior_claims_count_5yr": 1,
        }
    ],
}

HOME = {"street": "100 Example Street", "zip_code": "08540"}
HOME_ADDRESS = {**HOME, "city": "Princeton", "state": "NJ"}
HOME_APPLICANT = {**HOME, "full_name": "Alex Sample"}

# One request per source that finds a record: method, path and body.
FOUND = {
    Lookup.ADDRESS: ("POST", "/address/lookup", HOME_ADDRESS),
    Lookup.PROPERTY_RECORD: ("POST", "/property-records/lookup", HOME),
    Lookup.HAZARD: ("GET", "/hazard/regions/NJ-MERCER", None),
    Lookup.CLAIMS: ("POST", "/claims/lookup", HOME_APPLICANT),
}


def _client(**settings: Any) -> TestClient:
    return TestClient(create_app(MockData.model_validate(DATA), **settings))


def _ask(client: TestClient, lookup: Lookup) -> Any:
    method, path, body = FOUND[lookup]
    return client.request(method, path, json=body)


def test_mock_server_health_reports_ok():
    response = _client().get("/health")

    assert (response.status_code, response.json()) == (200, {"status": "ok"})


# ---------- A record that is found ----------


@pytest.mark.parametrize(
    ("lookup", "record"),
    [
        (
            Lookup.ADDRESS,
            {
                "city": "Princeton",
                "county": "Mercer County",
                "state": "NJ",
                "zip_code": "08540",
                "region_id": "NJ-MERCER",
            },
        ),
        (
            Lookup.PROPERTY_RECORD,
            {
                "property_type": "single_family",
                "year_built": 1998,
                "living_area_sqft": 1800,
                "construction_type": "frame",
            },
        ),
        (Lookup.HAZARD, {"environmental_score": 20}),
        (Lookup.CLAIMS, {"prior_claims_count_5yr": 1}),
    ],
    ids=[lookup.value for lookup in Lookup],
)
def test_mock_server_known_record_is_returned_as_json(lookup, record):
    response = _ask(_client(), lookup)

    assert (response.status_code, response.json()) == (200, record)


# ---------- A record that is not there ----------


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/address/lookup", {**HOME_ADDRESS, "street": "1 Unknown Road"}),
        ("POST", "/property-records/lookup", {**HOME, "street": "1 Unknown Road"}),
        ("GET", "/hazard/regions/XX-NOWHERE", None),
        ("POST", "/claims/lookup", {**HOME_APPLICANT, "full_name": "Someone Else"}),
    ],
    ids=[lookup.value for lookup in Lookup],
)
def test_mock_server_unknown_record_answers_404(method, path, body):
    response = _client().request(method, path, json=body)

    assert response.status_code == 404


@pytest.mark.parametrize(
    "body",
    [{"street": "100 Example Street"}, {**HOME, "owner": "Alex Sample"}],
    ids=["missing_field", "unlisted_field"],
)
def test_mock_server_malformed_request_answers_422(body):
    response = _client().post("/property-records/lookup", json=body)

    assert response.status_code == 422


# ---------- A source that is down or slow ----------


@pytest.mark.parametrize("lookup", list(Lookup), ids=[item.value for item in Lookup])
def test_mock_server_source_set_as_unavailable_answers_503(lookup):
    response = _ask(_client(unavailable=[lookup]), lookup)

    assert response.status_code == 503


def test_mock_server_source_set_as_unavailable_leaves_the_others_answering():
    client = _client(unavailable=[Lookup.HAZARD])

    response = _ask(client, Lookup.ADDRESS)

    assert response.status_code == 200


def test_mock_server_source_set_as_slow_waits_before_answering():
    waits: list[float] = []
    client = _client(slow=[Lookup.HAZARD], delay_seconds=7.5, sleep=waits.append)

    _ask(client, Lookup.HAZARD)

    assert waits == [7.5]


def test_mock_server_source_not_set_as_slow_answers_without_waiting():
    waits: list[float] = []
    client = _client(slow=[Lookup.HAZARD], delay_seconds=7.5, sleep=waits.append)

    _ask(client, Lookup.ADDRESS)

    assert waits == []


# ---------- Started from the environment ----------


def test_mock_server_from_environment_serves_the_shipped_records(monkeypatch):
    monkeypatch.delenv("MOCK_SERVICES_UNAVAILABLE", raising=False)
    monkeypatch.delenv("MOCK_SERVICES_SLOW", raising=False)
    client = TestClient(create_app_from_environment())

    response = client.post("/address/lookup", json=HOME_ADDRESS)

    assert response.status_code == 200


def test_mock_server_from_environment_takes_down_the_sources_named(monkeypatch):
    monkeypatch.setenv("MOCK_SERVICES_UNAVAILABLE", "hazard, claims")
    monkeypatch.delenv("MOCK_SERVICES_SLOW", raising=False)
    client = TestClient(create_app_from_environment())

    statuses = {lookup: _ask(client, lookup).status_code for lookup in Lookup}

    assert statuses == {
        Lookup.ADDRESS: 200,
        Lookup.PROPERTY_RECORD: 200,
        Lookup.HAZARD: 503,
        Lookup.CLAIMS: 503,
    }


def test_mock_server_from_environment_slows_the_sources_named(monkeypatch):
    monkeypatch.delenv("MOCK_SERVICES_UNAVAILABLE", raising=False)
    monkeypatch.setenv("MOCK_SERVICES_SLOW", "hazard")
    monkeypatch.setenv("MOCK_SERVICES_DELAY_SECONDS", "2.5")
    waits: list[float] = []
    client = TestClient(create_app_from_environment(sleep=waits.append))

    for lookup in Lookup:
        _ask(client, lookup)

    assert waits == [2.5]


def test_mock_server_from_environment_delay_that_is_not_a_number_raises(monkeypatch):
    monkeypatch.setenv("MOCK_SERVICES_DELAY_SECONDS", "soon")

    with pytest.raises(ValueError, match="MOCK_SERVICES_DELAY_SECONDS"):
        create_app_from_environment()


def test_mock_server_from_environment_unknown_source_name_raises(monkeypatch):
    monkeypatch.setenv("MOCK_SERVICES_UNAVAILABLE", "weather")

    with pytest.raises(ValueError, match="names weather; the sources are"):
        create_app_from_environment()
