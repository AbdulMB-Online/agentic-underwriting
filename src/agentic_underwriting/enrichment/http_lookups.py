"""HTTP lookups: the four lookups, answered by a service over HTTP.

Each one sends a real request and turns the answer into evidence. They
satisfy the same interfaces as the in-process mocks, so the enrichment
agent cannot tell which it was given.

How an answer is read:
- 200 with a record: evidence, stamped here with the source and the time.
- 404 saying "no record": the source has nothing, so None.
- Anything else, a timeout, or no connection: `LookupUnavailableError`.
"""

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

import httpx2
from pydantic import ValidationError

from agentic_underwriting.contracts.enrichment import (
    AddressEvidence,
    ClaimsEvidence,
    EvidenceRecord,
    HazardEvidence,
    PropertyEvidence,
)
from agentic_underwriting.enrichment.lookups import LookupUnavailableError, Lookups
from agentic_underwriting.enrichment.mock import (
    MockAddressLookup,
    MockClaimsLookup,
    MockHazardLookup,
    MockPropertyRecordLookup,
)

SERVICES_URL_SETTING = "MOCK_SERVICES_URL"
REQUEST_TIMEOUT_SECONDS = 3.0

# What the service says when it has nothing for the request. A 404 without
# it means the request went to the wrong place, which is not "no record".
NO_RECORD = "no record"

Clock = Callable[[], datetime]


class _HttpSource:
    """What the HTTP lookups share: asking the service and reading its answer."""

    def __init__(self, client: httpx2.Client, *, source: str, clock: Clock) -> None:
        self._client = client
        self.source = source
        self._clock = clock

    def _found[Evidence: EvidenceRecord](
        self,
        evidence_type: type[Evidence],
        method: str,
        path: str,
        body: dict[str, str] | None = None,
    ) -> Evidence | None:
        try:
            response = self._client.request(method, path, json=body)
        except httpx2.HTTPError as error:
            raise LookupUnavailableError(
                f"{self.source} could not be reached ({type(error).__name__})"
            ) from error

        answer = _json(response)
        if response.status_code == 404 and answer == {"detail": NO_RECORD}:
            return None
        if response.status_code != 200:
            raise LookupUnavailableError(
                f"{self.source} failed (status {response.status_code})"
            )
        if not isinstance(answer, dict):
            raise LookupUnavailableError(f"{self.source} did not send a record")

        stamped = {
            **answer,
            "source": self.source,
            "retrieved_at": self._clock().isoformat(),
        }
        try:
            # Read as JSON, so text for a choice or a time is accepted and
            # text for a number is not.
            return evidence_type.model_validate_json(json.dumps(stamped))
        except ValidationError:
            raise LookupUnavailableError(
                f"{self.source} sent a record that does not fit"
            ) from None


def _json(response: httpx2.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


class HttpAddressLookup(_HttpSource):
    def find(
        self, *, street: str, city: str, state: str, zip_code: str
    ) -> AddressEvidence | None:
        # Applicant details go in the body. An address in a URL ends up in logs.
        return self._found(
            AddressEvidence,
            "POST",
            "/address/lookup",
            {"street": street, "city": city, "state": state, "zip_code": zip_code},
        )


class HttpPropertyRecordLookup(_HttpSource):
    def find(self, *, street: str, zip_code: str) -> PropertyEvidence | None:
        return self._found(
            PropertyEvidence,
            "POST",
            "/property-records/lookup",
            {"street": street, "zip_code": zip_code},
        )


class HttpHazardLookup(_HttpSource):
    def find(self, *, region_id: str) -> HazardEvidence | None:
        return self._found(
            HazardEvidence, "GET", f"/hazard/regions/{quote(region_id, safe='')}"
        )


class HttpClaimsLookup(_HttpSource):
    def find(
        self, *, full_name: str, street: str, zip_code: str
    ) -> ClaimsEvidence | None:
        return self._found(
            ClaimsEvidence,
            "POST",
            "/claims/lookup",
            {"full_name": full_name, "street": street, "zip_code": zip_code},
        )


def mock_service_lookups(
    client: httpx2.Client, *, clock: Clock = lambda: datetime.now(UTC)
) -> Lookups:
    """The four lookups over HTTP, pointed at the mock server.

    The data behind the mock server is made up, so each source keeps the
    same `mock_` name it has in-process.
    """
    return Lookups(
        address=HttpAddressLookup(
            client, source=MockAddressLookup.source, clock=clock
        ),
        property_record=HttpPropertyRecordLookup(
            client, source=MockPropertyRecordLookup.source, clock=clock
        ),
        hazard=HttpHazardLookup(client, source=MockHazardLookup.source, clock=clock),
        claims=HttpClaimsLookup(client, source=MockClaimsLookup.source, clock=clock),
    )


def mock_service_lookups_from_environment() -> Lookups:
    """Build the HTTP lookups from the mock server address in the environment."""
    services_url = os.environ.get(SERVICES_URL_SETTING)
    if not services_url:
        raise RuntimeError(f"{SERVICES_URL_SETTING} must be set. See .env.example.")
    return mock_service_lookups(
        httpx2.Client(base_url=services_url, timeout=REQUEST_TIMEOUT_SECONDS)
    )
