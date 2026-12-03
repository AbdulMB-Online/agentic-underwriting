"""Mock server: the four mocked sources, reachable over HTTP.

Run it with:

    uv run uvicorn --factory --port 8600 \\
        agentic_underwriting.enrichment.mock_server:create_app_from_environment

Each source has its own endpoint and answers from its own JSON file of
made-up records. Nothing here is real, and no outside service is called.

A source can be taken down or slowed when the server starts, so that a
caller meets a real error or a real timeout:

    MOCK_SERVICES_UNAVAILABLE=hazard,claims
    MOCK_SERVICES_SLOW=address
    MOCK_SERVICES_DELAY_SECONDS=10
"""

import os
import time
from collections.abc import Callable, Collection
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from agentic_underwriting.contracts.enrichment import EvidenceRecord, Lookup
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    MockData,
    load_mock_data,
    mock_lookups,
)

UNAVAILABLE_SETTING = "MOCK_SERVICES_UNAVAILABLE"
SLOW_SETTING = "MOCK_SERVICES_SLOW"
DELAY_SETTING = "MOCK_SERVICES_DELAY_SECONDS"

DEFAULT_DELAY_SECONDS = 10.0


class _Query(BaseModel):
    model_config = ConfigDict(extra="forbid")


# Applicant details travel in the request body, never in the URL, because
# URLs are written to server logs.
class AddressQuery(_Query):
    street: str
    city: str
    state: str
    zip_code: str


class PropertyQuery(_Query):
    street: str
    zip_code: str


class ClaimsQuery(_Query):
    full_name: str
    street: str
    zip_code: str


def create_app(
    data: MockData,
    *,
    unavailable: Collection[Lookup] = (),
    slow: Collection[Lookup] = (),
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    sleep: Callable[[float], object] = time.sleep,
) -> FastAPI:
    """Build the server over one set of mock data.

    A source in `unavailable` answers 503. A source in `slow` waits
    `delay_seconds` before it answers.
    """
    lookups = mock_lookups(data)
    app = FastAPI(title="Mock enrichment sources")

    def reach(lookup: Lookup) -> None:
        """Apply the delay or the outage set for one source."""
        if lookup in slow:
            sleep(delay_seconds)
        if lookup in unavailable:
            source = getattr(lookups, lookup.value).source
            raise HTTPException(status_code=503, detail=f"{source} is unavailable")

    def record(found: EvidenceRecord | None) -> dict[str, Any]:
        """The facts found, as JSON. The caller adds the source and the time."""
        if found is None:
            raise HTTPException(status_code=404, detail="no record")
        return found.model_dump(mode="json", exclude={"source", "retrieved_at"})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/address/lookup")
    def address(query: AddressQuery) -> dict[str, Any]:
        reach(Lookup.ADDRESS)
        return record(lookups.address.find(**query.model_dump()))

    @app.post("/property-records/lookup")
    def property_record(query: PropertyQuery) -> dict[str, Any]:
        reach(Lookup.PROPERTY_RECORD)
        return record(lookups.property_record.find(**query.model_dump()))

    @app.get("/hazard/regions/{region_id}")
    def hazard(region_id: str) -> dict[str, Any]:
        reach(Lookup.HAZARD)
        return record(lookups.hazard.find(region_id=region_id))

    @app.post("/claims/lookup")
    def claims(query: ClaimsQuery) -> dict[str, Any]:
        reach(Lookup.CLAIMS)
        return record(lookups.claims.find(**query.model_dump()))

    return app


def _sources_named(setting: str) -> tuple[Lookup, ...]:
    """The sources listed in an environment setting, separated by commas."""
    names = [name.strip() for name in os.environ.get(setting, "").split(",")]
    known = {lookup.value for lookup in Lookup}
    unknown = [name for name in names if name and name not in known]
    if unknown:
        raise ValueError(
            f"{setting} names {', '.join(unknown)}; the sources are "
            f"{', '.join(sorted(known))}"
        )
    return tuple(Lookup(name) for name in names if name)


def _delay_seconds() -> float:
    wanted = os.environ.get(DELAY_SETTING)
    if wanted is None:
        return DEFAULT_DELAY_SECONDS
    try:
        return float(wanted)
    except ValueError:
        raise ValueError(
            f"{DELAY_SETTING} must be a number of seconds, not {wanted!r}"
        ) from None


def create_app_from_environment(
    *, sleep: Callable[[float], object] = time.sleep
) -> FastAPI:
    """Build the server over the shipped mock data, set up from the environment."""
    return create_app(
        load_mock_data(MOCK_DATA_PATH),
        unavailable=_sources_named(UNAVAILABLE_SETTING),
        slow=_sources_named(SLOW_SETTING),
        delay_seconds=_delay_seconds(),
        sleep=sleep,
    )
