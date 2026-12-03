"""Mocked lookups: four stand-in sources, each answering from its own JSON file.

No real service is called. Every piece of evidence names a source starting
with `mock_`, so made-up data is never mistaken for real data.

The sources are independent, as real services are. What one source knows
about an address says nothing about what another source knows.
"""

import json
from collections.abc import Callable, Collection
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, model_validator

from agentic_underwriting.contracts.application import (
    ConstructionType,
    StateCode,
    Text,
    Year,
    ZipCode,
)
from agentic_underwriting.contracts.enrichment import (
    AddressEvidence,
    ClaimsEvidence,
    HazardEvidence,
    Lookup,
    PropertyEvidence,
    PropertyType,
    Score,
)
from agentic_underwriting.enrichment.lookups import LookupUnavailableError, Lookups

# The folder that holds one data file per mocked source.
MOCK_DATA_PATH = Path(__file__).with_name("mock_data")

Clock = Callable[[], datetime]


def _same(text: str) -> str:
    """Text with case and spacing differences removed, for matching records."""
    return " ".join(text.split()).casefold()


def _address_key(street: str, zip_code: str) -> tuple[str, str]:
    return _same(street), _same(zip_code)


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MockAddress(_Record):
    """One address the mocked address source knows."""

    street: Text
    city: Text
    state: StateCode
    zip_code: ZipCode
    county: Text
    region_id: Text


class MockPropertyRecord(_Record):
    """One property the mocked property source has on record."""

    street: Text
    zip_code: ZipCode
    property_type: PropertyType
    year_built: Year | None
    living_area_sqft: PositiveInt | None
    construction_type: ConstructionType


class MockRegionHazard(_Record):
    """One region the mocked hazard source has data for."""

    region_id: Text
    environmental_score: Score


class MockClaimsRecord(_Record):
    """One applicant at one address in the mocked claims history."""

    full_name: Text
    street: Text
    zip_code: ZipCode
    prior_claims_count_5yr: NonNegativeInt


def _listed_twice(keys: list[object]) -> bool:
    return len(keys) != len(set(keys))


class MockData(_Record):
    """The records of the four mocked sources. Each field is one source's data."""

    address_lookup: tuple[MockAddress, ...]
    property_records: tuple[MockPropertyRecord, ...]
    hazard_data: tuple[MockRegionHazard, ...]
    claims_history: tuple[MockClaimsRecord, ...]

    @model_validator(mode="after")
    def _no_source_lists_a_record_twice(self) -> Self:
        if _listed_twice(
            [_address_key(held.street, held.zip_code) for held in self.address_lookup]
        ):
            raise ValueError("the address source lists an address twice")
        if _listed_twice(
            [_address_key(home.street, home.zip_code) for home in self.property_records]
        ):
            raise ValueError("the property source lists a property twice")
        if _listed_twice([region.region_id for region in self.hazard_data]):
            raise ValueError("the hazard source lists a region twice")
        if _listed_twice(
            [
                (_same(entry.full_name), _address_key(entry.street, entry.zip_code))
                for entry in self.claims_history
            ]
        ):
            raise ValueError("the claims source lists an applicant twice")
        return self


def load_mock_data(directory: Path) -> MockData:
    """Read one JSON file per mocked source, named after the source."""
    return MockData.model_validate(
        {
            source: json.loads(
                (directory / f"{source}.json").read_text(encoding="utf-8")
            )
            for source in MockData.model_fields
        }
    )


class _MockSource:
    """What the mocked lookups share: a source name, the clock and the off switch."""

    lookup: Lookup
    source: str

    def __init__(self, clock: Clock, unavailable: Collection[Lookup]) -> None:
        self._clock = clock
        self._unavailable = self.lookup in unavailable

    def _answering(self) -> None:
        if self._unavailable:
            raise LookupUnavailableError(f"{self.source} is unavailable")


class MockAddressLookup(_MockSource):
    lookup = Lookup.ADDRESS
    source = "mock_address_lookup"

    def __init__(
        self,
        addresses: tuple[MockAddress, ...],
        clock: Clock,
        unavailable: Collection[Lookup],
    ) -> None:
        super().__init__(clock, unavailable)
        self._addresses = addresses

    def find(
        self, *, street: str, city: str, state: str, zip_code: str
    ) -> AddressEvidence | None:
        self._answering()
        wanted = _address_key(street, zip_code)
        for known in self._addresses:
            if _address_key(known.street, known.zip_code) == wanted:
                # Matched on street and ZIP. The city returned is the one on
                # record, so a different submitted city shows as a discrepancy.
                return AddressEvidence(
                    source=self.source,
                    retrieved_at=self._clock(),
                    city=known.city,
                    county=known.county,
                    state=known.state,
                    zip_code=known.zip_code,
                    region_id=known.region_id,
                )
        return None


class MockPropertyRecordLookup(_MockSource):
    lookup = Lookup.PROPERTY_RECORD
    source = "mock_property_records"

    def __init__(
        self,
        properties: tuple[MockPropertyRecord, ...],
        clock: Clock,
        unavailable: Collection[Lookup],
    ) -> None:
        super().__init__(clock, unavailable)
        self._properties = properties

    def find(self, *, street: str, zip_code: str) -> PropertyEvidence | None:
        self._answering()
        wanted = _address_key(street, zip_code)
        for home in self._properties:
            if _address_key(home.street, home.zip_code) == wanted:
                return PropertyEvidence(
                    source=self.source,
                    retrieved_at=self._clock(),
                    property_type=home.property_type,
                    year_built=home.year_built,
                    living_area_sqft=home.living_area_sqft,
                    construction_type=home.construction_type,
                )
        return None


class MockHazardLookup(_MockSource):
    lookup = Lookup.HAZARD
    source = "mock_hazard_data"

    def __init__(
        self,
        regions: tuple[MockRegionHazard, ...],
        clock: Clock,
        unavailable: Collection[Lookup],
    ) -> None:
        super().__init__(clock, unavailable)
        self._regions = regions

    def find(self, *, region_id: str) -> HazardEvidence | None:
        self._answering()
        for region in self._regions:
            if region.region_id == region_id:
                return HazardEvidence(
                    source=self.source,
                    retrieved_at=self._clock(),
                    environmental_score=region.environmental_score,
                )
        return None


class MockClaimsLookup(_MockSource):
    lookup = Lookup.CLAIMS
    source = "mock_claims_history"

    def __init__(
        self,
        claims: tuple[MockClaimsRecord, ...],
        clock: Clock,
        unavailable: Collection[Lookup],
    ) -> None:
        super().__init__(clock, unavailable)
        self._claims = claims

    def find(
        self, *, full_name: str, street: str, zip_code: str
    ) -> ClaimsEvidence | None:
        self._answering()
        wanted = (_same(full_name), _address_key(street, zip_code))
        for entry in self._claims:
            held = (_same(entry.full_name), _address_key(entry.street, entry.zip_code))
            if held == wanted:
                return ClaimsEvidence(
                    source=self.source,
                    retrieved_at=self._clock(),
                    prior_claims_count_5yr=entry.prior_claims_count_5yr,
                )
        return None


def mock_lookups(
    data: MockData,
    *,
    clock: Clock = lambda: datetime.now(UTC),
    unavailable: Collection[Lookup] = (),
) -> Lookups:
    """The four mocked lookups, each over its own source's records.

    A lookup named in `unavailable` raises `LookupUnavailableError`, which
    stands in for a source that is down.
    """
    return Lookups(
        address=MockAddressLookup(data.address_lookup, clock, unavailable),
        property_record=MockPropertyRecordLookup(
            data.property_records, clock, unavailable
        ),
        hazard=MockHazardLookup(data.hazard_data, clock, unavailable),
        claims=MockClaimsLookup(data.claims_history, clock, unavailable),
    )
