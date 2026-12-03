"""The lookups the enrichment agent may run, as interfaces.

The agent depends only on these. Whether a lookup is answered by a mock or
by a real service is decided where the agent is called from.

Each lookup names its `source`. Its `find` returns the evidence, or None when
the source has no record. It raises `LookupUnavailableError` when the source
itself could not answer.
"""

from dataclasses import dataclass
from typing import Protocol

from agentic_underwriting.contracts.enrichment import (
    AddressEvidence,
    ClaimsEvidence,
    HazardEvidence,
    PropertyEvidence,
)


class LookupUnavailableError(Exception):
    """A source could not be reached or failed. Trying again may work."""


class AddressLookup(Protocol):
    source: str

    def find(
        self, *, street: str, city: str, state: str, zip_code: str
    ) -> AddressEvidence | None: ...


class PropertyRecordLookup(Protocol):
    source: str

    def find(self, *, street: str, zip_code: str) -> PropertyEvidence | None: ...


class HazardLookup(Protocol):
    source: str

    def find(self, *, region_id: str) -> HazardEvidence | None: ...


class ClaimsLookup(Protocol):
    source: str

    def find(
        self, *, full_name: str, street: str, zip_code: str
    ) -> ClaimsEvidence | None: ...


@dataclass(frozen=True)
class Lookups:
    """The four lookups, handed to the agent together.

    Each field is named after the `Lookup` kind it answers.
    """

    address: AddressLookup
    property_record: PropertyRecordLookup
    hazard: HazardLookup
    claims: ClaimsLookup
