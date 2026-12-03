"""Enrichment contracts: what the enrichment agent receives and hands back.

Evidence found by a lookup is kept apart from what the applicant declared.
A disagreement between the two is a discrepancy, and a lookup that found
nothing is a gap. Neither is ever replaced with a default.
"""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from agentic_underwriting.contracts.application import (
    ConstructionType,
    NormalizedApplication,
    StateCode,
    Text,
    Year,
    ZipCode,
)

Score = Annotated[int, Field(ge=0, le=100)]


class Lookup(StrEnum):
    """The kinds of lookup.

    Each value is also the name of the result field that holds its evidence.
    """

    ADDRESS = "address"
    PROPERTY_RECORD = "property_record"
    HAZARD = "hazard"
    CLAIMS = "claims"


class PropertyType(StrEnum):
    SINGLE_FAMILY = "single_family"
    CONDO = "condo"
    MULTI_FAMILY = "multi_family"
    MANUFACTURED = "manufactured"
    UNKNOWN = "unknown"


class GapReason(StrEnum):
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"
    MISSING_INPUT = "missing_input"
    NOT_REQUESTED = "not_requested"


class _Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class EnrichmentInput(_Contract):
    """One case for the enrichment agent: its ID and its normalized application."""

    case_id: Text
    application: NormalizedApplication


class EvidenceRecord(_Contract):
    """What one lookup found, with where it came from and when."""

    source: Text
    retrieved_at: AwareDatetime


class AddressEvidence(EvidenceRecord):
    """The address as the source holds it. `region_id` keys the hazard lookup.

    The city and state are the source's own, so they can be compared with
    what the applicant declared.
    """

    city: Text
    county: Text
    state: StateCode
    zip_code: ZipCode
    region_id: Text


class PropertyEvidence(EvidenceRecord):
    """Facts on record about the property. A fact the record lacks stays empty."""

    property_type: PropertyType
    year_built: Year | None
    living_area_sqft: PositiveInt | None
    construction_type: ConstructionType


class HazardEvidence(EvidenceRecord):
    """How hazardous the property's region is, from 0 (least) to 100 (most)."""

    environmental_score: Score


class ClaimsEvidence(EvidenceRecord):
    """Claims on record for the applicant and property in the last five years."""

    prior_claims_count_5yr: NonNegativeInt


class Discrepancy(_Contract):
    """An answer the applicant declared and a found fact that disagree."""

    question: Text
    declared: int | str
    found: int | str
    source: Text

    @model_validator(mode="after")
    def _values_differ(self) -> Self:
        if self.declared == self.found:
            raise ValueError(
                "a discrepancy needs a declared and a found value that differ"
            )
        return self


class EvidenceGap(_Contract):
    """A lookup that produced no evidence, and why."""

    lookup: Lookup
    reason: GapReason
    message: Text


class EnrichmentResult(_Contract):
    """Everything the enrichment agent found for one case.

    Each lookup has either its evidence or one gap that explains its absence.
    """

    case_id: Text

    address: AddressEvidence | None
    property_record: PropertyEvidence | None
    hazard: HazardEvidence | None
    claims: ClaimsEvidence | None

    discrepancies: tuple[Discrepancy, ...]
    gaps: tuple[EvidenceGap, ...]

    @model_validator(mode="after")
    def _every_lookup_has_evidence_or_one_gap(self) -> Self:
        for lookup in Lookup:
            has_evidence = getattr(self, lookup.value) is not None
            gaps = sum(1 for gap in self.gaps if gap.lookup is lookup)
            if gaps > 1:
                raise ValueError(f"{lookup.value} has more than one gap")
            if has_evidence and gaps:
                raise ValueError(f"{lookup.value} has both evidence and a gap")
            if not has_evidence and not gaps:
                raise ValueError(f"{lookup.value} has neither evidence nor a gap")
        return self
