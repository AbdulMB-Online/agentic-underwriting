"""Application contracts: the submitted form and its normalized version."""

from datetime import date
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    model_validator,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
StateCode = Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]
ZipCode = Annotated[str, StringConstraints(pattern=r"^\d{5}(-\d{4})?$")]
Year = Annotated[int, Field(ge=1600, le=2100)]


def current_year() -> int:
    """The year treated as the present when a year answer is checked."""
    return date.today().year


def impossible_years(
    *, year_built: int | None, roof_replacement_year: int | None
) -> dict[str, str]:
    """Year answers that cannot be true, keyed by question, each with the reason.

    A year after the current year is impossible. A roof replaced before the
    home was built makes both answers impossible, because either may be wrong.
    """
    this_year = current_year()
    problems: dict[str, str] = {}
    if year_built is not None and year_built > this_year:
        problems["year_built"] = f"year built {year_built} cannot be in the future"
    if roof_replacement_year is not None and roof_replacement_year > this_year:
        problems["roof_replacement_year"] = (
            f"roof replacement year {roof_replacement_year} cannot be in the future"
        )
    if (
        not problems
        and year_built is not None
        and roof_replacement_year is not None
        and roof_replacement_year < year_built
    ):
        conflict = (
            f"roof replacement year {roof_replacement_year} "
            f"is before year built {year_built}"
        )
        problems["roof_replacement_year"] = conflict
        problems["year_built"] = conflict
    return problems


class TriState(StrEnum):
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"


class Condition(StrEnum):
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    UNKNOWN = "unknown"


class OccupancyType(StrEnum):
    OWNER_OCCUPIED_PRIMARY = "owner_occupied_primary"
    SECONDARY_HOME = "secondary_home"
    RENTAL = "rental"
    UNKNOWN = "unknown"


class ConstructionType(StrEnum):
    FRAME = "frame"
    MASONRY = "masonry"
    MASONRY_VENEER = "masonry_veneer"
    STEEL = "steel"
    LOG = "log"
    OTHER = "other"
    UNKNOWN = "unknown"


class RoofMaterial(StrEnum):
    ASPHALT_SHINGLE = "asphalt_shingle"
    METAL = "metal"
    TILE = "tile"
    SLATE = "slate"
    WOOD_SHAKE = "wood_shake"
    FLAT_MEMBRANE = "flat_membrane"
    OTHER = "other"
    UNKNOWN = "unknown"


class HeatingSystem(StrEnum):
    CENTRAL_FURNACE = "central_furnace"
    HEAT_PUMP = "heat_pump"
    BOILER = "boiler"
    ELECTRIC_BASEBOARD = "electric_baseboard"
    WOOD_STOVE = "wood_stove"
    SPACE_HEATER = "space_heater"
    NONE = "none"
    OTHER = "other"
    UNKNOWN = "unknown"


class IssueCode(StrEnum):
    MISSING = "missing"
    INVALID = "invalid"
    DECLARED_UNKNOWN = "declared_unknown"


class RawApplication(BaseModel):
    """An application exactly as submitted. Every answer is optional free text.

    `notes` is free text the applicant added. `document_text` is the text
    taken from a file the applicant uploaded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    full_name: str | None = None

    street: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None

    occupancy_type: str | None = None
    business_use: str | None = None
    vacant: str | None = None

    roof_replacement_year: str | None = None
    roof_condition: str | None = None
    electrical_condition: str | None = None
    plumbing_condition: str | None = None
    known_damage: str | None = None

    requested_dwelling_coverage: str | None = None
    prior_claims_count_5yr: str | None = None

    year_built: str | None = None
    living_area_sqft: str | None = None
    construction_type: str | None = None
    roof_material: str | None = None
    heating_system: str | None = None

    smoke_detectors: str | None = None
    swimming_pool: str | None = None

    notes: str | None = None
    document_text: str | None = None


class ValidationIssue(BaseModel):
    """One problem found in a submitted answer."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    field: Text
    code: IssueCode
    message: Text


class NormalizedApplication(BaseModel):
    """An application with every answer in a fixed shape.

    Every question must be answered explicitly. A missing answer is None or
    the UNKNOWN member, never a default.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    full_name: Text | None

    street: Text | None
    city: Text | None
    state: StateCode | None
    zip_code: ZipCode | None

    occupancy_type: OccupancyType
    business_use: TriState
    vacant: TriState

    roof_replacement_year: Year | None
    roof_condition: Condition
    electrical_condition: Condition
    plumbing_condition: Condition
    known_damage: TriState

    requested_dwelling_coverage: PositiveInt | None
    prior_claims_count_5yr: NonNegativeInt | None

    year_built: Year | None
    living_area_sqft: PositiveInt | None
    construction_type: ConstructionType
    roof_material: RoofMaterial
    heating_system: HeatingSystem

    smoke_detectors: TriState
    swimming_pool: TriState

    issues: tuple[ValidationIssue, ...] = ()

    @model_validator(mode="after")
    def _years_are_possible(self) -> Self:
        problems = impossible_years(
            year_built=self.year_built,
            roof_replacement_year=self.roof_replacement_year,
        )
        if problems:
            raise ValueError("; ".join(dict.fromkeys(problems.values())))
        return self
