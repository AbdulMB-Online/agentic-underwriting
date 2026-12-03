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


def _current_year() -> int:
    return date.today().year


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
    """An application exactly as submitted. Every answer is optional free text."""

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
    def _years_are_not_in_the_future(self) -> Self:
        this_year = _current_year()
        years = {
            "year built": self.year_built,
            "roof replacement year": self.roof_replacement_year,
        }
        in_the_future = [
            f"{name} {year}"
            for name, year in years.items()
            if year is not None and year > this_year
        ]
        if in_the_future:
            raise ValueError(f"{' and '.join(in_the_future)} cannot be in the future")
        return self

    @model_validator(mode="after")
    def _roof_is_not_older_than_the_home(self) -> Self:
        roof_year = self.roof_replacement_year
        year_built = self.year_built
        if roof_year is not None and year_built is not None and roof_year < year_built:
            raise ValueError(
                f"roof replacement year {roof_year} is before year built {year_built}"
            )
        return self
