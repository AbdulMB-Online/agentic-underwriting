from collections.abc import Callable
from typing import Any

import pytest

from agentic_underwriting.contracts import application as application_contract
from agentic_underwriting.contracts.application import (
    Condition,
    ConstructionType,
    HeatingSystem,
    NormalizedApplication,
    OccupancyType,
    RoofMaterial,
    TriState,
)


@pytest.fixture
def current_year_is_2026(monkeypatch):
    """Fix the year the contract treats as the present."""
    monkeypatch.setattr(application_contract, "current_year", lambda: 2026)


@pytest.fixture
def make_application() -> Callable[..., NormalizedApplication]:
    """Build an eligible application whose every answer scores 0 in 2026.

    A test passes only the answers it checks.
    """

    def _make(**overrides: Any) -> NormalizedApplication:
        fields: dict[str, Any] = {
            "full_name": "Alex Sample",
            "street": "100 Example Street",
            "city": "Princeton",
            "state": "NJ",
            "zip_code": "08540",
            "occupancy_type": OccupancyType.OWNER_OCCUPIED_PRIMARY,
            "business_use": TriState.NO,
            "vacant": TriState.NO,
            "roof_replacement_year": 2020,
            "roof_condition": Condition.GOOD,
            "electrical_condition": Condition.GOOD,
            "plumbing_condition": Condition.GOOD,
            "known_damage": TriState.NO,
            "requested_dwelling_coverage": 350_000,
            "prior_claims_count_5yr": 0,
            "year_built": 2015,
            "living_area_sqft": 1800,
            "construction_type": ConstructionType.FRAME,
            "roof_material": RoofMaterial.ASPHALT_SHINGLE,
            "heating_system": HeatingSystem.CENTRAL_FURNACE,
            "smoke_detectors": TriState.YES,
            "swimming_pool": TriState.NO,
        }
        return NormalizedApplication(**{**fields, **overrides})

    return _make
