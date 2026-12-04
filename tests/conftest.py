from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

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
from agentic_underwriting.contracts.risk import (
    FactorExplanation,
    RiskAssessment,
    RiskFactor,
)
from agentic_underwriting.policy.assessment import PolicyAssessment, assess
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules
from agentic_underwriting.contracts.enrichment import (
    AddressEvidence,
    ClaimsEvidence,
    EnrichmentResult,
    EvidenceGap,
    GapReason,
    HazardEvidence,
    Lookup,
    PropertyEvidence,
    PropertyType,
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


@pytest.fixture
def make_enrichment() -> Callable[..., EnrichmentResult]:
    """Build evidence from every lookup, agreeing with `make_application`.

    A test passes only the evidence it changes. Pass None for a lookup to
    leave it out; its gap is added.
    """
    found_at = datetime(2026, 12, 3, 14, 0, tzinfo=UTC)

    def _make(case_id: str = "case-001", **evidence: Any) -> EnrichmentResult:
        found: dict[str, Any] = {
            "address": AddressEvidence(
                source="mock_address_lookup",
                retrieved_at=found_at,
                city="Princeton",
                county="Mercer County",
                state="NJ",
                zip_code="08540",
                region_id="NJ-MERCER",
            ),
            "property_record": PropertyEvidence(
                source="mock_property_records",
                retrieved_at=found_at,
                property_type=PropertyType.SINGLE_FAMILY,
                year_built=2015,
                living_area_sqft=1800,
                construction_type=ConstructionType.FRAME,
            ),
            "hazard": HazardEvidence(
                source="mock_hazard_data", retrieved_at=found_at, environmental_score=20
            ),
            "claims": ClaimsEvidence(
                source="mock_claims_history",
                retrieved_at=found_at,
                prior_claims_count_5yr=0,
            ),
            **evidence,
        }
        gaps = tuple(
            EvidenceGap(lookup=lookup, reason=GapReason.NOT_FOUND, message="no record")
            for lookup in Lookup
            if found[lookup.value] is None
        )
        return EnrichmentResult(
            case_id=case_id,
            discrepancies=found.pop("discrepancies", ()),
            gaps=gaps,
            **found,
        )

    return _make


@pytest.fixture
def make_risk_assessment(
    make_application: Callable[..., NormalizedApplication],
    make_enrichment: Callable[..., EnrichmentResult],
) -> Callable[..., RiskAssessment]:
    """Build the assessment of one case under the ho3_v2 rules.

    With nothing passed the case has nothing against it. A test passes the
    evidence and the answers it changes.
    """

    def _make(evidence: dict[str, Any] | None = None, **answers: Any) -> RiskAssessment:
        enrichment = make_enrichment(**(evidence or {}))
        computed = assess(
            make_application(**answers),
            enrichment,
            assessment_year=2026,
            rules=load_rules(HO3_V2_PATH),
        )
        return RiskAssessment.model_validate(
            {
                **{
                    name: getattr(computed, name)
                    for name in PolicyAssessment.model_fields
                },
                "case_id": enrichment.case_id,
                "discrepancies": enrichment.discrepancies,
                "gaps": enrichment.gaps,
                "explanations": tuple(
                    FactorExplanation(factor=factor, text=f"About {factor.value}.")
                    for factor in RiskFactor
                ),
            }
        )

    return _make


@pytest.fixture(scope="session")
def span_exporter():
    """Collects every OpenTelemetry span the code under test produces."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return exporter


@pytest.fixture
def spans(span_exporter):
    """Call it for the spans one test has produced, in the order they finished."""
    span_exporter.clear()
    return span_exporter.get_finished_spans
