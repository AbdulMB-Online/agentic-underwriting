import json
from datetime import UTC, datetime
from typing import Any

import pytest

from agentic_underwriting.agents.enrichment import (
    INSTRUCTIONS,
    MAX_STEPS,
    TOOL_NAMES,
    enrichment_agent,
)
from agentic_underwriting.contracts.application import ConstructionType
from agentic_underwriting.contracts.enrichment import (
    AddressEvidence,
    ClaimsEvidence,
    Discrepancy,
    EnrichmentInput,
    EnrichmentResult,
    EvidenceGap,
    GapReason,
    HazardEvidence,
    Lookup,
    PropertyEvidence,
    PropertyType,
)
from agentic_underwriting.enrichment.lookups import LookupUnavailableError, Lookups
from agentic_underwriting.enrichment.mock import MockData, mock_lookups
from agentic_underwriting.model.fake import FakeModel, ToolCalls
from agentic_underwriting.model.interface import ModelUnavailableError

LOOKED_UP_AT = datetime(2026, 12, 3, 14, 0, tzinfo=UTC)

# What the four mocked sources hold. It agrees with the shared application
# fixture, so a test changes only the answer or the record it is about.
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
            "year_built": 2015,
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
            "prior_claims_count_5yr": 0,
        }
    ],
}

ADDRESS = AddressEvidence(
    source="mock_address_lookup",
    retrieved_at=LOOKED_UP_AT,
    city="Princeton",
    county="Mercer County",
    state="NJ",
    zip_code="08540",
    region_id="NJ-MERCER",
)
PROPERTY = PropertyEvidence(
    source="mock_property_records",
    retrieved_at=LOOKED_UP_AT,
    property_type=PropertyType.SINGLE_FAMILY,
    year_built=2015,
    living_area_sqft=1800,
    construction_type=ConstructionType.FRAME,
)
HAZARD = HazardEvidence(
    source="mock_hazard_data", retrieved_at=LOOKED_UP_AT, environmental_score=20
)
CLAIMS = ClaimsEvidence(
    source="mock_claims_history", retrieved_at=LOOKED_UP_AT, prior_claims_count_5yr=0
)

EVERY_LOOKUP = tuple(Lookup)


class _Counted:
    """Wraps one lookup and counts how often it is run."""

    def __init__(self, lookup: Any) -> None:
        self._lookup = lookup
        self.source: str = lookup.source
        self.runs = 0

    def find(self, **arguments: str) -> Any:
        self.runs += 1
        return self._lookup.find(**arguments)


def _lookups(*unavailable: Lookup, **changed_data: Any) -> Lookups:
    return mock_lookups(
        MockData.model_validate({**DATA, **changed_data}),
        clock=lambda: LOOKED_UP_AT,
        unavailable=unavailable,
    )


def _asks_for(*rounds: tuple[Lookup, ...]) -> FakeModel:
    """A model that calls the tools of the given lookups, one group per round."""
    return FakeModel(
        ToolCalls(*([TOOL_NAMES[lookup] for lookup in calls] for calls in rounds))
    )


def _told(model: FakeModel) -> list[tuple[str, str]]:
    """Each tool the model called and what it was told, in order."""
    return model.tool_runs[0].results


def _gap(result: EnrichmentResult, lookup: Lookup) -> EvidenceGap:
    return next(gap for gap in result.gaps if gap.lookup is lookup)


def _reasons(result: EnrichmentResult) -> dict[Lookup, GapReason]:
    return {gap.lookup: gap.reason for gap in result.gaps}


@pytest.fixture
def enrich(make_application):
    """Run the agent on the shared application, with any answers changed."""

    def _enrich(
        model: FakeModel, lookups: Lookups | None = None, **answers: Any
    ) -> EnrichmentResult:
        enrichment_input = EnrichmentInput(
            case_id="case-001", application=make_application(**answers)
        )
        return enrichment_agent(
            enrichment_input, model=model, lookups=lookups or _lookups()
        )

    return _enrich


# ---------- Every lookup finds its record ----------


def test_enrichment_agent_every_lookup_requested_returns_all_the_evidence(enrich):
    result = enrich(_asks_for(EVERY_LOOKUP))

    assert result == EnrichmentResult(
        case_id="case-001",
        address=ADDRESS,
        property_record=PROPERTY,
        hazard=HAZARD,
        claims=CLAIMS,
        discrepancies=(),
        gaps=(),
    )


def test_enrichment_agent_stops_asking_once_every_lookup_has_an_outcome(enrich):
    model = _asks_for(EVERY_LOOKUP, EVERY_LOOKUP)

    enrich(model)

    # The second round is never played: there are four calls, not eight.
    assert len(_told(model)) == 4


def test_enrichment_agent_lookups_spread_over_rounds_return_all_the_evidence(enrich):
    model = _asks_for(
        (Lookup.ADDRESS,), (Lookup.HAZARD, Lookup.PROPERTY_RECORD, Lookup.CLAIMS)
    )

    result = enrich(model)

    assert (result.address, result.property_record, result.hazard, result.claims) == (
        ADDRESS,
        PROPERTY,
        HAZARD,
        CLAIMS,
    )


# ---------- What the agent asks the model ----------


def test_enrichment_agent_offers_the_model_one_tool_for_each_lookup(enrich):
    model = _asks_for(EVERY_LOOKUP)

    enrich(model)

    assert [(run.instructions, run.tools) for run in model.tool_runs] == [
        (
            INSTRUCTIONS,
            (
                "address_lookup",
                "property_record_lookup",
                "hazard_lookup",
                "claims_lookup",
            ),
        )
    ]


def test_enrichment_agent_content_shows_what_can_run(enrich):
    model = _asks_for(EVERY_LOOKUP)

    enrich(model)

    assert json.loads(model.tool_runs[0].content) == {
        "inputs_available": {
            "full_name": True,
            "street": True,
            "city": True,
            "state": True,
            "zip_code": True,
            "region_id": False,
        },
        "lookups": {
            "address": {
                "tool": "address_lookup",
                "needs": ["street", "city", "state", "zip_code"],
                "status": "not_run",
            },
            "property_record": {
                "tool": "property_record_lookup",
                "needs": ["street", "zip_code"],
                "status": "not_run",
            },
            "hazard": {
                "tool": "hazard_lookup",
                "needs": ["region_id"],
                "status": "not_run",
            },
            "claims": {
                "tool": "claims_lookup",
                "needs": ["full_name", "street", "zip_code"],
                "status": "not_run",
            },
        },
        "max_rounds": MAX_STEPS,
    }


def test_enrichment_agent_tells_the_model_how_each_lookup_ended(enrich):
    model = _asks_for(EVERY_LOOKUP)

    enrich(model, _lookups(Lookup.CLAIMS, property_records=[]))

    assert _told(model) == [
        ("address_lookup", "found"),
        ("property_record_lookup", "not_found"),
        ("hazard_lookup", "found"),
        ("claims_lookup", "unavailable"),
    ]


def test_enrichment_agent_shows_the_model_no_applicant_details(enrich):
    model = _asks_for(EVERY_LOOKUP)

    enrich(model)

    shown = model.tool_runs[0].content + json.dumps(_told(model))
    assert ("Alex Sample" in shown, "100 Example Street" in shown) == (False, False)


# ---------- Code decides what really runs ----------


def test_enrichment_agent_lookup_never_requested_is_reported_as_not_requested(enrich):
    result = enrich(_asks_for((Lookup.ADDRESS,), ()))

    assert _reasons(result) == {
        Lookup.PROPERTY_RECORD: GapReason.NOT_REQUESTED,
        Lookup.HAZARD: GapReason.NOT_REQUESTED,
        Lookup.CLAIMS: GapReason.NOT_REQUESTED,
    }


def test_enrichment_agent_hazard_called_before_the_address_is_told_to_wait(enrich):
    model = _asks_for((Lookup.HAZARD, Lookup.ADDRESS), ())

    enrich(model)

    assert _told(model)[0] == (
        "hazard_lookup",
        "cannot run yet: region_id is not known until address_lookup has found "
        "the address",
    )


def test_enrichment_agent_hazard_told_to_wait_runs_when_called_again(enrich):
    model = _asks_for((Lookup.HAZARD, Lookup.ADDRESS), (Lookup.HAZARD,), ())

    result = enrich(model)

    assert result.hazard == HAZARD


def test_enrichment_agent_lookup_called_twice_runs_once(enrich):
    lookups = _lookups()
    address = _Counted(lookups.address)
    counted = Lookups(
        address=address,
        property_record=lookups.property_record,
        hazard=lookups.hazard,
        claims=lookups.claims,
    )
    model = _asks_for((Lookup.ADDRESS, Lookup.ADDRESS), (Lookup.ADDRESS,), ())

    enrich(model, counted)

    assert address.runs == 1


def test_enrichment_agent_asks_the_model_no_more_than_the_round_limit(enrich):
    model = _asks_for(*[(Lookup.HAZARD,)] * (MAX_STEPS + 2))

    enrich(model)

    assert len(_told(model)) == MAX_STEPS


# ---------- A lookup that produces nothing ----------


def test_enrichment_agent_source_with_no_record_is_reported_as_not_found(enrich):
    result = enrich(_asks_for(EVERY_LOOKUP), _lookups(property_records=[]))

    assert _gap(result, Lookup.PROPERTY_RECORD) == EvidenceGap(
        lookup=Lookup.PROPERTY_RECORD,
        reason=GapReason.NOT_FOUND,
        message="mock_property_records has no record",
    )


def test_enrichment_agent_source_that_is_down_is_reported_as_unavailable(enrich):
    result = enrich(_asks_for(EVERY_LOOKUP), _lookups(Lookup.CLAIMS))

    assert _gap(result, Lookup.CLAIMS) == EvidenceGap(
        lookup=Lookup.CLAIMS,
        reason=GapReason.UNAVAILABLE,
        message="mock_claims_history is unavailable",
    )


class _Broken:
    """A lookup with a fault of its own: it raises an error no source should."""

    source = "mock_property_records"

    def find(self, **inputs: str) -> Any:
        raise KeyError(f"no parser for the record of {inputs['street']}")


def test_enrichment_agent_lookup_that_fails_unexpectedly_is_a_gap_not_a_crash(enrich):
    working = _lookups()
    one_broken = Lookups(
        address=working.address,
        property_record=_Broken(),
        hazard=working.hazard,
        claims=working.claims,
    )

    result = enrich(_asks_for(EVERY_LOOKUP), one_broken)

    # The gap names the kind of error and not its message, which can quote
    # the applicant's details. The lookups after it still ran.
    assert (_gap(result, Lookup.PROPERTY_RECORD), result.hazard, result.claims) == (
        EvidenceGap(
            lookup=Lookup.PROPERTY_RECORD,
            reason=GapReason.UNAVAILABLE,
            message="mock_property_records failed unexpectedly (KeyError)",
        ),
        HAZARD,
        CLAIMS,
    )


class _SaysTooMuch:
    """A lookup that is down, and names the applicant's street when it says so."""

    source = "mock_property_records"

    def find(self, **inputs: str) -> Any:
        raise LookupUnavailableError(f"no reply for {inputs['street']}")


def test_enrichment_agent_gap_for_a_source_that_is_down_is_worded_by_the_agent(enrich):
    # Whoever writes a lookup words its error, and may name the applicant in
    # it. The gap says which source is down in the agent's own words.
    working = _lookups()
    one_down = Lookups(
        address=working.address,
        property_record=_SaysTooMuch(),
        hazard=working.hazard,
        claims=working.claims,
    )

    result = enrich(_asks_for(EVERY_LOOKUP), one_down)

    assert _gap(result, Lookup.PROPERTY_RECORD) == EvidenceGap(
        lookup=Lookup.PROPERTY_RECORD,
        reason=GapReason.UNAVAILABLE,
        message="mock_property_records is unavailable",
    )


def test_enrichment_agent_source_that_is_down_leaves_the_other_evidence(enrich):
    result = enrich(_asks_for(EVERY_LOOKUP), _lookups(Lookup.CLAIMS))

    assert (result.address, result.property_record, result.hazard) == (
        ADDRESS,
        PROPERTY,
        HAZARD,
    )


def test_enrichment_agent_lookup_without_its_application_answer_is_missing_input(
    enrich,
):
    result = enrich(_asks_for(EVERY_LOOKUP), full_name=None)

    assert _gap(result, Lookup.CLAIMS) == EvidenceGap(
        lookup=Lookup.CLAIMS,
        reason=GapReason.MISSING_INPUT,
        message="cannot run without full_name",
    )


def test_enrichment_agent_lookup_that_can_never_run_is_settled_without_the_model(
    enrich,
):
    everything_else = (Lookup.ADDRESS, Lookup.PROPERTY_RECORD, Lookup.HAZARD)
    model = _asks_for(everything_else, (Lookup.CLAIMS,))

    enrich(model, full_name=None)

    # The claims lookup can never run, so the work is finished after one
    # round and the model is not asked again.
    assert [tool for tool, _ in _told(model)] == [
        "address_lookup",
        "property_record_lookup",
        "hazard_lookup",
    ]


def test_enrichment_agent_with_nothing_that_can_run_does_not_ask_the_model(enrich):
    never_asked = FakeModel()

    enrich(never_asked, street=None)

    assert never_asked.tool_runs == []


def test_enrichment_agent_content_shows_a_lookup_that_can_never_run(enrich):
    model = _asks_for(EVERY_LOOKUP)

    enrich(model, full_name=None)

    content = json.loads(model.tool_runs[0].content)
    assert content["lookups"]["claims"]["status"] == "missing_input"


def test_enrichment_agent_missing_input_gap_names_every_answer_that_is_missing(
    enrich,
):
    result = enrich(_asks_for(EVERY_LOOKUP), street=None, zip_code=None)

    assert _gap(result, Lookup.PROPERTY_RECORD).message == (
        "cannot run without street and zip_code"
    )


def test_enrichment_agent_hazard_without_a_found_address_is_missing_input(enrich):
    result = enrich(_asks_for(EVERY_LOOKUP), street="1 Unknown Road")

    assert _gap(result, Lookup.HAZARD) == EvidenceGap(
        lookup=Lookup.HAZARD,
        reason=GapReason.MISSING_INPUT,
        message="cannot run without region_id",
    )


def test_enrichment_agent_address_not_found_on_the_last_step_settles_the_hazard(
    enrich,
):
    waiting_steps = [(Lookup.HAZARD,)] * (MAX_STEPS - 1)
    model = _asks_for(*waiting_steps, (Lookup.ADDRESS,))

    result = enrich(model, street="1 Unknown Road")

    assert _reasons(result)[Lookup.HAZARD] is GapReason.MISSING_INPUT


def test_enrichment_agent_gaps_are_listed_in_lookup_order(enrich):
    result = enrich(_asks_for(()))

    assert [gap.lookup for gap in result.gaps] == list(Lookup)


# ---------- Declared answers against found facts ----------


@pytest.mark.parametrize(
    ("declared_answer", "changed_data", "discrepancy"),
    [
        (
            {"year_built": 2018, "roof_replacement_year": 2020},
            {},
            Discrepancy(
                question="year_built",
                declared=2018,
                found=2015,
                source="mock_property_records",
            ),
        ),
        (
            {"living_area_sqft": 2400},
            {},
            Discrepancy(
                question="living_area_sqft",
                declared=2400,
                found=1800,
                source="mock_property_records",
            ),
        ),
        (
            {"construction_type": ConstructionType.MASONRY},
            {},
            Discrepancy(
                question="construction_type",
                declared="masonry",
                found="frame",
                source="mock_property_records",
            ),
        ),
        (
            {"prior_claims_count_5yr": 1},
            {},
            Discrepancy(
                question="prior_claims_count_5yr",
                declared=1,
                found=0,
                source="mock_claims_history",
            ),
        ),
        (
            {"state": "NY"},
            {},
            Discrepancy(
                question="state",
                declared="NY",
                found="NJ",
                source="mock_address_lookup",
            ),
        ),
        (
            {"city": "Trenton"},
            {},
            Discrepancy(
                question="city",
                declared="Trenton",
                found="Princeton",
                source="mock_address_lookup",
            ),
        ),
    ],
    ids=[
        "year_built",
        "living_area",
        "construction_type",
        "claims_count",
        "state",
        "city",
    ],
)
def test_enrichment_agent_declared_answer_that_differs_from_the_record_is_reported(
    enrich, declared_answer, changed_data, discrepancy
):
    result = enrich(
        _asks_for(EVERY_LOOKUP), _lookups(**changed_data), **declared_answer
    )

    assert result.discrepancies == (discrepancy,)


@pytest.mark.parametrize(
    "declared_answer",
    [
        {"year_built": None},
        {"living_area_sqft": None},
        {"construction_type": ConstructionType.UNKNOWN},
        {"prior_claims_count_5yr": None},
    ],
    ids=["year_built", "living_area", "construction_type", "claims_count"],
)
def test_enrichment_agent_answer_the_applicant_left_empty_is_not_a_discrepancy(
    enrich, declared_answer
):
    result = enrich(_asks_for(EVERY_LOOKUP), **declared_answer)

    assert result.discrepancies == ()


def test_enrichment_agent_city_typed_differently_is_not_a_discrepancy(enrich):
    result = enrich(_asks_for(EVERY_LOOKUP), city="PRINCETON")

    assert result.discrepancies == ()


def test_enrichment_agent_several_differences_are_all_reported(enrich):
    result = enrich(
        _asks_for(EVERY_LOOKUP),
        city="Trenton",
        living_area_sqft=2400,
        prior_claims_count_5yr=1,
    )

    assert [discrepancy.question for discrepancy in result.discrepancies] == [
        "city",
        "living_area_sqft",
        "prior_claims_count_5yr",
    ]


def test_enrichment_agent_fact_the_record_lacks_is_not_a_discrepancy(enrich):
    record_without_facts = {
        **DATA["property_records"][0],
        "year_built": None,
        "living_area_sqft": None,
        "construction_type": "unknown",
    }

    result = enrich(
        _asks_for(EVERY_LOOKUP), _lookups(property_records=[record_without_facts])
    )

    assert result.discrepancies == ()


# ---------- No answer from the model ----------


def test_enrichment_agent_model_error_is_passed_on(enrich):
    model = FakeModel(ModelUnavailableError("service is down"))

    with pytest.raises(ModelUnavailableError, match="service is down"):
        enrich(model)
