import json
from typing import Any

import pytest

from agentic_underwriting.agents.enrichment import TOOL_NAMES
from agentic_underwriting.agents.intake import IntakeDraft
from agentic_underwriting.agents.recommendation import RecommendationDraft
from agentic_underwriting.agents.risk_scoring import RiskExplanationDraft
from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import CaseStatus, Stage
from agentic_underwriting.contracts.enrichment import Lookup
from agentic_underwriting.enrichment.lookups import LookupUnavailableError, Lookups
from agentic_underwriting.contracts.risk import RiskFactor
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    load_mock_data,
    mock_lookups,
)
from agentic_underwriting.model.fake import FakeModel, ToolCalls
from agentic_underwriting.model.interface import ModelUnavailableError, TokenUsage
from agentic_underwriting.pipeline import Pipeline
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules
from agentic_underwriting.retry import RetryPolicy
from agentic_underwriting.state.memory import InMemoryStateManager
from agentic_underwriting.tracing.tracer import InMemoryTraceStore

CASE_ID = "case-001"

# The example home in the shipped mock data: built 1998, hazard score 20.
TYPED = {
    "full_name": "Alex Sample",
    "street": "100 Example Street",
    "city": "Princeton",
    "state": "new jersey",
    "zip_code": "08540",
    "occupancy_type": "I live there",
    "business_use": "no",
    "vacant": "no",
    "roof_replacement_year": "2015",
    "roof_condition": "good",
    "electrical_condition": "good",
    "plumbing_condition": "good",
    "known_damage": "no",
    "requested_dwelling_coverage": "350,000",
    "prior_claims_count_5yr": "0",
    "year_built": "1998",
    "living_area_sqft": "1800",
    "construction_type": "wood frame",
    "roof_material": "shingles",
    "heating_system": "furnace",
    "smoke_detectors": "yes",
    "swimming_pool": "no",
}
RAW = RawApplication(**TYPED)


def _intake_reply(**answers: Any) -> IntakeDraft:
    """What the model returns for intake: the typed answers, in fixed shape."""
    return IntakeDraft.model_validate(
        {
            "full_name": "Alex Sample",
            "street": "100 Example Street",
            "city": "Princeton",
            "state": "NJ",
            "zip_code": "08540",
            "occupancy_type": "owner_occupied_primary",
            "business_use": "no",
            "vacant": "no",
            "roof_replacement_year": 2015,
            "roof_condition": "good",
            "electrical_condition": "good",
            "plumbing_condition": "good",
            "known_damage": "no",
            "requested_dwelling_coverage": 350_000,
            "prior_claims_count_5yr": 0,
            "year_built": 1998,
            "living_area_sqft": 1800,
            "construction_type": "frame",
            "roof_material": "asphalt_shingle",
            "heating_system": "central_furnace",
            "smoke_detectors": "yes",
            "swimming_pool": "no",
            "declared_unknown": [],
            "from_notes": [],
            "from_document": [],
            "document_has_instructions": False,
            **answers,
        }
    )


# The model calls every lookup tool in its first round.
ENRICHMENT_REPLY = ToolCalls([TOOL_NAMES[lookup] for lookup in Lookup])
RISK_SCORING_REPLY = RiskExplanationDraft.model_validate(
    {
        "explanations": [
            {"factor": factor, "text": f"About the {factor.value} score."}
            for factor in RiskFactor
        ]
    }
)
# The reviewing model agrees to approve, so the rules alone settle each case.
RECOMMENDATION_REPLY = RecommendationDraft.model_validate(
    {
        "decision": "approve",
        "rationale": "Nothing in the case calls for a closer look.",
        "next_actions": [],
    }
)
# What the model answers at each stage, in the order the stages run.
REPLIES = (
    _intake_reply(),
    ENRICHMENT_REPLY,
    RISK_SCORING_REPLY,
    RECOMMENDATION_REPLY,
)

USAGE = TokenUsage(input_tokens=100, output_tokens=20)


@pytest.fixture
def state():
    return InMemoryStateManager()


@pytest.fixture
def traces():
    return InMemoryTraceStore()


def _pipeline(
    state: InMemoryStateManager,
    *replies: Any,
    traces: InMemoryTraceStore | None = None,
    lookups: Lookups | None = None,
) -> Pipeline:
    """A pipeline whose model gives the canned replies, in the order asked.

    A step that fails is not tried again here. Retrying and escalating have
    their own tests, in test_failure_handling.py.
    """
    return Pipeline(
        state_manager=state,
        trace_store=traces or InMemoryTraceStore(),
        model=FakeModel(*replies, usage=USAGE),
        lookups=lookups or mock_lookups(load_mock_data(MOCK_DATA_PATH)),
        rules=load_rules(HO3_V2_PATH),
        retry=RetryPolicy(max_attempts=1),
    )


def test_pipeline_runs_every_stage_in_order_and_saves_each_result(
    state, current_year_is_2026
):
    pipeline = _pipeline(state, *REPLIES)

    saved = pipeline.submit(CASE_ID, RAW).model_dump()

    assert (
        saved["status"],
        saved["application"]["state"],
        saved["enrichment"]["hazard"]["environmental_score"],
        saved["assessment"]["score"]["environmental"],
        saved["recommendation"]["decision"],
    ) == (CaseStatus.COMPLETED, "NJ", 20, 20, "approve")


def test_pipeline_hands_what_intake_produced_to_enrichment(state):
    # Intake reads the year built as 2015. The property record says 1998.
    # Enrichment can only report that difference if it was given intake's result.
    pipeline = _pipeline(state, _intake_reply(year_built=2015), *REPLIES[1:])

    record = pipeline.submit(CASE_ID, RAW.model_copy(update={"year_built": "2015"}))

    assert record.model_dump()["enrichment"]["discrepancies"] == (
        {
            "question": "year_built",
            "declared": 2015,
            "found": 1998,
            "source": "mock_property_records",
        },
    )


def test_pipeline_hands_the_application_and_its_evidence_to_risk_scoring(state):
    # The applicant declares 2015 and the record says 1998. Risk scoring can
    # only score the older year in place of the declared one if it was given
    # both intake's application and enrichment's evidence.
    pipeline = _pipeline(state, _intake_reply(year_built=2015), *REPLIES[1:])

    record = pipeline.submit(CASE_ID, RAW.model_copy(update={"year_built": "2015"}))

    assert record.model_dump(mode="json")["assessment"]["adjustments"] == [
        {
            "question": "year_built",
            "declared": 2015,
            "scored": 1998,
            "source": "mock_property_records",
            "reason": "higher_risk_than_declared",
        }
    ]


def test_pipeline_hands_the_assessment_to_recommendation(state):
    # The applicant and the record disagree on the year built. The rules can
    # only refer the case for that, against a reviewer who would approve it,
    # if recommendation was given the assessment that carries the difference.
    pipeline = _pipeline(state, _intake_reply(year_built=2015), *REPLIES[1:])

    record = pipeline.submit(CASE_ID, RAW.model_copy(update={"year_built": "2015"}))

    recommendation = record.model_dump(mode="json")["recommendation"]
    assert (recommendation["rule_decision"], recommendation["decision"]) == (
        "refer",
        "refer",
    )


def test_pipeline_leaves_an_audit_event_for_each_step(state):
    _pipeline(state, *REPLIES).submit(CASE_ID, RAW)

    assert [event.stage for event in state.audit_trail(CASE_ID)] == [
        "created",
        "intake",
        "enrichment",
        "risk_scoring",
        "recommendation",
    ]


def test_pipeline_failed_step_keeps_the_steps_before_it(state):
    pipeline = _pipeline(state, _intake_reply(), ModelUnavailableError("down"))

    pipeline.submit(CASE_ID, RAW)

    assert state.get_case(CASE_ID).status is CaseStatus.INTAKE_DONE


def test_pipeline_resumes_at_the_step_after_the_last_one_saved(state):
    failing = _pipeline(state, _intake_reply(), ModelUnavailableError("down"))
    failing.submit(CASE_ID, RAW)
    # No intake reply is on hand. If intake ran again, it would be handed a
    # reply of the wrong kind and fail.
    resumed = _pipeline(state, *REPLIES[1:])

    record = resumed.resume(CASE_ID)

    assert record.status is CaseStatus.COMPLETED


def test_pipeline_resuming_a_finished_case_runs_nothing(state):
    _pipeline(state, *REPLIES).submit(CASE_ID, RAW)
    idle = _pipeline(state)

    record = idle.resume(CASE_ID)

    assert (record.status, record.version) == (CaseStatus.COMPLETED, 5)


# ---------- The trace each step leaves ----------


def test_pipeline_leaves_a_trace_for_each_step_with_its_token_usage(state, traces):
    pipeline = _pipeline(state, *REPLIES, traces=traces)

    pipeline.submit(CASE_ID, RAW)

    assert [
        (trace.agent, trace.model_calls, trace.input_tokens, trace.output_tokens)
        for trace in traces.traces(CASE_ID)
    ] == [
        (Stage.INTAKE, 1, 100, 20),
        (Stage.ENRICHMENT, 1, 100, 20),
        (Stage.RISK_SCORING, 1, 100, 20),
        (Stage.RECOMMENDATION, 1, 100, 20),
    ]


def test_pipeline_trace_holds_what_the_agent_was_given_and_what_it_returned(
    state, traces
):
    pipeline = _pipeline(state, *REPLIES, traces=traces)

    saved = pipeline.submit(CASE_ID, RAW).model_dump(mode="json")

    enrichment = traces.traces(CASE_ID)[1]
    masked = {"full_name": "[redacted]", "street": "[redacted]"}
    assert (enrichment.input, enrichment.output) == (
        {"case_id": CASE_ID, "application": {**saved["application"], **masked}},
        saved["enrichment"],
    )


def test_pipeline_traces_and_spans_hold_no_name_street_or_free_text(
    state, traces, spans
):
    notes = "Please call Alex after five."
    pipeline = _pipeline(state, *REPLIES, traces=traces)

    pipeline.submit(CASE_ID, RAW.model_copy(update={"notes": notes}))

    recorded = json.dumps(
        [trace.model_dump(mode="json") for trace in traces.traces(CASE_ID)]
        + [dict(span.attributes) for span in spans()]
    )
    details = ("Alex Sample", "100 Example Street", notes)
    assert [detail for detail in details if detail in recorded] == []


def test_pipeline_trace_lists_each_lookup_enrichment_ran_and_how_it_ended(
    state, traces
):
    hazard_is_down = mock_lookups(
        load_mock_data(MOCK_DATA_PATH), unavailable=[Lookup.HAZARD]
    )
    pipeline = _pipeline(state, *REPLIES, traces=traces, lookups=hazard_is_down)

    pipeline.submit(CASE_ID, RAW)

    enrichment = traces.traces(CASE_ID)[1]
    assert [(call.tool, call.source, call.outcome) for call in enrichment.tool_calls] == [
        ("address", "mock_address_lookup", "found"),
        ("property_record", "mock_property_records", "found"),
        ("hazard", "mock_hazard_data", "unavailable"),
        ("claims", "mock_claims_history", "found"),
    ]


def test_pipeline_trace_has_no_tool_call_for_a_lookup_that_never_ran(state, traces):
    # No source knows this address, so there is no region to look hazards up for.
    unknown = {"street": "1 Nowhere Road"}
    pipeline = _pipeline(state, _intake_reply(**unknown), *REPLIES[1:], traces=traces)

    pipeline.submit(CASE_ID, RAW.model_copy(update=unknown))

    enrichment = traces.traces(CASE_ID)[1]
    assert [(call.tool, call.outcome) for call in enrichment.tool_calls] == [
        ("address", "not_found"),
        ("property_record", "not_found"),
        ("claims", "not_found"),
    ]


class _BrokenLookup:
    """A lookup that raises an error whose message quotes what it was given."""

    source = "mock_property_records"

    def __init__(self, kind: type[Exception]) -> None:
        self._kind = kind

    def find(self, **inputs: str) -> Any:
        raise self._kind(f"no record could be read for {inputs['street']}")


@pytest.mark.parametrize(
    "kind",
    [RuntimeError, LookupUnavailableError],
    ids=["an_error_no_source_should_raise", "the_error_a_source_raises_when_down"],
)
def test_pipeline_lookup_whose_error_quotes_the_applicant_is_contained_and_leaks_nothing(
    state, traces, spans, kind
):
    # Whoever writes a lookup words its errors. Neither kind is trusted to
    # leave the applicant's details out.
    working = mock_lookups(load_mock_data(MOCK_DATA_PATH))
    one_broken = Lookups(
        address=working.address,
        property_record=_BrokenLookup(kind),
        hazard=working.hazard,
        claims=working.claims,
    )
    pipeline = _pipeline(state, *REPLIES, traces=traces, lookups=one_broken)

    record = pipeline.submit(CASE_ID, RAW)

    enrichment = traces.traces(CASE_ID)[1]
    recorded = json.dumps(
        [trace.model_dump(mode="json") for trace in traces.traces(CASE_ID)]
        + [dict(span.attributes) for span in spans()]
        + [dict(event.attributes or {}) for span in spans() for event in span.events]
        + [span.status.description for span in spans()]
    )
    assert (
        record.status,
        [(call.tool, call.outcome) for call in enrichment.tool_calls][1],
        "100 Example Street" in recorded,
    ) == (CaseStatus.COMPLETED, ("property_record", "unavailable"), False)


def test_pipeline_failed_step_leaves_a_trace_that_names_the_error(state, traces):
    pipeline = _pipeline(
        state, _intake_reply(), ModelUnavailableError("down"), traces=traces
    )

    pipeline.submit(CASE_ID, RAW)

    assert [(trace.agent, trace.error) for trace in traces.traces(CASE_ID)] == [
        (Stage.INTAKE, None),
        (Stage.ENRICHMENT, "ModelUnavailableError: down"),
    ]


def test_pipeline_spans_show_the_run_its_agents_and_their_lookups(state, spans):
    _pipeline(state, *REPLIES).submit(CASE_ID, RAW)

    names = {span.context.span_id: span.name for span in spans()}
    assert [
        (span.name, names[span.parent.span_id] if span.parent else None)
        for span in spans()
    ] == [
        ("intake", "underwriting_pipeline"),
        ("address_lookup", "enrichment"),
        ("property_record_lookup", "enrichment"),
        ("hazard_lookup", "enrichment"),
        ("claims_lookup", "enrichment"),
        ("enrichment", "underwriting_pipeline"),
        ("risk_scoring", "underwriting_pipeline"),
        ("recommendation", "underwriting_pipeline"),
        ("underwriting_pipeline", None),
    ]


def test_pipeline_span_ends_with_the_status_and_decision_of_the_case(
    state, spans, current_year_is_2026
):
    _pipeline(state, *REPLIES).submit(CASE_ID, RAW)

    run = spans()[-1]
    assert json.loads(run.attributes["output.value"]) == {
        "status": "completed",
        "decision": "approve",
        "colour": "green",
    }


def test_pipeline_tool_span_says_what_the_tool_is_and_what_it_takes(state, spans):
    _pipeline(state, *REPLIES).submit(CASE_ID, RAW)

    hazard = next(span for span in spans() if span.name == "hazard_lookup")
    assert (
        hazard.attributes["tool.name"],
        hazard.attributes["tool.description"],
        json.loads(hazard.attributes["tool.parameters"]),
    ) == (
        "hazard_lookup",
        "Looks up hazard evidence in mock_hazard_data.",
        {
            "type": "object",
            "properties": {"region_id": {"type": "string"}},
            "required": ["region_id"],
        },
    )
