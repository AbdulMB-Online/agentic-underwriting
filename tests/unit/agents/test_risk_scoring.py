import json
from datetime import UTC, datetime
from typing import Any

import pytest

from agentic_underwriting.agents.risk_scoring import (
    INSTRUCTIONS,
    MAX_EXPLANATION_CHARACTERS,
    RiskExplanationDraft,
    risk_scoring_agent,
)
from agentic_underwriting.contracts.application import (
    Condition,
    ConstructionType,
    TriState,
)
from agentic_underwriting.contracts.enrichment import (
    Discrepancy,
    PropertyEvidence,
    PropertyType,
)
from agentic_underwriting.contracts.risk import (
    RiskAssessment,
    RiskFactor,
    RiskScoringInput,
)
from agentic_underwriting.model.fake import FakeModel
from agentic_underwriting.model.interface import (
    ModelInvalidOutputError,
    ModelUnavailableError,
)
from agentic_underwriting.policy.assessment import PolicyAssessment, assess
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules

RULES = load_rules(HO3_V2_PATH)
ASSESSMENT_YEAR = 2026

# A record that says the home is older than the applicant declared (2015).
OLDER_ON_RECORD = PropertyEvidence(
    source="mock_property_records",
    retrieved_at=datetime(2026, 12, 3, 14, 0, tzinfo=UTC),
    property_type=PropertyType.SINGLE_FAMILY,
    year_built=1962,
    living_area_sqft=1800,
    construction_type=ConstructionType.FRAME,
)
YEAR_BUILT_DIFFERS = Discrepancy(
    question="year_built", declared=2015, found=1962, source="mock_property_records"
)


def _notes(*factors: RiskFactor, **texts: str) -> RiskExplanationDraft:
    """A draft with one note per factor, all four when none is named."""
    return RiskExplanationDraft.model_validate(
        {
            "explanations": [
                {
                    "factor": factor,
                    "text": texts.get(factor.value, f"About the {factor.value} score."),
                }
                for factor in factors or tuple(RiskFactor)
            ]
        }
    )


@pytest.fixture
def case(make_application, make_enrichment):
    """The input for one case, with any answers or evidence changed."""

    def _case(
        answers: dict[str, Any] | None = None, **evidence: Any
    ) -> RiskScoringInput:
        return RiskScoringInput(
            case_id="case-001",
            application=make_application(**(answers or {})),
            enrichment=make_enrichment(**evidence),
            assessment_year=ASSESSMENT_YEAR,
        )

    return _case


def _run(risk_scoring_input: RiskScoringInput, model: FakeModel) -> RiskAssessment:
    return risk_scoring_agent(risk_scoring_input, model=model, rules=RULES)


# ---------- What the agent hands back ----------


def test_risk_scoring_agent_returns_what_the_policy_engine_computed(case):
    older = case(property_record=OLDER_ON_RECORD)
    computed = assess(
        older.application,
        older.enrichment,
        assessment_year=ASSESSMENT_YEAR,
        rules=RULES,
    )

    assessment = _run(older, FakeModel(_notes()))

    assert assessment.model_dump(include=set(PolicyAssessment.model_fields)) == (
        computed.model_dump()
    )


def test_risk_scoring_agent_passes_on_what_enrichment_could_not_settle(case):
    unsettled = case(hazard=None, discrepancies=(YEAR_BUILT_DIFFERS,))

    assessment = _run(unsettled, FakeModel(_notes()))

    assert (assessment.discrepancies, assessment.gaps) == (
        unsettled.enrichment.discrepancies,
        unsettled.enrichment.gaps,
    )


def test_risk_scoring_agent_returns_the_explanations_in_factor_order(case):
    out_of_order = _notes(
        RiskFactor.SAFETY,
        RiskFactor.CLAIMS,
        RiskFactor.STRUCTURAL,
        RiskFactor.ENVIRONMENTAL,
        claims="No claims on record.",
    )

    assessment = _run(case(), FakeModel(out_of_order))

    assert [(note.factor, note.text) for note in assessment.explanations] == [
        (RiskFactor.STRUCTURAL, "About the structural score."),
        (RiskFactor.ENVIRONMENTAL, "About the environmental score."),
        (RiskFactor.CLAIMS, "No claims on record."),
        (RiskFactor.SAFETY, "About the safety score."),
    ]


# ---------- What the agent asks the model ----------


def test_risk_scoring_agent_asks_the_model_once_for_the_explanations(case):
    model = FakeModel(_notes())

    _run(case(), model)

    assert [(asked.instructions, asked.output_type) for asked in model.requests] == [
        (INSTRUCTIONS, RiskExplanationDraft)
    ]


def test_risk_scoring_agent_content_shows_the_values_that_were_scored(case):
    model = FakeModel(_notes())

    _run(case(property_record=OLDER_ON_RECORD), model)

    content = json.loads(model.requests[0].content)
    assert (
        content["scored_inputs"]["structural"]["building_age_years"],
        content["adjustments"],
    ) == (
        64,
        [
            {
                "question": "year_built",
                "declared": 2015,
                "scored": 1962,
                "source": "mock_property_records",
                "reason": "higher_risk_than_declared",
            }
        ],
    )


def test_risk_scoring_agent_content_shows_the_score_both_ways(case):
    model = FakeModel(_notes())

    assessment = _run(case(property_record=OLDER_ON_RECORD), model)

    content = json.loads(model.requests[0].content)
    assert (content["score"]["total"], content["score_as_declared"]["total"]) == (
        assessment.score.total,
        assessment.score_as_declared.total,
    )


def test_risk_scoring_agent_content_says_when_the_score_is_provisional(case):
    model = FakeModel(_notes())

    _run(case(hazard=None), model)

    content = json.loads(model.requests[0].content)
    assert (content["score"]["provisional"], content["adjustments"][0]["reason"]) == (
        True,
        "assumed_for_missing",
    )


def test_risk_scoring_agent_content_keeps_the_answer_of_an_assumed_part(case):
    # A part and the answer behind it can share a name, as known damage does.
    # The part's assumed score must not replace the answer.
    unanswered = {
        "known_damage": TriState.UNKNOWN,
        "smoke_detectors": TriState.UNKNOWN,
        "swimming_pool": TriState.UNKNOWN,
    }
    model = FakeModel(_notes())

    _run(case(unanswered), model)

    inputs = json.loads(model.requests[0].content)["scored_inputs"]
    assert (
        inputs["structural"]["known_damage"],
        inputs["safety"]["smoke_detectors"],
        inputs["safety"]["swimming_pool"],
    ) == ("unknown", "unknown", "unknown")


def test_risk_scoring_agent_content_shows_what_each_input_scored_and_its_weight(case):
    answers = {"roof_condition": Condition.FAIR, "known_damage": TriState.YES}
    model = FakeModel(_notes())

    _run(case(answers), model)

    assert json.loads(model.requests[0].content)["input_scores"] == {
        "structural": {
            "roof": {"score": 50, "weight_percent": 35},
            "electrical": {"score": 0, "weight_percent": 15},
            "plumbing": {"score": 0, "weight_percent": 15},
            "building_age": {"score": 0, "weight_percent": 15},
            "known_damage": {"score": 100, "weight_percent": 20},
        },
        "environmental": {"environmental_score": {"score": 20, "weight_percent": 100}},
        "claims": {"prior_claims_count_5yr": {"score": 0, "weight_percent": 100}},
        "safety": {
            "smoke_detectors": {"score": 0, "weight_percent": 40},
            "swimming_pool": {"score": 0, "weight_percent": 60},
        },
    }


@pytest.mark.parametrize(
    "answers",
    [
        {
            "roof_condition": Condition.FAIR,
            "plumbing_condition": Condition.POOR,
            "known_damage": TriState.YES,
            "swimming_pool": TriState.YES,
        },
        # A blank roof year is scored from the year the home was built.
        {"roof_replacement_year": None, "year_built": 2000},
    ],
    ids=["several_inputs_scored", "roof_year_taken_from_year_built"],
)
def test_risk_scoring_agent_input_scores_add_up_to_the_score_of_their_part(
    case, answers
):
    model = FakeModel(_notes())

    assessment = _run(case(answers), model)

    def mixed(part: str) -> float:
        inputs = json.loads(model.requests[0].content)["input_scores"][part]
        weighted: float = sum(
            scored["score"] * scored["weight_percent"] for scored in inputs.values()
        )
        return weighted / 100

    # If the two ever disagree, the explanation would describe a score the
    # rules did not give.
    assert (mixed("structural"), mixed("safety")) == (
        assessment.score.structural,
        assessment.score.safety,
    )


def test_risk_scoring_agent_input_that_cannot_be_scored_has_no_input_score(case):
    model = FakeModel(_notes())

    _run(case({"known_damage": TriState.UNKNOWN}), model)

    structural = json.loads(model.requests[0].content)["input_scores"]["structural"]
    assert structural["known_damage"] == {"score": None, "weight_percent": 20}


def test_risk_scoring_agent_content_holds_no_applicant_details(case):
    city_differs = Discrepancy(
        question="city",
        declared="Trenton",
        found="Princeton",
        source="mock_address_lookup",
    )
    model = FakeModel(_notes())

    _run(case(discrepancies=(city_differs,)), model)

    content = model.requests[0].content
    details = ("Alex Sample", "100 Example Street", "Princeton", "Trenton", "08540")
    assert [detail for detail in details if detail in content] == []


# ---------- A model answer that cannot be used ----------


@pytest.mark.parametrize(
    "draft",
    [
        _notes(RiskFactor.STRUCTURAL, RiskFactor.ENVIRONMENTAL, RiskFactor.CLAIMS),
        _notes(*RiskFactor, RiskFactor.CLAIMS),
        _notes(claims="   "),
        _notes(claims="x" * (MAX_EXPLANATION_CHARACTERS + 1)),
    ],
    ids=["factor_missing", "factor_twice", "blank_text", "text_too_long"],
)
def test_risk_scoring_agent_explanations_that_do_not_fit_raise_invalid_output(
    case, draft
):
    with pytest.raises(ModelInvalidOutputError):
        _run(case(), FakeModel(draft))


def test_risk_scoring_agent_explanation_at_the_length_limit_is_accepted(case):
    longest = "x" * MAX_EXPLANATION_CHARACTERS

    assessment = _run(case(), FakeModel(_notes(claims=longest)))

    assert assessment.explanations[2].text == longest


def test_risk_scoring_agent_model_error_is_passed_on(case):
    model = FakeModel(ModelUnavailableError("service is down"))

    with pytest.raises(ModelUnavailableError, match="service is down"):
        _run(case(), model)
