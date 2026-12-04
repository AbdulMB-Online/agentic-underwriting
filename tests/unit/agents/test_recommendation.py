import json
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_underwriting.agents.recommendation import (
    INSTRUCTIONS,
    MAX_ACTION_CHARACTERS,
    MAX_NEXT_ACTIONS,
    MAX_RATIONALE_CHARACTERS,
    RecommendationDraft,
    recommendation_agent,
)
from agentic_underwriting.contracts.application import TriState
from agentic_underwriting.contracts.enrichment import Discrepancy
from agentic_underwriting.contracts.recommendation import UnderwritingRecommendation
from agentic_underwriting.model.fake import FakeModel
from agentic_underwriting.model.interface import (
    ModelInvalidOutputError,
    ModelUnavailableError,
)
from agentic_underwriting.policy.decision import (
    Colour,
    Decision,
    DecisionReason,
    ReasonCode,
)


def _draft(
    decision: Decision = Decision.APPROVE, **changes: Any
) -> RecommendationDraft:
    return RecommendationDraft.model_validate(
        {
            "decision": decision,
            "rationale": "  The case is complete and the score is low.  ",
            "next_actions": ["  Issue the quote.  "],
            **changes,
        }
    )


# ---------- The decision ----------


def test_recommendation_agent_approves_when_the_rules_and_the_reviewer_agree(
    make_risk_assessment,
):
    recommendation = recommendation_agent(
        make_risk_assessment(), model=FakeModel(_draft())
    )

    assert recommendation == UnderwritingRecommendation(
        case_id="case-001",
        rules_version="ho3_v2",
        decision=Decision.APPROVE,
        colour=Colour.GREEN,
        rule_decision=Decision.APPROVE,
        reviewer_decision=Decision.APPROVE,
        reasons=(),
        rationale="The case is complete and the score is low.",
        next_actions=("Issue the quote.",),
    )


def test_recommendation_agent_reviewer_can_send_an_approvable_case_to_a_person(
    make_risk_assessment,
):
    recommendation = recommendation_agent(
        make_risk_assessment(), model=FakeModel(_draft(Decision.REFER))
    )

    assert (
        recommendation.decision,
        recommendation.colour,
        recommendation.reviewer_decision,
        recommendation.reasons,
    ) == (
        Decision.REFER,
        Colour.YELLOW,
        Decision.REFER,
        (
            DecisionReason(
                code=ReasonCode.REVIEWER_CONCERN,
                detail="the reviewing model recommended a referral",
            ),
        ),
    )


def test_recommendation_draft_cannot_decline():
    # Declining is for the rules alone. The shape the model fills in offers
    # only approve and refer, so a decline is not a usable answer.
    with pytest.raises(ValidationError):
        _draft(Decision.DECLINE)


def test_recommendation_agent_reviewer_cannot_approve_what_the_rules_refer(
    make_risk_assessment,
):
    assessment = make_risk_assessment(business_use=TriState.YES)

    recommendation = recommendation_agent(assessment, model=FakeModel(_draft()))

    assert (
        recommendation.decision,
        recommendation.rule_decision,
        recommendation.reviewer_decision,
        [reason.code for reason in recommendation.reasons],
    ) == (
        Decision.REFER,
        Decision.REFER,
        Decision.APPROVE,
        [ReasonCode.ELIGIBILITY_FINDING],
    )


# ---------- What the agent asks the model ----------


def test_recommendation_agent_asks_the_model_once_for_a_review(make_risk_assessment):
    model = FakeModel(_draft())

    recommendation_agent(make_risk_assessment(), model=model)

    assert [(asked.instructions, asked.output_type) for asked in model.requests] == [
        (INSTRUCTIONS, RecommendationDraft)
    ]


def test_recommendation_agent_content_shows_what_the_rules_allow_and_why(
    make_risk_assessment,
):
    model = FakeModel(_draft())

    recommendation_agent(make_risk_assessment(business_use=TriState.YES), model=model)

    content = json.loads(model.requests[0].content)
    assert (content["rules_allow"], content["reasons"]) == (
        "refer",
        [{"code": "eligibility_finding", "detail": "ELIG-BUSINESS-USE"}],
    )


def test_recommendation_agent_content_holds_no_applicant_details(make_risk_assessment):
    city_differs = Discrepancy(
        question="city",
        declared="Trenton",
        found="Princeton",
        source="mock_address_lookup",
    )
    model = FakeModel(_draft())

    recommendation_agent(
        make_risk_assessment({"discrepancies": (city_differs,)}), model=model
    )

    content = model.requests[0].content
    details = ("Alex Sample", "100 Example Street", "Princeton", "Trenton", "08540")
    assert [detail for detail in details if detail in content] == []


# ---------- A model answer that cannot be used ----------


@pytest.mark.parametrize(
    "changes",
    [
        {"rationale": "   "},
        {"rationale": "x" * (MAX_RATIONALE_CHARACTERS + 1)},
        {"next_actions": ["Call the applicant."] * (MAX_NEXT_ACTIONS + 1)},
        {"next_actions": ["  "]},
        {"next_actions": ["x" * (MAX_ACTION_CHARACTERS + 1)]},
    ],
    ids=[
        "blank_rationale",
        "rationale_too_long",
        "too_many_actions",
        "blank_action",
        "action_too_long",
    ],
)
def test_recommendation_agent_review_that_does_not_fit_raises_invalid_output(
    make_risk_assessment, changes
):
    model = FakeModel(_draft(**changes))

    with pytest.raises(ModelInvalidOutputError):
        recommendation_agent(make_risk_assessment(), model=model)


def test_recommendation_agent_model_error_is_passed_on(make_risk_assessment):
    model = FakeModel(ModelUnavailableError("service is down"))

    with pytest.raises(ModelUnavailableError, match="service is down"):
        recommendation_agent(make_risk_assessment(), model=model)
