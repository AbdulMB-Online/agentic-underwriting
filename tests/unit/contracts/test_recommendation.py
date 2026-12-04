from typing import Any

import pytest
from pydantic import ValidationError

from agentic_underwriting.contracts.recommendation import UnderwritingRecommendation
from agentic_underwriting.policy.decision import Colour, Decision

FIELDS: dict[str, Any] = {
    "case_id": "case-001",
    "rules_version": "ho3_v2",
    "decision": Decision.REFER,
    "colour": Colour.YELLOW,
    "rule_decision": Decision.APPROVE,
    "reviewer_decision": Decision.REFER,
    "reasons": (),
    "rationale": "A person should look at this case.",
    "next_actions": ("Ask for a roof inspection report.",),
}


@pytest.mark.parametrize(
    "decisions",
    [
        {"decision": Decision.APPROVE, "colour": Colour.GREEN},
        {"decision": Decision.DECLINE, "colour": Colour.RED},
        {
            "decision": Decision.DECLINE,
            "colour": Colour.RED,
            "reviewer_decision": Decision.DECLINE,
        },
        {"colour": Colour.GREEN},
    ],
    ids=[
        "less_strict_than_the_reviewer",
        "stricter_than_either",
        "reviewer_declines",
        "colour_of_another_decision",
    ],
)
def test_recommendation_that_contradicts_itself_raises_validation_error(decisions):
    with pytest.raises(ValidationError):
        UnderwritingRecommendation(**{**FIELDS, **decisions})


def test_recommendation_survives_json_round_trip():
    recommendation = UnderwritingRecommendation(**FIELDS)

    restored = UnderwritingRecommendation.model_validate_json(
        recommendation.model_dump_json()
    )

    assert restored == recommendation
