"""Recommendation contract: the advisory decision handed to an underwriter.

The decision is advisory. A person makes the binding one.
"""

from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from agentic_underwriting.contracts.application import Text
from agentic_underwriting.policy.decision import (
    COLOURS,
    Colour,
    Decision,
    DecisionReason,
    stricter,
)


class UnderwritingRecommendation(BaseModel):
    """The recommendation for one case, and how it was reached.

    `rule_decision` is the least strict decision the rules allow.
    `reviewer_decision` is what the reviewing model proposed: approve or
    refer. `decision` is the stricter of the two, so the model can send a
    case to a person and can never approve one the rules would not.
    `colour` is the traffic light for the decision: green for approve,
    yellow for refer and red for decline.

    The reasons come from the rules. The rationale and next actions are
    written by the model.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: Text
    rules_version: Text
    decision: Decision
    colour: Colour
    rule_decision: Decision
    reviewer_decision: Decision
    reasons: tuple[DecisionReason, ...]
    rationale: Text
    next_actions: tuple[Text, ...]

    @model_validator(mode="after")
    def _decision_is_the_stricter_of_the_two(self) -> Self:
        if self.reviewer_decision is Decision.DECLINE:
            raise ValueError("the reviewing model cannot decline a case")
        if self.colour is not COLOURS[self.decision]:
            raise ValueError(f"{self.colour} is not the colour of {self.decision}")
        if self.decision is not stricter(self.rule_decision, self.reviewer_decision):
            raise ValueError(
                "the decision must be the stricter of the rule decision "
                "and the reviewer's decision"
            )
        return self
