"""Recommendation agent: the advisory decision for one assessed case.

Two parties decide, and the stricter one wins. Code works out the least
strict decision the rules allow. The model then reviews the whole case and
gives its own decision, with a rationale and next actions for the
underwriter. The model can send a case to a person that the rules would
approve. It can never approve a case the rules refer or decline.

The model is shown the assessment, not the applicant's name or address.
"""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict

from agentic_underwriting.contracts.recommendation import UnderwritingRecommendation
from agentic_underwriting.contracts.risk import RiskAssessment
from agentic_underwriting.model.interface import Model, ModelInvalidOutputError
from agentic_underwriting.policy.decision import (
    COLOURS,
    Decision,
    DecisionReason,
    ReasonCode,
    decide,
    stricter,
)

MAX_RATIONALE_CHARACTERS = 2000
MAX_NEXT_ACTIONS = 5
MAX_ACTION_CHARACTERS = 200

INSTRUCTIONS = """\
You are the final reviewer of a home insurance application before it goes to a \
human underwriter. Your recommendation is advisory.

The message you receive is a JSON document:
- "rules_allow": the least strict decision the fixed rules allow for this case: \
"approve", "refer" (send to an underwriter) or "decline".
- "reasons": everything the rules found against the case. It is empty when the \
rules found nothing.
- "score": the risk score, from 0 (lowest risk) to 100, its band and its four \
parts. When "provisional" is true, part of it rests on an assumed value.
- "explanations": what drove each part of the score.
- "adjustments": each value that was scored in place of what the applicant entered.
- "unanswered": required questions with no answer.

The final decision is the stricter of what the rules allow and what you return. \
So you can send a case to an underwriter that the rules would approve, and you \
cannot soften what the rules say.

Review the case as a whole and return:
- "decision": your own view, "approve" or "refer". When the rules allow approval, \
you may still choose "refer" if, taken together, the case worries you: for example \
several parts that are each acceptable but point the same way. When the rules \
allow only "refer" or "decline", return "refer".
- "rationale": five to eight plain sentences for the underwriter that explain the \
FINAL decision, in this order:
  1. The final decision and the reason for it. When the rules allow only \
"decline", the final decision is a decline: say that the application is declined \
and why. When the final decision is "refer", say what a person needs to look at. \
When it is "approve", say why nothing stands in the way. If you chose "refer" for \
a case the rules would approve, say exactly what concerned you.
  2. What drove the score: the total, its band, and the parts that contributed \
most, with the inputs behind them.
  3. What the evidence confirmed and what it left open: each discrepancy, each \
lookup that produced nothing, every adjustment and every assumed value, and any \
unanswered question. If there is none of these, say that the declared answers \
were confirmed.
  Do not write about what you are returning or about these instructions.
- "next_actions": up to five short, concrete actions for the underwriter that fit \
the final decision, most important first. For a decline, these are the steps to \
confirm the facts it rests on and to close the application. For each assumed or \
missing value, name the document to check.

Use only the facts in the document. Do not estimate or add any.
"""


class RecommendationDraft(BaseModel):
    """What the reviewing model proposes.

    Its decision can only be approve or refer. Declining a case is for the
    rules alone, so the shape the model fills in does not offer it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: Literal[Decision.APPROVE, Decision.REFER]
    rationale: str
    next_actions: tuple[str, ...]


def recommendation_agent(
    assessment: RiskAssessment, *, model: Model
) -> UnderwritingRecommendation:
    """Recommend a decision for one assessed case.

    Raises a `ModelError` when the model gives no usable review.
    """
    rule_decision, reasons = decide(
        assessment, assessment.discrepancies, assessment.gaps
    )
    reply = model.generate(
        instructions=INSTRUCTIONS,
        content=_content(assessment, rule_decision, reasons),
        output_type=RecommendationDraft,
    )
    rationale, next_actions = _checked(reply.output)

    reviewer_decision = reply.output.decision
    if rule_decision is Decision.APPROVE and reviewer_decision is Decision.REFER:
        reasons += (
            DecisionReason(
                code=ReasonCode.REVIEWER_CONCERN,
                detail="the reviewing model recommended a referral",
            ),
        )
    decision = stricter(rule_decision, reviewer_decision)
    return UnderwritingRecommendation(
        case_id=assessment.case_id,
        rules_version=assessment.score.rules_version,
        decision=decision,
        colour=COLOURS[decision],
        rule_decision=rule_decision,
        reviewer_decision=reviewer_decision,
        reasons=reasons,
        rationale=rationale,
        next_actions=next_actions,
    )


def _content(
    assessment: RiskAssessment,
    rule_decision: Decision,
    reasons: tuple[DecisionReason, ...],
) -> str:
    """What the model reviews: the rules' decision, its reasons and the score.

    It holds no name and no address. A discrepancy appears only as the name
    of its question, because its values can be a city or a street.
    """
    score = assessment.score
    return json.dumps(
        {
            "rules_allow": rule_decision.value,
            "reasons": [reason.model_dump(mode="json") for reason in reasons],
            "score": score.model_dump(
                mode="json",
                include={
                    "total",
                    "band",
                    "structural",
                    "environmental",
                    "claims",
                    "safety",
                    "provisional",
                },
            ),
            "explanations": {
                note.factor.value: note.text for note in assessment.explanations
            },
            "adjustments": [
                change.model_dump(mode="json") for change in assessment.adjustments
            ],
            "unanswered": list(assessment.completeness.unanswered),
        },
        indent=2,
    )


def _checked(draft: RecommendationDraft) -> tuple[str, tuple[str, ...]]:
    """The model's rationale and next actions, or an error if they do not fit."""
    rationale = draft.rationale.strip()
    if not rationale:
        raise ModelInvalidOutputError("the rationale is empty")
    if len(rationale) > MAX_RATIONALE_CHARACTERS:
        raise ModelInvalidOutputError(
            f"the rationale is longer than {MAX_RATIONALE_CHARACTERS} characters"
        )

    next_actions = tuple(action.strip() for action in draft.next_actions)
    if len(next_actions) > MAX_NEXT_ACTIONS:
        raise ModelInvalidOutputError(
            f"there are more than {MAX_NEXT_ACTIONS} next actions"
        )
    if any(not action for action in next_actions):
        raise ModelInvalidOutputError("a next action is empty")
    if any(len(action) > MAX_ACTION_CHARACTERS for action in next_actions):
        raise ModelInvalidOutputError(
            f"a next action is longer than {MAX_ACTION_CHARACTERS} characters"
        )
    return rationale, next_actions
