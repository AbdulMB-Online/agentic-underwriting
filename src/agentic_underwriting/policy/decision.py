"""Decision rule: the least strict decision the rules allow for an assessed case.

Plain code, no model. Everything that counts against a case is already in
its assessment, so the rule only collects it. Each thing found is a reason,
and the strictest outcome among them is the decision.

A case is approved or declined only when every detail is present and
confirmed. Then the risk band decides: a low or moderate band may be
approved and a very high band is declined. If anything is missing,
unconfirmed, assumed or in conflict, the case is referred to a person,
whatever its score.
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from agentic_underwriting.contracts.enrichment import Discrepancy, EvidenceGap
from agentic_underwriting.policy.assessment import PolicyAssessment
from agentic_underwriting.policy.rules import EligibilityOutcome, RiskBand


class Decision(StrEnum):
    """An advisory decision. The members run from least to most strict."""

    APPROVE = "approve"
    REFER = "refer"
    DECLINE = "decline"


class Colour(StrEnum):
    """The traffic light shown for a decision."""

    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


COLOURS = {
    Decision.APPROVE: Colour.GREEN,
    Decision.REFER: Colour.YELLOW,
    Decision.DECLINE: Colour.RED,
}


class ReasonCode(StrEnum):
    ELIGIBILITY_FINDING = "eligibility_finding"
    UNANSWERED_QUESTION = "unanswered_question"
    EVIDENCE_GAP = "evidence_gap"
    DISCREPANCY = "discrepancy"
    NO_SCORE = "no_score"
    ASSUMED_VALUE = "assumed_value"
    HIGH_RISK_BAND = "high_risk_band"
    REVIEWER_CONCERN = "reviewer_concern"


class DecisionReason(BaseModel):
    """One thing that counts against approving a case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: ReasonCode
    detail: str


# What a risk band means for a case with every detail confirmed. A band not
# listed here may be approved.
REFER_BANDS = frozenset({RiskBand.HIGH})
DECLINE_BANDS = frozenset({RiskBand.VERY_HIGH})


def stricter(first: Decision, second: Decision) -> Decision:
    order = list(Decision)
    return max(first, second, key=order.index)


def decide(
    assessment: PolicyAssessment,
    discrepancies: tuple[Discrepancy, ...],
    gaps: tuple[EvidenceGap, ...],
) -> tuple[Decision, tuple[DecisionReason, ...]]:
    """The least strict decision the rules allow, and every reason behind it."""
    decision = Decision.APPROVE
    reasons: list[DecisionReason] = []

    def count_against(code: ReasonCode, detail: str, outcome: Decision) -> None:
        nonlocal decision
        reasons.append(DecisionReason(code=code, detail=detail))
        decision = stricter(decision, outcome)

    for finding in assessment.eligibility.findings:
        # A rule file calls this outcome "deny".
        outcome = (
            Decision.DECLINE
            if finding.outcome is EligibilityOutcome.DENY
            else Decision.REFER
        )
        count_against(ReasonCode.ELIGIBILITY_FINDING, finding.rule.value, outcome)
    for question in assessment.completeness.unanswered:
        count_against(ReasonCode.UNANSWERED_QUESTION, question, Decision.REFER)
    for gap in gaps:
        count_against(
            ReasonCode.EVIDENCE_GAP,
            f"{gap.lookup.value}: {gap.reason.value}",
            Decision.REFER,
        )
    for discrepancy in discrepancies:
        count_against(ReasonCode.DISCREPANCY, discrepancy.question, Decision.REFER)

    score = assessment.score
    if score.total is None:
        # Without a total there is nothing to approve on.
        count_against(ReasonCode.NO_SCORE, ", ".join(score.unscored), Decision.REFER)
    elif score.band in DECLINE_BANDS:
        # A case is declined on its score only when nothing else is in doubt.
        # Otherwise a person looks at it first. A score that rests on an
        # assumed answer is in doubt too: the assumption is the riskiest
        # reading, so it can support an approval but not a decline.
        for assumption in score.assumptions:
            count_against(ReasonCode.ASSUMED_VALUE, assumption.value, Decision.REFER)
        outcome = Decision.REFER if reasons else Decision.DECLINE
        count_against(ReasonCode.HIGH_RISK_BAND, score.band.value, outcome)
    elif score.band in REFER_BANDS:
        count_against(ReasonCode.HIGH_RISK_BAND, score.band.value, Decision.REFER)

    return decision, tuple(reasons)
