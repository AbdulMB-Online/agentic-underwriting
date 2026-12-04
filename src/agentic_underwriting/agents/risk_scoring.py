"""Risk scoring agent: assesses one case from its application and its evidence.

The policy engine computes everything that decides the case: which values
are scored, the score, the eligibility findings and what is unanswered. That
happens before the model is asked, and the model cannot change any of it.

The model then explains each part of the score in plain words for an
underwriter. It is shown the scores and the values behind them, not the
applicant's name or address. Code checks that there is exactly one
explanation for each part of the score.
"""

import json

from pydantic import BaseModel, ConfigDict

from agentic_underwriting.contracts.risk import (
    FactorExplanation,
    RiskAssessment,
    RiskFactor,
    RiskScoringInput,
)
from agentic_underwriting.model.interface import Model, ModelInvalidOutputError
from agentic_underwriting.policy.assessment import (
    AdjustmentReason,
    PolicyAssessment,
    assess,
)
from agentic_underwriting.policy.rules import PolicyRules
from agentic_underwriting.policy.scoring import RiskScore

# The longest explanation accepted for one part of the score.
MAX_EXPLANATION_CHARACTERS = 600

INSTRUCTIONS = """\
You explain a home insurance risk score to an underwriter. The score has already \
been computed by fixed rules. You do not change it, and you do not decide the case.

The message you receive is a JSON document:
- "score": the score that stands. It has a total from 0 (lowest risk) to 100, a \
band, and four parts: structural, environmental, claims and safety. "unscored" \
names every input that could not be scored because an answer or a record was \
missing. When "provisional" is true, each of those was given an assumed middle \
value so that a total could still be shown. When it is false and a part is null, \
that part and the total could not be scored at all.
- "score_as_declared": the same score using only what the applicant entered.
- "weights": how much each part counts toward the total, in percent.
- "scored_inputs": the values each part was scored from.
- "adjustments": each value that was scored in place of what the applicant \
entered, with the reason. "filled_blank" means the applicant left it empty and a \
record supplied it. "higher_risk_than_declared" means a record disagreed with the \
applicant and gave the higher risk, so the record's value was scored. \
"roof_year_from_year_built" means the roof year was empty, so the year the home \
was built was used. "assumed_for_missing" means that input could not be scored, so \
the assumed middle value was used.
- "discrepancies", "gaps", "eligibility_findings" and "unanswered": what else \
was found. They are there for context.

Return one explanation for each of the four parts: structural, environmental, \
claims and safety. For each one:
- Say in one to three plain sentences what drove that part of the score, naming \
the inputs that mattered most.
- If an adjustment changed an input of that part, say so, and give both the \
value the applicant entered and the value that was scored.
- If an input of that part was assumed for a missing value, say which one, say \
that its score is an assumption and not a measurement, and say that the reviewer \
should check additional documents for it before deciding.
- If the part is null, say that it could not be scored and what was missing.
- Use only the numbers and facts in the document. Do not estimate or add any.
- Do not say whether the application should be approved, referred or declined. \
Another step decides that.
"""


class FactorNote(BaseModel):
    """What the model wrote about one part of the score."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factor: RiskFactor
    text: str


class RiskExplanationDraft(BaseModel):
    """What the model proposes: a note for each part of the score."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    explanations: tuple[FactorNote, ...]


def risk_scoring_agent(
    risk_scoring_input: RiskScoringInput, *, model: Model, rules: PolicyRules
) -> RiskAssessment:
    """Assess one case.

    Raises a `ModelError` when the model gives no usable explanation.
    """
    enrichment = risk_scoring_input.enrichment
    computed = assess(
        risk_scoring_input.application,
        enrichment,
        assessment_year=risk_scoring_input.assessment_year,
        rules=rules,
    )
    reply = model.generate(
        instructions=INSTRUCTIONS,
        content=_content(risk_scoring_input, computed, rules),
        output_type=RiskExplanationDraft,
    )
    return RiskAssessment.model_validate(
        {
            **{name: getattr(computed, name) for name in PolicyAssessment.model_fields},
            "case_id": risk_scoring_input.case_id,
            "discrepancies": enrichment.discrepancies,
            "gaps": enrichment.gaps,
            "explanations": _checked(reply.output),
        }
    )


def _content(
    risk_scoring_input: RiskScoringInput, computed: PolicyAssessment, rules: PolicyRules
) -> str:
    """What the model explains from: scores and the values behind them.

    It holds no name and no address. A discrepancy is named by its question
    only, because its values can be a city or a street.
    """
    enrichment = risk_scoring_input.enrichment
    # The application with each replaced answer applied: the values that were
    # scored. A part scored at an assumed value is left out: that is a score,
    # not an answer, and a part can share its name with an answer.
    scored = risk_scoring_input.application.model_copy(
        update={
            change.question: change.scored
            for change in computed.adjustments
            if change.reason is not AdjustmentReason.ASSUMED_FOR_MISSING
        }
    )

    def age(year: int | None) -> int | None:
        return None if year is None else risk_scoring_input.assessment_year - year

    return json.dumps(
        {
            "rules_version": rules.version,
            "weights": rules.total_weights.model_dump(),
            "score": _score(computed.score),
            "score_as_declared": _score(computed.score_as_declared),
            "scored_inputs": {
                "structural": {
                    "roof_age_years": age(scored.roof_replacement_year),
                    "roof_condition": scored.roof_condition.value,
                    "electrical_condition": scored.electrical_condition.value,
                    "plumbing_condition": scored.plumbing_condition.value,
                    "building_age_years": age(scored.year_built),
                    "known_damage": scored.known_damage.value,
                },
                "environmental": {
                    "environmental_score": computed.score.environmental
                },
                "claims": {"prior_claims_count_5yr": scored.prior_claims_count_5yr},
                "safety": {
                    "smoke_detectors": scored.smoke_detectors.value,
                    "swimming_pool": scored.swimming_pool.value,
                },
            },
            "adjustments": [
                change.model_dump(mode="json") for change in computed.adjustments
            ],
            "discrepancies": [
                {"question": discrepancy.question, "source": discrepancy.source}
                for discrepancy in enrichment.discrepancies
            ],
            "gaps": [
                {"lookup": gap.lookup.value, "reason": gap.reason.value}
                for gap in enrichment.gaps
            ],
            "eligibility_findings": [
                finding.model_dump(mode="json")
                for finding in computed.eligibility.findings
            ],
            "unanswered": list(computed.completeness.unanswered),
        },
        indent=2,
    )


def _score(score: RiskScore) -> dict[str, object]:
    return score.model_dump(
        mode="json",
        include={
            "total",
            "band",
            "structural",
            "environmental",
            "claims",
            "safety",
            "unscored",
            "provisional",
        },
    )


def _checked(draft: RiskExplanationDraft) -> tuple[FactorExplanation, ...]:
    """The model's notes as explanations, one for each part, in a fixed order."""
    notes: dict[RiskFactor, str] = {}
    for note in draft.explanations:
        text = note.text.strip()
        if note.factor in notes:
            raise ModelInvalidOutputError(
                f"the {note.factor.value} score was explained more than once"
            )
        if not text:
            raise ModelInvalidOutputError(
                f"the explanation of the {note.factor.value} score is empty"
            )
        if len(text) > MAX_EXPLANATION_CHARACTERS:
            raise ModelInvalidOutputError(
                f"the explanation of the {note.factor.value} score is longer than "
                f"{MAX_EXPLANATION_CHARACTERS} characters"
            )
        notes[note.factor] = text

    unexplained = [factor.value for factor in RiskFactor if factor not in notes]
    if unexplained:
        raise ModelInvalidOutputError(
            f"no explanation was given for {', '.join(unexplained)}"
        )
    return tuple(
        FactorExplanation(factor=factor, text=notes[factor]) for factor in RiskFactor
    )
