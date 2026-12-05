"""Risk scoring agent: assesses one case from its application and its evidence.

The policy engine computes everything that decides the case: which values
are scored, the score, the eligibility findings and what is unanswered. That
happens before the model is asked, and the model cannot change any of it.

The model then explains each part of the score in plain words for an
underwriter. It is shown the scores, the values behind them, and what each
value scored and weighs under the rules, not the applicant's name or
address. Code checks that there is exactly one explanation for each part of
the score.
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
from agentic_underwriting.contracts.application import NormalizedApplication
from agentic_underwriting.contracts.enrichment import EnrichmentResult
from agentic_underwriting.policy.rules import PolicyRules
from agentic_underwriting.policy.scoring import (
    RiskScore,
    building_age_score,
    claims_score,
    condition_score,
    known_damage_score,
    roof_score,
    smoke_detector_score,
    swimming_pool_score,
)

# The longest explanation accepted for one part of the score.
MAX_EXPLANATION_CHARACTERS = 1000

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
- "input_scores": for each part, what each of its inputs scored, from 0 (no added \
risk) to 100 (highest risk), and "weight_percent", that input's share of the part. \
A part's score is its inputs' scores weighted by those shares. The roof is scored \
as the higher of its age score and its condition score. A null score means that \
input could not be scored from an answer or a record.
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
claims and safety. For each one, write three to five plain sentences:
- Start with the part's score and how much the part counts toward the total.
- Say which inputs drove it. Name the input that contributed most, with its \
value, its score and its weight. If other inputs added nothing, name them. For a \
part with a single input, say that it is the whole part and leave it at that.
- Say in plain words what that means for the risk, for example that an older roof \
or a prior claim raises it. Give the direction only, and no numbers that are not \
in the document.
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
            "input_scores": _input_scores(
                scored, enrichment, risk_scoring_input.assessment_year, rules
            ),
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


def _input_scores(
    scored: NormalizedApplication,
    enrichment: EnrichmentResult,
    assessment_year: int,
    rules: PolicyRules,
) -> dict[str, dict[str, dict[str, float | None]]]:
    """What each input scored under the rules, and its share of its part.

    These are the engine's own scoring functions applied to the values that
    were scored, so the model explains the rules' arithmetic and does not
    guess at it. An input that could not be scored has no score here.
    """

    def scored_as(score: float | None, weight: int) -> dict[str, float | None]:
        return {"score": score, "weight_percent": weight}

    structural, safety = rules.structural_weights, rules.safety_weights
    hazard = enrichment.hazard
    return {
        "structural": {
            "roof": scored_as(
                roof_score(
                    roof_replacement_year=scored.roof_replacement_year,
                    roof_condition=scored.roof_condition,
                    assessment_year=assessment_year,
                    rules=rules,
                ),
                structural.roof,
            ),
            "electrical": scored_as(
                condition_score(scored.electrical_condition, rules),
                structural.electrical,
            ),
            "plumbing": scored_as(
                condition_score(scored.plumbing_condition, rules), structural.plumbing
            ),
            "building_age": scored_as(
                building_age_score(
                    year_built=scored.year_built,
                    assessment_year=assessment_year,
                    rules=rules,
                ),
                structural.building_age,
            ),
            "known_damage": scored_as(
                known_damage_score(scored.known_damage, rules),
                structural.known_damage,
            ),
        },
        "environmental": {
            "environmental_score": scored_as(
                None if hazard is None else hazard.environmental_score, 100
            )
        },
        "claims": {
            "prior_claims_count_5yr": scored_as(
                claims_score(scored.prior_claims_count_5yr, rules), 100
            )
        },
        "safety": {
            "smoke_detectors": scored_as(
                smoke_detector_score(scored.smoke_detectors, rules),
                safety.smoke_detectors,
            ),
            "swimming_pool": scored_as(
                swimming_pool_score(scored.swimming_pool, rules), safety.swimming_pool
            ),
        },
    }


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
