"""Playground: try an application by hand.

Run with:  uv run --env-file .env --group ui streamlit run playground/app.py

When MOCK_SERVICES_URL is set, the enrichment lookups go over HTTP to the mock
server, which must be started first:

    uv run uvicorn --factory --port 8600 \\
        agentic_underwriting.enrichment.mock_server:create_app_from_environment

Without that setting the lookups are answered in-process and no server is needed.

Two tabs:
- Form: pick each answer in its fixed shape and run it through the policy
  engine. It makes no model call.
- Free text: type answers the way an applicant would, or upload a .txt or
  .pdf document that holds them. The intake agent calls the real model to
  turn them into the fixed shape. The enrichment agent then gathers evidence
  from four mocked sources, the risk scoring agent scores the case with
  that evidence, and the recommendation agent gives the advisory decision.
  Each run makes a few paid requests.

Sample documents to upload are in playground/samples/.

The page holds no rules of its own. It shows what the package returns.
"""

import os
from datetime import date
from enum import StrEnum
from typing import Any

import streamlit as st
from pydantic import ValidationError

from agentic_underwriting.agents.enrichment import enrichment_agent
from agentic_underwriting.agents.intake import (
    MINIMUM_DOCUMENT_ANSWERS,
    QUESTIONS,
    intake_agent,
)
from agentic_underwriting.agents.recommendation import recommendation_agent
from agentic_underwriting.agents.risk_scoring import risk_scoring_agent
from agentic_underwriting.contracts.application import (
    Condition,
    ConstructionType,
    HeatingSystem,
    NormalizedApplication,
    OccupancyType,
    RawApplication,
    RoofMaterial,
    TriState,
)
from agentic_underwriting.contracts.enrichment import (
    EnrichmentInput,
    EnrichmentResult,
    GapReason,
    Lookup,
)
from agentic_underwriting.contracts.recommendation import UnderwritingRecommendation
from agentic_underwriting.contracts.risk import RiskAssessment, RiskScoringInput
from agentic_underwriting.documents.reader import (
    DocumentRejectedError,
    read_document,
)
from agentic_underwriting.enrichment.http_lookups import (
    SERVICES_URL_SETTING,
    mock_service_lookups_from_environment,
)
from agentic_underwriting.enrichment.mock import (
    MOCK_DATA_PATH,
    load_mock_data,
    mock_lookups,
)
from agentic_underwriting.model.anthropic_adapter import (
    anthropic_model_from_environment,
)
from agentic_underwriting.model.interface import ModelError
from agentic_underwriting.policy.completeness import check_completeness
from agentic_underwriting.policy.decision import Colour
from agentic_underwriting.policy.eligibility import check_eligibility
from agentic_underwriting.policy.rules import HO3_V2_PATH, load_rules
from agentic_underwriting.policy.scoring import score_risk

WHOLE_NUMBER_ANSWERS = (
    "requested_dwelling_coverage",
    "prior_claims_count_5yr",
    "year_built",
    "living_area_sqft",
    "roof_replacement_year",
)

# A starting point for the free-text tab: answers as an applicant might type them.
EXAMPLE_SUBMISSION = {
    "full_name": "alex sample",
    "street": "100 Example Street",
    "city": "princeton",
    "state": "new jersey",
    "zip_code": "",
    "occupancy_type": "I live here full time, it is my only home",
    "business_use": "no",
    "vacant": "nope",
    "roof_replacement_year": "about 5 years ago",
    "roof_condition": "good",
    "electrical_condition": "no idea",
    "plumbing_condition": "fair",
    "known_damage": "no",
    "requested_dwelling_coverage": "$350,000",
    "prior_claims_count_5yr": "none",
    "year_built": "1998",
    "living_area_sqft": "around 1,800 sq ft",
    "construction_type": "wood frame",
    "roof_material": "asphalt shingles",
    "heating_system": "gas furnace",
    "smoke_detectors": "yes, on every floor",
    "swimming_pool": "no",
}
EXAMPLE_NOTES = "The ZIP is 08540. The roof was replaced after a storm."

# A second starting point: every box empty and all the answers in the notes.
NOTES_ONLY_EXAMPLE = (
    "My name is Alex Sample and I live at 100 Example Street, Princeton, "
    "New Jersey 08540. I own the home and live there full time. It was built "
    "in 1998 and the roof was replaced in 2015, it's in good shape. About "
    "1,800 square feet, wood frame with asphalt shingles and a gas furnace. "
    "No pool. Smoke detectors on every floor. No claims in the last five "
    "years. I'd like $350,000 of coverage. Electrical and plumbing are both "
    "in good condition. I don't run a business from the house, it isn't "
    "vacant, and there is no damage I know of."
)
START_WITH_BOXES = "Answers typed in the boxes"
START_WITH_NOTES = "Boxes empty, answers in the notes"
START_WITH_DOCUMENT = "Boxes empty, answers in an uploaded document"


def _label(member: StrEnum) -> str:
    return member.value.replace("_", " ")


def _choice[Choice: StrEnum](label: str, start: Choice) -> Choice:
    choices = list(type(start))
    return st.selectbox(
        label, choices, index=choices.index(start), format_func=_label
    )


def _text(label: str, start: str) -> str | None:
    """A text box. An emptied box is a missing answer."""
    return st.text_input(label, value=start).strip() or None


def _shown(score: float | None) -> str:
    return "no score" if score is None else f"{score:g}"


def _answer_shown(answer: object) -> str:
    if answer is None:
        return "(empty)"
    return _label(answer) if isinstance(answer, StrEnum) else str(answer)


def _assessment_year(tab: str) -> int:
    """The year ages are worked out from. No applicant supplies it."""
    return st.number_input(
        "Assessment year", value=date.today().year, key=f"{tab}_assessment_year"
    )


def _show_enrichment(result: EnrichmentResult) -> None:
    st.divider()
    st.subheader("Enrichment agent")
    st.caption(
        "Evidence from four mocked sources. Every record is made up, and each "
        f"source name starts with mock_. Lookups were answered by {answered_by}."
    )
    gaps = {gap.lookup: gap for gap in result.gaps}
    if services_url and any(
        gap.reason is GapReason.UNAVAILABLE for gap in result.gaps
    ):
        st.info(
            f"A source at {services_url} did not answer. If the mock server is "
            "not running, start it with the command at the top of "
            "playground/app.py, or remove MOCK_SERVICES_URL to answer the "
            "lookups in-process."
        )
    outcomes, details = [], []
    for lookup in Lookup:
        evidence = getattr(result, lookup.value)
        if evidence is None:
            outcomes.append(_label(gaps[lookup].reason))
            details.append(gaps[lookup].message)
        else:
            facts = evidence.model_dump(exclude={"source", "retrieved_at"})
            outcomes.append(f"found by {evidence.source}")
            details.append(
                ", ".join(
                    f"{name.replace('_', ' ')}: {_answer_shown(value)}"
                    for name, value in facts.items()
                )
            )
    st.table(
        {
            "Lookup": [_label(lookup) for lookup in Lookup],
            "Outcome": outcomes,
            "Details": details,
        }
    )
    for discrepancy in result.discrepancies:
        st.warning(
            f"**{discrepancy.question}**: the applicant declared "
            f"{discrepancy.declared}, {discrepancy.source} says {discrepancy.found}"
        )
    if not result.discrepancies:
        st.success("No declared answer disagrees with a record that was found.")


def _show_recommendation(recommendation: UnderwritingRecommendation) -> None:
    st.divider()
    st.subheader("Recommendation agent")
    st.caption(
        "Advisory only. The rules give the least strict decision allowed, the "
        "model reviews the case, and the stricter of the two stands."
    )
    banner, light = {
        Colour.GREEN: (st.success, "\U0001f7e2"),
        Colour.YELLOW: (st.warning, "\U0001f7e1"),
        Colour.RED: (st.error, "\U0001f534"),
    }[recommendation.colour]
    banner(
        f"{light} {recommendation.colour.value.capitalize()}: "
        f"**{recommendation.decision.value.upper()}**"
    )
    rules_say, reviewer_says = st.columns(2)
    rules_say.metric("Rules allow", recommendation.rule_decision.value)
    reviewer_says.metric("Model reviewer", recommendation.reviewer_decision.value)

    st.markdown("**Reasons**")
    if recommendation.reasons:
        for reason in recommendation.reasons:
            st.write(f"- {_label(reason.code)}: {reason.detail}")
    else:
        st.write("Nothing was found against the case.")
    st.markdown("**Rationale** (written by the model)")
    st.write(recommendation.rationale)
    st.markdown("**Next actions** (written by the model)")
    for action in recommendation.next_actions:
        st.write(f"- {action}")
    with st.expander("Full recommendation"):
        st.json(recommendation.model_dump(mode="json"))


def _show_assessment(assessment: RiskAssessment) -> None:
    score, as_declared = assessment.score, assessment.score_as_declared
    explained = {note.factor.value: note.text for note in assessment.explanations}

    st.divider()
    st.subheader("Risk scoring agent")
    st.caption(
        f"Rule version: {score.rules_version}. The numbers are computed by the "
        "policy engine. The explanations are written by the model."
    )
    total, band, declared = st.columns(3)
    total.metric(
        "Total (provisional)" if score.provisional else "Total", _shown(score.total)
    )
    band.metric("Band", "none" if score.band is None else _label(score.band))
    declared.metric("Total as declared", _shown(as_declared.total))
    if score.provisional:
        st.warning(
            "This score is provisional. These parts could not be scored and were "
            f"given an assumed middle value: {', '.join(score.unscored)}. Review "
            "additional documents for them before deciding. A provisional score "
            "never leads to an approval."
        )

    parts = ("structural", "environmental", "claims", "safety")
    st.table(
        {
            "Part": [part.capitalize() for part in parts],
            "Score": [_shown(getattr(score, part)) for part in parts],
            "As declared": [_shown(getattr(as_declared, part)) for part in parts],
            "Explanation": [explained[part] for part in parts],
        }
    )
    if score.unscored and not score.provisional:
        st.warning("Could not score: " + ", ".join(score.unscored))

    st.markdown("**Values scored in place of what the applicant entered**")
    if assessment.adjustments:
        for change in assessment.adjustments:
            st.warning(
                f"**{change.question}**: entered {_answer_shown(change.declared)}, "
                f"scored {change.scored} ({_label(change.reason)}, "
                f"from {change.source})"
            )
    else:
        st.success("None. Every scored value is what the applicant entered.")

    completeness_panel, eligibility_panel = st.columns(2)
    with completeness_panel:
        st.markdown("**Completeness**")
        if assessment.completeness.unanswered:
            st.warning("Unanswered: " + ", ".join(assessment.completeness.unanswered))
        else:
            st.success("Every required question is answered.")
    with eligibility_panel:
        st.markdown("**Eligibility**")
        if assessment.eligibility.findings:
            for finding in assessment.eligibility.findings:
                st.warning(
                    f"{finding.rule.value}: {finding.outcome.value} "
                    f"(from {finding.field})"
                )
        else:
            st.success("No findings.")

    with st.expander("Full assessment"):
        st.json(assessment.model_dump(mode="json"))


def _show_policy_results(
    application: NormalizedApplication, environmental_score: int, assessment_year: int
) -> None:
    completeness = check_completeness(application, rules)
    eligibility = check_eligibility(application, rules)
    score = score_risk(
        application,
        environmental_score=environmental_score,
        assessment_year=assessment_year,
        rules=rules,
    )

    st.divider()
    st.caption(f"Rule version: {rules.version}")
    completeness_panel, eligibility_panel, score_panel = st.columns(3)

    with completeness_panel:
        st.subheader("Completeness")
        if completeness.unanswered:
            st.warning("Unanswered: " + ", ".join(completeness.unanswered))
        else:
            st.success("Every required question is answered.")

    with eligibility_panel:
        st.subheader("Eligibility")
        if eligibility.findings:
            for finding in eligibility.findings:
                st.warning(
                    f"{finding.rule.value}: {finding.outcome.value} "
                    f"(from {finding.field})"
                )
        else:
            st.success("No findings.")

    with score_panel:
        st.subheader("Risk score")
        total, band = st.columns(2)
        total.metric(
            "Total (provisional)" if score.provisional else "Total",
            _shown(score.total),
        )
        band.metric("Band", "none" if score.band is None else _label(score.band))
        st.table(
            {
                "Category": ["Structural", "Environmental", "Claims", "Safety"],
                "Score": [
                    _shown(score.structural),
                    _shown(score.environmental),
                    _shown(score.claims),
                    _shown(score.safety),
                ],
            }
        )
        if score.provisional:
            st.warning(
                "Provisional. Assumed a middle value for: " + ", ".join(score.unscored)
            )
        elif score.unscored:
            st.warning("Could not score: " + ", ".join(score.unscored))
        for assumption in score.assumptions:
            st.info(f"Assumption used: {_label(assumption)}")

    with st.expander("Full results"):
        st.json(
            {
                "application": application.model_dump(mode="json"),
                "completeness": completeness.model_dump(mode="json"),
                "eligibility": eligibility.model_dump(mode="json"),
                "score": score.model_dump(mode="json"),
            }
        )


def _form_tab() -> None:
    st.caption(
        "Fill in an application and run it through the policy engine. "
        "Empty a box or pick unknown to see how a missing answer is handled. "
        "This tab makes no model call."
    )
    answers: dict[str, Any] = {}

    with st.form("application"):
        applicant, occupancy, condition = st.columns(3)

        with applicant:
            st.subheader("Applicant and address")
            answers["full_name"] = _text("Full name", "Alex Sample")
            answers["street"] = _text("Street", "100 Example Street")
            answers["city"] = _text("City", "Princeton")
            answers["state"] = _text("State (two capital letters)", "NJ")
            answers["zip_code"] = _text("ZIP code", "08540")
            st.subheader("Coverage and claims")
            answers["requested_dwelling_coverage"] = _text(
                "Dwelling coverage requested", "350000"
            )
            answers["prior_claims_count_5yr"] = _text(
                "Claims in the last five years", "0"
            )

        with occupancy:
            st.subheader("Occupancy")
            answers["occupancy_type"] = _choice(
                "Occupancy", OccupancyType.OWNER_OCCUPIED_PRIMARY
            )
            answers["business_use"] = _choice("Business use", TriState.NO)
            answers["vacant"] = _choice("Vacant", TriState.NO)
            st.subheader("Property")
            answers["year_built"] = _text("Year built", "2015")
            answers["living_area_sqft"] = _text("Living area (square feet)", "1800")
            answers["construction_type"] = _choice(
                "Construction", ConstructionType.FRAME
            )
            answers["roof_material"] = _choice(
                "Roof material", RoofMaterial.ASPHALT_SHINGLE
            )
            answers["heating_system"] = _choice(
                "Heating", HeatingSystem.CENTRAL_FURNACE
            )

        with condition:
            st.subheader("Condition")
            answers["roof_replacement_year"] = _text(
                "Year the roof was last replaced (blank: year built is used)", "2020"
            )
            answers["roof_condition"] = _choice("Roof condition", Condition.GOOD)
            answers["electrical_condition"] = _choice(
                "Electrical condition", Condition.GOOD
            )
            answers["plumbing_condition"] = _choice(
                "Plumbing condition", Condition.GOOD
            )
            answers["known_damage"] = _choice("Known damage", TriState.NO)
            st.subheader("Safety")
            answers["smoke_detectors"] = _choice("Smoke detectors", TriState.YES)
            answers["swimming_pool"] = _choice("Swimming pool", TriState.NO)
            st.subheader("Not on the form")
            environmental_score = st.slider("Environmental hazard score", 0, 100, 0)
            assessment_year = _assessment_year("form")

        submitted = st.form_submit_button("Run", type="primary")

    if not submitted:
        return

    # Text that is not a whole number is passed on as typed, so the contract
    # reports it together with every other problem.
    for answer in WHOLE_NUMBER_ANSWERS:
        typed = answers[answer]
        if typed is not None and typed.replace(",", "").isdecimal():
            answers[answer] = int(typed.replace(",", ""))

    try:
        application = NormalizedApplication(**answers)
    except ValidationError as error:
        st.error("The application contract rejected these answers:")
        for problem in error.errors():
            where = f"**{problem['loc'][0]}**: " if problem["loc"] else ""
            st.write(f"- {where}{problem['msg']}")
        return

    _show_policy_results(application, environmental_score, assessment_year)


def _free_text_tab() -> None:
    st.caption(
        "Type answers the way an applicant would, or upload a document that "
        "holds them. The intake agent asks the model to turn them into the "
        "fixed shape, and plain code checks every value. The enrichment agent "
        "then gathers evidence from four mocked sources, the risk scoring "
        "agent scores the case with it, and the recommendation agent gives "
        "the advisory decision. Each run makes a few paid model calls."
    )
    st.info(
        "A typed answer always wins. The notes and the document are read only "
        "for a question whose box is empty. The boxes never change: what the "
        "agents returned is shown under the Run button. The environmental "
        "score comes from the mocked hazard source, not from a slider."
    )
    start = st.radio(
        "Start from",
        [START_WITH_BOXES, START_WITH_NOTES, START_WITH_DOCUMENT],
        horizontal=True,
    )
    # Each starting point keeps its own boxes, so switching does not mix them.
    boxes = {
        START_WITH_BOXES: "boxes",
        START_WITH_NOTES: "notes_only",
        START_WITH_DOCUMENT: "document_only",
    }[start]
    starting_notes = {
        START_WITH_BOXES: EXAMPLE_NOTES,
        START_WITH_NOTES: NOTES_ONLY_EXAMPLE,
        START_WITH_DOCUMENT: "",
    }[start]
    submitted_text: dict[str, str | None] = {}

    with st.form("submission"):
        columns = st.columns(3)
        for position, question in enumerate(QUESTIONS):
            with columns[position * len(columns) // len(QUESTIONS)]:
                typed = st.text_input(
                    question.replace("_", " "),
                    value=EXAMPLE_SUBMISSION[question]
                    if start == START_WITH_BOXES
                    else "",
                    key=f"typed_{boxes}_{question}",
                )
                submitted_text[question] = typed if typed.strip() else None
        notes = st.text_area(
            "Notes", value=starting_notes, height=160, key=f"typed_{boxes}_notes"
        )
        uploaded = st.file_uploader(
            "Document (optional, .txt or .pdf). Samples are in playground/samples/.",
            type=["txt", "pdf"],
            key=f"typed_{boxes}_document",
        )
        assessment_year = _assessment_year("free_text")
        submitted = st.form_submit_button(
            "Run the agents (paid model calls)", type="primary"
        )

    if not submitted:
        return

    # The file is read by plain code first. A file that is turned away never
    # reaches the model, so it costs nothing.
    document_text = None
    if uploaded is not None:
        try:
            document_text = read_document(uploaded.name, uploaded.getvalue())
        except DocumentRejectedError as error:
            st.error(f"The document was not accepted: {error}.")
            return
        # A typed answer always wins, and a document is used only when it
        # answers enough empty boxes. With too few boxes empty it can never
        # be used, so the run stops here, before any paid model call.
        empty_boxes = sum(
            1 for question in QUESTIONS if submitted_text[question] is None
        )
        if empty_boxes < MINIMUM_DOCUMENT_ANSWERS:
            st.error(
                f"The document would not be used, so nothing was sent to the model. "
                f"A typed answer always wins, and only {empty_boxes} of the boxes "
                f"above are empty. A document must answer at least "
                f"{MINIMUM_DOCUMENT_ANSWERS} empty boxes.\n\n"
                f"To use the document, choose **{START_WITH_DOCUMENT}** at the top "
                "of this tab and upload it again. To run the typed answers, "
                "remove the file."
            )
            return
        with st.expander(f"Text read from {uploaded.name}"):
            st.text(document_text)

    try:
        model = anthropic_model_from_environment()
    except RuntimeError as error:
        st.error(f"{error} Start the playground with `--env-file .env`.")
        return

    raw_application = RawApplication(
        **submitted_text,
        notes=notes if notes.strip() else None,
        document_text=document_text,
    )
    try:
        with st.spinner("Intake agent: asking the model..."):
            application = intake_agent(raw_application, model=model)
        with st.spinner("Enrichment agent: planning and running lookups..."):
            enrichment = enrichment_agent(
                EnrichmentInput(case_id="playground", application=application),
                model=model,
                lookups=lookups,
            )
        with st.spinner("Risk scoring agent: scoring and explaining..."):
            assessment = risk_scoring_agent(
                RiskScoringInput(
                    case_id="playground",
                    application=application,
                    enrichment=enrichment,
                    assessment_year=assessment_year,
                ),
                model=model,
                rules=rules,
            )
        with st.spinner("Recommendation agent: reviewing the case..."):
            recommendation = recommendation_agent(assessment, model=model)
    except ModelError as error:
        st.error(f"The model gave no usable answer. {type(error).__name__}: {error}")
        return

    st.divider()
    st.subheader("Intake agent")
    st.table(
        {
            "Question": [question.replace("_", " ") for question in QUESTIONS],
            "Submitted": [
                _answer_shown(submitted_text[question]) for question in QUESTIONS
            ],
            "Normalized": [
                _answer_shown(getattr(application, question)) for question in QUESTIONS
            ],
        }
    )
    if application.issues:
        for issue in application.issues:
            st.warning(f"**{issue.field}** ({_label(issue.code)}): {issue.message}")
    else:
        st.success("No issues.")

    _show_enrichment(enrichment)
    _show_assessment(assessment)
    _show_recommendation(recommendation)


st.set_page_config(page_title="Underwriting playground", layout="wide")
st.title("Underwriting playground")

rules = load_rules(HO3_V2_PATH)

# With the mock server's address set, the lookups go over HTTP. Without it
# they are answered in-process from the same data files.
services_url = os.environ.get(SERVICES_URL_SETTING)
if services_url:
    lookups = mock_service_lookups_from_environment()
    answered_by = f"the mock server at {services_url}, over HTTP"
else:
    lookups = mock_lookups(load_mock_data(MOCK_DATA_PATH))
    answered_by = "in-process mocks, with no server"

form_tab, free_text_tab = st.tabs(["Form", "Free text (four agents)"])
with form_tab:
    _form_tab()
with free_text_tab:
    _free_text_tab()
