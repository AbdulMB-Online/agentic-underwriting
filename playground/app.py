"""Playground: try an application against the policy engine by hand.

Run with:  uv run --group ui streamlit run playground/app.py

The page holds no rules of its own. It builds an application from the form
and shows what the policy engine returns for it.
"""

from datetime import date
from enum import StrEnum
from typing import Any

import streamlit as st
from pydantic import ValidationError

from agentic_underwriting.contracts.application import (
    Condition,
    ConstructionType,
    HeatingSystem,
    NormalizedApplication,
    OccupancyType,
    RoofMaterial,
    TriState,
)
from agentic_underwriting.policy.completeness import check_completeness
from agentic_underwriting.policy.eligibility import check_eligibility
from agentic_underwriting.policy.rules import HO3_V1_PATH, load_rules
from agentic_underwriting.policy.scoring import score_risk

WHOLE_NUMBER_ANSWERS = (
    "requested_dwelling_coverage",
    "prior_claims_count_5yr",
    "year_built",
    "living_area_sqft",
    "roof_replacement_year",
)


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


st.set_page_config(page_title="Underwriting playground", layout="wide")
st.title("Underwriting playground")
st.caption(
    "Fill in an application and run it through the policy engine. "
    "Empty a box or pick unknown to see how a missing answer is handled."
)

rules = load_rules(HO3_V1_PATH)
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
        answers["prior_claims_count_5yr"] = _text("Claims in the last five years", "0")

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
        answers["construction_type"] = _choice("Construction", ConstructionType.FRAME)
        answers["roof_material"] = _choice(
            "Roof material", RoofMaterial.ASPHALT_SHINGLE
        )
        answers["heating_system"] = _choice("Heating", HeatingSystem.CENTRAL_FURNACE)

    with condition:
        st.subheader("Condition")
        answers["roof_replacement_year"] = _text(
            "Year the roof was last replaced (blank: year built is used)", "2020"
        )
        answers["roof_condition"] = _choice("Roof condition", Condition.GOOD)
        answers["electrical_condition"] = _choice(
            "Electrical condition", Condition.GOOD
        )
        answers["plumbing_condition"] = _choice("Plumbing condition", Condition.GOOD)
        answers["known_damage"] = _choice("Known damage", TriState.NO)
        st.subheader("Safety")
        answers["smoke_detectors"] = _choice("Smoke detectors", TriState.YES)
        answers["swimming_pool"] = _choice("Swimming pool", TriState.NO)
        st.subheader("Not on the form")
        environmental_score = st.slider("Environmental hazard score", 0, 100, 0)
        assessment_year = st.number_input("Assessment year", value=date.today().year)

    submitted = st.form_submit_button("Run", type="primary")

if submitted:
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
        st.stop()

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
        total.metric("Total", _shown(score.total))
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
        if score.unscored:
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
