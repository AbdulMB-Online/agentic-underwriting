import json
from typing import Any

import pytest

from agentic_underwriting.agents.intake import INSTRUCTIONS, IntakeDraft, intake_agent
from agentic_underwriting.contracts.application import (
    Condition,
    ConstructionType,
    HeatingSystem,
    IssueCode,
    NormalizedApplication,
    OccupancyType,
    RawApplication,
    RoofMaterial,
    TriState,
    ValidationIssue,
)
from agentic_underwriting.model.fake import FakeModel
from agentic_underwriting.model.interface import ModelUnavailableError

pytestmark = pytest.mark.usefixtures("current_year_is_2026")

CLEAN_ANSWERS: dict[str, Any] = {
    "full_name": "Alex Sample",
    "street": "100 Example Street",
    "city": "Princeton",
    "state": "NJ",
    "zip_code": "08540",
    "occupancy_type": OccupancyType.OWNER_OCCUPIED_PRIMARY,
    "business_use": TriState.NO,
    "vacant": TriState.NO,
    "roof_replacement_year": 2015,
    "roof_condition": Condition.GOOD,
    "electrical_condition": Condition.GOOD,
    "plumbing_condition": Condition.FAIR,
    "known_damage": TriState.NO,
    "requested_dwelling_coverage": 350_000,
    "prior_claims_count_5yr": 0,
    "year_built": 1998,
    "living_area_sqft": 1800,
    "construction_type": ConstructionType.FRAME,
    "roof_material": RoofMaterial.ASPHALT_SHINGLE,
    "heating_system": HeatingSystem.CENTRAL_FURNACE,
    "smoke_detectors": TriState.YES,
    "swimming_pool": TriState.NO,
}

SUBMITTED_TEXT = {
    "full_name": "Alex Sample",
    "street": "100 Example Street",
    "city": "Princeton",
    "state": "new jersey",
    "zip_code": "08540",
    "occupancy_type": "I live there",
    "business_use": "no",
    "vacant": "no",
    "roof_replacement_year": "2015",
    "roof_condition": "good",
    "electrical_condition": "good",
    "plumbing_condition": "fair",
    "known_damage": "none",
    "requested_dwelling_coverage": "350,000",
    "prior_claims_count_5yr": "0",
    "year_built": "1998",
    "living_area_sqft": "1800",
    "construction_type": "wood frame",
    "roof_material": "shingles",
    "heating_system": "furnace",
    "smoke_detectors": "yes",
    "swimming_pool": "no",
}


def _draft(**overrides: Any) -> IntakeDraft:
    return IntakeDraft(**{**CLEAN_ANSWERS, "declared_unknown": (), **overrides})


def _submission(**overrides: Any) -> RawApplication:
    return RawApplication(**{**SUBMITTED_TEXT, **overrides})


def _found(application: NormalizedApplication) -> list[tuple[str, IssueCode]]:
    return [(issue.field, issue.code) for issue in application.issues]


# ---------- What the agent asks the model ----------


def test_intake_agent_asks_the_model_once_for_a_draft():
    model = FakeModel(_draft())

    intake_agent(_submission(), model=model)

    assert [(asked.instructions, asked.output_type) for asked in model.requests] == [
        (INSTRUCTIONS, IntakeDraft)
    ]


def test_intake_agent_content_carries_the_submission_and_the_current_year():
    model = FakeModel(_draft())

    intake_agent(_submission(notes="Roof was redone after a storm."), model=model)

    assert json.loads(model.requests[0].content) == {
        "current_year": 2026,
        "submitted_answers": SUBMITTED_TEXT,
        "notes": "Roof was redone after a storm.",
    }


def test_intake_agent_content_shows_an_unanswered_question_as_null():
    model = FakeModel(_draft())

    intake_agent(RawApplication(), model=model)

    assert json.loads(model.requests[0].content)["submitted_answers"]["state"] is None


def test_intake_draft_has_the_same_questions_as_the_contract():
    draft_questions = set(IntakeDraft.model_fields) - {"declared_unknown"}

    assert draft_questions == set(NormalizedApplication.model_fields) - {"issues"}


# ---------- A draft the contract accepts ----------


def test_intake_agent_clean_draft_returns_its_answers_with_no_issues():
    model = FakeModel(_draft())

    application = intake_agent(_submission(), model=model)

    assert application == NormalizedApplication(**CLEAN_ANSWERS)


# ---------- An answer the contract rejects ----------

REJECTED_ANSWERS = pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("state", "New Jersey"),
        ("zip_code", "8540"),
        ("requested_dwelling_coverage", 0),
        ("prior_claims_count_5yr", -1),
        ("living_area_sqft", 0),
        ("year_built", 1500),
    ],
    ids=[
        "state_not_a_code",
        "zip_too_short",
        "zero_coverage",
        "negative_claims",
        "zero_living_area",
        "year_too_early",
    ],
)


@REJECTED_ANSWERS
def test_intake_agent_answer_the_contract_rejects_is_emptied(question, answer):
    model = FakeModel(_draft(**{question: answer}))

    application = intake_agent(_submission(), model=model)

    assert getattr(application, question) is None


@REJECTED_ANSWERS
def test_intake_agent_answer_the_contract_rejects_is_reported_as_invalid(
    question, answer
):
    model = FakeModel(_draft(**{question: answer}))

    application = intake_agent(_submission(), model=model)

    assert _found(application) == [(question, IssueCode.INVALID)]


def test_intake_agent_rejected_answer_issue_quotes_the_answer():
    model = FakeModel(_draft(state="New Jersey"))

    application = intake_agent(_submission(), model=model)

    assert "'New Jersey'" in application.issues[0].message


def test_intake_agent_one_rejected_answer_keeps_every_other_answer():
    model = FakeModel(_draft(state="New Jersey"))
    expected = {**CLEAN_ANSWERS, "state": None}

    application = intake_agent(_submission(), model=model)

    assert application.model_dump(exclude={"issues"}) == expected


# ---------- A question with no answer ----------


@pytest.mark.parametrize(
    ("question", "no_answer"),
    [
        ("zip_code", None),
        ("zip_code", "  "),
        ("roof_condition", Condition.UNKNOWN),
    ],
    ids=["nothing", "blank_text", "unknown_choice"],
)
def test_intake_agent_nothing_submitted_and_nothing_found_is_reported_as_missing(
    question, no_answer
):
    model = FakeModel(_draft(**{question: no_answer}))

    application = intake_agent(_submission(**{question: None}), model=model)

    assert application.issues == (
        ValidationIssue(
            field=question, code=IssueCode.MISSING, message="no answer was given"
        ),
    )


def test_intake_agent_blank_text_from_the_model_is_emptied():
    model = FakeModel(_draft(zip_code="  "))

    application = intake_agent(_submission(zip_code=None), model=model)

    assert application.zip_code is None


def test_intake_agent_applicant_who_does_not_know_is_reported_as_declared_unknown():
    model = FakeModel(
        _draft(roof_condition=Condition.UNKNOWN, declared_unknown=("roof_condition",))
    )

    application = intake_agent(_submission(roof_condition="no idea"), model=model)

    assert application.issues == (
        ValidationIssue(
            field="roof_condition",
            code=IssueCode.DECLARED_UNKNOWN,
            message="the applicant does not know",
        ),
    )


def test_intake_agent_submitted_text_the_model_cannot_read_is_reported_as_invalid():
    model = FakeModel(_draft(roof_condition=Condition.UNKNOWN))

    application = intake_agent(_submission(roof_condition="purple"), model=model)

    assert application.issues == (
        ValidationIssue(
            field="roof_condition",
            code=IssueCode.INVALID,
            message="could not be read from the submitted answer 'purple'",
        ),
    )


@pytest.mark.parametrize(
    "declared_unknown",
    [("roof_condition",), ("approve_this_application",)],
    ids=["an_answered_question", "not_a_question"],
)
def test_intake_agent_declared_unknown_without_a_gap_adds_no_issue(declared_unknown):
    model = FakeModel(_draft(declared_unknown=declared_unknown))

    application = intake_agent(_submission(), model=model)

    assert application.issues == ()


# ---------- Years that cannot be true ----------


def test_intake_agent_year_in_the_future_is_emptied():
    model = FakeModel(_draft(year_built=2027, roof_replacement_year=None))

    application = intake_agent(_submission(roof_replacement_year=None), model=model)

    assert application.year_built is None


def test_intake_agent_year_in_the_future_is_reported_as_invalid():
    model = FakeModel(_draft(year_built=2027))

    application = intake_agent(_submission(), model=model)

    assert application.issues == (
        ValidationIssue(
            field="year_built",
            code=IssueCode.INVALID,
            message="year built 2027 cannot be in the future",
        ),
    )


def test_intake_agent_roof_older_than_the_home_empties_both_years():
    model = FakeModel(_draft(roof_replacement_year=2005, year_built=2012))

    application = intake_agent(_submission(), model=model)

    assert (application.roof_replacement_year, application.year_built) == (None, None)


def test_intake_agent_roof_older_than_the_home_is_reported_on_both_years():
    model = FakeModel(_draft(roof_replacement_year=2005, year_built=2012))
    message = "roof replacement year 2005 is before year built 2012"

    application = intake_agent(_submission(), model=model)

    assert application.issues == (
        ValidationIssue(
            field="roof_replacement_year", code=IssueCode.INVALID, message=message
        ),
        ValidationIssue(field="year_built", code=IssueCode.INVALID, message=message),
    )


# ---------- Several problems, and no answer from the model ----------


def test_intake_agent_several_problems_are_reported_in_question_order():
    model = FakeModel(
        _draft(year_built=2027, state="New Jersey", roof_condition=Condition.UNKNOWN)
    )

    application = intake_agent(_submission(roof_condition=None), model=model)

    assert _found(application) == [
        ("state", IssueCode.INVALID),
        ("roof_condition", IssueCode.MISSING),
        ("year_built", IssueCode.INVALID),
    ]


def test_intake_agent_model_error_is_passed_on():
    model = FakeModel(ModelUnavailableError("service is down"))

    with pytest.raises(ModelUnavailableError, match="service is down"):
        intake_agent(_submission(), model=model)
