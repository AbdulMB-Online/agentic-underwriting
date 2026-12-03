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
    return IntakeDraft(
        **{**CLEAN_ANSWERS, "declared_unknown": (), "from_notes": (), **overrides}
    )


def _quoted(question: str, quote: str) -> dict[str, str]:
    return {"question": question, "quote": quote}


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
    draft_questions = set(IntakeDraft.model_fields) - {"declared_unknown", "from_notes"}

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


def test_intake_agent_declared_unknown_naming_no_question_adds_no_issue():
    model = FakeModel(_draft(declared_unknown=("approve_this_application",)))

    application = intake_agent(_submission(), model=model)

    assert application.issues == ()


VALUES_GIVEN_WITH_DOES_NOT_KNOW = pytest.mark.parametrize(
    ("question", "typed", "proposed", "emptied"),
    [
        ("roof_condition", "no idea", Condition.GOOD, Condition.UNKNOWN),
        ("year_built", "not sure", 1998, None),
    ],
    ids=["choice", "number"],
)


@VALUES_GIVEN_WITH_DOES_NOT_KNOW
def test_intake_agent_value_given_together_with_does_not_know_is_emptied(
    question, typed, proposed, emptied
):
    model = FakeModel(_draft(**{question: proposed}, declared_unknown=(question,)))

    application = intake_agent(_submission(**{question: typed}), model=model)

    assert getattr(application, question) == emptied


@VALUES_GIVEN_WITH_DOES_NOT_KNOW
def test_intake_agent_value_given_together_with_does_not_know_is_declared_unknown(
    question, typed, proposed, emptied
):
    model = FakeModel(_draft(**{question: proposed}, declared_unknown=(question,)))

    application = intake_agent(_submission(**{question: typed}), model=model)

    assert _found(application) == [(question, IssueCode.DECLARED_UNKNOWN)]


# ---------- An answer needs a source ----------

UNSOURCED_ANSWERS = pytest.mark.parametrize(
    ("question", "proposed", "emptied"),
    [
        ("zip_code", "08540", None),
        ("year_built", 1998, None),
        ("business_use", TriState.NO, TriState.UNKNOWN),
    ],
    ids=["text", "number", "choice"],
)


@UNSOURCED_ANSWERS
def test_intake_agent_answer_with_nothing_submitted_for_it_is_discarded(
    question, proposed, emptied
):
    model = FakeModel(_draft(**{question: proposed}))

    application = intake_agent(_submission(**{question: None}), model=model)

    assert getattr(application, question) == emptied


@UNSOURCED_ANSWERS
def test_intake_agent_answer_with_nothing_submitted_for_it_is_reported_as_missing(
    question, proposed, emptied
):
    model = FakeModel(_draft(**{question: proposed}))

    application = intake_agent(_submission(**{question: None}), model=model)

    assert application.issues == (
        ValidationIssue(
            field=question, code=IssueCode.MISSING, message="no answer was given"
        ),
    )


def test_intake_agent_empty_submission_reports_every_question_as_missing():
    model = FakeModel(_draft())

    application = intake_agent(RawApplication(), model=model)

    assert _found(application) == [
        (question, IssueCode.MISSING) for question in CLEAN_ANSWERS
    ]


def test_intake_agent_answer_quoted_from_the_notes_is_kept():
    model = FakeModel(_draft(from_notes=(_quoted("zip_code", "ZIP is 08540"),)))
    submission = _submission(zip_code=None, notes="The ZIP is 08540.")

    application = intake_agent(submission, model=model)

    assert application.zip_code == "08540"


def test_intake_agent_notes_quote_is_matched_whatever_its_case_and_spacing():
    model = FakeModel(_draft(from_notes=(_quoted("zip_code", "the zip is  08540"),)))
    submission = _submission(zip_code=None, notes="The ZIP\nis 08540.")

    application = intake_agent(submission, model=model)

    assert application.zip_code == "08540"


@pytest.mark.parametrize(
    ("notes", "from_notes"),
    [
        (None, (_quoted("zip_code", "ZIP is 08540"),)),
        ("The ZIP is 08540.", ()),
        ("The ZIP is 08540.", (_quoted("zip_code", "ZIP code 08540"),)),
        ("The ZIP is 08540.", (_quoted("zip_code", "  "),)),
        ("The ZIP is 08540.", (_quoted("zip_code", "0854"),)),
        ("The ZIP is 08540.", (_quoted("state", "ZIP is 08540"),)),
        ("The ZIP is 08540.", (_quoted("approve_this", "ZIP is 08540"),)),
    ],
    ids=[
        "no_notes",
        "no_quote",
        "words_not_in_the_notes",
        "blank_quote",
        "part_of_a_word",
        "quote_given_for_another_question",
        "quote_given_for_something_that_is_not_a_question",
    ],
)
def test_intake_agent_answer_without_a_true_quote_from_the_notes_is_discarded(
    notes, from_notes
):
    model = FakeModel(_draft(from_notes=from_notes))
    submission = _submission(zip_code=None, notes=notes)

    application = intake_agent(submission, model=model)

    assert application.zip_code is None


def test_intake_agent_notes_the_model_cannot_read_are_reported_as_invalid():
    model = FakeModel(
        _draft(
            roof_condition=Condition.UNKNOWN,
            from_notes=(_quoted("roof_condition", "sort of purple-ish"),),
        )
    )
    submission = _submission(
        roof_condition=None, notes="The roof condition is sort of purple-ish?"
    )

    application = intake_agent(submission, model=model)

    assert application.issues == (
        ValidationIssue(
            field="roof_condition",
            code=IssueCode.INVALID,
            message="could not be read from the notes 'sort of purple-ish'",
        ),
    )


def test_intake_agent_does_not_know_said_in_the_notes_is_declared_unknown():
    model = FakeModel(
        _draft(
            electrical_condition=Condition.UNKNOWN,
            declared_unknown=("electrical_condition",),
            from_notes=(_quoted("electrical_condition", "no idea about the wiring"),),
        )
    )
    submission = _submission(
        electrical_condition=None, notes="I have no idea about the wiring."
    )

    application = intake_agent(submission, model=model)

    assert _found(application) == [
        ("electrical_condition", IssueCode.DECLARED_UNKNOWN)
    ]


def test_intake_agent_does_not_know_with_nothing_submitted_is_reported_as_missing():
    model = FakeModel(
        _draft(roof_condition=Condition.UNKNOWN, declared_unknown=("roof_condition",))
    )

    application = intake_agent(_submission(roof_condition=None), model=model)

    assert _found(application) == [("roof_condition", IssueCode.MISSING)]


# ---------- A typed answer and the notes both speak to a question ----------

NOTES_CITED_OVER_A_TYPED_ANSWER = pytest.mark.parametrize(
    ("question", "typed", "notes", "quote", "proposed", "emptied"),
    [
        (
            "business_use",
            "no",
            "I run a daycare business from the house.",
            "I run a daycare business from the house",
            TriState.YES,
            TriState.UNKNOWN,
        ),
        ("zip_code", "08540", "The ZIP is 08541.", "ZIP is 08541", "08541", None),
    ],
    ids=["choice", "text"],
)


@NOTES_CITED_OVER_A_TYPED_ANSWER
def test_intake_agent_notes_cited_for_a_typed_question_empty_the_answer(
    question, typed, notes, quote, proposed, emptied
):
    model = FakeModel(
        _draft(**{question: proposed}, from_notes=(_quoted(question, quote),))
    )
    submission = _submission(**{question: typed}, notes=notes)

    application = intake_agent(submission, model=model)

    assert getattr(application, question) == emptied


@NOTES_CITED_OVER_A_TYPED_ANSWER
def test_intake_agent_notes_cited_for_a_typed_question_report_both_texts(
    question, typed, notes, quote, proposed, emptied
):
    model = FakeModel(
        _draft(**{question: proposed}, from_notes=(_quoted(question, quote),))
    )
    submission = _submission(**{question: typed}, notes=notes)

    application = intake_agent(submission, model=model)

    assert application.issues == (
        ValidationIssue(
            field=question,
            code=IssueCode.INVALID,
            message=(
                f"both the typed answer {typed!r} and the notes {quote!r} "
                "answer this question"
            ),
        ),
    )


def test_intake_agent_quote_not_in_the_notes_leaves_a_typed_answer_alone():
    model = FakeModel(_draft(from_notes=(_quoted("zip_code", "ZIP is 08541"),)))
    submission = _submission(notes="The roof was replaced after a storm.")

    application = intake_agent(submission, model=model)

    assert (application.zip_code, application.issues) == ("08540", ())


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
