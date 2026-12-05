from agentic_underwriting.enrichment.lookups import LookupUnavailableError
from agentic_underwriting.model.interface import ModelUnavailableError
from agentic_underwriting.tracing.sanitize import (
    describe_error,
    identifying_values,
    sanitized,
)


def test_sanitized_masks_the_name_and_street_wherever_they_are_nested():
    document = {
        "case_id": "case-001",
        "application": {
            "full_name": "Alex Sample",
            "street": "100 Example Street",
            "city": "Princeton",
            "year_built": 1998,
        },
    }

    assert sanitized(document) == {
        "case_id": "case-001",
        "application": {
            "full_name": "[redacted]",
            "street": "[redacted]",
            "city": "Princeton",
            "year_built": 1998,
        },
    }


def test_sanitized_replaces_free_text_with_its_length():
    document = {"document_text": "x" * 727, "notes": "Call after 5pm."}

    assert sanitized(document) == {
        "document_text": "[redacted: 727 characters]",
        "notes": "[redacted: 15 characters]",
    }


def test_sanitized_leaves_a_blank_answer_blank():
    # A reader must still be able to tell a missing name from a masked one.
    document = {"full_name": None, "street": None, "notes": None}

    assert sanitized(document) == document


def test_sanitized_masks_the_words_an_invalid_issue_quotes_and_nothing_else_in_it():
    quoting = {
        "field": "roof_condition",
        "code": "invalid",
        "message": "could not be read from the notes 'ask Alex Sample'",
    }
    fixed_wording = {
        "field": "year_built",
        "code": "missing",
        "message": "no answer was given",
    }
    about_the_document = {
        "field": "document",
        "code": "invalid",
        "message": "the document contains instructions addressed to the system",
    }

    result = sanitized({"issues": [quoting, fixed_wording, about_the_document]})

    assert result == {
        "issues": [
            {**quoting, "message": "[redacted: 50 characters]"},
            fixed_wording,
            about_the_document,
        ]
    }


def test_identifying_values_are_the_name_with_its_longer_parts_and_the_street():
    document = {
        "case_id": "case-001",
        "application": {
            "full_name": "Jo Ann Carter",
            "street": "18 Monument Avenue",
            "city": "Richmond",
            "notes": None,
        },
    }

    # "Jo" is too short to mask by itself: it would blank out ordinary words.
    assert identifying_values(document) == {
        "full_name": {"Jo Ann Carter", "Ann", "Carter"},
        "street": {"18 Monument Avenue"},
    }


def test_identifying_values_are_found_inside_a_list_of_documents():
    documents = [{"full_name": "Jamie Carter"}, {"street": "18 Monument Avenue"}]

    assert identifying_values(documents) == {
        "full_name": {"Jamie Carter", "Jamie", "Carter"},
        "street": {"18 Monument Avenue"},
    }


def test_describe_error_keeps_the_message_of_a_model_error_only():
    # A model error's message is worded in this code, and its tests check
    # that nothing else gets into it. Every other error is worded by whoever
    # raised it, so only its kind is kept.
    quoting = "no reply for 100 Example Street"

    described = [
        describe_error(ModelUnavailableError("the model service failed (status 529)")),
        describe_error(LookupUnavailableError(quoting)),
        describe_error(ValueError(quoting)),
    ]

    assert described == [
        "ModelUnavailableError: the model service failed (status 529)",
        "LookupUnavailableError (message withheld)",
        "ValueError (message withheld)",
    ]

