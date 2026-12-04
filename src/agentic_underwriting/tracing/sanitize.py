"""Sanitising: what a trace may hold of an agent's input and output.

A trace is read by more people and tools than the case record is, so it does
not carry what identifies the applicant. The name and the street are masked,
and free text, which can say anything, is replaced by its length. An intake
issue that quotes what the applicant submitted keeps its question and its
kind, and loses its message. Every other value is kept, so a trace still
shows what an agent worked from and what it produced. The case record itself
is not changed.
"""

from typing import Any

from agentic_underwriting.contracts.application import IssueCode, ValidationIssue

# Answers that identify the applicant.
IDENTIFYING = frozenset({"full_name", "street"})
# Text the applicant wrote freely, or that was read from their document.
FREE_TEXT = frozenset({"document_text", "notes"})

MASK = "[redacted]"

_ISSUE_FIELDS = frozenset(ValidationIssue.model_fields)
# The issue about the uploaded document as a whole. Its message is fixed
# wording that quotes nothing, and says why a document was not used.
_DOCUMENT = "document"


def sanitized(value: Any) -> Any:
    """The same document with identifying answers masked, at any depth.

    A blank answer stays blank, so a missing name can be told from a masked one.
    """
    if isinstance(value, list):
        return [sanitized(part) for part in value]
    if not isinstance(value, dict):
        return value
    if _quotes_the_applicant(value):
        return {**value, "message": _length_only(value["message"])}
    return {key: _sanitized_answer(key, part) for key, part in value.items()}


def _quotes_the_applicant(value: dict[str, Any]) -> bool:
    """Whether this is an intake issue whose message repeats submitted words.

    An answer that could not be used is reported with the words it was given
    in. An answer that is missing or not known is reported in fixed wording.
    """
    return (
        value.keys() == _ISSUE_FIELDS
        and value["code"] == IssueCode.INVALID
        and value["field"] != _DOCUMENT
    )


def _length_only(text: object) -> str:
    return f"[redacted: {len(str(text)):,} characters]"


def _sanitized_answer(key: str, value: Any) -> Any:
    if value is None:
        return None
    if key in IDENTIFYING:
        return MASK
    if key in FREE_TEXT:
        return _length_only(value)
    return sanitized(value)
