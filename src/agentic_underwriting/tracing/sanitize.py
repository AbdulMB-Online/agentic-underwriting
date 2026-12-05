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
from agentic_underwriting.model.interface import ModelError

# The one kind of error whose message is kept. A model error is raised by
# the model adapter and the agents, which word it from fixed text, numbers
# and names that cannot hold an applicant's details, and their tests check
# that nothing else gets into it.
#
# No other error is trusted, whatever its type. A lookup, for one, is handed
# in from outside, and whoever writes it words its errors.
_WORDED_HERE = (ModelError,)
# The longest description of an error that is kept.
_MAX_ERROR_CHARACTERS = 500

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


# A part of a name shorter than this is not masked by itself: it would
# blank out ordinary short words.
_SHORTEST_NAME_PART = 3


def identifying_values(value: Any) -> dict[str, set[str]]:
    """The applicant's name with its parts, and the street, wherever they are nested.

    These are the pieces of text to look for when identifying answers have to
    be masked inside free text, where there is no field name to go by. They
    are grouped by the answer they come from, so a caller can tell whether
    each kind was found at all.
    """
    found: dict[str, set[str]] = {}

    def add(kind: str, texts: set[str]) -> None:
        found.setdefault(kind, set()).update(texts)

    if isinstance(value, list):
        for part in value:
            for kind, texts in identifying_values(part).items():
                add(kind, texts)
    elif isinstance(value, dict):
        for key, part in value.items():
            if key in IDENTIFYING and isinstance(part, str) and part.strip():
                add(key, {part.strip()})
                if key == "full_name":
                    add(
                        key,
                        {
                            word
                            for word in part.split()
                            if len(word) >= _SHORTEST_NAME_PART
                        },
                    )
            else:
                for kind, texts in identifying_values(part).items():
                    add(kind, texts)
    return found


def describe_error(error: BaseException) -> str:
    """An error as a trace, a span or a case record may show it.

    A model error is shown with its message. Any other error is named by
    its kind alone: its message was written elsewhere, and can quote the
    very values it failed on.
    """
    kind = type(error).__name__
    if isinstance(error, _WORDED_HERE):
        return f"{kind}: {error}"[:_MAX_ERROR_CHARACTERS]
    return f"{kind} (message withheld)"

