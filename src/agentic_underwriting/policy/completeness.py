"""Completeness check: which required questions the applicant left unanswered."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from agentic_underwriting.contracts.application import NormalizedApplication
from agentic_underwriting.policy.rules import PolicyRules


class CompletenessResult(BaseModel):
    """The unanswered required questions under one version of the rules.

    Nothing unanswered means the application is complete.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rules_version: str
    unanswered: tuple[str, ...]


def _is_unanswered(answer: object) -> bool:
    if answer is None:
        return True
    return isinstance(answer, StrEnum) and answer.value == "unknown"


def check_completeness(
    application: NormalizedApplication, rules: PolicyRules
) -> CompletenessResult:
    unanswered = tuple(
        question
        for question in rules.required_answers
        if _is_unanswered(getattr(application, question))
    )
    return CompletenessResult(rules_version=rules.version, unanswered=unanswered)
