"""Eligibility checks: reasons an application cannot be approved automatically."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from agentic_underwriting.contracts.application import (
    NormalizedApplication,
    OccupancyType,
    TriState,
)
from agentic_underwriting.contracts.enrichment import PropertyEvidence, PropertyType
from agentic_underwriting.policy.rules import EligibilityOutcome, PolicyRules


class EligibilityRule(StrEnum):
    UNSUPPORTED_STATE = "ELIG-UNSUPPORTED-STATE"
    NOT_OWNER_OCCUPIED = "ELIG-NOT-OWNER-OCCUPIED"
    VACANT = "ELIG-VACANT"
    BUSINESS_USE = "ELIG-BUSINESS-USE"
    KNOWN_DAMAGE = "ELIG-KNOWN-DAMAGE"
    MISSING_INFORMATION = "ELIG-MISSING-INFORMATION"
    UNSUPPORTED_PROPERTY_TYPE = "ELIG-UNSUPPORTED-PROPERTY-TYPE"
    UNVERIFIED_PROPERTY_TYPE = "ELIG-UNVERIFIED-PROPERTY-TYPE"
    PROVISIONAL_SCORE = "ELIG-PROVISIONAL-SCORE"


class EligibilityFinding(BaseModel):
    """One rule the application triggered, the outcome and the answer behind it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule: EligibilityRule
    outcome: EligibilityOutcome
    field: str


class EligibilityResult(BaseModel):
    """Every finding for one application under one version of the rules.

    No findings means the application is eligible.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rules_version: str
    findings: tuple[EligibilityFinding, ...]


def check_eligibility(
    application: NormalizedApplication, rules: PolicyRules
) -> EligibilityResult:
    supported_states = rules.eligibility.supported_states
    outcomes = rules.eligibility.outcomes
    findings: list[EligibilityFinding] = []

    def report(rule: EligibilityRule, outcome: EligibilityOutcome, field: str) -> None:
        findings.append(EligibilityFinding(rule=rule, outcome=outcome, field=field))

    def report_missing(field: str) -> None:
        report(EligibilityRule.MISSING_INFORMATION, outcomes.missing_information, field)

    if application.state is None:
        report_missing("state")
    elif application.state not in supported_states:
        report(EligibilityRule.UNSUPPORTED_STATE, outcomes.unsupported_state, "state")

    if application.occupancy_type is OccupancyType.UNKNOWN:
        report_missing("occupancy_type")
    elif application.occupancy_type is not OccupancyType.OWNER_OCCUPIED_PRIMARY:
        report(
            EligibilityRule.NOT_OWNER_OCCUPIED,
            outcomes.not_owner_occupied,
            "occupancy_type",
        )

    yes_no_checks = (
        ("vacant", application.vacant, EligibilityRule.VACANT, outcomes.vacant),
        (
            "business_use",
            application.business_use,
            EligibilityRule.BUSINESS_USE,
            outcomes.business_use,
        ),
        (
            "known_damage",
            application.known_damage,
            EligibilityRule.KNOWN_DAMAGE,
            outcomes.known_damage,
        ),
    )
    for field, answer, rule, outcome in yes_no_checks:
        if answer is TriState.UNKNOWN:
            report_missing(field)
        elif answer is TriState.YES:
            report(rule, outcome, field)

    return EligibilityResult(rules_version=rules.version, findings=tuple(findings))


def check_property_type(
    property_record: PropertyEvidence | None, rules: PolicyRules
) -> tuple[EligibilityFinding, ...]:
    """The finding, if any, about the kind of property on record.

    The application form does not ask for the property type, so it can only
    come from a record. Rules that list no supported types do not check it.
    """
    supported = rules.eligibility.supported_property_types
    outcomes = rules.eligibility.outcomes
    if (
        supported is None
        or outcomes.unsupported_property_type is None
        or outcomes.unverified_property_type is None
    ):
        return ()

    found = None if property_record is None else property_record.property_type
    if found is None or found is PropertyType.UNKNOWN:
        rule = EligibilityRule.UNVERIFIED_PROPERTY_TYPE
        outcome = outcomes.unverified_property_type
    elif found not in supported:
        rule = EligibilityRule.UNSUPPORTED_PROPERTY_TYPE
        outcome = outcomes.unsupported_property_type
    else:
        return ()
    return (EligibilityFinding(rule=rule, outcome=outcome, field="property_type"),)
