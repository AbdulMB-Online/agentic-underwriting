"""Enrichment agent: gathers outside evidence about one application.

The model acts: it is offered one tool for each lookup and calls the ones it
wants run. After each call it is told how the lookup ended, and it can call
more tools in a further round.

Plain code keeps control of what a call does. A lookup runs only when its
inputs exist, never twice, and never past the round limit. Code also stamps
every result, compares declared answers with found facts, and gives every
lookup that produced no evidence a gap that says why. A lookup that fails,
for whatever reason, becomes a gap and never ends the step.

A tool takes no input from the model. Code supplies the applicant's details
to the lookup, and the model is told only how the lookup ended, so it is
never shown those details.
"""

import json
from functools import partial
from typing import Any

from agentic_underwriting.contracts.application import NormalizedApplication
from agentic_underwriting.contracts.enrichment import (
    AddressEvidence,
    ClaimsEvidence,
    Discrepancy,
    EnrichmentInput,
    EnrichmentResult,
    EvidenceGap,
    EvidenceRecord,
    GapReason,
    Lookup,
    PropertyEvidence,
)
from agentic_underwriting.enrichment.lookups import LookupUnavailableError, Lookups
from agentic_underwriting.model.interface import Model, Tool

# The most rounds of tool calls the model gets.
MAX_STEPS = 4

# What each lookup needs before it can run. The names are the arguments of
# its `find`. `region_id` comes from the address lookup; the rest come from
# the application.
NEEDS: dict[Lookup, tuple[str, ...]] = {
    Lookup.ADDRESS: ("street", "city", "state", "zip_code"),
    Lookup.PROPERTY_RECORD: ("street", "zip_code"),
    Lookup.HAZARD: ("region_id",),
    Lookup.CLAIMS: ("full_name", "street", "zip_code"),
}

# The tool the model calls to run each lookup, and what the model is told
# the tool does.
TOOL_NAMES: dict[Lookup, str] = {lookup: f"{lookup.value}_lookup" for lookup in Lookup}
TOOL_DESCRIPTIONS: dict[Lookup, str] = {
    Lookup.ADDRESS: (
        "Checks the applicant's address against the address source and finds "
        "the region it is in. Needs the street, city, state and zip code."
    ),
    Lookup.PROPERTY_RECORD: (
        "Finds the public record of the property: its type, the year it was "
        "built, its living area and its construction. Needs the street and "
        "zip code."
    ),
    Lookup.HAZARD: (
        "Finds the environmental hazard score of the property's region. Needs "
        "the region, which is known only after address_lookup has found the "
        "address."
    ),
    Lookup.CLAIMS: (
        "Finds how many claims the applicant made in the last five years. "
        "Needs the applicant's name, the street and the zip code."
    ),
}

WAIT_FOR_THE_ADDRESS = (
    "cannot run yet: region_id is not known until address_lookup has found "
    "the address"
)

INSTRUCTIONS = """\
You gather outside evidence for a home insurance application by calling lookup \
tools.

Each tool runs one lookup. A tool takes no input: the code that runs it supplies \
the applicant's details, which you are not shown. After each call you are told \
how the lookup ended: "found", "not_found" or "unavailable".

The message you receive is a JSON document with three parts:
- "inputs_available": for each input a lookup can need, whether it is known yet.
- "lookups": each lookup, the tool that runs it, the inputs it needs, and its \
status. "not_run" means it has no outcome yet. Any other status means it is \
finished, and its tool will not run it again.
- "max_rounds": the most turns you get to call tools.

What to do:
- Call the tool of every lookup whose status is "not_run" and whose needed \
inputs are all available. Call them together in one turn where you can.
- hazard_lookup needs "region_id", which becomes known only when address_lookup \
finds the address. Call address_lookup first. You may call both in the same \
turn, as long as address_lookup comes first. If address_lookup does not find \
the address, hazard_lookup cannot run.
- Do not call a tool again once its lookup is finished. Each lookup has one outcome.
- Stop calling tools when no "not_run" lookup can usefully run.

An underwriter follows up on every lookup that did not run, so leaving one out \
when it could have run creates needless work.
"""


def enrichment_agent(
    enrichment_input: EnrichmentInput, *, model: Model, lookups: Lookups
) -> EnrichmentResult:
    """Gather evidence for one case.

    Raises a `ModelError` when the model gives no usable answer.
    """
    application = enrichment_input.application
    evidence: dict[Lookup, EvidenceRecord] = {}
    gaps: dict[Lookup, EvidenceGap] = {}

    def is_finished(lookup: Lookup) -> bool:
        return lookup in evidence or lookup in gaps

    def settle_what_cannot_run() -> None:
        """Give a gap to each lookup whose inputs can no longer arrive."""
        for lookup in Lookup:
            if not is_finished(lookup):
                missing, may_still_arrive = _missing_inputs(
                    lookup, application, evidence, gaps
                )
                if missing and not may_still_arrive:
                    gaps[lookup] = EvidenceGap(
                        lookup=lookup,
                        reason=GapReason.MISSING_INPUT,
                        message=f"cannot run without {' and '.join(missing)}",
                    )

    def everything_is_finished() -> bool:
        settle_what_cannot_run()
        return all(is_finished(lookup) for lookup in Lookup)

    def call(lookup: Lookup) -> str:
        """What happens when the model calls a lookup's tool, and what it is told."""
        settle_what_cannot_run()
        if is_finished(lookup):
            return f"already finished: {_status(lookup, evidence, gaps)}"
        missing, _ = _missing_inputs(lookup, application, evidence, gaps)
        if missing:
            # Only the hazard lookup can be waiting: its region may still arrive.
            return WAIT_FOR_THE_ADDRESS
        _run(lookup, lookups, application, evidence, gaps)
        return _status(lookup, evidence, gaps)

    # The model is asked only when there is something it could have run.
    if not everything_is_finished():
        model.run_tools(
            instructions=INSTRUCTIONS,
            content=_content(application, evidence, gaps),
            tools=[
                Tool(
                    name=TOOL_NAMES[lookup],
                    description=TOOL_DESCRIPTIONS[lookup],
                    run=partial(call, lookup),
                )
                for lookup in Lookup
            ],
            max_rounds=MAX_STEPS,
            finished=everything_is_finished,
        )

    settle_what_cannot_run()
    for lookup in Lookup:
        if not is_finished(lookup):
            gaps[lookup] = EvidenceGap(
                lookup=lookup,
                reason=GapReason.NOT_REQUESTED,
                message="the lookup was never requested",
            )

    return EnrichmentResult.model_validate(
        {
            "case_id": enrichment_input.case_id,
            **{lookup.value: evidence.get(lookup) for lookup in Lookup},
            "discrepancies": _discrepancies(application, evidence),
            "gaps": tuple(gaps[lookup] for lookup in Lookup if lookup in gaps),
        }
    )


def _status(
    lookup: Lookup,
    evidence: dict[Lookup, EvidenceRecord],
    gaps: dict[Lookup, EvidenceGap],
) -> str:
    """How a lookup stands: found, the reason it produced nothing, or not run."""
    if lookup in evidence:
        return "found"
    if lookup in gaps:
        return gaps[lookup].reason.value
    return "not_run"


def _inputs(
    application: NormalizedApplication, evidence: dict[Lookup, EvidenceRecord]
) -> dict[str, str | None]:
    """Every input a lookup can need, or None where it is not known."""
    address = evidence.get(Lookup.ADDRESS)
    return {
        "full_name": application.full_name,
        "street": application.street,
        "city": application.city,
        "state": application.state,
        "zip_code": application.zip_code,
        "region_id": address.region_id
        if isinstance(address, AddressEvidence)
        else None,
    }


def _missing_inputs(
    lookup: Lookup,
    application: NormalizedApplication,
    evidence: dict[Lookup, EvidenceRecord],
    gaps: dict[Lookup, EvidenceGap],
) -> tuple[tuple[str, ...], bool]:
    """The inputs a lookup lacks, and whether a later lookup may still supply them.

    Only the region can arrive later: the address lookup provides it, as long
    as that lookup has not already ended without finding the address.
    """
    inputs = _inputs(application, evidence)
    missing = tuple(name for name in NEEDS[lookup] if inputs[name] is None)
    may_still_arrive = missing == ("region_id",) and Lookup.ADDRESS not in gaps
    return missing, may_still_arrive


def _run(
    lookup: Lookup,
    lookups: Lookups,
    application: NormalizedApplication,
    evidence: dict[Lookup, EvidenceRecord],
    gaps: dict[Lookup, EvidenceGap],
) -> None:
    """Run one lookup, whose inputs all exist, and record its evidence or its gap."""
    inputs = _inputs(application, evidence)
    source: Any = getattr(lookups, lookup.value)
    try:
        found: EvidenceRecord | None = source.find(
            **{name: inputs[name] for name in NEEDS[lookup]}
        )
    except LookupUnavailableError:
        # The gap is worded here, not by the lookup. A lookup is handed in
        # from outside, and its own message can name the applicant.
        gaps[lookup] = EvidenceGap(
            lookup=lookup,
            reason=GapReason.UNAVAILABLE,
            message=f"{source.source} is unavailable",
        )
        return
    except Exception as error:
        # A fault in one lookup must not end the whole step. It is treated
        # like a source that is down: the others still run and the case goes
        # to a person. Only the kind of error is kept, because its message
        # can quote the applicant's details.
        gaps[lookup] = EvidenceGap(
            lookup=lookup,
            reason=GapReason.UNAVAILABLE,
            message=f"{source.source} failed unexpectedly ({type(error).__name__})",
        )
        return
    if found is None:
        gaps[lookup] = EvidenceGap(
            lookup=lookup,
            reason=GapReason.NOT_FOUND,
            message=f"{source.source} has no record",
        )
        return
    evidence[lookup] = found


def _content(
    application: NormalizedApplication,
    evidence: dict[Lookup, EvidenceRecord],
    gaps: dict[Lookup, EvidenceGap],
) -> str:
    """What the model starts from: which inputs exist and how each lookup stands."""
    inputs = _inputs(application, evidence)
    return json.dumps(
        {
            "inputs_available": {
                name: value is not None for name, value in inputs.items()
            },
            "lookups": {
                lookup.value: {
                    "tool": TOOL_NAMES[lookup],
                    "needs": list(NEEDS[lookup]),
                    "status": _status(lookup, evidence, gaps),
                }
                for lookup in Lookup
            },
            "max_rounds": MAX_STEPS,
        },
        indent=2,
    )


def _discrepancies(
    application: NormalizedApplication, evidence: dict[Lookup, EvidenceRecord]
) -> tuple[Discrepancy, ...]:
    """Each declared answer that differs from a found fact.

    An answer the applicant left empty, or a fact the record lacks, is not a
    disagreement: there is nothing to compare.
    """
    compared: list[tuple[str, int | str | None, int | str | None, str]] = []

    address = evidence.get(Lookup.ADDRESS)
    if isinstance(address, AddressEvidence):
        compared.append(("state", application.state, address.state, address.source))
        # A city is free text, so one typed in other capitals is the same city.
        city = application.city
        if city is not None and _plain(city) != _plain(address.city):
            compared.append(("city", city, address.city, address.source))

    record = evidence.get(Lookup.PROPERTY_RECORD)
    if isinstance(record, PropertyEvidence):
        compared += [
            ("year_built", application.year_built, record.year_built, record.source),
            (
                "living_area_sqft",
                application.living_area_sqft,
                record.living_area_sqft,
                record.source,
            ),
            (
                "construction_type",
                _known(application.construction_type.value),
                _known(record.construction_type.value),
                record.source,
            ),
        ]

    claims = evidence.get(Lookup.CLAIMS)
    if isinstance(claims, ClaimsEvidence):
        compared.append(
            (
                "prior_claims_count_5yr",
                application.prior_claims_count_5yr,
                claims.prior_claims_count_5yr,
                claims.source,
            )
        )

    return tuple(
        Discrepancy(question=question, declared=declared, found=found, source=source)
        for question, declared, found, source in compared
        if declared is not None and found is not None and declared != found
    )


def _plain(text: str) -> str:
    """Text with case and spacing differences removed, for comparing."""
    return " ".join(text.split()).casefold()


def _known(choice: str) -> str | None:
    return None if choice == "unknown" else choice
