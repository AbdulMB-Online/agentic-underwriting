"""Enrichment agent: gathers outside evidence about one application.

The model plans: at each step it picks which lookups to run next. Plain code
decides what really runs. It runs a lookup only when its inputs exist, never
twice, and never past the step limit. Code also stamps every result, compares
declared answers with found facts, and gives every lookup that produced no
evidence a gap that says why.

The model sees which inputs exist and how each lookup ended. It is not sent
the applicant's details.
"""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict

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
from agentic_underwriting.model.interface import Model

# The most times the model is asked what to look up next.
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

INSTRUCTIONS = """\
You plan the evidence lookups for a home insurance application. Other code runs \
the lookups you choose and reports back what happened.

The message you receive is a JSON document with three parts:
- "inputs_available": for each input a lookup can need, whether it is known yet.
- "lookups": each lookup, the inputs it needs, and its status. "not_run" means it \
has no outcome yet. Any other status means it is finished.
- "steps_left": how many more times you will be asked, counting this one.

Return in "lookups" the lookups to run next:
- Choose every lookup whose status is "not_run" and whose needed inputs are all \
available. Running them together saves a step.
- The hazard lookup needs "region_id", which becomes available only after the \
address lookup has found the address. You may choose both in the same step: the \
address lookup runs first.
- Do not choose a lookup that is finished. It will not run again.
- Return an empty list when no "not_run" lookup can usefully run.

An underwriter follows up on every lookup that did not run, so leaving one out \
when it could have run creates needless work.
"""


class EnrichmentStep(BaseModel):
    """What the model proposes at one step: the lookups to run next."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lookups: tuple[Lookup, ...]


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

    for step in range(MAX_STEPS):
        # Settled before the model is asked, so no step is spent on a
        # lookup that code already knows cannot run.
        settle_what_cannot_run()
        if all(is_finished(lookup) for lookup in Lookup):
            break
        reply = model.generate(
            instructions=INSTRUCTIONS,
            content=_content(application, evidence, gaps, MAX_STEPS - step),
            output_type=EnrichmentStep,
        )
        if not reply.output.lookups:
            break
        # Lookups run in a fixed order, so the address is found before the
        # hazard lookup needs its region. A lookup named twice runs once.
        for lookup in Lookup:
            if lookup in reply.output.lookups and not is_finished(lookup):
                _run(lookup, lookups, application, evidence, gaps)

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
    """Run one lookup and record its evidence or its gap.

    A lookup that lacks an input is left alone: it is either waiting for an
    input that may still arrive, or it is settled before the next step.
    """
    missing, _ = _missing_inputs(lookup, application, evidence, gaps)
    if missing:
        return

    inputs = _inputs(application, evidence)
    source: Any = getattr(lookups, lookup.value)
    try:
        found: EvidenceRecord | None = source.find(
            **{name: inputs[name] for name in NEEDS[lookup]}
        )
    except LookupUnavailableError as error:
        gaps[lookup] = EvidenceGap(
            lookup=lookup, reason=GapReason.UNAVAILABLE, message=str(error)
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
    steps_left: int,
) -> str:
    """What the model plans from: which inputs exist and how each lookup ended."""

    def status(lookup: Lookup) -> str:
        if lookup in evidence:
            return "found"
        if lookup in gaps:
            return gaps[lookup].reason.value
        return "not_run"

    inputs = _inputs(application, evidence)
    return json.dumps(
        {
            "inputs_available": {
                name: value is not None for name, value in inputs.items()
            },
            "lookups": {
                lookup.value: {"needs": list(NEEDS[lookup]), "status": status(lookup)}
                for lookup in Lookup
            },
            "steps_left": steps_left,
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
