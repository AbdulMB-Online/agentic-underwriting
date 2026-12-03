"""Policy rules: the numbers the policy code reads, loaded from a rule file."""

from collections.abc import Hashable
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_underwriting.contracts.application import (
    NormalizedApplication,
    StateCode,
    Text,
)

HO3_V1_PATH = Path(__file__).with_name("ho3_v1.yaml")

Score = Annotated[int, Field(strict=True, ge=0, le=100)]
Weight = Annotated[int, Field(strict=True, ge=0, le=100)]
Years = Annotated[int, Field(strict=True, ge=0)]


class RiskBand(StrEnum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    VERY_HIGH = "very_high"


class EligibilityOutcome(StrEnum):
    DENY = "deny"
    REFER = "refer"


class _RulesModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ConditionScores(_RulesModel):
    """Scores for a known condition. An unknown condition has no score."""

    good: Score
    fair: Score
    poor: Score


class AgeBand(_RulesModel):
    """Ages up to and including up_to_years get this score."""

    up_to_years: Years
    score: Score


class AgeBands(_RulesModel):
    bands: tuple[AgeBand, ...]
    older_score: Score

    @model_validator(mode="after")
    def _bands_run_youngest_first(self) -> Self:
        limits = [band.up_to_years for band in self.bands]
        if limits != sorted(set(limits)):
            raise ValueError("age bands must run youngest first, without repeats")
        return self


class _Weights(_RulesModel):
    """Percent weights for one score. They must add up to 100."""

    @model_validator(mode="after")
    def _weights_add_up_to_100(self) -> Self:
        total = sum(self.model_dump().values())
        if total != 100:
            raise ValueError(f"weights add up to {total}, not 100")
        return self


class StructuralWeights(_Weights):
    roof: Weight
    electrical: Weight
    plumbing: Weight
    building_age: Weight
    known_damage: Weight


class SafetyWeights(_Weights):
    smoke_detectors: Weight
    swimming_pool: Weight


class TotalWeights(_Weights):
    structural: Weight
    environmental: Weight
    claims: Weight
    safety: Weight


class RiskBandLimit(_RulesModel):
    """Totals below this limit fall in this band."""

    below: Score
    band: RiskBand


class RiskBands(_RulesModel):
    bands: tuple[RiskBandLimit, ...]
    highest: RiskBand

    @model_validator(mode="after")
    def _bands_run_lowest_first(self) -> Self:
        limits = [limit.below for limit in self.bands]
        if limits != sorted(set(limits)):
            raise ValueError("risk bands must run lowest first, without repeats")
        return self


class EligibilityOutcomes(_RulesModel):
    """What happens to an application that meets each condition."""

    unsupported_state: EligibilityOutcome
    not_owner_occupied: EligibilityOutcome
    vacant: EligibilityOutcome
    business_use: EligibilityOutcome
    known_damage: EligibilityOutcome
    missing_information: EligibilityOutcome


class EligibilityRules(_RulesModel):
    supported_states: Annotated[tuple[StateCode, ...], Field(min_length=1)]
    outcomes: EligibilityOutcomes


class PolicyRules(_RulesModel):
    """One version of the policy rules."""

    version: Text
    condition_scores: ConditionScores
    roof_age: AgeBands
    building_age: AgeBands
    known_damage_score: Score
    prior_claims_scores: Annotated[tuple[Score, ...], Field(min_length=1)]
    missing_roof_year_uses_year_built: Annotated[bool, Field(strict=True)]
    structural_weights: StructuralWeights
    no_smoke_detectors_score: Score
    swimming_pool_score: Score
    safety_weights: SafetyWeights
    total_weights: TotalWeights
    risk_bands: RiskBands
    eligibility: EligibilityRules
    required_answers: tuple[str, ...]

    @field_validator("required_answers")
    @classmethod
    def _required_answers_are_form_questions(
        cls, questions: tuple[str, ...]
    ) -> tuple[str, ...]:
        form_questions = set(NormalizedApplication.model_fields) - {"issues"}
        unlisted = [name for name in questions if name not in form_questions]
        if unlisted:
            raise ValueError(f"not questions on the application form: {unlisted}")
        if len(set(questions)) != len(questions):
            raise ValueError("a required answer is listed more than once")
        return questions


class _UniqueKeyLoader(yaml.SafeLoader):
    """A safe YAML loader that rejects a mapping with a repeated key.

    Plain YAML loading keeps the last value and drops the earlier one silently.
    """

    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[Hashable, Any]:
        mapping = super().construct_mapping(node, deep=deep)
        seen: set[Hashable] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"found repeated key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return mapping


def load_rules(path: Path) -> PolicyRules:
    text = path.read_text(encoding="utf-8")
    return PolicyRules.model_validate(yaml.load(text, Loader=_UniqueKeyLoader))
