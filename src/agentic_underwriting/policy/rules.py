"""Scoring rules: the numbers the scoring code reads, loaded from a rule file."""

from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_underwriting.contracts.application import Condition, Text

HO3_V1_PATH = Path(__file__).with_name("ho3_v1.yaml")

Score = Annotated[int, Field(strict=True, ge=0, le=100)]
Weight = Annotated[int, Field(strict=True, ge=0, le=100)]
Years = Annotated[int, Field(strict=True, ge=0)]


class _RulesModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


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


class StructuralWeights(_RulesModel):
    roof: Weight
    electrical: Weight
    plumbing: Weight
    building_age: Weight
    known_damage: Weight

    @model_validator(mode="after")
    def _weights_add_up_to_100(self) -> Self:
        total = (
            self.roof
            + self.electrical
            + self.plumbing
            + self.building_age
            + self.known_damage
        )
        if total != 100:
            raise ValueError(f"structural weights add up to {total}, not 100")
        return self


class ScoringRules(_RulesModel):
    """One version of the scoring rules."""

    version: Text
    condition_scores: dict[Condition, Score]
    roof_age: AgeBands
    building_age: AgeBands
    known_damage_score: Score
    prior_claims_scores: Annotated[tuple[Score, ...], Field(min_length=1)]
    structural_weights: StructuralWeights

    @field_validator("condition_scores")
    @classmethod
    def _good_fair_and_poor_have_scores(
        cls, scores: dict[Condition, int]
    ) -> dict[Condition, int]:
        if set(scores) != {Condition.GOOD, Condition.FAIR, Condition.POOR}:
            raise ValueError("condition_scores must list good, fair and poor only")
        return scores


def load_rules(path: Path) -> ScoringRules:
    return ScoringRules.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
