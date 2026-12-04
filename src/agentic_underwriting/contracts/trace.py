"""Step trace: what one agent did on one case, for anyone reading it later.

A trace is written for every step, whether it succeeded or failed. It holds
the step's input and output with the applicant's name, street and free text
masked. The case record is where the full application is kept.
"""

from typing import Any

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    NonNegativeInt,
)

from agentic_underwriting.contracts.application import Text
from agentic_underwriting.contracts.case import Stage


class StepTrace(BaseModel):
    """One agent step on one case.

    A step that succeeded has an `output` and no `error`. A step that failed
    has an `error` and no `output`. The token counts are the total over
    every model call the step made.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: Text
    agent: Stage
    started_at: AwareDatetime
    duration_ms: NonNegativeFloat
    input: dict[str, Any]
    output: dict[str, Any] | None
    error: str | None
    # The model that answered. Empty when no call got an answer.
    model: str | None
    model_calls: NonNegativeInt
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
