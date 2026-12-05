"""Step trace: what one agent did on one case, for anyone reading it later.

A trace is written for every step, whether it succeeded or failed. It holds
the step's input and output with the applicant's name, street and free text
masked. The case record is where the full application is kept.
"""

from enum import StrEnum
from typing import Any

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
)

from agentic_underwriting.contracts.application import Text
from agentic_underwriting.contracts.case import Stage


class ToolOutcome(StrEnum):
    """How a tool call ended."""

    FOUND = "found"
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"


class ToolCall(BaseModel):
    """One call an agent's step made to a tool, such as a lookup.

    It says which tool, what answered, how long it took and how it ended.
    What was found is in the step's output.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: Text
    source: Text
    duration_ms: NonNegativeFloat
    outcome: ToolOutcome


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
    # The tool calls the step made, in the order it made them.
    tool_calls: tuple[ToolCall, ...] = ()
    # Which try at the step this was. A step that fails may be tried again,
    # and each try leaves its own trace.
    attempt: PositiveInt = 1
