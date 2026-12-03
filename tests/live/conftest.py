"""Shared by the live checks: the real model, with its replies kept for reporting."""

import os

import pytest
from pydantic import BaseModel

from agentic_underwriting.model.anthropic_adapter import (
    API_KEY_SETTING,
    MODEL_SETTING,
    anthropic_model_from_environment,
)
from agentic_underwriting.model.interface import Model, ModelReply


class RecordingModel:
    """Passes each call to the real model and keeps the replies."""

    def __init__(self, model: Model) -> None:
        self._model = model
        self.replies: list[ModelReply[BaseModel]] = []

    def generate[Output: BaseModel](
        self, *, instructions: str, content: str, output_type: type[Output]
    ) -> ModelReply[Output]:
        reply = self._model.generate(
            instructions=instructions, content=content, output_type=output_type
        )
        self.replies.append(reply)
        return reply

    def last_call(self) -> str:
        reply = self.replies[-1]
        usage = reply.usage
        return (
            f"model: {reply.model}\n"
            f"tokens in: {usage.input_tokens}, out: {usage.output_tokens}"
        )


@pytest.fixture(scope="module")
def real_model() -> RecordingModel:
    """The real model, or a skip with the reason when the settings are missing."""
    missing = [
        setting
        for setting in (API_KEY_SETTING, MODEL_SETTING)
        if not os.environ.get(setting)
    ]
    if missing:
        pytest.skip(f"{' and '.join(missing)} not set")
    return RecordingModel(anthropic_model_from_environment())
