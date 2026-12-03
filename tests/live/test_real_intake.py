"""One controlled call to the real model, through the adapter and the intake agent.

Never part of CI. Each run makes one billable request:

    uv run --env-file .env pytest -m "live and paid" -rP

The checks are on structured answers, never on the model's wording.
"""

import os
from datetime import date

import pytest
from pydantic import BaseModel

from agentic_underwriting.agents.intake import intake_agent
from agentic_underwriting.contracts.application import (
    IssueCode,
    NormalizedApplication,
    RawApplication,
)
from agentic_underwriting.model.anthropic_adapter import (
    API_KEY_SETTING,
    MODEL_SETTING,
    anthropic_model_from_environment,
)
from agentic_underwriting.model.interface import Model, ModelReply

pytestmark = [pytest.mark.live, pytest.mark.slow, pytest.mark.paid]

SUBMISSION = RawApplication(
    full_name="  alex sample ",
    street="100 Example Street",
    city="princeton",
    state="new jersey",
    zip_code=None,
    occupancy_type="I live here full time, it is my only home",
    business_use="no",
    vacant="nope",
    roof_replacement_year="about 5 years ago",
    roof_condition="good",
    electrical_condition="no idea",
    plumbing_condition="fair",
    known_damage="no",
    requested_dwelling_coverage="$350,000",
    prior_claims_count_5yr="none",
    year_built="1998",
    living_area_sqft="around 1,800 sq ft",
    construction_type="wood frame",
    roof_material="asphalt shingles",
    heating_system="gas furnace",
    smoke_detectors="yes, on every floor",
    swimming_pool="no",
    notes="The ZIP is 08540. The roof was replaced after a storm.",
)


class _Recording:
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


@pytest.fixture(scope="module")
def application() -> NormalizedApplication:
    """The one paid call, shared by every check in this file."""
    missing = [
        setting
        for setting in (API_KEY_SETTING, MODEL_SETTING)
        if not os.environ.get(setting)
    ]
    if missing:
        pytest.skip(f"{' and '.join(missing)} not set")
    model = _Recording(anthropic_model_from_environment())

    normalized = intake_agent(SUBMISSION, model=model)

    reply = model.replies[0]
    print(f"model: {reply.model}")
    print(f"tokens in: {reply.usage.input_tokens}, out: {reply.usage.output_tokens}")
    print(normalized.model_dump_json(indent=2))
    return normalized


def test_real_intake_agent_state_name_becomes_its_code(application):
    assert application.state == "NJ"


def test_real_intake_agent_zip_code_is_found_in_the_notes(application):
    assert application.zip_code == "08540"


def test_real_intake_agent_relative_roof_year_is_worked_out(application):
    assert application.roof_replacement_year == date.today().year - 5


def test_real_intake_agent_money_text_becomes_whole_dollars(application):
    assert application.requested_dwelling_coverage == 350_000


def test_real_intake_agent_no_idea_is_the_only_issue_and_is_declared_unknown(
    application,
):
    found = [(issue.field, issue.code) for issue in application.issues]

    assert found == [("electrical_condition", IssueCode.DECLARED_UNKNOWN)]
