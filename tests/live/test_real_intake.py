"""One controlled call to the real model, through the adapter and the intake agent.

Never part of CI. Each run makes one billable request:

    uv run --env-file .env pytest -m "live and paid" -rP

The checks are on structured answers, never on the model's wording.
"""

from datetime import date

import pytest

from agentic_underwriting.agents.intake import intake_agent
from agentic_underwriting.contracts.application import IssueCode, RawApplication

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


@pytest.fixture(scope="module")
def application(real_model):
    """The one paid call, shared by every check in this file."""
    normalized = intake_agent(SUBMISSION, model=real_model)

    print(real_model.last_call())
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
