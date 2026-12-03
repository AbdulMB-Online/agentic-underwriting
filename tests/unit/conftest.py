import pytest

from agentic_underwriting.contracts import application as application_contract


@pytest.fixture
def current_year_is_2026(monkeypatch):
    """Fix the year the contract treats as the present."""
    monkeypatch.setattr(application_contract, "current_year", lambda: 2026)
