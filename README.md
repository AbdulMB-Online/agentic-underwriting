# agentic-underwriting

A multi-agent pipeline that assesses HO-3 homeowners insurance applications. Four agents handle intake, enrichment, risk scoring and recommendation, and together produce an advisory decision: approve, deny or refer to a human underwriter.

## Status

The repository currently holds the project foundation (packaging, type checking, the test runner and continuous integration), the [state and memory design](docs/state-design.md) and the application contracts. The agents and the pipeline arrive in later pull requests.

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the project dependencies.

## Setup

```bash
uv sync
```

## Checks

```bash
uv run mypy
uv run pytest -m "not integration and not slow and not eval and not paid and not live"
```

GitHub Actions runs the same commands on every pull request to `main`.

## Layout

| Path | Purpose |
|---|---|
| `src/agentic_underwriting/` | Application package |
| `src/agentic_underwriting/contracts/` | Typed contracts exchanged between agents |
| `docs/state-design.md` | State and memory design |
| `tests/unit/` | Fast tests that need no network or infrastructure |
| `.github/workflows/ci.yml` | Continuous integration workflow |
