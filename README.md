# agentic-underwriting

A multi-agent pipeline that assesses HO-3 homeowners insurance applications. Four agents handle intake, enrichment, risk scoring and recommendation, and together produce an advisory decision: approve, deny or refer to a human underwriter.

## Status

The repository currently holds the project foundation (packaging, type checking, the test runner and continuous integration), the [state and memory design](docs/state-design.md), the application contracts and the policy engine. The agents and the pipeline arrive in later pull requests.

## Policy engine

The policy engine scores an application and checks its eligibility with plain code and no model call, so the same application and rule version always give the same result.

- The numbers behind every score and eligibility outcome live in a versioned rule file, `src/agentic_underwriting/policy/ho3_v1.yaml`. The file is validated when it loads, and a malformed file is rejected.
- A rule change is made as a new versioned file. Each result records the rule version that produced it.
- A missing or unknown answer is never scored or treated as eligible. It is reported, so the case can go to an underwriter.
- One blank answer has a rule: a blank roof replacement year is scored from the year the home was built, the oldest the roof can be, and the result says so.
- A completeness check lists every required question the applicant left unanswered.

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

## Playground

A one-page form for trying an application by hand. It builds an application from your answers and shows what the policy engine returns: unanswered questions, eligibility findings, the score with its parts, and any assumption used.

```bash
uv run --group ui streamlit run playground/app.py
```

The page opens in the browser at `http://localhost:8501`. Empty a box or pick "unknown" to see how a missing answer is handled.

The page holds no rules of its own and is a developer aid. Streamlit is installed only by the `ui` group, so the default install and continuous integration do not need it.

## Layout

| Path | Purpose |
|---|---|
| `src/agentic_underwriting/` | Application package |
| `src/agentic_underwriting/contracts/` | Typed contracts exchanged between agents |
| `src/agentic_underwriting/policy/` | Versioned policy rules, risk scoring and eligibility checks |
| `playground/app.py` | Page for trying an application by hand |
| `docs/state-design.md` | State and memory design |
| `tests/unit/` | Fast tests that need no network or infrastructure |
| `.github/workflows/ci.yml` | Continuous integration workflow |
