# agentic-underwriting

A four-agent pipeline that reviews HO-3 homeowners insurance applications. Instead of asking one model for the whole decision, it divides the work into four stages and produces an advisory decision: approve, decline, or refer to a human underwriter. A person makes the binding decision.

## How it works

Every agent makes a model call, and plain code owns every outcome that must be reproducible.

| Stage | The model | Code |
|---|---|---|
| Intake | Reads the typed answers, notes and an uploaded `.txt` or `.pdf` into one value per question, quoting the words each value rests on | Checks each value against the contract and its quote. A typed answer wins. A document with instructions in it, or too few answers, is ignored. |
| Enrichment | Calls a tool for each lookup it wants run: address, property record, hazard and claims | Runs the lookups, guards their order, and records evidence, discrepancies and gaps. The model never sees the applicant's details. |
| Risk scoring | Explains each part of the score for an underwriter | Computes the score and eligibility from a versioned rule file. The model cannot change a number. |
| Recommendation | Reviews the case and answers approve or refer, with a rationale and next actions | Sets the least strict decision the rules allow. The final decision is the stricter of the two. |

The lookups are answered by mocked sources with made-up records, in-process or over HTTP from a small mock server.

## Design

- **State.** A hybrid: typed message passing for every agent handoff, and one case record in PostgreSQL as the source of truth. Agents never touch storage. A state manager is the only writer, and it saves each result with an audit event in one transaction. See [docs/state-design.md](docs/state-design.md).
- **Pipeline.** A LangGraph graph with one node per stage. The graph carries only the case ID, and a run starts at the first stage the case record shows as unfinished, so a stopped case resumes without repeating saved work.
- **Failure handling.** A failed step is retried up to three times, waiting 1 second and then 2. If it still fails, or fails in a way a retry cannot fix, the case is escalated to a person and gets no recommendation. The run never crashes. See [docs/failure-handling.md](docs/failure-handling.md).
- **Fallback model.** With `OPENAI_API_KEY` set, a step that loses every attempt to an outage of Claude's service gets one more attempt on `gpt-6.1-terra` before its case is escalated.
- **Model access.** Agents depend on a two-method interface, `generate` and `run_tools`, and receive a model by injection. Only `model/anthropic_adapter.py` and `model/openai_adapter.py` import a provider SDK. Unit tests use a fake model, so they need no key and no network.
- **Tracing.** Every attempt at a step leaves a trace in PostgreSQL: the agent, its input and output, duration, model, token counts, tool calls and any error. The applicant's name, street and free text are masked before a trace is written. The same runs can be browsed as a tree in [Arize Phoenix](https://arize.com/docs/phoenix).

## Cost and latency

Measured from the traces of nine real cases:

| | Per case |
|---|---|
| Cost | $0.042 on average |
| Time, start to finish | 14.7 seconds on average |
| Model calls | 5 |

The pipeline suits an overnight batch or a "submit and wait" flow, and not anything that must answer in a second or two. The figures and the reasoning are in [docs/cost-latency.md](docs/cost-latency.md).

## Setup

You need [uv](https://docs.astral.sh/uv/) and [Docker](https://www.docker.com/).

```bash
uv sync
cp .env.example .env          # then fill in ANTHROPIC_API_KEY
docker compose up -d --build
```

| Service | What it is | Where |
|---|---|---|
| `postgres` | Case records and traces | `localhost:5432` |
| `phoenix` | Trace viewer | `http://localhost:6006` |
| `mock-services` | Answers the enrichment lookups | `http://localhost:8600` |
| `playground` | A page for trying an application by hand | `http://localhost:8501` |

Every port is published to this machine only.

## Run a case

```bash
uv run --env-file .env python -m agentic_underwriting.cli run playground/samples/approve_clean_application.txt
```

This runs the document through all four agents against the real model, which makes a few small paid requests, and prints the trace of each step. Other samples in `playground/samples/` are declined or referred.

| Command | What it does | Model call |
|---|---|---|
| `run DOCUMENT` | Runs a `.txt` or `.pdf` application as a new case. `--case-id` names it. | Paid |
| `resume CASE_ID` | Runs the stages a case has not finished | Paid |
| `trace CASE_ID` | Prints the stored trace of a case. `--full` shows every input and output. | None |
| `report CASE_ID ...` | Prints the cost and latency of the cases named | None |
| `escalated` | Lists the cases waiting on a person | None |

To see a failure handled, make one agent's model calls time out on purpose:

```bash
uv run --env-file .env python -m agentic_underwriting.cli run playground/samples/application.txt \
    --simulate-failure risk_scoring:always
```

All three attempts fail and the case is escalated. With `risk_scoring:2` the third attempt succeeds and the case ends in a decision.

## Settings

| Setting | Purpose |
|---|---|
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | The model every agent calls, `claude-sonnet-5-5` |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | The fallback model, `gpt-6.1-terra`. Leave the key empty to have no fallback. |
| `DATABASE_URL` | The database that holds case records and traces |
| `TEST_DATABASE_URL` | The separate database the integration tests use |
| `MOCK_SERVICES_URL` | The mock server. Leave it empty to answer the lookups in-process. |
| `PHOENIX_COLLECTOR_ENDPOINT` | Phoenix. Leave it empty to send nothing. |
| `PHOENIX_MODEL_CONTENT` | `masked` shows each model call's prompt and answer in Phoenix with the name and street masked |

The type check and the unit tests need none of these.

## Checks

```bash
uv run mypy
uv run pytest -m "not integration and not slow and not eval and not paid and not live"
uv run --env-file .env pytest -m "integration and not eval and not paid and not live"
```

The integration tests need the database running and no key. GitHub Actions runs all three on every pull request to `main`, and a second job builds the image and starts the mock server and the playground from it.

The live checks call the real models and are run by hand only. Each run makes a handful of small paid requests:

```bash
uv run --env-file .env pytest -m "live and paid"
```

## Layout

| Path | Purpose |
|---|---|
| `src/agentic_underwriting/agents/` | The four agents, each callable on its own |
| `src/agentic_underwriting/contracts/` | Typed contracts exchanged between agents |
| `src/agentic_underwriting/policy/` | Versioned rules, risk scoring and eligibility |
| `src/agentic_underwriting/model/` | The model interface, the two adapters and the fake used in tests |
| `src/agentic_underwriting/enrichment/` | Lookup interfaces, mocked sources and the mock server |
| `src/agentic_underwriting/documents/` | Gets the text out of an uploaded file |
| `src/agentic_underwriting/state/` | The state manager, in memory and in PostgreSQL |
| `src/agentic_underwriting/tracing/` | Step traces, sanitising, and the spans sent to Phoenix |
| `src/agentic_underwriting/pipeline.py`, `retry.py` | The pipeline, with retry and escalation |
| `src/agentic_underwriting/cli.py` | The command line |
| `playground/` | The page for trying an application by hand, and sample documents |
| `tests/` | Unit, integration and live tests |
| `docs/` | State design, cost and latency, failure handling |
