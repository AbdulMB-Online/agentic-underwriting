# agentic-underwriting

A multi-agent pipeline that assesses HO-3 homeowners insurance applications. Four agents handle intake, enrichment, risk scoring and recommendation, and together produce an advisory decision: approve, decline or refer to a human underwriter.

## Status

The repository currently holds the project foundation (packaging, type checking, the test runner and continuous integration), the [state and memory design](docs/state-design.md), the contracts, the policy engine, the model adapter, the document reader, and all four agents: intake, enrichment, risk scoring and recommendation. Each agent can be called by itself. The case record and the state manager that stores it in PostgreSQL are in place. A [pipeline](#pipeline) connects all four agents and takes a case from a submitted application to an advisory decision, and every step it runs is [traced](#tracing). A step that fails is [retried and then escalated to a person](#failure-handling); it never crashes the run.

## Policy engine

The policy engine scores an application and checks its eligibility with plain code and no model call, so the same application and rule version always give the same result.

- The numbers behind every score and eligibility outcome live in a versioned rule file, `src/agentic_underwriting/policy/ho3_v1.yaml`. The file is validated when it loads, and a malformed file is rejected.
- A rule change is made as a new versioned file. Each result records the rule version that produced it.
- A missing or unknown answer is never treated as eligible or as low risk. It is reported, so the case can go to an underwriter. Under version 1 of the rules it is not scored, so there is no total.
- One blank answer has a rule: a blank roof replacement year is scored from the year the home was built, the oldest the roof can be, and the result says so.
- A completeness check lists every required question the applicant left unanswered.

Version 2 of the rule file, `ho3_v2.yaml`, adds how evidence from the enrichment agent is used. Version 1 is unchanged, and under it evidence is ignored.

| Situation | Rule in version 2 |
|---|---|
| The applicant's answer and a record disagree | The one that gives the higher risk is scored. A tie leaves the applicant's answer. |
| The applicant left an answer empty and a record has it | The record's value is scored |
| The record shows a property type that is not supported | Eligibility finding: refer |
| No record confirms the property type | Eligibility finding: refer |
| A part cannot be scored, because an answer or a record is missing | It is scored at a stated middle value, 50, so that a provisional total can be shown. The total is marked provisional and each assumed part is reported. |

A provisional score exists to give a reviewer a number to work from. It is never treated as a measurement and never leads to an approval: the case is referred, with a note naming each part to check.

The applicant's answers are never changed. Every value scored in place of an answer, and every part scored at an assumed value, is listed as an adjustment with the score: the question, what was entered, what was scored, the source and the reason. The score as the applicant declared things is kept beside the score that stands, so the effect of each adjustment can be seen.

## Intake agent

`intake_agent(raw_application, model=model)` turns an application as submitted into the fixed contract shape. A submission is every answer as free text, optional notes, and the text of an optional uploaded document.

- The model reads the submission and proposes one value per question. It returns values only: choices from fixed lists, numbers, and the name and address.
- Plain code then checks every value. A value is kept only when the applicant submitted something it could come from and the contract accepts it.
- A value taken from the notes or the document must come with the exact words it rests on, and code checks that those words appear there.
- A typed answer wins over the notes and the document. If the model cites two sources for one question, the value is emptied and both texts are reported for an underwriter to resolve.
- A value given together with "the applicant does not know" is emptied, because the two contradict each other.
- Anything else is emptied and reported with a reason: `missing` (nothing was given), `declared_unknown` (the applicant said they do not know) or `invalid` (something was given but could not be used).
- A year in the future, or a roof replaced before the home was built, is emptied and reported.
- The submission reaches the model as data in a JSON document, separate from the instructions, and the agent has no tools and no say in the decision.

An uploaded document has two more rules, both applied by code:

- It must answer at least five questions that have no typed answer. A document that answers fewer is not treated as an application, and nothing in it is used.
- If the model reports that the document contains instructions addressed to the system, nothing in it is used.

Either way the result says that the document was ignored, and why.

## Document reader

`read_document(filename, data)` gets the text out of an uploaded `.txt` or `.pdf` file with plain code and no model call.

- A file becomes text or is turned away with a reason. It is never cut short, because that would drop answers without anyone knowing.
- Limits: 2 MB, 10 pages and 20,000 characters of text. The size is checked before the file is opened.
- A PDF needs a text layer. A scanned document, a password-protected PDF and a damaged file are each turned away with their own reason.

Code confirms that a value has a source and a valid shape. Whether the model read the source correctly is measured by evaluation, which arrives with the cost and latency work.

## Enrichment agent

`enrichment_agent(enrichment_input, model=model, lookups=lookups)` gathers outside evidence about one application, so the pipeline does not rely only on what the applicant declared.

There are four lookups: address, property record, hazard data and claims history. Each sits behind its own small interface, so the agent does not know what answers it.

- The model acts. It is offered one tool for each lookup and calls the ones it wants run, through the model API's tool calling. After each call it is told how the lookup ended, and it can call more tools in a further round. A typical run takes two rounds: the address, property record and claims lookups together, then the hazard lookup once the address has given a region.
- Plain code keeps control of what a call does: a lookup runs only when its inputs exist, never twice, and never past the round limit. A hazard lookup called before the address is known is told to wait.
- A tool takes no input from the model. Code supplies the applicant's details to the lookup, and the model is told only `found`, `not_found` or `unavailable`, so it is never shown those details.
- Every lookup ends with evidence, stamped with its source and the time, or with a gap that says why: `not_found`, `unavailable`, `missing_input` or `not_requested`. A missing record is never replaced with a default.
- A lookup that fails, for whatever reason, never ends the step. A fault no source should raise is recorded as `unavailable` with the kind of error, the other lookups still run, and the gap sends the case to a person.
- Code compares each declared answer with the fact found. A difference is recorded as a discrepancy with both values. The declared answer is never overwritten.

### Mocked sources

No real data service is called. The four lookups are answered by mocked sources, each reading its own JSON file of made-up records in `src/agentic_underwriting/enrichment/mock_data/`.

- Every person, address and value in those files is invented, and every piece of evidence names a source that starts with `mock_`.
- The sources are independent, as separate services are: what one knows about an address says nothing about what another knows.
- A real connector can replace a mock later without changing the agent, because the agent depends only on the lookup interfaces.

The mocked sources can be reached in two ways. The agent cannot tell which it was given.

| Way | How it works | Needs |
|---|---|---|
| In-process | The lookups read the JSON files directly | Nothing. The unit tests use this. |
| Over HTTP | The lookups send real requests to a small mock server, which answers from the same JSON files | The mock server running |

### Mock server

`docker compose up -d` runs the mock server as the `mock-services` container. To run it directly on this machine instead, stop that container first, because both use port 8600:

```bash
uv run uvicorn --factory --port 8600 \
    agentic_underwriting.enrichment.mock_server:create_app_from_environment
```

Each source has its own endpoint. Applicant details travel in the request body, never in the URL, so they do not end up in server logs.

| Source | Request |
|---|---|
| Address | `POST /address/lookup` |
| Property records | `POST /property-records/lookup` |
| Hazard data | `GET /hazard/regions/{region_id}` |
| Claims history | `POST /claims/lookup` |

An HTTP lookup reads the answer like this: 200 is evidence, a 404 saying "no record" is a missing record, and anything else, a timeout or no connection is reported as the source being unavailable.

A source can be taken down or slowed when the server starts, so a caller meets a real error or a real timeout:

| Setting | Effect |
|---|---|
| `MOCK_SERVICES_UNAVAILABLE=hazard,claims` | Those sources answer 503 |
| `MOCK_SERVICES_SLOW=address` | That source waits before it answers |
| `MOCK_SERVICES_DELAY_SECONDS=10` | How long a slow source waits |

## Risk scoring agent

`risk_scoring_agent(risk_scoring_input, model=model, rules=rules)` assesses one case from its application and its evidence.

- The policy engine computes everything that decides the case: which values are scored, the score, the eligibility findings and what is unanswered. That happens before the model is asked, and the model cannot change any of it.
- The model then explains each of the four parts of the score in plain words for an underwriter, in three to five sentences each: what drove it, which inputs added nothing, and what that means for the risk. It is shown the scores, the values behind them, and what each value scored and weighs under the rules, not the applicant's name or address.
- Code checks that there is exactly one explanation for each part. Anything else is rejected as an invalid model answer.
- The result carries the adjustments, and the discrepancies and gaps from enrichment, so the next agent has everything that was not taken at face value in one place.

The explanations are the model's own wording. Code checks their structure, not their accuracy; that is measured by evaluation.

## Recommendation agent

`recommendation_agent(assessment, model=model)` gives the advisory decision for one assessed case, shown as a traffic light. A person makes the binding decision.

| Colour | Decision | When |
|---|---|---|
| Green | Approve | Every detail is present and confirmed, and the risk band is low or moderate |
| Yellow | Refer | Something is missing, unconfirmed, assumed or in conflict, or the risk band is high. A person needs to look. |
| Red | Decline | Every detail is present and confirmed, and the risk band is very high |

A case is declined on its score only when nothing else is in doubt. If anything is, it goes to a person, whatever the score.

Two parties decide, and the stricter one stands.

- **The rules, in code.** Everything that counts against a case is already in its assessment. Each item is a reason, and the strictest outcome among them is the least strict decision the rules allow.
- **The model, as reviewer.** It looks at the case as a whole and gives its own decision, approve or refer, with next actions for the underwriter and a rationale of five to eight sentences: the decision, what drove the score, and what the evidence confirmed or left open.

| Rules allow | Model says | Decision |
|---|---|---|
| Approve | Approve | Approve |
| Approve | Refer | Refer. The model saw a reason for caution. |
| Refer or decline | Anything | What the rules say. The model cannot relax a rule. |

The model can send a case to a person. It can never approve one the rules would not, and it cannot decline: declining a case needs a rule. The result records both decisions, so it is always clear who decided what.

What counts against a case under the rules:

| Found in the assessment | Outcome |
|---|---|
| An eligibility finding whose outcome in the rule file is `deny` | Decline |
| Any other eligibility finding, including a provisional score | Refer |
| A required question with no answer | Refer |
| A lookup that produced no evidence | Refer |
| A discrepancy between the applicant and a record | Refer |
| No total score | Refer |
| A risk band of high | Refer |
| A risk band of very high, with something else also against the case | Refer |
| A risk band of very high, with nothing else against the case | Decline |

## State management

One case record is the source of truth for a case. Agents never touch storage: each result is handed to a state manager, which checks it and commits it.

- **Case record.** The submitted application, each agent's result, a status and a version. A result is added once, in order, and never changed afterwards.
- **One writer.** The state manager is the only code that writes a case. Three rules hold for every write:

| Rule | How it is enforced |
|---|---|
| A result and its audit event are saved together or not at all | One database transaction |
| Two writers cannot overwrite each other | A write names the version it read. If the case has moved on, the write is refused. |
| A stage cannot run out of order or twice | The stage must be the next one for the case |

- **Audit trail.** Every write adds one event: what happened, when, and a short summary with no applicant details.
- **Escalation.** A case whose next stage could not be completed is marked as escalated, under the same three rules as any other write. Completing that stage later clears the mark, and the audit trail keeps that it happened.
- **Two implementations behind one interface.** `PostgresStateManager` stores cases in PostgreSQL. `InMemoryStateManager` keeps them in memory for unit tests. One test suite runs against both, so they cannot drift apart.

In PostgreSQL a case is one row in `cases`, with each agent's result stored as a JSON document in its own column, and its events are rows in `audit_events`. The tables are defined in `src/agentic_underwriting/state/schema.sql`.

## Pipeline

`Pipeline` runs a case through the agents, one stage after another. It is a LangGraph graph with one node for each stage: intake, enrichment, risk scoring and recommendation. A case that has been through all four is `completed` and holds its decision.

- **The graph carries only the case ID.** Each node reads the case record from the state manager, builds its agent's input from what earlier stages saved, runs the agent, and hands the result to the state manager to commit. The case record stays the single source of truth.
- **Two entry points.** `submit(case_id, raw_application)` creates a case and runs it. `resume(case_id)` runs the stages a case has not finished.
- **A run starts at the first unfinished stage,** which it reads from the case's status. A case that stopped part-way resumes without repeating saved work, and resuming a finished case runs nothing.
- **A failed step is retried, then escalated.** It does not crash the run. See [Failure handling](#failure-handling).

## Failure handling

A step that fails is handled by one rule: retry, then escalate. The run never ends in a crash, and a case that could not be finished never gets a recommendation.

1. **Try the step.** Each try leaves its own numbered trace.
2. **Retry what a retry can fix.** A timeout, a service error, or a reply that was cut off or not usable is tried again: up to three attempts, waiting 1 second and then 2.
3. **Escalate the rest.** A step that still fails, or fails in a way a retry cannot fix (the model refuses, the request is rejected, or the fault is in this code), has its case escalated to a person.

An escalated case is marked in PostgreSQL with the stage that failed, the reason and the number of attempts, together with an audit event. It keeps every result it already had and holds none for the failed stage. No later agent runs, so there is no recommendation. `escalated` lists the cases waiting on a person, and `resume` tries the failed stage afresh.

To see it, make one agent's model calls time out on purpose:

```bash
uv run --env-file .env python -m agentic_underwriting.cli run playground/samples/application.txt \
    --case-id demo-escalate --simulate-failure risk_scoring:always
```

```text
02:26:08  case demo-escalate: risk_scoring attempt 1 of 3 failed: ModelUnavailableError: the model service could not be reached (simulated timeout). Trying again in 1 second.
02:26:09  case demo-escalate: risk_scoring attempt 2 of 3 failed: ModelUnavailableError: the model service could not be reached (simulated timeout). Trying again in 2 seconds.
02:26:12  case demo-escalate: risk_scoring attempt 3 of 3 failed: ModelUnavailableError: the model service could not be reached (simulated timeout). Escalating the case to human review.

Case demo-escalate   status: enrichment_done
ESCALATED TO HUMAN REVIEW
  failed stage:  risk_scoring
  attempts:      3
  reason:        ModelUnavailableError: the model service could not be reached (simulated timeout)
  since:         2026-12-05 02:26 UTC
  No recommendation was produced for this case.
  To try the failed stage again: python -m agentic_underwriting.cli resume demo-escalate
```

With `risk_scoring:2` in place of `risk_scoring:always`, the first two attempts fail, the third succeeds, and the case ends in a decision.

If `OPENAI_API_KEY` is set, a step that loses all its attempts to Claude's service being unreachable gets one more attempt on a fallback model, OpenAI's `gpt-6.1-terra`, before its case is escalated.

A data source that is down is handled inside the enrichment step: that lookup becomes a gap, the others still run, and the gap sends the case to a person. A command that cannot be carried out at all, for an unknown case or a database that cannot be reached, ends with one line and status 1, not a traceback.

The rule, both runs in full, the audit trail of an escalated case and where the code is are in [docs/failure-handling.md](docs/failure-handling.md).

## Tracing

Every agent step the pipeline runs leaves a trace, whether the step succeeded or failed.

| In a trace | Meaning |
|---|---|
| `case_id`, `agent` | Which case, and which agent ran |
| `started_at`, `duration_ms` | When the step started and how long it took |
| `input`, `output` | What the agent was given and what it returned, sanitised |
| `error` | Empty when the step succeeded. On failure there is no output, and this holds the kind of error, with its message when this code worded it. |
| `attempt` | Which try at the step this was. A step that is retried leaves one trace for each attempt. |
| `model`, `model_calls` | The model that answered, and how many calls the step made |
| `input_tokens`, `output_tokens` | The totals over every model call in the step |

- **No agent reports its own usage.** Each step is handed a model that counts the calls made through it and the tokens they used.
- **Tool calls are recorded.** Each lookup the enrichment agent runs is added to its step's trace with the tool, the source that answered, how long it took and how it ended: `found`, `not_found` or `unavailable`.
- **Traces are sanitised before they are written.** The applicant's name and street are masked, and free text (the notes and the document) is replaced by its length. An intake issue that quotes what the applicant submitted keeps its question and its kind, and its message is replaced by its length. Every other value is kept. The case record is where the full application is held.
- **Traces are kept in PostgreSQL,** in the `step_traces` table, and in memory for unit tests. One test suite runs against both.

### Run a case and read its trace

```bash
uv run --env-file .env python -m agentic_underwriting.cli run playground/samples/approve_clean_application.txt
```

This runs the document through the pipeline against the real model and PostgreSQL, which makes a few small paid requests, and prints the trace:

```text
Case native-tools-approve   status: completed
Decision: APPROVE (green)

[1] intake         ok         4,443 ms   1 model call   4,069 in / 823 out tokens   claude-sonnet-5-5
    started 2026-12-04 21:26:42 UTC
    input:
      {
        "document_text": "[redacted: 727 characters]"
      }
    output:
      {
        "full_name": "[redacted]",
        "street": "[redacted]",
        "city": "Richmond",
        "state": "VA",
        ...
      }

[2] enrichment     ok         1,298 ms   2 model calls   3,074 in / 111 out tokens   claude-sonnet-5-5
    started 2026-12-04 21:26:46 UTC
    tool calls:
      address          found               7 ms   mock_address_lookup
      property_record  found               3 ms   mock_property_records
      claims           found               1 ms   mock_claims_history
      hazard           found               3 ms   mock_hazard_data
    ...

[3] risk_scoring   ok         2,992 ms   1 model call   1,699 in / 254 out tokens   claude-sonnet-5-5
    ...

[4] recommendation ok         2,857 ms   1 model call   1,407 in / 279 out tokens   claude-sonnet-5-5
    ...

Total: 4 steps, 11,590 ms, 5 model calls, 10,249 in / 1,467 out tokens
```

| Command | What it does | Model call |
|---|---|---|
| `run DOCUMENT` | Runs a `.txt` or `.pdf` application as a new case and prints its trace. `--case-id` names the case. | Paid |
| `resume CASE_ID` | Runs the stages a case has not finished and prints its trace | Paid |
| `trace CASE_ID` | Prints the stored trace of a case | None |
| `report CASE_ID ...` | Prints the cost and latency of the cases named: per case, on average, and by agent | None |
| `escalated` | Lists the cases waiting on a person, with the stage that failed and why | None |

`run` and `resume` also take `--simulate-failure STAGE:TIMES`, described under [Failure handling](#failure-handling).

The printed trace leaves out empty values and cuts long text. Add `--full` to see every input and output as recorded.

### Phoenix

The same run can be browsed in [Arize Phoenix](https://arize.com/docs/phoenix), which `docker compose up -d` starts at `http://localhost:6006`. Each run appears as a tree: the pipeline, each agent step under it, and under each agent its model calls and tool calls in the order they happened. The run's output is how the case ended: its status and, once decided, the decision.

- A run and its agent steps open OpenTelemetry spans. With `PHOENIX_COLLECTOR_ENDPOINT` set, `run` and `resume` send them to Phoenix. With it empty, nothing is sent.
- An agent's span holds the same sanitised input and output as its trace.
- The model-call spans come from an instrumentation library that watches the Anthropic SDK from outside, so the model adapter is unchanged. They always carry the model, the timing and the token counts.
- What they carry of the prompt and the answer is a setting. With `PHOENIX_MODEL_CONTENT` empty, nothing. With `PHOENIX_MODEL_CONTENT=masked`, both are shown, including the tools the model called, with the applicant's name and street masked wherever they appear in the text. A run's spans are held until the run ends, when the name and street are known, and masked before any of them is sent. The content is shown only when both the name and the street are known: one that is not known cannot be masked, so the content is hidden.
- Masking matches text: a spelling of the name that differs from the one on record is not caught, and a surname that is also an ordinary word is masked wherever that word appears. It suits synthetic data and a Phoenix on this machine.
- The local Phoenix has no sign-in and does not report usage statistics. Its port is published to this machine only.

The traces in PostgreSQL are the record of a run. Phoenix is a viewer on top of it.

## Cost and latency

Measured from the traces of nine real cases, three each of an approved, a declined and a referred application:

| | Per case |
|---|---|
| Cost | $0.042 on average, at $2 input and $10 output per million tokens |
| Time, start to finish | 14.7 seconds on average, from 13.3 to 15.6 seconds |
| Model calls | 5 |

- Intake is the largest step: 40% of the cost and 30% of the time.
- Output tokens are 14% of the tokens and 46% of the cost.
- Nearly all the time is the model. The lookups and the database together are under 1% of it.
- A document at the 20,000-character limit raises a case to $0.052, because intake reads more. The other agents are unaffected.

The pipeline suits an overnight batch, at about $42 to $52 per 1,000 cases depending on document length. In real time it suits "submit and wait", and not anything that must answer in a second or two. The full figures, the method and the reasoning are in [docs/cost-latency.md](docs/cost-latency.md).

`report` prints these figures for any stored cases, and costs nothing to run:

```bash
uv run --env-file .env python -m agentic_underwriting.cli report CASE_ID CASE_ID
```

## Model access

Every model call goes through one narrow interface with two methods.

| Method | What it does |
|---|---|
| `generate(instructions, content, output_type)` | One answer, already in the requested shape, with the token counts |
| `run_tools(instructions, content, tools, max_rounds, finished)` | Lets the model call tools. Each tool is run and the model is told the result before it is asked again, until it calls nothing more, the work is finished or the round limit is reached. |

- `model/anthropic_adapter.py` is the only module that imports the `anthropic` SDK. Agents receive a model by injection and never name a provider.
- The adapter checks why the model stopped before it reads the answer, and reports each failure as a named error: refused, cut off, invalid output, unavailable (worth trying again) or request rejected (a setup fault).
- A reply that arrived but could not be used was still paid for, so its error carries what it cost. The adapter does not retry a request by itself: every retry belongs to the pipeline, where it is counted and traced.
- `model/faults.py` is a model whose calls time out on purpose, used to demonstrate failure handling.
- `model/openai_adapter.py` is a second adapter, the only module that imports the `openai` SDK. It puts an OpenAI model behind the same interface, as the fallback for when the first model cannot be reached.
- `model/fake.py` is a stand-in that returns the answers it was handed, or plays a scripted run of tool calls. The unit tests use it, so they need no key and no network.

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the project dependencies.
- [Docker](https://www.docker.com/), to run PostgreSQL, Phoenix and the application's own containers. The unit tests do not need it.

## Setup

```bash
uv sync
```

Copy `.env.example` to `.env` and fill in the key. The `.env` file is git-ignored.

Build the application's image and start everything:

```bash
docker compose up -d --build
```

| Service | What it is | Where |
|---|---|---|
| `postgres` | PostgreSQL 17, with two databases: `underwriting` for case records and traces, and `underwriting_test` for the integration tests | `localhost:5432` |
| `phoenix` | Shows the traces of each run | `http://localhost:6006` |
| `mock-services` | The mock server that answers the enrichment lookups | `http://localhost:8600` |
| `playground` | The page for trying an application by hand | `http://localhost:8501` |

Every port is published to this machine only. `docker compose down` stops everything and keeps the data. To start only the two ready-made services, name them: `docker compose up -d postgres phoenix`.

### Running a case in a container

The mock server, the playground and the command line all run from one image, built from the `Dockerfile`. Running a case is a command, not a service:

```bash
docker compose run --rm cli run playground/samples/approve_clean_application.txt
docker compose run --rm cli trace CASE_ID
```

- The sample documents are inside the image, under `playground/samples/`.
- The key and the model name are taken from `.env` and passed to the container by name. Nothing else in that file reaches a container, and `.env` is never part of the image.
- Inside the containers the database, the mock server and Phoenix are reached by their service names. `compose.yaml` sets those addresses, so the ones in `.env` apply only to commands run directly on this machine.
- The image holds the application and its dependencies, and runs as an ordinary user. Tests and development tools are not in it.

Everything in this README that starts with `uv run` still works directly on this machine, against the same containers.

| Setting | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Key for the Anthropic API |
| `ANTHROPIC_MODEL` | The model every agent calls, `claude-sonnet-5-5` |
| `OPENAI_API_KEY` | Key for the OpenAI API, for the fallback model. Leave it empty to have no fallback. |
| `OPENAI_MODEL` | The fallback model, `gpt-6.1-terra` |
| `MOCK_SERVICES_URL` | Address of the mock server, `http://localhost:8600`. Leave it empty to answer the enrichment lookups in-process. |
| `DATABASE_URL` | Address of the database that holds the case records and traces |
| `PHOENIX_COLLECTOR_ENDPOINT` | Address of Phoenix, `http://localhost:6006`. Leave it empty to send nothing to Phoenix. |
| `PHOENIX_MODEL_CONTENT` | `masked` shows each model call's prompt and answer in Phoenix with the applicant's name and street masked. Leave it empty to send neither. |
| `TEST_DATABASE_URL` | Address of the separate database the integration tests use, which they empty on each run |

The database user name and password are the local ones from `compose.yaml` and protect nothing but that container. The type check and the unit tests need none of these settings.

## Checks

```bash
uv run mypy
uv run pytest -m "not integration and not slow and not eval and not paid and not live"
```

The integration tests start the mock server on a local port and run the enrichment agent against it over HTTP, and they run the state manager and trace store suites against PostgreSQL. They need the database running, no key, and reach nothing outside the machine:

```bash
uv run --env-file .env pytest -m "integration and not eval and not paid and not live"
```

Without `TEST_DATABASE_URL` the database tests are skipped with a reason.

GitHub Actions runs all three commands on every pull request to `main`, with its own PostgreSQL service for the integration tests. A second job builds the image from the `Dockerfile` and starts the mock server and the playground from it, so an image that does not build or does not start fails the pull request.

The live checks call the real model through the adapter. For the intake agent they send one typed submission, one uploaded document, and the same document with an instruction planted in it. For the enrichment agent they plan the lookups for two cases against the mocked sources. For the risk scoring agent they explain two computed scores. For the recommendation agent they review three assessed cases. A last check runs a whole case with the first model timing out, so the fallback model answers all four stages and runs the lookups. Each run makes a handful of small paid requests:

```bash
uv run --env-file .env pytest -m "live and paid" -rP
```

In GitHub Actions the `live-evals` job runs the same checks on every pull request to `main`, on `main` itself, and when the workflow is started by hand from the Actions tab. It is left out for a pull request from a fork, which cannot read the secrets. It reads two repository secrets, `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`, and fails when either is not set, so a run that skipped every check cannot pass.

## Playground

A page for trying an application by hand. It shows what the policy engine returns: unanswered questions, eligibility findings, the score with its parts, and any assumption used.

`docker compose up -d` runs it as the `playground` container. To run it directly on this machine instead, stop that container first, because both use port 8501:

```bash
uv run --env-file .env --group ui streamlit run playground/app.py
```

The page opens in the browser at `http://localhost:8501` and has two tabs.

If `MOCK_SERVICES_URL` is set, start the mock server first, in a second terminal, with the command under "Mock server" above. The enrichment section of the page says whether its lookups were answered over HTTP or in-process.

| Tab | What it does | Model call |
|---|---|---|
| Form | Each answer is picked in its fixed shape and run through the policy engine. Empty a box or pick "unknown" to see how a missing answer is handled. | None |
| Free text (four agents) | Answers are typed the way an applicant would write them, or a `.txt` or `.pdf` document that holds them is uploaded. The intake agent turns them into the fixed shape, shown side by side with what was typed. The enrichment agent gathers evidence from the mocked sources. The risk scoring agent scores the case with that evidence, lists every value it scored in place of what was entered, and explains each part of the score. The recommendation agent gives the advisory decision, with the rules' decision and the model's shown side by side. | A few paid requests per run |

Sample documents to upload are in `playground/samples/`, with a short guide to what each one produces: one that is approved, one that is declined, and three that are referred (an application with reported damage, as text and as a PDF, the same application with an instruction planted in it, and a short letter that is not an application).

The page holds no rules of its own and is a developer aid. Streamlit is installed only by the `ui` group, so the default install and the test job in continuous integration do not need it. The image includes it.

## Layout

| Path | Purpose |
|---|---|
| `src/agentic_underwriting/` | Application package |
| `src/agentic_underwriting/contracts/` | Typed contracts exchanged between agents |
| `src/agentic_underwriting/policy/` | Versioned policy rules, risk scoring and eligibility checks |
| `src/agentic_underwriting/model/` | The model interface, the Anthropic adapter and the fake used in tests |
| `src/agentic_underwriting/documents/` | The reader that gets text out of an uploaded file |
| `src/agentic_underwriting/enrichment/` | The lookup interfaces, the mocked sources, the mock server, the HTTP lookups and the made-up data |
| `src/agentic_underwriting/agents/` | The agents, each callable on its own |
| `src/agentic_underwriting/state/` | The state manager, in memory and in PostgreSQL, and the table definitions |
| `src/agentic_underwriting/pipeline.py` | The LangGraph pipeline that runs a case through the agents, retrying and escalating a step that fails |
| `src/agentic_underwriting/retry.py` | How often a failed step is tried again, and which failures are worth another try |
| `src/agentic_underwriting/tracing/` | Step traces, their stores, sanitising, the printed report, and the spans sent to Phoenix |
| `src/agentic_underwriting/cli.py` | The command that runs a case and prints its trace |
| `playground/app.py` | Page for trying an application by hand |
| `playground/samples/` | Sample documents to upload in the playground |
| `docs/state-design.md` | State and memory design |
| `docs/cost-latency.md` | Measured cost and latency, and what they mean for real-time and batch use |
| `docs/failure-handling.md` | How a failing step is retried and escalated, with real runs |
| `tests/unit/` | Fast tests that need no network or infrastructure |
| `tests/integration/` | Tests that start the mock server on a local port |
| `tests/state/` | One suite run against every state manager: in memory as a unit test, PostgreSQL as an integration test |
| `tests/tracing/` | One suite run against every trace store, in the same way |
| `Dockerfile` | Builds the one image the mock server, the playground and the command line run from |
| `.dockerignore` | Lists the only files that may enter the image |
| `compose.yaml` | Starts PostgreSQL, Phoenix, the mock server and the playground, and runs the command line |
| `tests/live/` | Checks that call the real models; run by hand or by the `live-evals` job |
| `.env.example` | The settings a real model call needs, without values |
| `.github/workflows/ci.yml` | Continuous integration workflow |
