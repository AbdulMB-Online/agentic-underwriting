# agentic-underwriting

A multi-agent pipeline that assesses HO-3 homeowners insurance applications. Four agents handle intake, enrichment, risk scoring and recommendation, and together produce an advisory decision: approve, deny or refer to a human underwriter.

## Status

The repository currently holds the project foundation (packaging, type checking, the test runner and continuous integration), the [state and memory design](docs/state-design.md), the application contracts, the policy engine, the model adapter, the document reader and the intake agent. The other three agents and the pipeline arrive in later pull requests.

## Policy engine

The policy engine scores an application and checks its eligibility with plain code and no model call, so the same application and rule version always give the same result.

- The numbers behind every score and eligibility outcome live in a versioned rule file, `src/agentic_underwriting/policy/ho3_v1.yaml`. The file is validated when it loads, and a malformed file is rejected.
- A rule change is made as a new versioned file. Each result records the rule version that produced it.
- A missing or unknown answer is never scored or treated as eligible. It is reported, so the case can go to an underwriter.
- One blank answer has a rule: a blank roof replacement year is scored from the year the home was built, the oldest the roof can be, and the result says so.
- A completeness check lists every required question the applicant left unanswered.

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

## Model access

Every model call goes through one narrow interface, `Model.generate(instructions, content, output_type)`, which returns an answer already in the requested shape together with the token counts.

- `model/anthropic_adapter.py` is the only module that imports the `anthropic` SDK. Agents receive a model by injection and never name a provider.
- The adapter checks why the model stopped before it reads the answer, and reports each failure as a named error: refused, cut off, invalid output, unavailable (worth trying again) or request rejected (a setup fault).
- `model/fake.py` is a stand-in that returns the answers it was handed. The unit tests use it, so they need no key and no network.

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the project dependencies.

## Setup

```bash
uv sync
```

A real model call needs two settings. Copy `.env.example` to `.env` and fill them in. The `.env` file is git-ignored.

| Setting | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Key for the Anthropic API |
| `ANTHROPIC_MODEL` | The model every agent calls, `claude-sonnet-5-5` |

The checks below need neither.

## Checks

```bash
uv run mypy
uv run pytest -m "not integration and not slow and not eval and not paid and not live"
```

GitHub Actions runs the same commands on every pull request to `main`.

The live checks send applications to the real model through the adapter and the intake agent: one typed submission, one uploaded document, and the same document with an instruction planted in it. They are never part of continuous integration, and each run makes three paid requests:

```bash
uv run --env-file .env pytest -m "live and paid" -rP
```

## Playground

A page for trying an application by hand. It shows what the policy engine returns: unanswered questions, eligibility findings, the score with its parts, and any assumption used.

```bash
uv run --env-file .env --group ui streamlit run playground/app.py
```

The page opens in the browser at `http://localhost:8501` and has two tabs.

| Tab | What it does | Model call |
|---|---|---|
| Form | Each answer is picked in its fixed shape and run through the policy engine. Empty a box or pick "unknown" to see how a missing answer is handled. | None |
| Free text (intake agent) | Answers are typed the way an applicant would write them, or a `.txt` or `.pdf` document that holds them is uploaded. The intake agent turns them into the fixed shape, shown side by side with what was typed, and the result is run through the policy engine. | One paid request per run |

Sample documents to upload are in `playground/samples/`: an application as text and as a PDF, the same application with an instruction planted in it, and a short letter that is not an application.

The page holds no rules of its own and is a developer aid. Streamlit is installed only by the `ui` group, so the default install and continuous integration do not need it.

## Layout

| Path | Purpose |
|---|---|
| `src/agentic_underwriting/` | Application package |
| `src/agentic_underwriting/contracts/` | Typed contracts exchanged between agents |
| `src/agentic_underwriting/policy/` | Versioned policy rules, risk scoring and eligibility checks |
| `src/agentic_underwriting/model/` | The model interface, the Anthropic adapter and the fake used in tests |
| `src/agentic_underwriting/documents/` | The reader that gets text out of an uploaded file |
| `src/agentic_underwriting/agents/` | The agents, each callable on its own |
| `playground/app.py` | Page for trying an application by hand |
| `playground/samples/` | Sample documents to upload in the playground |
| `docs/state-design.md` | State and memory design |
| `tests/unit/` | Fast tests that need no network or infrastructure |
| `tests/live/` | Checks that call the real model; run by hand only |
| `.env.example` | The settings a real model call needs, without values |
| `.github/workflows/ci.yml` | Continuous integration workflow |
