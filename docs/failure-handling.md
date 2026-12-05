# Failure handling

What the pipeline does when an agent fails: it retries, and if that does not help it escalates the case to a person. It does not crash, and it never produces a recommendation for a case it could not finish.

## The rule

Every agent step is run under the same rule.

1. **Try the step.** Each try is one attempt and leaves its own trace.
2. **If it fails in a way another try can get past, wait and try again.** A step gets up to three attempts. The wait doubles: 1 second before the second attempt, 2 seconds before the third.
3. **If it still fails, or fails in a way a retry cannot fix, escalate the case.** The case is marked as handed to a person, and the run ends.

| Kind of failure | What it is | Attempts |
|---|---|---|
| Model service unavailable | A timeout, a connection that fails, or an error from the service | 3 |
| Reply cut off | The model ran out of room before it finished | 3 |
| Reply not usable | The reply did not fit the shape asked for, or failed a check in the agent | 3 |
| Model refused | The model declined to answer | 1 |
| Request rejected | The service turned the request down, for a wrong key or model name | 1 |
| Any other error | A fault in this code | 1 |

The first three are retried because another try can get past them: an outage ends, and a model that answered badly once may answer properly the next time. The last three are not, because the same request brings the same result, and running faulty code again does not mend it. The Anthropic SDK's own retries are switched off, so no request is retried out of sight: every retry is an attempt, counted and traced.

The policy is one small class, `RetryPolicy`, and the loop that applies it is `Pipeline._run_stage`.

## A fallback model

There can be a second model, from another service, for when the first cannot be reached. It is OpenAI's `gpt-6.1-terra`, behind the same model interface as Claude, and it is used when `OPENAI_API_KEY` is set.

- **It is tried once, after the attempts on the first model.** A step that loses all three attempts to the first model's service being unreachable gets a fourth attempt on the fallback, straight away. If that fails too, the case is escalated.
- **Only an outage uses it.** A refusal, a rejected request, a reply that is not usable or a fault in this code does not. Another service would fail the same way, or would hide a real problem.
- **It is for the step, not the case.** The next stage goes back to the first model.
- **The trace says which model answered,** and the cost report prices each model at its own rate.

A real run, with risk scoring's calls to Claude made to time out:

```text
03:07:56  case demo-fallback: risk_scoring attempt 1 of 3 failed: ModelUnavailableError: the model service could not be reached (simulated timeout). Trying again in 1 second.
03:07:57  case demo-fallback: risk_scoring attempt 2 of 3 failed: ModelUnavailableError: the model service could not be reached (simulated timeout). Trying again in 2 seconds.
03:07:59  case demo-fallback: risk_scoring attempt 3 of 3 failed: ModelUnavailableError: the model service could not be reached (simulated timeout). Trying once more with the fallback model.
03:08:03  case demo-fallback: risk_scoring succeeded on attempt 4, with the fallback model.

Case demo-fallback   status: completed
Decision: REFER (yellow)

[5] risk_scoring   FAILED         1 ms   1 model call   0 in / 0 out tokens   no answer
    attempt 3, started 2026-12-05 03:07:59 UTC
[6] risk_scoring   ok         4,107 ms   1 model call   1,573 in / 267 out tokens   gpt-6.1-terra
    attempt 4, started 2026-12-05 03:07:59 UTC
[7] recommendation ok         4,266 ms   1 model call   1,721 in / 512 out tokens   claude-sonnet-5-5
```

The same was run with the enrichment step, where the fallback model made the tool calls itself: all four lookups ran and the case was approved.

Two things follow from using a second service. The request goes to that service too, and for intake the request holds the applicant's document; the adapter asks the service not to keep it. And a different model words its explanations differently, so the trace is the record of which model wrote what.

## What escalating a case means

An escalated case is handed to a person. It is not a decision, and it is never treated as one.

- **The case record says so.** It holds the stage that failed, the reason and the number of attempts, written to PostgreSQL together with an audit event in one transaction.
- **The case keeps what it had.** Its status still shows the last stage that finished, and every earlier result is intact. It holds no result for the stage that failed.
- **Nothing runs after it.** No later agent is run, so there is no recommendation. A recommendation made without a risk assessment would be a wrong answer given silently.
- **A person can find it.** `escalated` lists every case waiting on a person, the longest wait first.
- **It can be picked up again.** `resume` tries the failed stage afresh, with a full set of attempts. When the stage succeeds the case carries on to a decision and stops being listed. The audit trail keeps the fact that it was escalated.

## Why a retry is safe

- **A failed attempt commits nothing.** A result is written to the case record only after its step has succeeded, so trying again cannot leave half a result behind.
- **Each attempt starts from the same input.** An agent's input is built from the case record, which does not change between attempts.
- **The lookups only read.** Running the enrichment step twice changes nothing in any source.

## Simulating a failure

The command line can make one agent's model calls time out on purpose:

```bash
python -m agentic_underwriting.cli run DOCUMENT --simulate-failure risk_scoring:2
python -m agentic_underwriting.cli run DOCUMENT --simulate-failure risk_scoring:always
```

The first makes the risk scoring agent's first two model calls time out, so the third attempt succeeds. The second makes every one time out, so the case is escalated. Any of the four stages can be named.

The stage is given a model that stands where the adapter stands and raises what the adapter raises when a request times out, without sending anything. The agent and the adapter are unchanged, and the failure's message says that it is simulated.

The same failure is also in the test suite without the simulation. Two tests in `tests/unit/pipeline/test_failure_handling.py` run the real Anthropic adapter and SDK over a network that never answers, so the underlying HTTP call itself times out:

- `test_timeout_in_the_risk_scoring_model_call_is_retried_then_escalated`
- `test_timeout_in_the_risk_scoring_model_call_recovers_when_a_retry_answers`

## What it looks like

These are real runs against the real model, on 5 December 2026. The inputs and outputs of each step are left out here to keep the blocks short.

### A failure that passes on a retry

```bash
python -m agentic_underwriting.cli run playground/samples/approve_clean_application.txt \
    --case-id demo-retry --simulate-failure risk_scoring:2
```

```text
Simulating a failure: the first 2 model calls of risk_scoring will time out.

02:28:57  case demo-retry: risk_scoring attempt 1 of 3 failed: ModelUnavailableError: the model service could not be reached (simulated timeout). Trying again in 1 second.
02:28:58  case demo-retry: risk_scoring attempt 2 of 3 failed: ModelUnavailableError: the model service could not be reached (simulated timeout). Trying again in 2 seconds.
02:29:04  case demo-retry: risk_scoring succeeded on attempt 3 of 3.

Case demo-retry   status: completed
Decision: APPROVE (green)

[1] intake         ok         4,338 ms   1 model call   4,069 in / 827 out tokens   claude-sonnet-5-5
    started 2026-12-05 02:28:50 UTC

[2] enrichment     ok         2,005 ms   2 model calls   3,074 in / 111 out tokens   claude-sonnet-5-5
    started 2026-12-05 02:28:55 UTC

[3] risk_scoring   FAILED         1 ms   1 model call   0 in / 0 out tokens   no answer
    attempt 1, started 2026-12-05 02:28:57 UTC
    error: ModelUnavailableError: the model service could not be reached (simulated timeout)

[4] risk_scoring   FAILED         1 ms   1 model call   0 in / 0 out tokens   no answer
    attempt 2, started 2026-12-05 02:28:58 UTC
    error: ModelUnavailableError: the model service could not be reached (simulated timeout)

[5] risk_scoring   ok         3,655 ms   1 model call   2,275 in / 490 out tokens   claude-sonnet-5-5
    attempt 3, started 2026-12-05 02:29:00 UTC

[6] recommendation ok         2,924 ms   1 model call   1,763 in / 360 out tokens   claude-sonnet-5-5
    started 2026-12-05 02:29:04 UTC

Total: 4 steps in 6 attempts, 12,924 ms, 7 model calls, 11,181 in / 1,788 out tokens
```

The waits are visible in the times: attempt 2 starts a second after attempt 1, and attempt 3 two seconds after attempt 2. The case then finishes with a decision, and the trace keeps both failed attempts.

### A failure that never passes

```bash
python -m agentic_underwriting.cli run playground/samples/application.txt \
    --case-id demo-escalate --simulate-failure risk_scoring:always
```

```text
Simulating a failure: every model call of risk_scoring will time out.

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

[1] intake         ok         4,432 ms   1 model call   4,080 in / 846 out tokens   claude-sonnet-5-5
    started 2026-12-05 02:26:02 UTC

[2] enrichment     ok         2,349 ms   2 model calls   3,074 in / 111 out tokens   claude-sonnet-5-5
    started 2026-12-05 02:26:06 UTC

[3] risk_scoring   FAILED         1 ms   1 model call   0 in / 0 out tokens   no answer
    attempt 1, started 2026-12-05 02:26:08 UTC
    error: ModelUnavailableError: the model service could not be reached (simulated timeout)

[4] risk_scoring   FAILED         1 ms   1 model call   0 in / 0 out tokens   no answer
    attempt 2, started 2026-12-05 02:26:09 UTC
    error: ModelUnavailableError: the model service could not be reached (simulated timeout)

[5] risk_scoring   FAILED         1 ms   1 model call   0 in / 0 out tokens   no answer
    attempt 3, started 2026-12-05 02:26:11 UTC
    error: ModelUnavailableError: the model service could not be reached (simulated timeout)

Total: 3 steps in 5 attempts, 6,784 ms, 6 model calls, 7,154 in / 957 out tokens
```

The command ended normally, with status 0 and no traceback. The case stopped at `enrichment_done`: the recommendation agent never ran.

### The case waiting on a person

```bash
python -m agentic_underwriting.cli escalated
```

```text
Cases waiting on a person: 1
  case                        failed stage    attempts  since                 reason
  demo-escalate               risk_scoring           3  2026-12-05 02:26 UTC  ModelUnavailableError: the model service could not be reached (simulated timeout)
```

### Coming back to it

```bash
python -m agentic_underwriting.cli resume demo-escalate
```

```text
Case demo-escalate   status: completed
Decision: REFER (yellow)
```

With the failure gone, the risk scoring stage ran, the case reached a decision, and `escalated` then printed `No case is waiting on a person.` The audit trail of the case keeps the whole story:

| Version | Event | What it recorded |
|---|---|---|
| 1 | created | |
| 2 | intake | 0 issues |
| 3 | enrichment | 0 gaps, 1 discrepancy |
| 4 | escalated | risk_scoring, 3 attempts, the reason |
| 5 | risk_scoring | total 32.4, band low |
| 6 | recommendation | refer, yellow, 2 reasons |

In a trace, attempts are numbered within a run. The resumed run's risk scoring step is its own attempt 1, listed after the three attempts of the run before it.

## A data source that is down

A failing lookup takes a different path, because it is not the whole step that fails. The enrichment agent records a gap for that lookup, runs the others, and the gap sends the case to a person. A lookup is not retried.

With the hazard source switched off and the application that is otherwise approved:

```text
Case demo-source-down   status: completed
Decision: REFER (yellow)

[2] enrichment     ok         2,106 ms   2 model calls   3,074 in / 111 out tokens   claude-sonnet-5-5
    tool calls:
      address          found               3 ms   mock_address_lookup
      property_record  found               1 ms   mock_property_records
      claims           found               1 ms   mock_claims_history
      hazard           unavailable         1 ms   mock_hazard_data
```

The recommendation's reasons include the evidence gap `hazard: unavailable` and the provisional score that follows from it. The case was not approved on evidence that was missing, and nothing crashed.

A lookup that fails with an error no source should raise is handled the same way, and only the kind of error is recorded.

The gap is worded by the enrichment agent, from the source's name: `mock_hazard_data is unavailable`. A lookup's own error message is never recorded, in the gap or in Phoenix.

## A command that cannot be carried out

Some failures are not a step failing. The command line reports each in one line and ends with status 1, without a traceback:

```text
error: no case no-such-case
error: case demo-escalate already exists
error: the document could not be read: nowhere.txt
error: the database could not be reached. Start it with: docker compose up -d
```

A missing setting is named the same way. If the database cannot be reached, nothing can be recorded, so the command stops there and the case stays as its last committed stage left it. A failure nobody foresaw is reported by its kind only; `--debug` shows the full traceback.

| Exit status | Meaning |
|---|---|
| 0 | The case was handled: it has a decision, or it was escalated to a person |
| 1 | The command could not be carried out |
| 130 | The command was stopped from the keyboard. Every stage that had finished is saved, and `resume` carries on. |

## What is kept out of the record of a failure

- **The message of any error that is not a model error.** It was written elsewhere and can quote the values the error was about, so traces, spans and the case record hold only its kind, for example `RuntimeError (message withheld)`. That includes the error a lookup raises when its source is down: a lookup is handed in from outside, and whoever writes it words its errors.
- **What the model service says when it rejects a request.** The service's own wording can quote the request, so it is not recorded. What is recorded says enough to find the fault: the status, the kind of rejection, the field of the request the service objected to, and the ID it gave the request, for example `status 400, BadRequestError; field: max_tokens; request: req_011C...`. A field is the request's own structure, not its content. The same holds for every model error: its message is made only of words written in this code, numbers, and names that cannot hold an applicant's details.
- **Nothing is lost when a trace cannot be written.** The failure is logged and the step's own outcome stands. Losing a trace must not lose the case.

A reply that arrived but could not be used was still paid for, so the trace of that failed attempt counts its tokens.

## Where the code is

| What | Where |
|---|---|
| The retry policy and which failures are retried | `src/agentic_underwriting/retry.py` |
| The retry-then-escalate loop | `Pipeline._run_stage` in `src/agentic_underwriting/pipeline.py` |
| The escalation on the case record | `Escalation` in `src/agentic_underwriting/contracts/case.py` |
| Writing an escalation with its audit event | `escalate_case` in `src/agentic_underwriting/state/` |
| The simulated timeout | `src/agentic_underwriting/model/faults.py` |
| The fallback model's adapter | `src/agentic_underwriting/model/openai_adapter.py` |
| The flag, the printed progress and the clean exits | `src/agentic_underwriting/cli.py` |
| The tests | `tests/unit/pipeline/test_failure_handling.py`, `tests/unit/test_cli.py`, `tests/unit/model/test_faults.py`, `tests/state/test_state_manager.py` |
