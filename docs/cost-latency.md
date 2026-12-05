# Cost and latency

What one case costs and how long it takes, measured from the traces of real runs, and what that means for using the pipeline in real time or as an overnight batch.

## Summary

| | Measured over nine cases |
|---|---|
| Cost per case | $0.042 on average, from $0.040 to $0.044 |
| Time per case, start to finish | 14.7 seconds on average, from 13.3 to 15.6 seconds |
| Model calls per case | 5 |
| Cost of a case whose document is at the length limit | $0.052, from one further case |

- **Overnight batch: acceptable, and the better fit.** A night's work costs about $42 per 1,000 cases, or about $52 if every document were as long as the limit allows, and the time each case takes does not matter when nobody is waiting.
- **Real time: acceptable only as "submit and wait".** A person who submits an application and watches it progress gets an advisory decision in about 15 seconds. That is too slow for anything that must answer in a second or two, such as an instant quote on a form or another system calling with a short timeout.

The reasoning is in [Real time](#real-time) and [Overnight batch](#overnight-batch) below.

## What was measured

Nine cases were run through the whole pipeline: intake, enrichment, risk scoring and recommendation. Three sample documents from `playground/samples/` were each run three times.

| Document | Decision it leads to | Runs |
|---|---|---|
| `approve_clean_application.txt` | Approve | 3 |
| `decline_very_high_risk.txt` | Decline | 3 |
| `application.txt` | Refer | 3 |

- **Model:** `claude-sonnet-5-5`, called through the Anthropic API. Every token count is the one the API reported.
- **Enrichment sources:** the mocked sources, reached over HTTP on the same machine.
- **Storage:** PostgreSQL on the same machine.
- **When:** 5 December 2026, between 01:30 and 01:33 UTC, one case after another.

A tenth case measured what a long document does. It is reported on its own in [A long document](#a-long-document) and is not part of any average.

Every measured figure below comes from the step traces those runs stored. Where a figure is a projection from them, it says so. To print the same report:

```bash
uv run --env-file .env python -m agentic_underwriting.cli report \
    measure-v2-approve-1 measure-v2-approve-2 measure-v2-approve-3 \
    measure-v2-decline-1 measure-v2-decline-2 measure-v2-decline-3 \
    measure-v2-refer-1 measure-v2-refer-2 measure-v2-refer-3
```

## How the cost is calculated

A trace records the tokens each step read and wrote. Input and output tokens have different prices, so each is priced separately:

```text
cost = (input tokens × input price + output tokens × output price) ÷ 1,000,000
```

| Model | Input, per million tokens | Output, per million tokens |
|---|---|---|
| `claude-sonnet-5-5` | $2.00 | $10.00 |

These are Anthropic's list prices, checked on 4 December 2026 against <https://platform.claude.com/docs/en/about-claude/pricing>. They live in one table in `src/agentic_underwriting/tracing/cost.py`. A trace whose model is not in that table is reported as unpriced, never as free.

Worked example, case `measure-v2-approve-1`:

| | Tokens | Price per million | Cost |
|---|---|---|---|
| Input | 11,183 | $2.00 | $0.02237 |
| Output | 1,770 | $10.00 | $0.01770 |
| **Case** | | | **$0.04007** |

## How the time is measured

Two times are reported for each case.

- **Agent time** is the sum of the durations of the agent steps. Each duration is measured around the step, so it includes that step's model calls and tool calls.
- **End to end** runs from the first step starting to the last step ending. It also holds what happens between steps: committing each result to PostgreSQL and writing each trace.

The four agents run one after another, because each needs the result of the one before, so their times add up.

## Results by case

| Case | Decision | Model calls | Tokens in | Tokens out | Cost | Agent time | End to end |
|---|---|---|---|---|---|---|---|
| `measure-v2-approve-1` | approve | 5 | 11,183 | 1,770 | $0.0401 | 13,745 ms | 13,860 ms |
| `measure-v2-approve-2` | approve | 5 | 11,179 | 1,753 | $0.0399 | 13,227 ms | 13,327 ms |
| `measure-v2-approve-3` | approve | 5 | 11,185 | 1,792 | $0.0403 | 14,204 ms | 14,302 ms |
| `measure-v2-decline-1` | decline | 5 | 11,316 | 1,989 | $0.0425 | 14,816 ms | 14,924 ms |
| `measure-v2-decline-2` | decline | 5 | 11,282 | 1,921 | $0.0418 | 14,466 ms | 14,574 ms |
| `measure-v2-decline-3` | decline | 5 | 11,278 | 1,912 | $0.0417 | 14,940 ms | 15,035 ms |
| `measure-v2-refer-1` | refer | 5 | 11,417 | 1,949 | $0.0423 | 15,487 ms | 15,576 ms |
| `measure-v2-refer-2` | refer | 5 | 11,453 | 2,063 | $0.0435 | 15,383 ms | 15,477 ms |
| `measure-v2-refer-3` | refer | 5 | 11,432 | 2,041 | $0.0433 | 15,125 ms | 15,233 ms |
| **Average** | | 5.0 | 11,303 | 1,910 | **$0.0417** | 14,599 ms | **14,701 ms** |
| Lowest | | | | | $0.0399 | 13,227 ms | 13,327 ms |
| Highest | | | | | $0.0435 | 15,487 ms | 15,576 ms |

By kind of case:

| Decision | Average cost | Average end to end |
|---|---|---|
| Approve | $0.0401 | 13.8 seconds |
| Decline | $0.0420 | 14.8 seconds |
| Refer | $0.0430 | 15.4 seconds |

## Where the cost and the time go

Averages over the nine cases:

| Agent | Model calls | Tool calls | Tokens in | Tokens out | Cost | Share of cost | Time | Share of time |
|---|---|---|---|---|---|---|---|---|
| Intake | 1 | 0 | 4,074 | 838 | $0.0165 | 40% | 4,445 ms | 30% |
| Enrichment | 2 | 4 | 3,074 | 111 | $0.0073 | 17% | 2,425 ms | 17% |
| Risk scoring | 1 | 0 | 2,310 | 531 | $0.0099 | 24% | 4,105 ms | 28% |
| Recommendation | 1 | 0 | 1,844 | 430 | $0.0080 | 19% | 3,624 ms | 25% |

What stands out:

- **Intake is the largest step on both counts.** It reads the whole submission against 22 questions and writes a value for each, so it has the most tokens in and out: 40% of the cost and 30% of the time.
- **The two agents that write prose take more than half the time.** Risk scoring and recommendation together take 53% of it, because they write the most text and text is produced a token at a time.
- **Output tokens are 14% of the tokens and 46% of the cost.** They cost five times as much as input tokens, so how much each agent writes matters more than how much it reads.
- **The more there is to explain, the more a case costs.** A referred case costs about 7% more than an approved one, because the risk scoring and recommendation agents write more about it.
- **Nearly all the time is the model.** The four lookups took between 2 and 7 milliseconds each. Saving results and writing traces took about 100 milliseconds per case, under 1% of the total.
- **Cost is steady and time is less so.** Cost varied by 9% from the cheapest case to the dearest. Time varied by 17%.

One more observation on time, from outside this set. In runs made about four hours earlier, the enrichment step's two model calls took about 1.3 seconds together. In this set they took about 2.4 seconds, with the same code and the same requests. The speed of the model service changes through the day, so a latency budget needs room for that.

## What fuller answers cost

The nine cases above were run after the risk scoring and recommendation agents were changed to write more: three to five sentences for each part of the score in place of one to three, and a rationale of five to eight sentences in place of three to five. The same nine cases had been run half an hour before the change, so its effect is measured, not estimated.

| Average per case | Before | After | Change |
|---|---|---|---|
| Tokens out | 1,561 | 1,910 | +349 |
| Tokens in | 10,366 | 11,303 | +937 |
| Cost | $0.0363 | $0.0417 | +15% |
| End to end | 13.3 seconds | 14.7 seconds | +11% |

- **Risk scoring writes 531 tokens where it wrote 291,** and takes 4.1 seconds where it took 2.9.
- **Input rose too.** Risk scoring is now also given what each input scored and weighs, so that its explanations rest on the rules' own arithmetic. Recommendation reads the longer explanations.
- **Half a cent and a second and a half per case** is the price of the extra detail. It does not change either verdict below.

## A long document

The three sample documents are short, about 730 characters each, and the reader accepts up to 20,000. To see what length does, the approved sample was run once more with 57 paragraphs of neutral description of the house added, bringing it to 19,680 characters. That document is not kept in the repository.

| | Short document, average of three runs | Long document, one run |
|---|---|---|
| Characters | 728 | 19,680 |
| Decision | approve | approve |
| Intake, tokens in | 4,069 | 10,197 |
| Intake, tokens out | 826 | 823 |
| Intake, time | 4.5 seconds | 5.1 seconds |
| Case, cost | $0.0401 | $0.0520 |
| Case, end to end | 13.8 seconds | 14.7 seconds |

- **A document at the limit adds about 1.2 cents, 30% more.** All of it is intake reading 6,128 more input tokens. Intake wrote as much as before, and the decision was the same.
- **The other three agents are unaffected.** They work from the structured answers intake produces, never from the document, so their tokens did not change.
- **Intake took about half a second longer.** Its 5.1 seconds is outside the 4.3 to 4.8 seconds of the three short runs, though this is one run.

So a case costs between about 4.0 and 5.2 cents depending on how long its document is, before the small extra a referred case adds.

## Real time

"Real time" here means a person is waiting for the answer.

**Not acceptable where the answer must come in a second or two.** An instant quote on a web form, or another system calling this one with a timeout of a few seconds, would wait about 15 seconds and, in the slowest case measured, 15.6 seconds. No single agent would meet such a limit on its own: the fastest, enrichment, averages 2.4 seconds, and intake takes 4.4.

**Acceptable as "submit and wait".** For an applicant or an agent who submits an application and watches it being worked on, 15 seconds is reasonable, for three reasons:

1. **The decision is advisory.** A person makes the binding decision afterwards, so the pipeline's 15 seconds is not what the applicant is really waiting on.
2. **Progress can be shown.** Each of the four stages saves its result as it finishes, so a screen can show intake, enrichment, risk scoring and recommendation completing in turn. Fifteen seconds of visible progress is a different experience from fifteen seconds of nothing.
3. **There is headroom under a 30-second budget.** The slowest of the nine cases took 15.6 seconds, about half of it.

Two conditions come with that:

- **The budget must allow for bad moments.** Nine runs in one sitting say nothing about the slowest one case in a hundred, and the model service was nearly twice as slow on one step at one time of day as at another. Before promising a response time to anyone, the measurement should be repeated with a larger set and at different times.
- **A retry costs its step's time again.** If a step fails and is tried again, the case takes that much longer: between about 2.5 and 4.5 seconds, depending on the step, plus the wait before the retry, which is 1 second and then 2.

## Overnight batch

"Overnight batch" here means a set of applications is processed in a window of about eight hours and nobody waits on any one of them.

**Acceptable, and the better fit of the two.** The pipeline's one weakness, its 15 seconds, does not matter in a batch, and its cost is small and predictable.

| Cases | Cost at the measured average | Cost if every document were at the length limit |
|---|---|---|
| 100 | $4.17 | $5.20 |
| 1,000 | $41.71 | $52.01 |
| 10,000 | $417.06 | $520.06 |

The second column takes the one long-document case as the cost of every case, so it is an upper figure for approved cases, not an average.

The limit is throughput, and it is easy to work out:

- **One case at a time** processes 245 cases an hour, so about 1,960 in an eight-hour night, for about $82.
- **More than that needs cases run side by side.** Each case is independent of every other: an agent's input holds one case, and the only shared thing is the database. Ten thousand cases in eight hours would need six running at once.
- **The cost does not change with how many run at once.** It is set by the tokens, so 10,000 cases cost about $417 either way.

What a batch run would still need:

- **A check against the model service's rate limits** at the chosen number of side-by-side cases. That was not measured here.
- **Retrying inside the window.** A case that stops part-way keeps every stage it finished and resumes from the next one, so a failed case can simply be run again later in the night.

## What could lower them

None of these is built. Each would need measuring before its effect could be claimed.

| Change | What it would affect | Trade-off |
|---|---|---|
| Cache the fixed part of each prompt | Most of intake's 4,074 input tokens are instructions and the answer format, the same on every case. Cached input is read at $0.10 per million tokens, a twentieth of the normal price. | Only helps when cases arrive close together, because a cached prompt is kept for minutes |
| The Batch API for overnight work | Half price on every token: $1 input and $5 output per million. It fits the three single-request steps, which are 83% of the cost, so the saving would be up to about 41% of a case. | Results arrive later, not in seconds. The enrichment tool loop takes several requests and cannot be batched as it stands. |
| A smaller, faster model for intake or enrichment | Intake is the largest share of both cost and time | Reading a messy document correctly is the hardest reading task in the pipeline, so accuracy would need testing first |
| Shorter explanations | Output tokens are 46% of the cost. The measured difference between the shorter and the fuller answers is 15% of the cost and 11% of the time. | Less for the underwriter to go on |
