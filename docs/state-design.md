# State and memory design

## Decision

The pipeline uses a **hybrid** of the two patterns: explicit typed message passing for every agent handoff, and one central case record as the durable source of truth.

- Each agent is a plain function. It receives one typed input and returns one typed result. It never reads or writes the case record itself.
- The orchestrator builds each agent's input from the case record. The input is a read-only projection that holds only what that agent needs.
- The state manager is the only component that writes. It validates each result and commits it to the case record together with an audit event.

```mermaid
flowchart LR
    C[(Case record)] -->|read-only projection| O[Orchestrator]
    O -->|typed input| A[Agent function]
    A -->|typed result| O
    O -->|result| S[State manager]
    S -->|validate, commit, audit| C
```





## Why hybrid


| Need                                  | Shared store only                  | Message passing only                             | Hybrid                                                                   |
| ------------------------------------- | ---------------------------------- | ------------------------------------------------ | ------------------------------------------------------------------------ |
| Test one agent with a hardcoded input | Needs a store prepared first       | Yes                                              | Yes                                                                      |
| Control over who changes what         | Any agent can write any key        | Clear                                            | Clear: one typed result per agent, one writer                            |
| Recover after a failure mid-pipeline  | Stored state survives              | In-flight data is lost                           | Committed stages survive; work resumes after the last one                |
| Explain how a decision was reached    | Writes are scattered across agents | Nothing durable to inspect                       | Every stage has a stored result, its evidence sources and an audit event |
| Later agents see earlier evidence     | Yes                                | Only if every message carries everything forward | Yes, through the projection                                              |


1. **Underwriting decisions must be explainable.** A durable record of what each stage produced, and from which evidence, is required. Message passing alone leaves nothing to inspect afterwards.
2. **Agents must be testable alone.** A function that takes a typed input and returns a typed result can be unit tested with a known input and a fake model. A shared store alone ties every agent to the store's contents.
3. **Least privilege.** An agent sees only its projection. That keeps prompts small, limits how much applicant data reaches each model call and makes it impossible for one agent to overwrite another's output.
4. **Safe retries.** Inputs are immutable, so a failed agent call can be repeated with the same input. If retries run out, the case record is intact and the case is referred to a human.

The cost is two extra components, the orchestrator and the state manager, compared with either pattern alone.

## What each agent reads and produces


| Agent                  | Reads                                                                                                                       | Produces                                                                                                                                                            |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `intake_agent`         | `RawApplication`: the submitted fields, optional free-text notes and the text of an optional uploaded document | `NormalizedApplication`: cleaned fields plus validation issues for missing, invalid or explicitly unknown values, and for a document that was ignored |
| `enrichment_agent`     | `EnrichmentInput`: the normalized application and the case ID                                                               | `EnrichmentResult`: evidence records with source and retrieval time, discrepancies between declared and found values, and gaps where evidence could not be obtained |
| `risk_scoring_agent` | `RiskScoringInput`: the normalized application, the evidence with its discrepancies and gaps, and the assessment year. The policy rules are passed in beside it. | `RiskAssessment`: the score and the score as declared, every value scored in place of an applicant's answer, eligibility findings, completeness, the discrepancies and gaps passed on from enrichment, and an explanation of each part of the score |
| `recommendation_agent` | `RiskAssessment`: the assessment from the risk scoring agent, which carries the score, findings, adjustments, discrepancies and gaps | `UnderwritingRecommendation`: the advisory decision (approve, refer or decline) with its colour (green, yellow or red), the rules' decision and the model's, the reasons, a rationale and next actions |


Field-level detail for each contract is defined, with its tests, in the contracts pull request.

## Where the model reasons and where rules decide

Every agent makes a model call. Deterministic code owns every outcome that must be reproducible.


| Agent          | The model call contributes                                                                                                     | Deterministic code owns                                                                                                  |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------ |
| Intake         | Interprets typed answers, free-text notes and an uploaded document into candidate structured values, quotes the words each value rests on, and flags what is unclear | Schema validation, required fields and allowed values. Whether each value has a source, which source wins, and whether a document is used at all. A missing value stays missing. |
| Enrichment     | Chooses which permitted lookups to run next, from which inputs exist and how each lookup ended. It is not sent the applicant's details. | The allowed lookups, their order and inputs, the step limit, source and retrieval-time stamping, record matching, comparing declared values with found values, and a gap for every lookup that produced no evidence |
| Risk scoring   | Explains each part of the computed score in plain words for an underwriter. It is not sent the applicant's details and cannot change a number. | Which value is scored when a record and the applicant disagree, the eligibility gate, factor calculation, weighted score and completeness check, and the list of adjustments. The score is computed, never generated. |
| Recommendation | Reviews the case as a whole and gives its own decision, approve or refer, with a rationale and next actions. It can make the decision stricter, never less strict. | The least strict decision the rules allow and its reasons, then the final decision: the stricter of that and the model's |


If a model output fails validation, the case is referred to a human. It is never replaced with a guess.

## Where data lives


| Data                                                                                       | Location                                                | Written by         |
| ------------------------------------------------------------------------------------------ | ------------------------------------------------------- | ------------------ |
| Case record: application, evidence, assessment, recommendation, status and version         | PostgreSQL, the source of truth                         | State manager only |
| Audit events                                                                               | PostgreSQL, in the same transaction as the stage result | State manager      |
| Workflow progress: which stage runs next                                                   | LangGraph checkpoints, in separate tables               | Orchestrator       |
| Request context: case ID, execution ID, trace context, policy version, deadline and budget | In memory, passed with each call                        | Orchestrator       |
| Traces: each agent's input, output, duration and token usage                               | Tracing backend                                         | Tracing layer      |
| Cached external lookups                                                                    | Redis                                                   | Integration layer  |


- The state manager is the only component that talks to storage, so unit tests replace it with an in-memory implementation.
- Each committed result carries a version. A write based on a stale version is rejected, which prevents lost updates.
- Checkpoints hold progress, never business data. After a restart they are reconciled with the case record so a committed stage does not run twice.
- Redis only speeds up lookups. If it is unavailable, the lookup goes to the source.

## What is built so far

The design above is the target. This is what exists in the code today.

| Part of the design | State |
|---|---|
| Case record, with a version on every write | Built |
| State manager as the only writer, with stage order and stale-write checks | Built |
| Audit events in the same transaction as the stage result | Built, in PostgreSQL |
| PostgreSQL as the source of truth | Built. Each stage result is a JSON document in its own column. |
| In-memory state manager for unit tests | Built. One test suite runs against both. |
| Orchestrator and read-only projections | Built for all four agents, as a LangGraph graph. Each node builds its agent's input from the case record. |
| LangGraph checkpoints | Not used so far. The graph carries only the case ID, and a run starts at the first stage the case record shows as unfinished, so the case record alone says what runs next. |
| Traces | Built. One sanitised trace for each attempt at an agent step, kept in PostgreSQL, with the same steps shown as spans in Phoenix. |
| Retries, and referring a case to a person when they run out | Built. A failed step is tried up to three times. Then the case is marked as escalated in its record, with an audit event, and no later stage runs. See [failure-handling.md](failure-handling.md). |
| Redis cache | On hold. The lookups are local mocks, so there is nothing slow to cache. |

## Memory rules

- **One case per context.** An agent's input holds a single case. Nothing learned from one applicant is reused for another.
- **Nothing carries forward informally.** The typed results in the case record are the only link between agents.
- **Evidence keeps its source.** Declared values and found values are stored separately. A conflict is recorded as a discrepancy and never overwritten.
- **Missing is not zero.** Unknown, unavailable and conflicting are distinct states, and none of them is treated as low risk. Where the rules give a missing part a stated middle value, the score is marked provisional, the assumption is reported, and the case is referred, never approved.
- **Results, not private reasoning.** The record holds structured results, evidence references and the written rationale.
