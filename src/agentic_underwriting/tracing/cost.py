"""Cost and latency of a case, worked out from its stored step traces.

Nothing here calls a model or reads a database. It takes the traces a case
left behind and adds them up: tokens, model calls, time, and the cost of the
tokens at the model's list price.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from agentic_underwriting.contracts.case import Stage
from agentic_underwriting.contracts.trace import StepTrace


@dataclass(frozen=True)
class Price:
    """What a model costs, in US dollars for a million tokens."""

    input: float
    output: float


# List prices, by the model name a trace records. A model that is not here
# is reported as unpriced, never as free.
PRICES: Mapping[str, Price] = {
    "claude-sonnet-5-5": Price(input=2.00, output=10.00),
    # The fallback model.
    "gpt-6.1-terra": Price(input=1.00, output=5.00),
}
PRICES_CHECKED_ON = date(2026, 12, 4)


@dataclass(frozen=True)
class AgentUsage:
    """What one agent used on one case, over every attempt it made."""

    agent: Stage
    attempts: int
    model_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    duration_ms: float
    # None when a model it used has no price.
    cost: float | None


@dataclass(frozen=True)
class CaseUsage:
    """What one case used, agent by agent in the order they first ran.

    `agent_time_ms` is the time spent inside agent steps. `elapsed_ms` is the
    time from the first step starting to the last one ending, so it also
    holds what happens between steps: saving results and writing traces.
    For a case that was stopped and resumed, it holds the wait as well.
    """

    case_id: str
    agents: tuple[AgentUsage, ...]
    elapsed_ms: float

    @property
    def model_calls(self) -> int:
        return sum(agent.model_calls for agent in self.agents)

    @property
    def input_tokens(self) -> int:
        return sum(agent.input_tokens for agent in self.agents)

    @property
    def output_tokens(self) -> int:
        return sum(agent.output_tokens for agent in self.agents)

    @property
    def agent_time_ms(self) -> float:
        return sum(agent.duration_ms for agent in self.agents)

    @property
    def cost(self) -> float | None:
        """The cost of every token the case used, or None if any is unpriced."""
        costs = [agent.cost for agent in self.agents]
        return None if None in costs else sum(cost for cost in costs if cost)


def case_usage(
    traces: Sequence[StepTrace], *, prices: Mapping[str, Price] = PRICES
) -> CaseUsage:
    """Add up the traces of one case. A failed attempt counts: it was paid for."""
    if not traces:
        raise ValueError("a case with no traces has no usage to report")

    by_agent: dict[Stage, list[StepTrace]] = {}
    for trace in traces:
        by_agent.setdefault(trace.agent, []).append(trace)

    started = min(trace.started_at for trace in traces)
    ended = max(
        trace.started_at + timedelta(milliseconds=trace.duration_ms)
        for trace in traces
    )
    return CaseUsage(
        case_id=traces[0].case_id,
        agents=tuple(
            _agent_usage(agent, attempts, prices)
            for agent, attempts in by_agent.items()
        ),
        elapsed_ms=round((ended - started).total_seconds() * 1000, 3),
    )


def _agent_usage(
    agent: Stage, attempts: Sequence[StepTrace], prices: Mapping[str, Price]
) -> AgentUsage:
    costs = [_cost(attempt, prices) for attempt in attempts]
    return AgentUsage(
        agent=agent,
        attempts=len(attempts),
        model_calls=sum(attempt.model_calls for attempt in attempts),
        tool_calls=sum(len(attempt.tool_calls) for attempt in attempts),
        input_tokens=sum(attempt.input_tokens for attempt in attempts),
        output_tokens=sum(attempt.output_tokens for attempt in attempts),
        duration_ms=sum(attempt.duration_ms for attempt in attempts),
        cost=None if None in costs else sum(cost for cost in costs if cost),
    )


def _cost(trace: StepTrace, prices: Mapping[str, Price]) -> float | None:
    """What one step's tokens cost: input and output, each at its own price."""
    if trace.input_tokens == 0 and trace.output_tokens == 0:
        return 0.0
    price = prices.get(trace.model or "")
    if price is None:
        return None
    return (
        trace.input_tokens * price.input + trace.output_tokens * price.output
    ) / 1_000_000
