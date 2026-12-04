"""Pipeline: runs a case through the agents, one stage after another.

The pipeline is a LangGraph graph with one node for each stage. The graph
carries only the case ID. Each node reads the case record from the state
manager, builds its agent's input from what earlier stages saved, runs the
agent, and hands the result back to the state manager to commit.

Because every result is saved as soon as its stage finishes, a run that
stops part-way loses nothing: `resume` starts at the stage after the last
one saved.
"""

from collections.abc import Callable
from functools import partial
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from agentic_underwriting.agents.enrichment import enrichment_agent
from agentic_underwriting.agents.intake import intake_agent
from agentic_underwriting.contracts.application import RawApplication
from agentic_underwriting.contracts.case import CaseRecord, CaseStatus, Stage
from agentic_underwriting.contracts.enrichment import EnrichmentInput
from agentic_underwriting.enrichment.lookups import Lookups
from agentic_underwriting.model.interface import Model
from agentic_underwriting.state.manager import StateManager


class PipelineState(TypedDict):
    """What travels along the graph: which case is being worked on."""

    case_id: str


class Pipeline:
    """Runs one case at a time through the stages, saving after each one."""

    # The stages this pipeline runs, in order.
    STAGES: tuple[Stage, ...] = (Stage.INTAKE, Stage.ENRICHMENT)

    def __init__(
        self, *, state_manager: StateManager, model: Model, lookups: Lookups
    ) -> None:
        self._state_manager = state_manager
        self._model = model
        self._lookups = lookups
        self._agents: dict[Stage, Callable[[CaseRecord], BaseModel]] = {
            Stage.INTAKE: self._intake,
            Stage.ENRICHMENT: self._enrichment,
        }
        self._graph = self._build_graph()

    def submit(self, case_id: str, raw_application: RawApplication) -> CaseRecord:
        """Create a case and run it. Returns the record as it stands at the end."""
        self._state_manager.create_case(case_id, raw_application)
        return self.resume(case_id)

    def resume(self, case_id: str) -> CaseRecord:
        """Run the stages a case has not yet finished.

        An agent's error is passed on. Every stage that finished before it
        stays saved.
        """
        self._graph.invoke({"case_id": case_id})
        return self._state_manager.get_case(case_id)

    def _build_graph(
        self,
    ) -> CompiledStateGraph[PipelineState, None, PipelineState, PipelineState]:
        graph = StateGraph(PipelineState)
        for stage in self.STAGES:
            graph.add_node(stage.value, partial(self._run_stage, stage))
        # A run starts at the first stage the case has not finished.
        graph.add_conditional_edges(START, self._next_stage)
        for stage, following in zip(self.STAGES, self.STAGES[1:]):
            graph.add_edge(stage.value, following.value)
        graph.add_edge(self.STAGES[-1].value, END)
        return graph.compile()

    def _next_stage(self, state: PipelineState) -> str:
        record = self._state_manager.get_case(state["case_id"])
        stages_done = list(CaseStatus).index(record.status)
        if stages_done >= len(self.STAGES):
            return END
        return self.STAGES[stages_done].value

    def _run_stage(self, stage: Stage, state: PipelineState) -> PipelineState:
        """One graph node: read the case, run the stage's agent, save the result."""
        record = self._state_manager.get_case(state["case_id"])
        result = self._agents[stage](record)
        self._state_manager.commit_stage(
            record.case_id,
            expected_version=record.version,
            stage=stage,
            result=result,
        )
        return state

    def _intake(self, record: CaseRecord) -> BaseModel:
        return intake_agent(record.raw_application, model=self._model)

    def _enrichment(self, record: CaseRecord) -> BaseModel:
        assert record.application is not None
        return enrichment_agent(
            EnrichmentInput(case_id=record.case_id, application=record.application),
            model=self._model,
            lookups=self._lookups,
        )
