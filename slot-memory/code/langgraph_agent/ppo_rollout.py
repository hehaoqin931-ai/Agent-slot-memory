"""Synchronous, batched PPO steps using the shared LangGraph framework.

Each rank keeps its existing episode/memory objects. The graph coordinates one
decision for every environment, preserving vLLM batching. No checkpointer or
node retry is used: an environment step is a side effect, not a replayable chat.
"""
from __future__ import annotations

from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph


class BatchStep(TypedDict, total=False):
    iteration: int
    policy_version: int
    histories: list
    served: list[dict]
    values: list[float | None]
    decision_count: int


class StepResult(TypedDict):
    decision_count: int


class PPORolloutGraph:
    """Batch memory → actor → behavior validation → environment transaction."""

    def __init__(self, memory: Callable, actor: Callable,
                 score: Callable, execute: Callable):
        graph = StateGraph(BatchStep, output_schema=StepResult)
        for name, callback in (("memory", memory), ("actor", actor),
                               ("score", score), ("execute", execute)):
            graph.add_node(name, callback)
        graph.add_edge(START, "memory")
        graph.add_edge("memory", "actor")
        graph.add_edge("actor", "score")
        graph.add_edge("score", "execute")
        graph.add_edge("execute", END)
        self.graph = graph.compile()

    def step(self, iteration: int, policy_version: int) -> dict[str, Any]:
        return self.graph.invoke(
            {"iteration": iteration, "policy_version": policy_version},
            config={"recursion_limit": 8})
