"""In-Context RAG strong baseline: fixed recent window + raw vector Top-K."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np

from ..core.schemas import (
    MemoryItem,
    MemoryScope,
    RecallResult,
    StepFeedback,
    StepObservation,
)
from ..core.verifier import deterministic_importance, event_category, event_scope
from .base import MemoryBackend


class InContextRagBackend(MemoryBackend):
    backend_name = 'incontext_rag'

    def __init__(self, config, llm_client, embedder):
        super().__init__(config, llm_client, embedder)
        self.items: List[MemoryItem] = []

    def _persist_event(self, feedback: StepFeedback) -> MemoryItem:
        category = event_category(feedback)
        scope = event_scope(category)
        metadata: Dict[str, Any] = {
            **self._location_metadata(feedback.next_obs),
            'clock': self._clock,
        }
        gains = [k for k, v in feedback.inventory_delta.items() if v > 0]
        if gains:
            metadata['resource'] = gains[0]
        action = feedback.decision.action_name
        if action.startswith(('make_', 'place_')):
            metadata['rule_key'] = action
        item = MemoryItem(
            memory_id=self._new_id('rag'),
            content=feedback.verified_event_summary,
            category=category,
            scope=scope,
            episode_id=feedback.next_obs.episode_id,
            step_id=feedback.next_obs.step_id,
            importance=deterministic_importance(feedback),
            confidence=1.0,
            metadata=metadata,
        )
        self.items.append(item)
        return item

    def write_and_maintain(self, feedback: StepFeedback) -> Dict[str, Any]:
        triggered = self._process_feedback(feedback)
        if not triggered:
            return {'persisted': False, 'backend': self.backend_name}
        item = self._persist_event(feedback)
        return {'persisted': True, 'added': 1, 'item_id': item.memory_id,
                'backend': self.backend_name}

    def recall(self, obs: StepObservation, current_subgoal: str, top_k: int = 6) -> RecallResult:
        start = time.perf_counter()
        if not self.enable_recall:
            return self._empty_recall(latency_ms=(time.perf_counter() - start) * 1000.0,
                                      debug={'recall_disabled': True})
        active = [it for it in self.items if not it.superseded]
        selected: List[MemoryItem] = []
        debug: Dict[str, Any] = {'query': self.build_query(obs, current_subgoal)}
        if active:
            query = self.build_query(obs, current_subgoal)
            query_vec = self._embed([query])[0]
            matrix = self._embed([it.content for it in active])
            scores = self.embedder.cosine_scores(query_vec, matrix)
            order = np.argsort(-scores)[: max(1, int(top_k))]
            selected = [active[int(i)] for i in order]
            debug['scores'] = [round(float(scores[int(i)]), 4) for i in order]
        latency = (time.perf_counter() - start) * 1000.0
        return self._recall_result(selected, obs, debug_info=debug, latency_ms=latency)

    def on_episode_end(self, episode_id: int, trajectory: List[StepFeedback],
                       final_metrics: Dict[str, Any]) -> None:
        return None

    def reset(self, clear_semantic: bool = False) -> None:
        if clear_semantic:
            self.items = []
        else:
            self.items = [it for it in self.items if it.scope != MemoryScope.EPISODIC]
        self.recent_history.clear()
        self._ineffective_streak = 0

    def _all_items(self) -> List[MemoryItem]:
        return self.items

    def _restore_items(self, items: List[MemoryItem]) -> None:
        self.items = list(items)
