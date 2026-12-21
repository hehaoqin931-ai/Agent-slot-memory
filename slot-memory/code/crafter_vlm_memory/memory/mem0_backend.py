"""Mem0 route: LLM fact extraction + CRUD judge over a vector index."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np

from ..core.schemas import (
    MemoryCategory,
    MemoryItem,
    MemoryScope,
    RecallResult,
    StepFeedback,
    StepObservation,
)
from ..core.verifier import deterministic_importance, event_category, event_scope
from ..vlm.client import extract_json_object
from .base import MemoryBackend

EXTRACT_PROMPT = """## PROMPT_KIND: mem0_extract
Extract 1-3 atomic facts from this verified environment event. Only keep facts directly supported by the event.
Verified event: {summary}
Action: {action}
Outcome: effective={effective}; inventory_delta={inventory_delta}; stats_delta={stats_delta}; new_achievements={new_achievements}
Return JSON: {{"facts": [{{"text": "...", "category": "spatial_resource|crafting_rule|goal_state|failure_lesson", "scope": "episodic|semantic"}}]}}"""

CRUD_PROMPT = """## PROMPT_KIND: mem0_crud
Decide the memory operations for the candidate fact against the most similar existing memories.
CANDIDATE: {candidate}
CATEGORY: {category}
SCOPE: {scope}
EXISTING:
{existing}
Allowed operations: ADD (new fact), UPDATE (target_id, merged_text), DELETE (target_id, stale/conflicting), NOOP (duplicate).
Return JSON: {{"operations": [{{"op": "ADD|UPDATE|DELETE|NOOP", "target_id": "...", "merged_text": "...", "text": "..."}}]}}"""


def _parse_category(value: Any, fallback: MemoryCategory) -> MemoryCategory:
    try:
        return MemoryCategory(str(value))
    except Exception:
        return fallback


def _parse_scope(value: Any, fallback: MemoryScope) -> MemoryScope:
    try:
        return MemoryScope(str(value))
    except Exception:
        return fallback


class Mem0Backend(MemoryBackend):
    backend_name = 'mem0'

    def __init__(self, config, llm_client, embedder):
        super().__init__(config, llm_client, embedder)
        self.items: List[MemoryItem] = []

    # ----------------------------------------------------------------- writing
    def _extract_facts(self, feedback: StepFeedback) -> List[Dict[str, Any]]:
        fallback_category = event_category(feedback)
        fallback_scope = event_scope(fallback_category)
        fallback = [{
            'text': feedback.verified_event_summary,
            'category': fallback_category.value,
            'scope': fallback_scope.value,
        }]
        if self.llm is None:
            return fallback
        prompt = EXTRACT_PROMPT.format(
            summary=feedback.verified_event_summary,
            action=feedback.decision.action_name,
            effective=feedback.action_effective,
            inventory_delta=feedback.inventory_delta,
            stats_delta=feedback.stats_delta,
            new_achievements=feedback.new_achievements,
        )
        try:
            response = self.llm.chat_text(
                prompt, system='You extract structured memory facts. Reply with JSON only.',
                max_tokens=512, temperature=0.0,
            )
        except Exception:
            return fallback
        payload = extract_json_object(response)
        if not payload or not isinstance(payload.get('facts'), list):
            return fallback
        facts = []
        for entry in payload['facts'][:3]:
            if not isinstance(entry, dict):
                continue
            text = str(entry.get('text', '') or '').strip()
            if not text:
                continue
            facts.append({
                'text': text,
                'category': _parse_category(entry.get('category'), fallback_category).value,
                'scope': _parse_scope(entry.get('scope'), fallback_scope).value,
            })
        return facts or fallback

    def _search_similar(self, candidate: MemoryItem, top_n: int = 5) -> List[MemoryItem]:
        active = [it for it in self.items if not it.superseded]
        if not active:
            return []
        query_vec = self._embed([candidate.content])[0]
        matrix = self._embed([it.content for it in active])
        scores = self.embedder.cosine_scores(query_vec, matrix)
        order = np.argsort(-scores)[:top_n]
        return [active[int(i)] for i in order]

    def _crud_operations(
        self, candidate: MemoryItem, similar: List[MemoryItem]
    ) -> Optional[List[Dict[str, Any]]]:
        if self.llm is None:
            return None
        existing = '\n'.join(
            f'- {it.memory_id} | {it.content}' for it in similar
        ) or '- (empty)'
        prompt = CRUD_PROMPT.format(
            candidate=candidate.content,
            category=candidate.category.value,
            scope=candidate.scope.value,
            existing=existing,
        )
        try:
            response = self.llm.chat_text(
                prompt, system='You update a memory store. Reply with JSON only.',
                max_tokens=512, temperature=0.0,
            )
        except Exception:
            return None
        payload = extract_json_object(response)
        if not payload or not isinstance(payload.get('operations'), list):
            return None
        return [op for op in payload['operations'] if isinstance(op, dict)]

    def _apply_operations(
        self, candidate: MemoryItem, operations: List[Dict[str, Any]], stats: Dict[str, int]
    ) -> None:
        by_id = {it.memory_id: it for it in self.items}
        for op in operations:
            name = str(op.get('op', '')).strip().upper()
            target_id = str(op.get('target_id') or '')
            target = by_id.get(target_id)
            if name == 'ADD':
                text = str(op.get('text') or candidate.content).strip() or candidate.content
                category = _parse_category(op.get('category'), candidate.category)
                scope = _parse_scope(op.get('scope'), candidate.scope)
                new_item = MemoryItem(
                    memory_id=self._new_id('mem0'),
                    content=text,
                    category=category,
                    scope=scope,
                    episode_id=candidate.episode_id,
                    step_id=candidate.step_id,
                    importance=candidate.importance,
                    confidence=candidate.confidence,
                    metadata=dict(candidate.metadata),
                )
                status = self._standard_ingest(self.items, new_item)
                if status == 'duplicate':
                    stats['deduped'] += 1
                else:
                    stats['added'] += 1
            elif name == 'UPDATE' and target is not None:
                merged = str(op.get('merged_text') or op.get('text') or target.content).strip()
                target.content = merged or target.content
                target.step_id = candidate.step_id
                target.episode_id = candidate.episode_id
                target.importance = max(target.importance, candidate.importance)
                target.metadata['last_updated_step'] = candidate.step_id
                stats['updated'] += 1
            elif name == 'DELETE' and target is not None:
                target.superseded = True
                stats['deleted'] += 1
            elif name == 'NOOP':
                if target is not None:
                    target.step_id = candidate.step_id
                    target.access_count += 1
                stats['noop'] += 1
            else:
                status = self._standard_ingest(self.items, candidate)
                if status == 'duplicate':
                    stats['deduped'] += 1
                else:
                    stats['added'] += 1

    def write_and_maintain(self, feedback: StepFeedback) -> Dict[str, Any]:
        triggered = self._process_feedback(feedback)
        stats = {'persisted': False, 'added': 0, 'deduped': 0, 'updated': 0,
                 'deleted': 0, 'noop': 0, 'backend': self.backend_name}
        if not triggered:
            return stats
        stats['persisted'] = True
        for fact in self._extract_facts(feedback):
            category = _parse_category(fact.get('category'), event_category(feedback))
            scope = _parse_scope(fact.get('scope'), event_scope(category))
            candidate = MemoryItem(
                memory_id=self._new_id('mem0'),
                content=str(fact['text']),
                category=category,
                scope=scope,
                episode_id=feedback.next_obs.episode_id,
                step_id=feedback.next_obs.step_id,
                importance=deterministic_importance(feedback),
                confidence=0.9,
                metadata={
                    **self._location_metadata(feedback.next_obs),
                    'clock': self._clock,
                },
            )
            if not self.enable_maintenance:
                self.items.append(candidate)
                stats['added'] += 1
                continue
            similar = self._search_similar(candidate)
            operations = self._crud_operations(candidate, similar)
            if operations is None:
                status = self._standard_ingest(self.items, candidate)
                if status == 'duplicate':
                    stats['deduped'] += 1
                else:
                    stats['added'] += 1
            else:
                self._apply_operations(candidate, operations, stats)
        if self.enable_maintenance:
            self._prune_store(self.items)
        return stats

    # ----------------------------------------------------------------- recall
    def recall(self, obs: StepObservation, current_subgoal: str, top_k: int = 6) -> RecallResult:
        start = time.perf_counter()
        if not self.enable_recall:
            return self._empty_recall(latency_ms=(time.perf_counter() - start) * 1000.0,
                                      debug={'recall_disabled': True})
        query = self.build_query(obs, current_subgoal)
        active = [it for it in self.items if not it.superseded]
        selected: List[MemoryItem] = []
        debug: Dict[str, Any] = {'query': query}
        if active:
            query_vec = self._embed([query])[0]
            matrix = self._embed([it.content for it in active])
            scores = self.embedder.cosine_scores(query_vec, matrix)
            # hybrid: vector similarity with a tiny importance tie-breaker
            combined = scores + 0.001 * np.array([it.importance for it in active], dtype=np.float32)
            order = np.argsort(-combined)[: max(1, int(top_k or self.top_k))]
            selected = [active[int(i)] for i in order]
            debug['scores'] = [round(float(combined[int(i)]), 4) for i in order]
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
