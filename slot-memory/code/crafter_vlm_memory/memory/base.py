"""Unified MemoryBackend interface plus shared write-filter/maintenance logic."""

from __future__ import annotations

import json
import math
import time
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..core.schemas import (
    MemoryCategory,
    MemoryItem,
    MemoryScope,
    RecallResult,
    StepFeedback,
    StepObservation,
)
from ..vlm.prompts import format_memory_block

LOW_VITAL_THRESHOLD = 3


def manhattan(a, b) -> int:
    return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))


class MemoryBackend(ABC):
    backend_name = 'base'

    def __init__(self, config: Dict[str, Any], llm_client: Any, embedder: Any):
        self.config = dict(config or {})
        self.coordinate_free = bool(self.config.get('coordinate_free', False))
        self.llm = llm_client
        self.embedder = embedder
        self.max_items = int(self.config.get('max_items', 200) or 200)
        self.max_memory_tokens = int(self.config.get('max_memory_tokens', 600) or 600)
        self.top_k = int(self.config.get('top_k', 6) or 6)
        self.enable_maintenance = bool(self.config.get('enable_maintenance', True))
        self.enable_recall = bool(self.config.get('enable_recall', True))
        self.dedup_threshold = float(self.config.get('dedup_threshold', 0.88))
        self.recent_window = int(self.config.get('recent_window', 5) or 5)
        self.include_recent_history = bool(self.config.get('include_recent_history', True))

        self.recent_history = deque(maxlen=self.recent_window)
        self._ineffective_streak = 0
        self.current_step = 0
        self.current_episode = 0
        self._clock = 0
        self._id_counter = 0

    # ------------------------------------------------------------- identifiers
    def _new_id(self, prefix: Optional[str] = None) -> str:
        self._id_counter += 1
        return f'{prefix or self.backend_name}_{self._id_counter:05d}'

    def _sync_counter(self, items: List[MemoryItem]) -> None:
        highest = self._id_counter
        for item in items:
            tail = item.memory_id.rsplit('_', 1)[-1]
            if tail.isdigit():
                highest = max(highest, int(tail))
        self._id_counter = highest

    # ----------------------------------------------------------- shared helpers
    def _embed(self, texts):
        return self.embedder.encode(texts)

    def _cos(self, a: str, b: str) -> float:
        vectors = self._embed([a, b])
        return self.embedder.cosine(vectors[0], vectors[1])

    def build_query(self, obs: StepObservation, current_subgoal: str) -> str:
        low_stats = {k: v for k, v in obs.stats.items() if int(v) <= LOW_VITAL_THRESHOLD}
        location = '' if self.coordinate_free else f'Pos:{tuple(obs.player_pos)} | '
        return (
            f'{location}Stats:{low_stats} | '
            f'Inv:{obs.inventory} | Goal:{current_subgoal}'
        )

    def _location_metadata(self, obs):
        return {} if self.coordinate_free else {'pos': list(obs.player_pos)}

    def reset_working_memory(self):
        self.recent_history.clear()
        self._ineffective_streak = 0

    def _process_feedback(self, feedback: StepFeedback) -> bool:
        """Always called each step; updates working memory and write trigger."""
        self.current_step = int(feedback.next_obs.step_id)
        self.current_episode = int(feedback.next_obs.episode_id)
        self._clock += 1
        line = f'{feedback.decision.action_name}: {feedback.verified_event_summary}'
        self.recent_history.append(line)
        if feedback.action_effective:
            self._ineffective_streak = 0
        else:
            self._ineffective_streak += 1
        return self._persist_triggered(feedback)

    def _persist_triggered(self, feedback: StepFeedback) -> bool:
        if feedback.inventory_delta or feedback.new_achievements:
            return True
        if feedback.stats_delta:
            return True
        for vital in ('health', 'food', 'drink', 'energy'):
            if int(feedback.next_obs.stats.get(vital, 9) or 0) <= LOW_VITAL_THRESHOLD:
                return True
        if self._ineffective_streak >= 3:
            return True
        if feedback.done:
            return True
        action = feedback.decision.action_name
        if action in ('place_table', 'place_furnace') and feedback.action_effective:
            return True
        return False

    def _recall_result(
        self,
        items: List[MemoryItem],
        obs: StepObservation,
        debug_info: Optional[Dict[str, Any]] = None,
        recent_lines: Optional[List[str]] = None,
        latency_ms: float = 0.0,
    ) -> RecallResult:
        start = time.perf_counter()
        debug = dict(debug_info or {})
        if not self.enable_recall:
            return RecallResult(
                items=[], formatted_prompt_block='', token_estimate=0,
                recall_latency_ms=latency_ms + (time.perf_counter() - start) * 1000.0,
                debug_info={**debug, 'recall_disabled': True},
            )
        active = [it for it in items if not it.superseded]
        lines = list(self.recent_history) if (self.include_recent_history and recent_lines is None) \
            else (recent_lines or [])
        block, kept, tokens = format_memory_block(active, lines, self.max_memory_tokens)
        if not self.coordinate_free:
            self._on_recall_hits(kept, obs)
        debug['kept_ids'] = [it.memory_id for it in kept]
        return RecallResult(
            items=kept,
            formatted_prompt_block=block,
            token_estimate=tokens,
            recall_latency_ms=latency_ms + (time.perf_counter() - start) * 1000.0,
            debug_info=debug,
        )

    def _on_recall_hits(self, kept: List[MemoryItem], obs: StepObservation) -> None:
        for item in kept:
            item.access_count += 1
            item.last_accessed_step = int(obs.step_id)

    def _empty_recall(self, latency_ms: float = 0.0, debug: Optional[Dict[str, Any]] = None) -> RecallResult:
        return RecallResult(
            items=[], formatted_prompt_block='', token_estimate=0,
            recall_latency_ms=latency_ms, debug_info=debug or {},
        )

    # -------------------------------------------------------------- maintenance
    def _standard_ingest(self, store: List[MemoryItem], candidate: MemoryItem) -> str:
        """Shared dedup / staleness override / conflict / priority ingest."""
        if not self.enable_maintenance:
            store.append(candidate)
            return 'added'
        active = [it for it in store if not it.superseded]
        if candidate.category == MemoryCategory.GOAL_STATE:
            for old in active:
                if old.category == MemoryCategory.GOAL_STATE:
                    old.superseded = True
            store.append(candidate)
            return 'added'
        for old in active:
            if old.category != candidate.category:
                continue
            if self._cos(old.content, candidate.content) > self.dedup_threshold:
                old.step_id = candidate.step_id
                old.episode_id = candidate.episode_id
                old.access_count += 1
                old.importance = max(old.importance, candidate.importance)
                old.metadata['last_updated_step'] = candidate.step_id
                return 'duplicate'
        if (candidate.category == MemoryCategory.SPATIAL_RESOURCE
                and candidate.metadata.get('pos') is not None
                and candidate.metadata.get('resource') is not None):
            for old in active:
                if old.category != candidate.category:
                    continue
                if old.metadata.get('resource') != candidate.metadata.get('resource'):
                    continue
                old_pos = old.metadata.get('pos')
                if old_pos is not None and manhattan(old_pos, candidate.metadata['pos']) <= 2:
                    old.content = candidate.content
                    old.metadata.update(candidate.metadata)
                    old.step_id = candidate.step_id
                    old.episode_id = candidate.episode_id
                    old.last_accessed_step = candidate.step_id
                    old.superseded = False
                    return 'override'
        rule_key = candidate.metadata.get('rule_key')
        if rule_key:
            for old in active:
                if (old.category == candidate.category
                        and old.metadata.get('rule_key') == rule_key
                        and old.content != candidate.content):
                    old.superseded = True
        store.append(candidate)
        self._prune_store(store, candidate.category)
        return 'added'

    def _prune_store(self, store: List[MemoryItem], category: Optional[MemoryCategory] = None) -> int:
        removed = 0
        categories = [category] if category is not None else list(MemoryCategory)
        for cat in categories:
            active = [it for it in store if not it.superseded and it.category == cat]
            excess = len(active) - self.max_items
            if excess <= 0:
                continue

            def score(item: MemoryItem) -> float:
                last = max(int(item.last_accessed_step or 0), int(item.step_id or 0))
                recency = math.exp(-max(0, self._clock - last) / 50.0)
                return float(item.importance) * recency

            protected = [it for it in active
                         if it.scope == MemoryScope.SEMANTIC and it.importance >= 8.0]
            vulnerable = [it for it in active if it not in protected]
            vulnerable.sort(key=score)
            protected.sort(key=score)
            victims = (vulnerable + protected)[:excess]
            for victim in victims:
                victim.superseded = True
                removed += 1
        return removed

    # -------------------------------------------------------------- persistence
    def _all_items(self) -> List[MemoryItem]:
        return []

    def _restore_items(self, items: List[MemoryItem]) -> None:
        raise NotImplementedError

    def _extra_state(self) -> Dict[str, Any]:
        return {}

    def _load_extra(self, extra: Dict[str, Any]) -> None:
        return None

    def save(self, path: str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            'backend': self.backend_name,
            'items': [it.model_dump(mode='json') for it in self._all_items()],
            'extra': self._extra_state(),
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    def load(self, path: str) -> None:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        items = [MemoryItem.model_validate(entry) for entry in data.get('items', [])]
        self._restore_items(items)
        self._load_extra(data.get('extra') or {})
        self._sync_counter(items)

    # ---------------------------------------------------------------- interface
    @abstractmethod
    def recall(self, obs: StepObservation, current_subgoal: str, top_k: int = 6) -> RecallResult:
        ...

    @abstractmethod
    def write_and_maintain(self, feedback: StepFeedback) -> Dict[str, Any]:
        ...

    @abstractmethod
    def on_episode_end(
        self, episode_id: int, trajectory: List[StepFeedback], final_metrics: Dict[str, Any]
    ) -> None:
        ...

    @abstractmethod
    def reset(self, clear_semantic: bool = False) -> None:
        ...


def item_to_dict(item: MemoryItem) -> Dict[str, Any]:
    return item.model_dump(mode='json')


def item_from_dict(data: Dict[str, Any]) -> MemoryItem:
    return MemoryItem.model_validate(data)
