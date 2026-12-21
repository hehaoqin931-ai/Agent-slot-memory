"""MemoryBank route: hierarchical L1 events + L2 summaries with Ebbinghaus decay."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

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

SUMMARY_PROMPT = """## PROMPT_KIND: memorybank_summary
Compress these recent Crafter events into a short stage summary and survival profile.
Recent events:
{events}
Return one concise plain-text summary."""


class MemoryBankBackend(MemoryBackend):
    backend_name = 'memorybank'

    def __init__(self, config, llm_client, embedder):
        super().__init__(config, llm_client, embedder)
        self.tau = float(self.config.get('memorybank_tau', self.config.get('tau', 50.0)) or 50.0)
        self.retention_threshold = float(
            self.config.get('memorybank_retention_threshold',
                            self.config.get('min_retention', 0.15))
        )
        self.summary_every = int(self.config.get('memorybank_summary_every',
                                                 self.config.get('summary_every', 25)) or 25)
        self.items: List[MemoryItem] = []
        self.summaries: List[MemoryItem] = []

    # ------------------------------------------------------------- retention
    def _retention(self, item: MemoryItem) -> float:
        if not self.enable_maintenance:
            return 1.0
        meta = item.metadata
        strength = float(meta.get('S', 1.0) or 1.0)
        t_last = float(meta.get('t_last', self._clock) or 0.0)
        delta = max(0.0, float(self._clock) - t_last)
        return math.exp(-delta / max(strength * self.tau, 1e-6))

    def _cleanup(self) -> int:
        removed = 0
        if not self.enable_maintenance:
            return 0
        for item in self.items:
            if item.superseded:
                continue
            importance = float(item.metadata.get('I', item.importance) or item.importance)
            if self._retention(item) < self.retention_threshold and importance < 8.0:
                item.superseded = True
                removed += 1
        # hard capacity guard
        active = [it for it in self.items if not it.superseded]
        if len(active) > self.max_items:
            active.sort(key=lambda it: (float(it.metadata.get('I', 0)) * self._retention(it)))
            for victim in active[: len(active) - self.max_items]:
                victim.superseded = True
                removed += 1
        return removed

    # --------------------------------------------------------------- summaries
    def _make_summary(self, prefix: str, seed_text: str) -> MemoryItem:
        text = ''
        if self.llm is not None:
            prompt = SUMMARY_PROMPT.format(events=seed_text)
            try:
                response = self.llm.chat_text(
                    prompt, system='You summarize Crafter gameplay memory. Plain text only.',
                    max_tokens=256, temperature=0.0,
                )
                text = str(response or '').strip()
            except Exception:
                text = ''
        if not text:
            text = f'Summary: {seed_text[:400]}'
        item = MemoryItem(
            memory_id=self._new_id('mb_sum'),
            content=text if text.startswith('Summary') else f'Summary: {text}',
            category=category_goal(),
            scope=MemoryScope.EPISODIC,
            episode_id=self.current_episode,
            step_id=self.current_step,
            importance=6.0,
            confidence=0.9,
            metadata={'layer': 'L2', 'I': 6.0, 'S': 1.0, 't_last': self._clock,
                      'tag': prefix},
        )
        self.summaries.append(item)
        return item

    def _on_summary_tick(self, feedback: StepFeedback) -> Optional[MemoryItem]:
        step_id = int(feedback.next_obs.step_id)
        if step_id <= 0 or self.summary_every <= 0 or step_id % self.summary_every != 0:
            return None
        return self._make_summary(f'step_{step_id}', '\n'.join(f'- {line}' for line in self.recent_history))

    # ----------------------------------------------------------------- writing
    def write_and_maintain(self, feedback: StepFeedback) -> Dict[str, Any]:
        triggered = self._process_feedback(feedback)
        stats: Dict[str, Any] = {
            'persisted': False, 'added': 0, 'expired': 0, 'summaries': 0,
            'backend': self.backend_name,
        }
        if triggered:
            stats['persisted'] = True
            importance = deterministic_importance(feedback)
            category = event_category(feedback)
            scope = event_scope(category)
            item = MemoryItem(
                memory_id=self._new_id('mb'),
                content=feedback.verified_event_summary,
                category=category,
                scope=scope,
                episode_id=feedback.next_obs.episode_id,
                step_id=feedback.next_obs.step_id,
                importance=importance,
                confidence=1.0,
                metadata={'layer': 'L1', 'I': importance, 'S': 1.0,
                          't_last': self._clock,
                          **self._location_metadata(feedback.next_obs)},
            )
            self.items.append(item)
            stats['added'] += 1
        summary = self._on_summary_tick(feedback)
        if summary is not None:
            stats['summaries'] += 1
        stats['expired'] = self._cleanup()
        return stats

    # ------------------------------------------------------------------ recall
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
            sims = self.embedder.cosine_scores(query_vec, matrix)
            scored = []
            for item, sim in zip(active, sims):
                importance = float(item.metadata.get('I', item.importance) or item.importance)
                retention = self._retention(item)
                score = 0.5 * float(sim) + 0.3 * (importance / 10.0) + 0.2 * retention
                scored.append((score, item))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            k = max(1, int(top_k or self.top_k))
            selected = [item for _score, item in scored[:k]]
            debug['scores'] = [round(float(score), 4) for score, _ in scored[:k]]
        live_summaries = [s for s in self.summaries if not s.superseded]
        if live_summaries:
            latest = live_summaries[-1]
            if all(it.memory_id != latest.memory_id for it in selected):
                selected = [latest] + selected[:-1] if len(selected) >= max(1, int(top_k or self.top_k)) else [latest] + selected
            debug['latest_summary_id'] = latest.memory_id
        latency = (time.perf_counter() - start) * 1000.0
        return self._recall_result(selected, obs, debug_info=debug, latency_ms=latency)

    def _on_recall_hits(self, kept: List[MemoryItem], obs: StepObservation) -> None:
        for item in kept:
            item.access_count += 1
            item.last_accessed_step = int(obs.step_id)
            if item in self.summaries:
                continue
            item.metadata['S'] = float(item.metadata.get('S', 1.0) or 1.0) + 1.0
            item.metadata['t_last'] = self._clock

    # ------------------------------------------------------------- lifecycle
    def on_episode_end(self, episode_id: int, trajectory: List[StepFeedback],
                       final_metrics: Dict[str, Any]) -> None:
        achievements = final_metrics.get('unlocked_names') or []
        events = '\n'.join(
            f'- step {fb.next_obs.step_id} {fb.decision.action_name}: {fb.verified_event_summary}'
            for fb in trajectory[-12:]
        )
        seed = (
            f'Episode {episode_id} ended after {final_metrics.get("survival_steps")} steps; '
            f'achievements={achievements}; score={final_metrics.get("crafter_score")}.\n{events}'
        )
        profile_text = ''
        if self.llm is not None:
            prompt = SUMMARY_PROMPT.format(events=seed)
            try:
                profile_text = str(self.llm.chat_text(
                    prompt, system='You summarize Crafter gameplay memory. Plain text only.',
                    max_tokens=256, temperature=0.0,
                ) or '').strip()
            except Exception:
                profile_text = ''
        if not profile_text:
            profile_text = f'Episode {episode_id} profile: steps={final_metrics.get("survival_steps")}; achievements={achievements}'
        profile = MemoryItem(
            memory_id=self._new_id('mb_profile'),
            content=f'Survival profile: {profile_text}',
            category=category_goal(),
            scope=MemoryScope.SEMANTIC,
            episode_id=episode_id,
            step_id=final_metrics.get('survival_steps') or self.current_step,
            importance=7.0,
            confidence=0.8,
            metadata={'layer': 'L2_profile', 'I': 7.0, 'S': 1.0, 't_last': self._clock},
        )
        self.items.append(profile)

    def reset(self, clear_semantic: bool = False) -> None:
        if clear_semantic:
            self.items = []
            self.summaries = []
        else:
            self.items = [it for it in self.items if it.scope != MemoryScope.EPISODIC]
            self.summaries = []
        self.recent_history.clear()
        self._ineffective_streak = 0

    def _all_items(self) -> List[MemoryItem]:
        return self.items + self.summaries

    def _restore_items(self, items: List[MemoryItem]) -> None:
        self.items = [it for it in items if it.metadata.get('layer') != 'L2']
        self.summaries = [it for it in items if it.metadata.get('layer') == 'L2']

    def _extra_state(self) -> Dict[str, Any]:
        return {'clock': self._clock}

    def _load_extra(self, extra: Dict[str, Any]) -> None:
        self._clock = int(extra.get('clock', self._clock) or self._clock)


def category_goal():
    from ..core.schemas import MemoryCategory

    return MemoryCategory.GOAL_STATE
