"""Reflexion route: failure-driven verbal reflections across episodes."""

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

REFLEXION_PROMPT = """## PROMPT_KIND: reflexion
MODE: {mode}
{payload}
Generate concise actionable Crafter reflection rules. Each rule is Avoid or Strategy.
Return JSON: {{"rules": [{{"type": "Avoid|Strategy", "text": "..."}}]}}"""


class ReflexionBackend(MemoryBackend):
    backend_name = 'reflexion'

    def __init__(self, config, llm_client, embedder):
        super().__init__(config, llm_client, embedder)
        self.max_rules = int(self.config.get('reflexion_max_rules',
                                             self.config.get('max_reflections', 15)) or 15)
        self.ineffective_trigger = int(self.config.get('reflexion_ineffective_trigger', 5) or 5)
        self.reflections: List[MemoryItem] = []
        self.items: List[MemoryItem] = []

    # ------------------------------------------------------------- reflection
    def _parse_rules(self, response: str) -> List[Dict[str, str]]:
        payload = extract_json_object(response)
        rules: List[Dict[str, str]] = []
        if payload and isinstance(payload.get('rules'), list):
            for entry in payload['rules']:
                if isinstance(entry, dict):
                    rule_type = str(entry.get('type', 'Strategy') or 'Strategy').strip()
                    text = str(entry.get('text', '') or '').strip()
                else:
                    rule_type, text = 'Strategy', str(entry).strip()
                if text:
                    rules.append({'type': rule_type, 'text': text})
        return rules

    def _generate_rules(self, mode: str, payload: str, fallback: List[Dict[str, str]]) -> List[Dict[str, str]]:
        if self.llm is not None:
            prompt = REFLEXION_PROMPT.format(mode=mode, payload=payload)
            if self.coordinate_free:
                prompt = prompt.replace(
                    'Generate concise actionable Crafter reflection rules. Each rule is Avoid or Strategy.',
                    'Describe retrospective failure patterns supported by the supplied receipts. '
                    'Use declarative observations, no strategy instructions or guessed prerequisites.',
                )
            try:
                response = self.llm.chat_text(
                    prompt, system='You write concise post-episode reflections. JSON only.',
                    max_tokens=512, temperature=0.0,
                )
                rules = self._parse_rules(str(response or ''))
                if rules:
                    return rules
            except Exception:
                pass
        if self.coordinate_free:
            events = [line.lstrip('- ').strip() for line in payload.splitlines() if line.startswith('- ')]
            return [{'type': 'Avoid', 'text': event} for event in events[-2:] if event]
        return list(fallback)

    def _make_reflection_item(self, rule_type: str, text: str) -> MemoryItem:
        kind = 'AVOID' if rule_type.strip().lower().startswith('avoid') else 'STRATEGY'
        content = text if self.coordinate_free else f'{kind}: {text}'
        return MemoryItem(
            memory_id=self._new_id('refl'),
            content=content,
            category=MemoryCategory.FAILURE_LESSON,
            scope=MemoryScope.SEMANTIC,
            episode_id=self.current_episode,
            step_id=self.current_step,
            importance=9.0,
            confidence=0.85,
            metadata={'kind': 'reflection', 'type': kind, 'clock': self._clock},
        )

    def _is_duplicate_reflection(self, content: str) -> bool:
        if not self.reflections:
            return False
        if any(r.content == content for r in self.reflections):
            return True
        try:
            vectors = self._embed([content] + [r.content for r in self.reflections])
            for idx in range(1, len(vectors)):
                if self.embedder.cosine(vectors[0], vectors[idx]) > 0.92:
                    return True
        except Exception:
            pass
        return False

    def _add_reflection(self, rule_type: str, text: str) -> bool:
        item = self._make_reflection_item(rule_type, text)
        if self._is_duplicate_reflection(item.content):
            return False
        self.reflections.append(item)
        self._enforce_rule_cap()
        return True

    def _enforce_rule_cap(self) -> None:
        if len(self.reflections) <= self.max_rules:
            return
        listing = '\n'.join(f'- {r.content}' for r in self.reflections)
        merged = self._generate_rules(
            'merge',
            f'Merge and refine these reflections into at most {self.max_rules} concise rules:\n{listing}',
            fallback=[],
        )
        if merged:
            rebuilt: List[MemoryItem] = []
            seen = set()
            for rule in merged[: self.max_rules]:
                item = self._make_reflection_item(rule['type'], rule['text'])
                if item.content in seen:
                    continue
                seen.add(item.content)
                rebuilt.append(item)
            if rebuilt:
                self.reflections = rebuilt
                return
        self.reflections = self.reflections[-self.max_rules:]

    # ---------------------------------------------------------------- writing
    def write_and_maintain(self, feedback: StepFeedback) -> Dict[str, Any]:
        triggered = self._process_feedback(feedback)
        stats: Dict[str, Any] = {
            'persisted': False, 'added': 0, 'reflections_added': 0,
            'backend': self.backend_name,
        }
        if triggered:
            stats['persisted'] = True
            action = feedback.decision.action_name
            category = event_category(feedback)
            if not feedback.action_effective or feedback.stats_delta.get('health', 0) < 0:
                category = MemoryCategory.FAILURE_LESSON
            item = MemoryItem(
                memory_id=self._new_id('refl_evt'),
                content=feedback.verified_event_summary,
                category=category,
                scope=event_scope(category),
                episode_id=feedback.next_obs.episode_id,
                step_id=feedback.next_obs.step_id,
                importance=deterministic_importance(feedback),
                confidence=1.0,
                metadata={**self._location_metadata(feedback.next_obs), 'clock': self._clock,
                          'action': action},
            )
            status = self._standard_ingest(self.items, item)
            if status == 'duplicate':
                stats['deduped'] = 1
            else:
                stats['added'] += 1
        if (self._ineffective_streak >= self.ineffective_trigger
                and self._ineffective_streak % self.ineffective_trigger == 0):
            recent = '\n'.join(f'- {line}' for line in self.recent_history)
            last_action = feedback.decision.action_name
            rules = self._generate_rules(
                'online',
                f'Online micro-reflection after {self._ineffective_streak} consecutive ineffective steps.\n'
                f'Recent events:\n{recent}',
                fallback=[{'type': 'Avoid',
                           'text': f'Avoid repeating {last_action} after it repeatedly has no effect.'}],
            )
            for rule in rules[:2]:
                if self._add_reflection(rule['type'], rule['text']):
                    stats['reflections_added'] += 1
        return stats

    # ------------------------------------------------------------------ recall
    def recall(self, obs: StepObservation, current_subgoal: str, top_k: int = 6) -> RecallResult:
        start = time.perf_counter()
        if not self.enable_recall:
            return self._empty_recall(latency_ms=(time.perf_counter() - start) * 1000.0,
                                      debug={'recall_disabled': True})
        query = self.build_query(obs, current_subgoal)
        k = max(1, int(top_k or self.top_k))
        selected: List[MemoryItem] = list(self.reflections)
        active_events = [it for it in self.items if not it.superseded]
        debug: Dict[str, Any] = {'query': query, 'reflections': len(self.reflections)}
        if active_events:
            query_vec = self._embed([query])[0]
            matrix = self._embed([it.content for it in active_events])
            scores = self.embedder.cosine_scores(query_vec, matrix)
            order = np.argsort(-scores)[:k]
            selected.extend(active_events[int(i)] for i in order)
            debug['event_scores'] = [round(float(scores[int(i)]), 4) for i in order]
        latency = (time.perf_counter() - start) * 1000.0
        return self._recall_result(selected, obs, debug_info=debug, latency_ms=latency)

    # ------------------------------------------------------------- lifecycle
    def on_episode_end(self, episode_id: int, trajectory: List[StepFeedback],
                       final_metrics: Dict[str, Any]) -> None:
        events = '\n'.join(
            f'- step {fb.next_obs.step_id} {fb.decision.action_name}: {fb.verified_event_summary}'
            for fb in trajectory[-20:]
        )
        achievements = final_metrics.get('unlocked_names') or []
        payload = (
            f'Episode {episode_id} ended: survival_steps={final_metrics.get("survival_steps")}; '
            f'achievements={achievements}; health={final_metrics.get("health")}; '
            f'invalid_actions={final_metrics.get("invalid_actions")}.\n'
            f'Trajectory summary:\n{events}'
        )
        fallback = [
            {'type': 'Avoid', 'text': 'Avoid repeating blocked moves or failed crafts without materials.'},
            {'type': 'Strategy', 'text': 'Gather wood and stone early, then place a table to craft tools.'},
            {'type': 'Strategy', 'text': 'Eat, drink and sleep before health, food, drink or energy reach zero.'},
            {'type': 'Strategy', 'text': 'Use do on adjacent resources after positioning next to them.'},
        ]
        rules = self._generate_rules('episode', payload, fallback=fallback)
        for rule in rules[:5]:
            self._add_reflection(rule['type'], rule['text'])

    def reset(self, clear_semantic: bool = False) -> None:
        if clear_semantic:
            self.reflections = []
            self.items = []
        else:
            self.items = [it for it in self.items if it.scope != MemoryScope.EPISODIC]
        self.recent_history.clear()
        self._ineffective_streak = 0

    # ------------------------------------------------------------ persistence
    def _all_items(self) -> List[MemoryItem]:
        return self.items + self.reflections

    def _restore_items(self, items: List[MemoryItem]) -> None:
        self.reflections = [it for it in items if it.metadata.get('kind') == 'reflection']
        self.items = [it for it in items if it.metadata.get('kind') != 'reflection']
