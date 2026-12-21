"""HippoRAG route: lightweight knowledge graph + Personalized PageRank retrieval."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from ..core.schemas import (
    MemoryCategory,
    MemoryItem,
    MemoryScope,
    RecallResult,
    StepFeedback,
    StepObservation,
)
from ..core.verifier import (
    MOVE_DIRECTIONS,
    deterministic_importance,
    event_category,
    event_scope,
)
from ..vlm.client import extract_json_object
from .base import MemoryBackend

MAKE_REQUIREMENTS = {
    'wood_pickaxe': {'consumes': ['wood'], 'stations': ['table']},
    'stone_pickaxe': {'consumes': ['wood', 'stone'], 'stations': ['table']},
    'iron_pickaxe': {'consumes': ['wood', 'coal', 'iron'], 'stations': ['table', 'furnace']},
    'wood_sword': {'consumes': ['wood'], 'stations': ['table']},
    'stone_sword': {'consumes': ['wood', 'stone'], 'stations': ['table']},
    'iron_sword': {'consumes': ['wood', 'coal', 'iron'], 'stations': ['table', 'furnace']},
}

TRIPLE_PROMPT = """## PROMPT_KIND: hipporag_triples
Extract simple entity-relation triples from this verified Crafter event.
Only use relations such as REQUIRES, UNLOCKS, LOCATED_AT, CAUSES_DAMAGE, BLOCKED_AT.
VERIFIED_EVENT: {summary}
Action: {action}
Inventory delta: {inventory_delta}; Stats delta: {stats_delta}; New achievements: {new_achievements}
Return JSON: {{"triples": [{{"subject": "...", "relation": "...", "object": "...", "category": "spatial_resource|crafting_rule|goal_state|failure_lesson", "scope": "episodic|semantic"}}]}}"""

_TOKEN_RE = re.compile(r'[a-z0-9_]+')


class HippoRagBackend(MemoryBackend):
    backend_name = 'hipporag'

    def __init__(self, config, llm_client, embedder):
        super().__init__(config, llm_client, embedder)
        self.graph = nx.DiGraph()
        self.node_to_memories: Dict[str, List[str]] = {}
        self.triple_items: Dict[Tuple[str, str, str], str] = {}
        self.items: List[MemoryItem] = []

    # ------------------------------------------------------------- graph utils
    @staticmethod
    def _region(pos) -> str:
        return f'region_{int(pos[0])}_{int(pos[1])}'

    def _link(self, node: str, memory_id: str) -> None:
        bucket = self.node_to_memories.setdefault(node, [])
        if memory_id not in bucket:
            bucket.append(memory_id)

    def _add_edge(self, subject: str, relation: str, obj: str, scope: MemoryScope) -> None:
        if self.graph.has_edge(subject, obj):
            data = self.graph[subject][obj]
            data['weight'] = float(data.get('weight', 1.0)) + 1.0
            if scope == MemoryScope.SEMANTIC or str(data.get('scope')) == 'semantic':
                data['scope'] = MemoryScope.SEMANTIC.value
        else:
            self.graph.add_edge(subject, obj, relation=relation,
                                weight=1.0, scope=scope.value)

    # ------------------------------------------------------ deterministic rules
    def _rule_triples(self, feedback: StepFeedback) -> List[Dict[str, Any]]:
        triples: List[Dict[str, Any]] = []
        action = feedback.decision.action_name
        if self.coordinate_free:
            perception = feedback.prev_perception
            cue = getattr(perception, "facing_tile", None) or getattr(perception, "view_context", "unknown")
            outcome = 'effective' if feedback.action_effective else 'ineffective'
            relations = [(action, f'OBSERVED_{outcome.upper()}_FACING', cue)]
            relations.extend((action, 'OBSERVED_GAIN', k) for k, v in feedback.inventory_delta.items() if v > 0)
            relations.extend((action, 'OBSERVED_UNLOCK', name) for name in feedback.new_achievements)
            return [{'subject': subject, 'relation': relation, 'object': obj,
                     'category': event_category(feedback).value, 'scope': 'episodic'}
                    for subject, relation, obj in relations]
        region = self._region(feedback.next_obs.player_pos)
        prev_region = self._region(feedback.prev_obs.player_pos)
        if action.startswith('make_'):
            item = action[len('make_'):]
            if feedback.action_effective:
                req = MAKE_REQUIREMENTS.get(item, {'consumes': [], 'stations': []})
                consumed = [k for k, v in feedback.inventory_delta.items() if v < 0]
                for source in req['consumes'] + consumed:
                    triples.append({'subject': item, 'relation': 'REQUIRES', 'object': source,
                                    'category': MemoryCategory.CRAFTING_RULE.value,
                                    'scope': MemoryScope.SEMANTIC.value})
                for station in req['stations']:
                    triples.append({'subject': item, 'relation': 'REQUIRES', 'object': station,
                                    'category': MemoryCategory.CRAFTING_RULE.value,
                                    'scope': MemoryScope.SEMANTIC.value})
            else:
                triples.append({'subject': item, 'relation': 'BLOCKED_AT', 'object': region,
                                'category': MemoryCategory.FAILURE_LESSON.value,
                                'scope': MemoryScope.EPISODIC.value})
        elif action.startswith('place_') and feedback.action_effective:
            thing = action[len('place_'):]
            triples.append({'subject': thing, 'relation': 'LOCATED_AT', 'object': region,
                            'category': MemoryCategory.SPATIAL_RESOURCE.value,
                            'scope': MemoryScope.EPISODIC.value})
        elif action == 'do' and feedback.action_effective:
            for item, delta in feedback.inventory_delta.items():
                if delta > 0:
                    triples.append({'subject': item, 'relation': 'LOCATED_AT', 'object': region,
                                    'category': MemoryCategory.SPATIAL_RESOURCE.value,
                                    'scope': MemoryScope.EPISODIC.value})
            for achievement in feedback.new_achievements:
                if achievement.startswith('collect_'):
                    item = achievement[len('collect_'):]
                    triples.append({'subject': item, 'relation': 'UNLOCKS',
                                    'object': achievement,
                                    'category': MemoryCategory.CRAFTING_RULE.value,
                                    'scope': MemoryScope.SEMANTIC.value})
        if feedback.stats_delta.get('health', 0) < 0:
            source = 'move' if action.startswith('move_') else action
            triples.append({'subject': source, 'relation': 'CAUSES_DAMAGE',
                            'object': 'health',
                            'category': MemoryCategory.FAILURE_LESSON.value,
                            'scope': MemoryScope.SEMANTIC.value})
        if not feedback.action_effective and action.startswith('move_'):
            direction = MOVE_DIRECTIONS[action]
            triples.append({'subject': f'move_{direction}', 'relation': 'BLOCKED_AT',
                            'object': prev_region,
                            'category': MemoryCategory.FAILURE_LESSON.value,
                            'scope': MemoryScope.EPISODIC.value})
        if not feedback.action_effective and action == 'do':
            triples.append({'subject': 'do', 'relation': 'BLOCKED_AT', 'object': prev_region,
                            'category': MemoryCategory.FAILURE_LESSON.value,
                            'scope': MemoryScope.EPISODIC.value})
        return triples

    def _llm_triples(self, feedback: StepFeedback) -> List[Dict[str, Any]]:
        if self.llm is None:
            return []
        summary = feedback.verified_event_summary
        if self.coordinate_free:
            facing = getattr(feedback.prev_perception, "facing_tile", None)
            if facing:
                summary += f"; facing {facing}"
        prompt = TRIPLE_PROMPT.format(
            summary=summary,
            action=feedback.decision.action_name,
            inventory_delta=feedback.inventory_delta,
            stats_delta=feedback.stats_delta,
            new_achievements=feedback.new_achievements,
        )
        try:
            response = self.llm.chat_text(
                prompt, system='You extract knowledge graph triples. Reply with JSON only.',
                max_tokens=512, temperature=0.0,
            )
        except Exception:
            return []
        payload = extract_json_object(response)
        if not payload or not isinstance(payload.get('triples'), list):
            return []
        triples = []
        for entry in payload['triples'][:6]:
            if not isinstance(entry, dict):
                continue
            subject = str(entry.get('subject', '') or '').strip()
            relation = str(entry.get('relation', '') or '').strip()
            obj = str(entry.get('object', '') or '').strip()
            if not subject or not relation or not obj:
                continue
            try:
                category = MemoryCategory(str(entry.get('category', 'crafting_rule')))
            except Exception:
                category = MemoryCategory.CRAFTING_RULE
            try:
                scope = MemoryScope(str(entry.get('scope', 'semantic')))
            except Exception:
                scope = MemoryScope.SEMANTIC
            triples.append({'subject': subject, 'relation': relation, 'object': obj,
                            'category': category.value, 'scope': scope.value})
        return triples

    # ---------------------------------------------------------------- writing
    def _ingest_triples(self, triples: List[Dict[str, Any]], feedback: StepFeedback) -> List[str]:
        nodes: List[str] = []
        for triple in triples:
            subject = str(triple['subject'])
            relation = str(triple['relation'])
            obj = str(triple['object'])
            category = MemoryCategory(str(triple.get('category', 'crafting_rule')))
            scope = MemoryScope(str(triple.get('scope', 'semantic')))
            self._add_edge(subject, relation, obj, scope)
            key = (subject, relation, obj)
            if key not in self.triple_items:
                rule_item = MemoryItem(
                    memory_id=self._new_id('hip'),
                    content=f'{subject} {relation} {obj}',
                    category=category,
                    scope=scope,
                    episode_id=feedback.next_obs.episode_id,
                    step_id=feedback.next_obs.step_id,
                    importance=7.0 if relation == 'REQUIRES' else 6.0,
                    confidence=1.0,
                    metadata={'triple': [subject, relation, obj], 'clock': self._clock},
                )
                self.items.append(rule_item)
                self.triple_items[key] = rule_item.memory_id
                for node in (subject, obj):
                    self._link(node, rule_item.memory_id)
            else:
                rule_id = self.triple_items[key]
                for rule_item in self.items:
                    if rule_item.memory_id == rule_id:
                        rule_item.step_id = feedback.next_obs.step_id
                        rule_item.episode_id = feedback.next_obs.episode_id
                        break
            nodes.extend([subject, obj])
        return nodes

    def write_and_maintain(self, feedback: StepFeedback) -> Dict[str, Any]:
        triggered = self._process_feedback(feedback)
        stats: Dict[str, Any] = {'persisted': False, 'triples': 0, 'added': 0,
                                 'edges': self.graph.number_of_edges(),
                                 'backend': self.backend_name}
        if not triggered:
            return stats
        stats['persisted'] = True
        if self.coordinate_free:
            triples = self._llm_triples(feedback) or self._rule_triples(feedback)
        else:
            triples = self._rule_triples(feedback) or self._llm_triples(feedback)
        nodes = self._ingest_triples(triples, feedback) if triples else []
        stats['triples'] = len(triples)
        category = event_category(feedback)
        raw = MemoryItem(
            memory_id=self._new_id('hip'),
            content=feedback.verified_event_summary,
            category=category,
            scope=event_scope(category),
            episode_id=feedback.next_obs.episode_id,
            step_id=feedback.next_obs.step_id,
            importance=deterministic_importance(feedback),
            confidence=1.0,
            metadata={**self._location_metadata(feedback.next_obs), 'clock': self._clock},
        )
        status = self._standard_ingest(self.items, raw)
        if status != 'duplicate':
            stats['added'] += 1
            for node in dict.fromkeys(nodes):
                self._link(node, raw.memory_id)
        stats['edges'] = self.graph.number_of_edges()
        return stats

    # ----------------------------------------------------------------- recall
    def _seed_nodes(self, obs: StepObservation, subgoal: str) -> List[str]:
        seeds: List[str] = []
        for item, count in obs.inventory.items():
            if int(count or 0) > 0:
                seeds.append(str(item))
        tokens = _TOKEN_RE.findall((subgoal or '').lower())
        seeds.extend(tokens)
        if not self.coordinate_free:
            seeds.append(self._region(obs.player_pos))
        ordered = []
        for seed in seeds:
            if seed in self.graph.nodes and seed not in ordered:
                ordered.append(seed)
        return ordered

    def _vector_fallback(self, query: str, active: List[MemoryItem], k: int) -> List[MemoryItem]:
        if not active:
            return []
        query_vec = self._embed([query])[0]
        matrix = self._embed([it.content for it in active])
        scores = self.embedder.cosine_scores(query_vec, matrix)
        order = np.argsort(-scores)[:k]
        return [active[int(i)] for i in order]

    def recall(self, obs: StepObservation, current_subgoal: str, top_k: int = 6) -> RecallResult:
        start = time.perf_counter()
        if not self.enable_recall:
            return self._empty_recall(latency_ms=(time.perf_counter() - start) * 1000.0,
                                      debug={'recall_disabled': True})
        query = self.build_query(obs, current_subgoal)
        k = max(1, int(top_k or self.top_k))
        active = [it for it in self.items if not it.superseded]
        by_id = {it.memory_id: it for it in active}
        debug: Dict[str, Any] = {'query': query}
        seeds = self._seed_nodes(obs, current_subgoal)
        debug['seeds'] = seeds
        selected: List[MemoryItem] = []
        if seeds and self.graph.number_of_nodes() > 0:
            personalization = {node: 1.0 / len(seeds) for node in seeds}
            undirected = self.graph.to_undirected()
            ranks = nx.pagerank(undirected, alpha=0.85, personalization=personalization,
                                weight='weight', max_iter=200)
            ranked_nodes = sorted(ranks.items(), key=lambda kv: kv[1], reverse=True)
            debug['ppr_top'] = [(node, round(float(score), 4))
                                for node, score in ranked_nodes[:10]]
            seen = set()
            for node, _score in ranked_nodes:
                for memory_id in self.node_to_memories.get(node, []):
                    if memory_id in seen or memory_id not in by_id:
                        continue
                    seen.add(memory_id)
                    selected.append(by_id[memory_id])
                    if len(selected) >= k:
                        break
                if len(selected) >= k:
                    break
            chains = []
            for node, _score in ranked_nodes[:6]:
                for neighbor in list(undirected.neighbors(node))[:4]:
                    data = self.graph.get_edge_data(node, neighbor) or \
                        self.graph.get_edge_data(neighbor, node) or {}
                    chains.append(f'{node} -{data.get("relation", "REL")}-> {neighbor}')
            debug['ppr_chains'] = chains[:12]
        if not selected:
            selected = self._vector_fallback(query, active, k)
            debug['fallback'] = 'vector'
        latency = (time.perf_counter() - start) * 1000.0
        return self._recall_result(selected, obs, debug_info=debug, latency_ms=latency)

    def on_episode_end(self, episode_id: int, trajectory: List[StepFeedback],
                       final_metrics: Dict[str, Any]) -> None:
        return None

    def reset(self, clear_semantic: bool = False) -> None:
        if clear_semantic:
            self.items = []
            self.node_to_memories = {}
            self.triple_items = {}
            self.graph = nx.DiGraph()
        else:
            self.items = [it for it in self.items if it.scope != MemoryScope.EPISODIC]
            live_ids = {it.memory_id for it in self.items if not it.superseded}
            for u, v, data in list(self.graph.edges(data=True)):
                if str(data.get('scope')) == MemoryScope.EPISODIC.value:
                    self.graph.remove_edge(u, v)
            self.graph.remove_nodes_from([node for node, degree in list(self.graph.degree())
                                          if degree == 0])
            self.node_to_memories = {
                node: [mid for mid in mids if mid in live_ids]
                for node, mids in self.node_to_memories.items() if node in self.graph.nodes
            }
            self.node_to_memories = {k: v for k, v in self.node_to_memories.items() if v}
            prior_triples = {}
            for key, memory_id in self.triple_items.items():
                if memory_id in live_ids:
                    prior_triples[key] = memory_id
            self.triple_items = prior_triples
        self.recent_history.clear()
        self._ineffective_streak = 0

    # ------------------------------------------------------------ persistence
    def _all_items(self) -> List[MemoryItem]:
        return self.items

    def _restore_items(self, items: List[MemoryItem]) -> None:
        self.items = list(items)

    def _extra_state(self) -> Dict[str, Any]:
        return {
            'nodes': list(self.graph.nodes()),
            'edges': [
                {'u': u, 'v': v, 'relation': data.get('relation'),
                 'weight': float(data.get('weight', 1.0)), 'scope': data.get('scope')}
                for u, v, data in self.graph.edges(data=True)
            ],
            'node_to_memories': self.node_to_memories,
            'triple_items': [[list(key), value] for key, value in self.triple_items.items()],
        }

    def _load_extra(self, extra: Dict[str, Any]) -> None:
        self.graph = nx.DiGraph()
        for edge in extra.get('edges', []):
            scope = str(edge.get('scope', 'semantic'))
            self.graph.add_edge(
                edge['u'], edge['v'],
                relation=edge.get('relation'),
                weight=float(edge.get('weight', 1.0)),
                scope=scope,
            )
        for node in extra.get('nodes', []):
            if node not in self.graph:
                self.graph.add_node(node)
        self.node_to_memories = {
            str(node): list(mids)
            for node, mids in (extra.get('node_to_memories') or {}).items()
        }
        self.triple_items = {
            tuple(key): value for key, value in (extra.get('triple_items') or [])
        }
