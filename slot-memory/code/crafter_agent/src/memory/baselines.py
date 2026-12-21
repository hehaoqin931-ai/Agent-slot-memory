"""Receipt-based memory baselines with the same recall and actor contracts."""
from collections import deque
import json
from math import exp
from pathlib import Path
from time import perf_counter

import networkx as nx

from ..core.schemas import MemoryCategory, MemoryItem, MemoryScope, RecallResult
from ..core.verifier import GroundTruthVerifier
from .base import MemoryBackend, count_tokens, fit_lines, terms
from .slot_renderer import rule_text, safe_text


class Baseline(MemoryBackend):
    def __init__(self, embedder, budget=600, *, counter=count_tokens, writer=None, maintenance=True):
        self.embed = embedder
        self.budget = budget
        self.counter = counter
        self.writer = writer
        self.maintenance = maintenance
        self.verifier = GroundTruthVerifier()
        self.items = []
        self.recent = deque(maxlen=5)
        self.streak = 0
        self.writes = 0

    def reset(self, clear_semantic=False):
        self.items = [] if clear_semantic else [item for item in self.items if item.scope == MemoryScope.SEMANTIC]
        self.recent.clear()
        self.streak = 0

    def _record(self, feedback):
        self.verifier.validate(feedback)
        self.streak = 0 if feedback.action_effective else self.streak + 1
        obs = feedback.next_obs
        self.writes += 1
        scope = MemoryScope.EPISODIC if obs.stats and feedback.pos_changed else MemoryScope.SEMANTIC
        category = (MemoryCategory.FAILURE_LESSON if not feedback.action_effective else
                    MemoryCategory.CRAFTING_RULE if feedback.decision.action_name.startswith(("make_", "place_"))
                    else MemoryCategory.SPATIAL_RESOURCE if feedback.inventory_delta else MemoryCategory.GOAL_STATE)
        item = MemoryItem(memory_id=f"{obs.episode_id}:{obs.step_id}:{self.writes}",
                          content=feedback.verified_event_summary, category=category, scope=scope,
                          episode_id=obs.episode_id, step_id=obs.step_id, importance=feedback.importance,
                          metadata={"action": feedback.decision.action_name,
                                    "inventory": feedback.prev_obs.inventory, "effective": feedback.action_effective})
        self.recent.append(item)
        return item

    def write_and_maintain(self, feedback):
        self.items.append(self._record(feedback))
        return {"items": len(self.items)}

    def on_episode_end(self, episode_id, trajectory, final_metrics):
        pass

    def _eligible(self, obs):
        return [item for item in self.items if (item.episode_id, item.step_id) <= (obs.episode_id, obs.step_id)]

    def _similar(self, obs, goal, items):
        if not items:
            return []
        query = f"{goal} {obs.public_text} {obs.inventory} {obs.stats}"
        return (self.embed([item.content for item in items]) @ self.embed([query])[0]).tolist()

    def _rank(self, obs, goal, top_k):
        items = self._eligible(obs)
        scores = self._similar(obs, goal, items)
        return [item for _, item in sorted(zip(scores, items), key=lambda pair: pair[0], reverse=True)[:top_k]]

    def recall(self, obs, current_subgoal, top_k=6):
        start = perf_counter()
        ranked = self._rank(obs, current_subgoal, top_k)
        text = fit_lines([safe_text(rule_text(item)) for item in ranked], self.budget, self.counter)
        return RecallResult(items=ranked, formatted_prompt_block=text, token_estimate=self.counter(text),
                            recall_latency_ms=(perf_counter() - start) * 1000)

    def _embedding_identity(self):
        return [self.embed.name, self.embed.width] if self.embed is not None else None

    def save(self, path):
        destination = Path(path)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(json.dumps(dict(
            kind=type(self).__name__, embedding=self._embedding_identity(),
            items=[item.model_dump(mode="json") for item in self.items],
            recent=[item.model_dump(mode="json") for item in self.recent],
            streak=self.streak, writes=self.writes,
        )))
        temporary.replace(destination)

    def load(self, path):
        data = json.loads(Path(path).read_text())
        if data["kind"] != type(self).__name__ or data["embedding"] != self._embedding_identity():
            raise ValueError("Baseline or embedding configuration mismatch")
        self.items = [MemoryItem.model_validate(item) for item in data["items"]]
        self.recent = deque((MemoryItem.model_validate(item) for item in data["recent"]), maxlen=5)
        self.streak, self.writes = data["streak"], data["writes"]


class NoMemory(Baseline):
    def write_and_maintain(self, feedback):
        self.verifier.validate(feedback)
        self.streak = 0 if feedback.action_effective else self.streak + 1
        return {"items": 0}


class InContextRAG(Baseline):
    def _rank(self, obs, goal, top_k):
        recent = [item for item in reversed(self.recent)
                  if (item.episode_id, item.step_id) <= (obs.episode_id, obs.step_id)]
        ranked = super()._rank(obs, goal, top_k)
        return list({item.memory_id: item for item in [*recent, *ranked]}.values())


class Mem0Backend(Baseline):
    def write_and_maintain(self, feedback):
        item = self._record(feedback)
        if not self.maintenance:
            self.items.append(item)
            return {"items": len(self.items)}
        neighbors = self._rank(feedback.next_obs, item.content, 5)
        plan = self.writer("mem0_crud", [item.content, *(old.content for old in neighbors)]) if self.writer else None
        if isinstance(plan, dict) and plan.get("op") in {"ADD", "UPDATE", "DELETE", "NOOP"}:
            op = plan["op"]
            target = plan.get("target")
            old = neighbors[target] if type(target) is int and 0 <= target < len(neighbors) else None
            if op == "NOOP":
                return {"items": len(self.items), "operation": op}
            if old is not None and op in {"UPDATE", "DELETE"}:
                self.items.remove(old)
                if op == "DELETE":
                    return {"items": len(self.items), "operation": op}
                item.verified_count = old.verified_count + 1
            self.items.append(item)
            return {"items": len(self.items), "operation": op}
        candidates = [old for old in neighbors if old.category == item.category and old.scope == item.scope]
        for old in candidates:
            if old.metadata == item.metadata and old.content == item.content:
                item.verified_count = old.verified_count + 1
                self.items.remove(old)
                break
        self.items.append(item)
        return {"items": len(self.items)}


class MemoryBankBackend(Baseline):
    @staticmethod
    def _age(obs, item):
        now = obs.episode_id * 1000 + obs.step_id
        stamp = item.metadata.get("last_time", item.episode_id * 1000 + item.step_id)
        return max(0, now - stamp)

    def _retention(self, obs, item):
        return exp(-self._age(obs, item) / (50.0 * item.metadata.get("strength", 1.0)))

    def write_and_maintain(self, feedback):
        item = self._record(feedback)
        if feedback.new_achievements or feedback.next_obs.stats.get("health") == 0:
            item.importance = 10.0
        elif not feedback.action_effective:
            item.importance = max(item.importance, 7.0)
        elif not feedback.inventory_delta and not feedback.stats_delta:
            item.importance = 2.0
        self.items.append(item)
        if self.maintenance:
            self.items = [old for old in self.items if old.importance >= 8 or
                          self._retention(feedback.next_obs, old) >= 0.15]
            if item.step_id % 25 == 0:
                self._summarize(feedback.next_obs, self._eligible(feedback.next_obs)[-25:])
        return {"items": len(self.items)}

    def _summarize(self, obs, items):
        if not items:
            return
        content = [item.content for item in items]
        selected = self.writer("memorybank_summary", content) if self.writer else None
        if not isinstance(selected, list):
            selected = sorted(range(len(items)), key=lambda i: items[i].importance, reverse=True)[:3]
        evidence = [content[i] for i in selected if type(i) is int and 0 <= i < len(content)][:4]
        if evidence:
            self.items.append(MemoryItem(memory_id=f"summary:{obs.episode_id}:{obs.step_id}",
                content=" | ".join(evidence), importance=8, category=MemoryCategory.GOAL_STATE,
                scope=MemoryScope.SEMANTIC, episode_id=obs.episode_id, step_id=obs.step_id))

    def on_episode_end(self, episode_id, trajectory, final_metrics):
        if self.maintenance and trajectory:
            self._summarize(trajectory[-1].next_obs, [item for item in self.items
                            if item.episode_id == episode_id and not item.memory_id.startswith("summary:")])

    def _rank(self, obs, goal, top_k):
        items = self._eligible(obs)
        similarities = self._similar(obs, goal, items)
        ranked = sorted(zip(similarities, items), key=lambda pair: (
            0.5 * pair[0] + 0.3 * pair[1].importance / 10 + 0.2 * self._retention(obs, pair[1])
        ), reverse=True)[:top_k]
        for _, item in ranked:
            if self.maintenance:
                item.metadata["last_time"] = obs.episode_id * 1000 + obs.step_id
                item.metadata["strength"] = item.metadata.get("strength", 1.0) + 1
                item.access_count += 1
        return [item for _, item in ranked]


class HippoRAGBackend(Baseline):
    def write_and_maintain(self, feedback):
        item = self._record(feedback)
        action = feedback.decision.action_name
        relations = []
        for key, val in feedback.inventory_delta.items():
            relations.append((action, "consumed" if val < 0 else "produced", key))
        for key in feedback.new_achievements:
            relations.append((action, "unlocked", key))
        if feedback.stats_delta.get("health", 0) < 0:
            relations.append((action, "co_occurred_with", "health loss"))
        if not feedback.action_effective and action.startswith("move_"):
            relations.append((action, "blocked_at", str(feedback.prev_obs.player_pos)))
            item.scope = MemoryScope.EPISODIC
        item.metadata["relations"] = relations
        self.items.append(item)
        return {"items": len(self.items), "relations": len(relations)}

    def _rank(self, obs, goal, top_k):
        items = self._eligible(obs)
        graph = nx.DiGraph()
        for item in items:
            for source, relation, target in item.metadata.get("relations", []):
                weight = graph.get_edge_data(source, target, {}).get("weight", 0) + 1
                graph.add_edge(source, target, relation=relation, weight=weight)
                graph.add_edge(target, source, relation="inverse_" + relation, weight=weight)
        query = terms(f"{goal} {obs.inventory} {obs.public_text}")
        seeds = [node for node in graph if terms(node) & query]
        if not seeds:
            return super()._rank(obs, goal, top_k)
        scores = nx.pagerank(graph, alpha=0.85, personalization={node: 1 for node in seeds})
        return sorted(items, key=lambda item: sum(
            scores.get(source, 0) + scores.get(target, 0)
            for source, _, target in item.metadata.get("relations", [])
        ), reverse=True)[:top_k]


class ReflexionBackend(Baseline):
    def write_and_maintain(self, feedback):
        self._record(feedback)
        if self.streak == 5:
            self._reflect(feedback.next_obs, list(self.recent))
        return {"items": len(self.items)}

    def _reflect(self, obs, items):
        failures = [item for item in items if item.category == MemoryCategory.FAILURE_LESSON]
        evidence = list({item.content: item for item in failures}.values())
        candidates = [item.content for item in evidence]
        selected = self.writer("reflexion_evidence", candidates) if (self.writer and candidates) else None
        if not isinstance(selected, list):
            selected = list(range(len(candidates)))
        for index in selected[:5]:
            if type(index) is int and 0 <= index < len(candidates):
                item = evidence[index].model_copy(update=dict(
                    scope=MemoryScope.SEMANTIC, episode_id=obs.episode_id, step_id=obs.step_id))
                self.items.append(item)
        if self.maintenance:
            self.items = self.items[-15:]

    def on_episode_end(self, episode_id, trajectory, final_metrics):
        if trajectory:
            self._reflect(trajectory[-1].next_obs, list(self.recent))
