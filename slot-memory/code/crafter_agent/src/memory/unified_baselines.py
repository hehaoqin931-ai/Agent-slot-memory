"""Reuse the Crafter baseline writers/rankers with public observations."""
from collections import Counter, deque
from types import SimpleNamespace

from crafter_vlm_memory.memory.embedder import Embedder
from crafter_vlm_memory.memory.factory import BACKENDS

from ..core.perception_and_memory_api import evidence_safe


class _EmbeddingAdapter:
    def __init__(self, embed):
        self.embed = embed

    def encode(self, texts):
        return self.embed(texts).numpy()

    cosine = staticmethod(Embedder.cosine)
    cosine_scores = staticmethod(Embedder.cosine_scores)


def _verified_feedback(transition):
    return SimpleNamespace(
        prev_obs=transition.prev_obs, next_obs=transition.next_obs,
        prev_perception=transition.prev_perception, next_perception=transition.next_perception,
        decision=SimpleNamespace(action_name=transition.action_name), reward=transition.reward,
        done=transition.done, verified_event_summary=transition.verified_summary,
        action_effective=transition.action_effective, stats_delta=transition.stats_delta,
        inventory_delta=transition.inventory_delta, new_achievements=transition.new_achievements,
    )


class NoMemory:
    name = "none"

    def reset(self, *, clear_all):
        pass

    def build_local_evidence(self, obs, perception):
        return []

    def search(self, obs, perception, query, top_k):
        return []

    def rollout(self, obs, perception, sequences, depth):
        return [{"status": "unsupported_by_no_memory"}]

    def write_and_maintain(self, feedback):
        pass

    def on_episode_end(self, episode_id, trajectory, metrics):
        return {}


class TextMemoryAdapter:
    def __init__(self, name, embed, writer, config):
        self.name = name
        self.backend_type = BACKENDS[name]
        self.embed = _EmbeddingAdapter(embed)
        self.writer = writer
        self.config = {**config, "coordinate_free": True, "include_recent_history": False}
        self.receipts = deque(maxlen=config.get("history_capacity", 4096))
        self.reset(clear_all=True)

    def reset(self, *, clear_all):
        if clear_all:
            self.receipts.clear()
            self.backend = self.backend_type(self.config, self.writer, self.embed)
            self.latest = None
        self.backend.reset_working_memory()
        self.maintenance = Counter()

    def _check_cursor(self, obs):
        if self.latest is not None and obs.address <= self.latest:
            raise ValueError("Memory evidence is only available after the last executed transition")

    def build_local_evidence(self, obs, perception):
        return self.search(obs, perception, "", self.backend.top_k)

    def search(self, obs, perception, query, top_k):
        self._check_cursor(obs)
        result = self.backend.recall(obs, f"{perception.query()} {query}", top_k)
        items = []
        for item in result.items:
            # Legacy writers address receipts by their arrival step. The receipt is
            # causally available at that observation, after its source action.
            if ((item.episode_id, item.step_id) <= obs.address and evidence_safe(item.content)):
                items.append({"memory_id": item.memory_id, "episode_id": item.episode_id, "receipt_step": item.step_id,
                              "content": item.content, "type": "retrieved_record"})
            if len(items) == top_k:
                break
        return items

    def rollout(self, obs, perception, sequences, depth):
        self._check_cursor(obs)
        by_address = {(row["episode_id"], row["step_id"]): row for row in self.receipts}
        results = []
        for sequence in sequences:
            actions = sequence[:depth]
            matched = None
            for (episode, step), first in reversed(by_address.items()):
                if first["action"] != actions[0]:
                    continue
                path = [by_address.get((episode, step + offset)) for offset in range(len(actions))]
                if all(row is not None and row["action"] == action for row, action in zip(path, actions)):
                    matched = path
                    break
            if matched is None:
                results.append({"sequence": actions, "status": "unsupported_by_text_memory"})
            else:
                results.append({"sequence": actions, "status": "observed_historical_sequence", "steps": matched})
        return results

    def write_and_maintain(self, feedback):
        self._check_cursor(feedback.prev_obs)
        address = feedback.prev_obs.address
        if feedback.next_obs.address != (address[0], address[1] + 1):
            raise ValueError("Memory writes require one verified consecutive transition")
        if feedback.recalled_memory_ids:
            ids = set(feedback.recalled_memory_ids)
            available = [item for item in self.backend._all_items()
                         if not item.superseded and item.memory_id in ids]
            self.backend._on_recall_hits(available, feedback.prev_obs)
        updates = self.backend.write_and_maintain(_verified_feedback(feedback))
        self.maintenance.update({key: value for key, value in updates.items()
                                 if isinstance(value, (int, bool)) and key != "edges"})
        self.receipts.append(feedback.receipt())
        self.latest = address

    def on_episode_end(self, episode_id, trajectory, metrics):
        self.backend.on_episode_end(episode_id, [_verified_feedback(row) for row in trajectory], metrics)
        return {"maintenance": dict(self.maintenance), "active_records": sum(
            not item.superseded for item in self.backend._all_items()
        )}
