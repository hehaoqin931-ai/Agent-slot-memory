"""A verified observation graph, circular dynamics, and shared read-only queries."""
from collections import Counter, deque
from dataclasses import asdict, dataclass
import heapq
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch
from torch.nn.functional import normalize

from experiments.slot_memory_map.transition_map import phase_features

from ..core.schemas import (ActionOutcomeEvidence, EvidenceProvenance, MemoryItem,
                            PathStepEvidence, StateMatchEvidence)
from ..core.verifier import GroundTruthVerifier
from .base import MemoryBackend, terms
from .embedder import build_embedder
from .observation_features import visual_features
from .phase import PhaseDynamicsEngine
from .rules import VerifiedRules


class SlotMemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    slots: int = Field(8, ge=2)
    transition_model: str = Field("matrix", pattern="^(matrix|residual|discrete)$")
    readout_mode: str = Field("soft_k", pattern="^(project|soft_k)$")
    soft_k: int = Field(3, ge=2)
    soft_temperature: float = Field(0.08, gt=0)
    min_soft_confidence: float = Field(0.55, ge=0, le=1)
    max_inferred_distance: float = Field(0.65, gt=0)
    margin_ratio: float = Field(0.70, gt=0, lt=1)
    warmup_steps: int = Field(16, ge=0)
    enable_inferred: bool = True
    enable_phase: bool = True
    layout_persistent: bool = False
    use_coordinates: bool = True
    memory_batch: int = Field(4, ge=1)
    online_updates: int = Field(4, ge=0)
    episode_replay_passes: int = Field(32, ge=0)
    replay_capacity: int = Field(2048, ge=1)
    replay_batch_size: int = Field(32, ge=1)
    learning_rate: float = Field(0.003, gt=0)
    merge_threshold: float = Field(0.985, gt=0, le=1)
    dedup_cosine_threshold: float = Field(0.88, gt=0, le=1)
    spatial_stale_manhattan: int = Field(2, ge=0)
    max_items_per_category: int = Field(200, ge=1)
    allow_zero_replay_ablation: bool = False
    enable_maintenance: bool = True
    seed: int = 0

    @model_validator(mode="after")
    def require_replay(self):
        if not self.allow_zero_replay_ablation and not (
            self.online_updates or self.episode_replay_passes
        ):
            raise ValueError("A positive replay update budget is required")
        return self


@dataclass
class Node:
    episode: int
    step: int
    state: str
    vector: torch.Tensor
    raw: torch.Tensor
    pos: tuple[int, int] | None
    cues: tuple[str, ...]


@dataclass
class Transition:
    episode: int
    step: int
    action: str
    from_state: str
    to_state: str
    effective: bool
    summary: str
    source: torch.Tensor
    target: torch.Tensor
    evidence_type: str = "observed"


class SlotMemoryBackend(MemoryBackend):
    def __init__(self, config=None, embedder=None, *, token_budget=600, counter=None):
        self.cfg = config or SlotMemoryConfig()
        self.embed = embedder or build_embedder()
        self.verifier = GroundTruthVerifier()
        self.token_budget = token_budget
        self.counter = counter
        self.engine = PhaseDynamicsEngine(self.cfg, self.embed.width * 3)
        self.rules = VerifiedRules(self.embed, self.cfg)
        self.replay = deque(maxlen=self.cfg.replay_capacity)
        self.nodes = {}
        self.observed_edges = []
        self.reset()

    def reset(self, clear_semantic=False):
        if clear_semantic:
            self.engine = PhaseDynamicsEngine(self.cfg, self.embed.width * 3)
            self.replay.clear()
        if clear_semantic or not self.cfg.layout_persistent:
            self.nodes.clear()
            self.observed_edges.clear()
            self.next_state = 0
        else:
            self.next_state = getattr(self, "next_state", 0)
        self.rules.reset(clear_semantic)
        self.history = torch.zeros(self.embed.width)
        self.fresh, self.episode_edges = [], []
        self.streak = 0
        self.latest = None
        self.read_stats = Counter()

    def _raw(self, obs):
        quantities = []
        for key in ("wood", "stone", "coal", "iron", "wood_pickaxe", "stone_pickaxe",
                    "iron_pickaxe", "wood_sword"):
            value = max(0, obs.inventory.get(key, 0))
            quantities.append(f"{key}={min(value, 2 if key in ('wood', 'stone') else 1)}")
        vitals = [f"{key}={'low' if value <= 3 else 'mid' if value <= 6 else 'high'}"
                  for key, value in sorted(obs.stats.items())]
        details = " ".join([f"facing={obs.facing}", f"sleeping={obs.sleeping}", *vitals, *quantities])
        # MiniLM truncates long inputs, so encode the public RGB descriptor separately
        # using a fixed-width lexical projection of all quantized patches.
        if obs.image_b64:
            return normalize((self.embed([details + " " + obs.public_text])
                              + self.visual_embed([visual_features(obs.image_b64)]))[0], dim=0)
        return self.embed([details + " " + obs.public_text])[0]

    @property
    def visual_embed(self):
        if not hasattr(self, "_visual_embedder"):
            self._visual_embedder = build_embedder("lexical-hash-v1", self.embed.width)
        return self._visual_embedder

    def _vector(self, obs, feedback=None):
        raw = self._raw(obs)
        receipt = torch.zeros_like(raw)
        history = torch.zeros_like(raw)
        if feedback is not None:
            pure_move = (feedback.decision.action_name.lower().startswith("move_")
                         and feedback.pos_changed and not feedback.inventory_delta
                         and not any(amount < 0 for amount in feedback.stats_delta.values()))
            pure_move |= feedback.decision.action_name in {"LEFT", "RIGHT", "FORWARD"} and (
                feedback.action_effective and not feedback.inventory_delta and not feedback.stats_delta
            )
            if not pure_move:
                receipt = self.embed([feedback.verified_event_summary])[0]
                self.history = 0.9 * self.history + receipt
                history = normalize(self.history, dim=0)
        return raw, torch.cat((raw, 0.6 * receipt, 0.6 * history))

    def _node(self, obs, raw, vector, cues=()):
        address = (obs.episode_id, obs.step_id)
        if address in self.nodes:
            return self.nodes[address]
        pos = obs.player_pos if self.cfg.use_coordinates and obs.stats else None
        representatives = {node.state: node for node in self.nodes.values() if pos == node.pos}
        choices = list(representatives.values())
        state = None
        if choices:
            scores = normalize(torch.stack([node.vector for node in choices]), dim=-1) @ normalize(vector, dim=0)
            best = int(scores.argmax())
            if float(scores[best]) >= self.cfg.merge_threshold:
                state = choices[best].state
        if state is None:
            state = f"S{self.next_state:05d}"
            self.next_state += 1
        cues = tuple(dict.fromkeys(filter(None, (obs.public_text[:180], *cues))))
        node = Node(*address, state, vector, raw, pos, cues)
        self.nodes[address] = node
        return node

    def write_and_maintain(self, feedback):
        self.verifier.validate(feedback)
        obs, nxt = feedback.prev_obs, feedback.next_obs
        key = (obs.episode_id, obs.step_id)
        if self.latest is not None and key < self.latest:
            if any((edge.episode, edge.step) == key for edge in self.episode_edges):
                return {"duplicate_write": True}
            raise ValueError("Slot memory receives transitions in episode order")
        source = self.nodes.get(key)
        if source is None:
            source = self._node(obs, *self._vector(obs))
        action = feedback.decision.action_name
        cues = ()
        if feedback.action_effective:
            cues = tuple(f"obtained {key}" for key, val in feedback.inventory_delta.items() if val > 0)
            if action.startswith("place_") and action in feedback.new_achievements:
                cues += (f"placed {action.removeprefix('place_')} nearby",)
        target = self._node(nxt, *self._vector(nxt, feedback), cues=cues)
        edge = Transition(*key, action, source.state, target.state, feedback.action_effective,
                          feedback.verified_event_summary, source.vector, target.vector)
        assert edge.evidence_type == "observed"
        self.observed_edges.append(edge)
        self.episode_edges.append(edge)
        self.fresh.append(edge)
        self.latest = (nxt.episode_id, nxt.step_id)
        self.streak = 0 if feedback.action_effective else self.streak + 1
        event = self.rules.record(feedback, self.streak)
        if len(self.fresh) >= self.cfg.memory_batch or event:
            self._flush()
        return self.telemetry()

    def _flush(self):
        past = list(self.replay) if not self.cfg.allow_zero_replay_ablation else []
        self.engine.train(self.fresh, past, self.cfg.online_updates)
        self.replay.extend(self.fresh)
        self.fresh.clear()

    def on_episode_end(self, episode_id, trajectory, final_metrics):
        self._flush()
        prior = [edge for edge in self.replay if edge.episode != episode_id]
        current = self.episode_edges
        for _ in range(self.cfg.episode_replay_passes):
            batch = self.engine.rng.sample(current, min(len(current), self.cfg.replay_batch_size))
            keys = {(edge.episode, edge.step) for edge in batch}
            old = prior + [edge for edge in current if (edge.episode, edge.step) not in keys]
            self.engine.train(batch, old, 1)
        self.rules.end_episode(trajectory)

    def telemetry(self):
        return {**self.read_stats, "optimizer_steps": self.engine.optimizer_steps,
                "mean_phase_shift_rad": self.engine.mean_phase_shift_rad,
                "distinct_replay": self.engine.distinct_replay, "replay_size": len(self.replay),
                "observed_edges": len(self.observed_edges)}

    @staticmethod
    def _before(episode, step, obs):
        return (episode, step) < (obs.episode_id, obs.step_id)

    def visible_nodes(self, obs):
        return [node for node in self.nodes.values() if self._before(node.episode, node.step, obs)]

    def visible_edges(self, obs):
        return [edge for edge in self.observed_edges if self._before(edge.episode, edge.step, obs)]

    def phase_ready(self, obs):
        return (self.cfg.enable_phase and self.engine.optimizer_steps >= self.cfg.warmup_steps
                and (self.latest is None or (obs.episode_id, obs.step_id) >= self.latest))

    def _query_vector(self, obs):
        node = self.nodes.get((obs.episode_id, obs.step_id))
        if node is not None:
            return node.raw, node.vector
        return self._vector(obs)

    @staticmethod
    def _similarity(phase, candidates):
        return phase_features(candidates) @ phase_features(phase) / phase.shape[-1]

    @torch.no_grad()
    def locate_state(self, obs, focus_query="", scope="both", top_k=3, *, audit=False):
        if scope == "semantic":
            return []
        nodes = [node for node in self.visible_nodes(obs)
                 if scope != "episodic" or node.episode == obs.episode_id]
        if not nodes:
            return []
        raw, vector = self._query_vector(obs)
        raw_scores = torch.stack([node.raw for node in nodes]) @ raw
        phase_scores = prediction_scores = None
        if self.phase_ready(obs):
            candidates = self.engine.model.bind(torch.stack([node.vector for node in nodes]))
            phase_scores = self._similarity(self.engine.model.bind(vector), candidates)
            last = next((edge for edge in reversed(self.observed_edges)
                         if (edge.episode, edge.step + 1) == (obs.episode_id, obs.step_id)), None)
            if last is not None:
                predicted = self.engine.model.predict(self.engine.model.bind(last.source[None]),
                                                      self.engine.actions([last.action]))[0]
                prediction_scores = self._similarity(predicted, candidates)
        observed_targets = {edge.to_state for edge in self.visible_edges(obs)
                            if edge.episode == obs.episode_id and edge.step + 1 == obs.step_id}
        matches = []
        for index, node in enumerate(nodes):
            raw_score = float(raw_scores[index])
            phase_score = None if phase_scores is None else float(phase_scores[index])
            pred_score = None if prediction_scores is None else float(prediction_scores[index])
            bonus = node.state in observed_targets
            cue = 0.05 if terms(focus_query) & terms(" ".join(node.cues)) else 0.0
            score = raw_score if phase_score is None else 0.45 * raw_score + 0.55 * phase_score
            if pred_score is not None:
                score = 0.75 * score + 0.25 * pred_score
            score += 0.10 * bonus + cue
            matches.append(StateMatchEvidence(
                node_id=f"{node.episode}:{node.step}", state_cluster_id=node.state,
                origin=self._origin(node.episode, obs), episode_id=node.episode, step_id=node.step,
                combined_score=score, raw_similarity=raw_score, phase_similarity=phase_score,
                prediction_similarity=pred_score, observed_successor_bonus=bonus,
                pos=node.pos, cues=list(node.cues),
            ))
        matches.sort(key=lambda item: (item.combined_score, item.episode_id, item.step_id), reverse=True)
        if audit and matches and matches[0].state_cluster_id != max(
            matches, key=lambda item: item.raw_similarity + 0.10 * item.observed_successor_bonus
        ).state_cluster_id:
            self.read_stats["phase_reranked_reads"] += 1
        best_by_state = {}
        for item in matches:
            best_by_state.setdefault(item.state_cluster_id, item)
        return list(best_by_state.values())[:top_k]

    def _source_state(self, obs):
        node = self.nodes.get((obs.episode_id, obs.step_id))
        if node is not None and node.state in {item.state for item in self.visible_nodes(obs)}:
            return node.state
        matches = self.locate_state(obs, top_k=1)
        if matches and matches[0].raw_similarity >= self.cfg.merge_threshold:
            # Absolute positions constrain witnessed evidence on coordinate-bearing maps.
            if not self.cfg.use_coordinates or not obs.stats or matches[0].pos == obs.player_pos:
                return matches[0].state_cluster_id
        return None

    @staticmethod
    def _origin(episode, obs):
        return "current_episode" if episode == obs.episode_id else "prior_episode"

    @torch.no_grad()
    def _infer(self, obs, vector, action, nodes):
        if not (self.cfg.enable_inferred and self.phase_ready(obs)):
            return None, None, None, {}
        candidates = {node.state: node for node in nodes}
        if len(candidates) < 2:
            return None, None, None, {}
        candidates = list(candidates.values())
        prediction = self.engine.model.predict(self.engine.model.bind(vector[None]),
                                               self.engine.actions([action]))[0]
        phases = self.engine.model.bind(torch.stack([node.vector for node in candidates]))
        distances = (2 - 2 * self._similarity(prediction, phases)).clamp_min(0).sqrt()
        values, indices = distances.topk(min(self.cfg.soft_k, len(candidates)), largest=False)
        d1, d2 = map(float, values[:2])
        ratio = d1 / d2 if d2 > 1e-8 else 1.0
        probabilities = {}
        passes = d1 <= self.cfg.max_inferred_distance and ratio <= self.cfg.margin_ratio
        if self.cfg.readout_mode == "soft_k":
            probs = (-values / self.cfg.soft_temperature).softmax(0).tolist()
            probabilities = {candidates[int(idx)].state: prob for idx, prob in zip(indices, probs)}
            passes &= probs[0] >= self.cfg.min_soft_confidence
        return candidates[int(indices[0])] if passes else None, d1, ratio, probabilities

    def query_action_outcomes(self, obs, candidate_actions, mode="fused", *, audit=False):
        source = self._source_state(obs)
        nodes, edges = self.visible_nodes(obs), self.visible_edges(obs)
        _, vector = self._query_vector(obs)
        outcomes = []
        for action in candidate_actions:
            records = [edge for edge in edges if edge.from_state == source and edge.action == action]
            if records:
                last = records[-1]
                count = len(records)
                rate = sum(edge.effective for edge in records) / count
                provenance = EvidenceProvenance(
                    evidence_type="observed", origin=self._origin(last.episode, obs),
                    episode_id=last.episode, step_id=last.step, written_at_step=last.step + 1,
                    visit_count=count,
                )
                outcomes.append(ActionOutcomeEvidence(
                    action_name=action, evidence_type="observed", observed_count=count,
                    effective_rate=rate, verified_delta_summary=last.summary,
                    blocked=not any(edge.effective for edge in records), provenance=provenance,
                ))
                continue
            target, distance, ratio, probs = (None, None, None, {})
            if mode == "fused":
                target, distance, ratio, probs = self._infer(obs, vector, action, nodes)
            if audit and distance is not None:
                self.read_stats["inferred_attempts"] += 1
                self.read_stats["inferred_gate_passes"] += int(target is not None)
            kind = "inferred" if target else "uncertain"
            episode, step = (target.episode, target.step) if target else (obs.episode_id, obs.step_id)
            outcomes.append(ActionOutcomeEvidence(
                action_name=action, evidence_type=kind,
                verified_delta_summary=("Predicted state " + target.state if target else
                                        "No verified outcome and no phase prediction passed the gate"),
                target_pos=target.pos if target else None, probabilities=probs,
                provenance=EvidenceProvenance(evidence_type=kind, origin=self._origin(episode, obs),
                    episode_id=episode, step_id=step, written_at_step=step,
                    chord_distance=distance, margin_ratio=ratio),
            ))
        return outcomes

    def trace_path(self, obs, target_query, max_hops=6, allow_inferred=False):
        source = self._source_state(obs)
        nodes = {node.state: node for node in self.visible_nodes(obs)}
        edges = self.visible_edges(obs)
        targets = {state for state, node in nodes.items() if (
            target_query.casefold() == state.casefold() or
            terms(target_query) <= terms(" ".join(node.cues))
        )}
        if source is None or not targets:
            return []
        counts = Counter((e.from_state, e.action, e.to_state) for e in edges if e.effective)
        provenance = {(e.from_state, e.action, e.to_state): e for e in edges if e.effective}
        queue = [(0, 0, 0.0, 0, source, [])]
        visited = set()
        serial = 0
        while queue:
            inferred, hops, distance, _, state, path = heapq.heappop(queue)
            if state in targets:
                return path
            if hops >= max_hops or (state, hops) in visited:
                continue
            visited.add((state, hops))
            links = []
            for (parent, action, target), count in counts.items():
                if state == parent and state != target and target in nodes:
                    edge = provenance[(parent, action, target)]
                    origin = EvidenceProvenance(evidence_type="observed", origin=self._origin(edge.episode, obs),
                        episode_id=edge.episode, step_id=edge.step, written_at_step=edge.step + 1,
                        visit_count=count)
                    links.append((action, target, count, None, origin))
            if allow_inferred:
                known = {edge.action for edge in edges if edge.from_state == state}
                for action in obs.legal_actions or sorted({edge.action for edge in edges}):
                    if action not in known:
                        node, d1, ratio, _ = self._infer(obs, nodes[state].vector, action, list(nodes.values()))
                        if node is not None and node.state != state:
                            origin = EvidenceProvenance(evidence_type="inferred",
                                origin=self._origin(node.episode, obs), episode_id=node.episode,
                                step_id=node.step, written_at_step=node.step,
                                chord_distance=d1, margin_ratio=ratio)
                            links.append((action, node.state, 0, d1, origin))
            for action, target, count, d1, origin in links:
                step = PathStepEvidence(from_state=state, action_name=action, to_state=target,
                                        evidence_type=origin.evidence_type,
                                        visit_count=count, chord_distance=d1,
                                        to_cues=list(nodes[target].cues), provenance=origin)
                serial += 1
                heapq.heappush(queue, (inferred + int(d1 is not None), hops + 1,
                                       distance + (d1 or 0), serial, target, [*path, step]))
        return []

    def search_rules(self, obs, query, category="all", top_k=4):
        return self.rules.search(obs, query, category, top_k)

    def recall(self, obs, current_subgoal, top_k=6, *, compact=False, legacy=False):
        from .slot_renderer import SlotRenderer

        return SlotRenderer(self).recall(obs, current_subgoal, top_k, compact=compact, legacy=legacy)

    def save(self, path):
        destination = Path(path)
        temporary = destination.with_name(destination.name + ".tmp")
        torch.save({
            "version": 1, "embedding": [self.embed.name, self.embed.width], "config": self.cfg.model_dump(),
            "model": self.engine.model.state_dict(), "optimizer": self.engine.optimizer.state_dict(),
            "optimizer_steps": self.engine.optimizer_steps, "rng": self.engine.rng.getstate(),
            "phase_shift": self.engine.mean_phase_shift_rad, "distinct_replay": self.engine.distinct_replay,
            "nodes": [asdict(node) for node in self.nodes.values()],
            "observed_edges": [asdict(edge) for edge in self.observed_edges],
            "fresh": [asdict(edge) for edge in self.fresh],
            "episode_edges": [asdict(edge) for edge in self.episode_edges],
            "replay": [asdict(edge) for edge in self.replay], "history": self.history,
            "latest": self.latest, "next_state": self.next_state, "streak": self.streak,
            "rules": [item.model_dump(mode="json") for item in self.rules.items],
            "read_stats": dict(self.read_stats),
        }, temporary)
        temporary.replace(destination)

    def load(self, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state.get("version") != 1 or state.get("embedding") != [self.embed.name, self.embed.width]:
            raise ValueError("Slot checkpoint version or embedding name/width mismatch")
        saved_config = {"use_coordinates": True, **state["config"]}
        if saved_config != self.cfg.model_dump():
            raise ValueError("Slot checkpoint configuration mismatch")
        self.engine.model.load_state_dict(state["model"])
        self.engine.optimizer.load_state_dict(state["optimizer"])
        self.engine.optimizer_steps = state["optimizer_steps"]
        self.engine.rng.setstate(state["rng"])
        self.engine.mean_phase_shift_rad = state["phase_shift"]
        self.engine.distinct_replay = state["distinct_replay"]
        self.nodes = {(node["episode"], node["step"]): Node(**node) for node in state["nodes"]}
        for key in ("observed_edges", "fresh", "episode_edges", "replay"):
            edges = [Transition(**edge) for edge in state[key]]
            if any(edge.evidence_type != "observed" for edge in edges):
                raise ValueError("Checkpoint contains a non-observed training edge")
            setattr(self, key, deque(edges, maxlen=self.cfg.replay_capacity) if key == "replay" else edges)
        self.history, self.latest = state["history"], state["latest"]
        self.next_state, self.streak = state["next_state"], state["streak"]
        self.rules.items = [MemoryItem.model_validate(item) for item in state["rules"]]
        self.read_stats = Counter(state["read_stats"])
