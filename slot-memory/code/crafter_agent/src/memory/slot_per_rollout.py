"""Coordinate-free Slot graph, surprise-weighted replay and bounded rollouts."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import islice
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch
from torch.nn.functional import normalize

from experiments.slot_memory_map.transition_map import phase_features

from .embedder import build_embedder
from .observation_features import visual_features
from .phase import PhaseDynamicsEngine


class UnifiedSlotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    slots: int = Field(8, ge=2)
    transition_model: Literal["matrix", "discrete", "residual"] = "matrix"
    soft_temperature: float = Field(0.08, gt=0)
    min_soft_confidence: float = Field(0.55, ge=0, le=1)
    max_chord_distance: float = Field(0.65, gt=0, le=2)
    max_margin_ratio: float = Field(0.70, gt=0, le=1)
    consistency_cos_threshold: float = Field(0.75, ge=-1, le=1)
    check_consistency: bool = True
    observed_only: bool = False
    rollout_depth: int = Field(2, ge=1, le=3)
    beam_width: int = Field(4, ge=1, le=12)
    memory_batch: int = Field(8, ge=1)
    online_replay_steps: int = Field(16, ge=0)
    episode_replay_steps: int = Field(256, ge=0)
    replay_batch_size: int = Field(64, ge=1)
    replay_capacity: int = Field(4096, ge=2)
    replay_sampler: Literal["per", "uniform"] = "per"
    per_alpha: float = Field(0.6, ge=0, le=1)
    per_beta_start: float = Field(0.4, ge=0, le=1)
    per_beta_end: float = Field(1.0, ge=0, le=1)
    learning_rate: float = Field(0.003, gt=0)
    merge_threshold: float = Field(0.985, ge=0, le=1)
    warmup_steps: int = Field(16, ge=0)
    # Fixed budgets by default preserve the matched-compute PER contrast.
    early_stop: bool = False
    seed: int = Field(0, ge=0)

    @model_validator(mode="after")
    def check_schedule(self):
        if self.per_beta_end < self.per_beta_start:
            raise ValueError("PER beta must be nondecreasing")
        return self


@dataclass
class GraphNode:
    vector: torch.Tensor
    cues: str


@dataclass
class ObservedEdge:
    receipt: dict
    origin: int
    destination: int
    source: torch.Tensor
    target: torch.Tensor
    action: str
    priority: float = 1.0

    @property
    def address(self):
        return self.receipt["episode_id"], self.receipt["step_id"]


class PrioritizedTransitionBuffer:
    def __init__(self, config, rng):
        self.edges = deque(maxlen=config.replay_capacity)
        self.cfg = config
        self.rng = rng

    def prioritize(self, edge, loss):
        if not math.isfinite(loss):
            raise ValueError("Replay loss must be finite")
        edge.priority = (max(0.0, loss) + 1e-3) ** self.cfg.per_alpha

    def sample(self, beta):
        rows = list(self.edges)
        count = min(len(rows), self.cfg.replay_batch_size)
        if self.cfg.replay_sampler == "uniform":
            return self.rng.sample(rows, count), [1.0] * count
        weights = [row.priority for row in rows]
        total = sum(weights)
        # Sampling with replacement makes the correction use the actual draw probability.
        selected = self.rng.choices(rows, weights=weights, k=count)
        correction = [(len(rows) * row.priority / total) ** -beta for row in selected]
        scale = max(correction)
        return selected, [value / scale for value in correction]


class SlotReplayTrainer:
    def __init__(self, engine, buffer, config):
        self.engine, self.buffer, self.cfg = engine, buffer, config
        self.metrics = {}

    @torch.no_grad()
    def score(self, rows):
        losses, accuracy, _, _ = self.engine.batch_objective(rows)
        return float(losses.mean()), float(accuracy)

    def train(self, updates, *, report=False):
        if len(self.buffer.edges) < 2 or not updates:
            return
        probe = list(islice(reversed(self.buffer.edges), self.cfg.replay_batch_size))
        before = self.score(probe)[0] if report else None
        stable = deque(maxlen=16)
        for step in range(updates):
            fraction = step / max(1, updates - 1)
            beta = self.cfg.per_beta_start + fraction * (self.cfg.per_beta_end - self.cfg.per_beta_start)
            rows, corrections = self.buffer.sample(beta)
            losses, accuracy, _, _ = self.engine.batch_objective(rows)
            loss = (losses * losses.new_tensor(corrections)).mean()
            self.engine.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.engine.optimizer.step()
            self.engine.optimizer_steps += 1
            if self.cfg.replay_sampler == "per":
                with torch.no_grad():
                    updated, _, _, _ = self.engine.batch_objective(rows)
                for edge, priority_loss in zip(rows, updated.tolist()):
                    self.buffer.prioritize(edge, priority_loss)
            if report and self.cfg.early_stop:
                stable.append((float(loss.detach()), float(accuracy)))
                if step >= 63 and len(stable) == 16:
                    stable_losses, stable_acc = zip(*stable)
                    if min(stable_acc) >= 0.99 and max(stable_losses) - min(stable_losses) < 1e-3:
                        break
        if report:
            after, acc = self.score(probe)
            self.metrics = {"loss_before": before, "loss_after": after,
                            "train_top1_acc": acc, "episode_replay_updates": step + 1}


@dataclass(frozen=True)
class Readout:
    state: int
    confidence: float
    chord_distance: float
    margin_ratio: float
    entropy: float


class SlotGraphRolloutEngine:
    def __init__(self, config, engine, nodes, edges):
        self.cfg, self.engine, self.nodes = config, engine, nodes
        self.observed = defaultdict(list)
        for edge in edges:
            self.observed[edge.origin, edge.action].append(edge)
        self.ids = tuple(nodes)
        self.phases = (engine.model.bind(torch.stack([nodes[key].vector for key in self.ids]))
                       if self.ids else None)
        self.features = phase_features(self.phases) if self.phases is not None else None
        self.stats = Counter()

    def predict(self, phase, action):
        return self.engine.model.predict(phase[None], self.engine.actions([action]))[0]

    def readout(self, phase):
        sums = self.features @ phase_features(phase)
        values, positions = sums.topk(min(3, len(self.ids)))
        distances = (2 - 2 * values / self.cfg.slots).clamp_min(0).sqrt()
        d1, d2 = float(distances[0]), float(distances[1])
        # Calibrate on all candidate logits at the same cosine-sum scale as training.
        confidence = float(sums.div(self.cfg.soft_temperature).softmax(0)[positions[0]])
        top_probabilities = values.div(self.cfg.soft_temperature).softmax(0)
        entropy = float(-(top_probabilities * top_probabilities.clamp_min(1e-12).log()).sum()
                        / math.log(len(values)))
        return Readout(self.ids[int(positions[0])], confidence, d1,
                       d1 / d2 if d2 > 1e-8 else 1.0, entropy)

    def _observed_path_agreement(self, source, actions, target):
        # Count exact path agreement and positive support from witnessed
        # permutations. A failed permutation does not imply nonlocal inconsistency.
        hits = total = alternate = 0
        if len(actions) < 2:
            return hits, total, alternate
        by_address = {edge.address: edge for edges in self.observed.values() for edge in edges}
        for action in dict.fromkeys(actions):
            for first in self.observed.get((source, action), ()):
                episode, start = first.address
                previous = first
                witnessed = [first.action]
                for offset in range(1, len(actions)):
                    nxt = by_address.get((episode, start + offset))
                    if nxt is None or nxt.origin != previous.destination:
                        break
                    previous = nxt
                    witnessed.append(previous.action)
                else:
                    if tuple(witnessed) == actions:
                        total += 1
                        hits += previous.destination == target
                    elif Counter(witnessed) == Counter(actions) and previous.destination == target:
                        alternate += 1
        return hits, total, alternate

    def expand(self, source, state, vector, continuous, actions):
        action = actions[-1]
        edge_rows = self.observed.get((state, action), ())
        if edge_rows:
            counts = Counter(row.destination for row in edge_rows)
            target, count = counts.most_common(1)[0]
            row = next(row for row in reversed(edge_rows) if row.destination == target)
            next_cont = self.predict(continuous, action) if continuous is not None else None
            return target, next_cont, {
                **row.receipt, "type": "observed", "cluster": target, "count": len(edge_rows),
                "outcomes": dict(counts), "confidence": round(count / len(edge_rows), 3),
            }
        if (self.cfg.observed_only or len(self.ids) < 2
                or self.engine.optimizer_steps < self.cfg.warmup_steps):
            return None, None, {"action": action, "type": "uncertain"}
        infer = self.readout(self.predict(self.engine.model.bind(vector), action))
        self.stats["inferred_attempts"] += 1
        metrics = dict(confidence=round(infer.confidence, 3), chord_distance=round(infer.chord_distance, 3),
                       margin_ratio=round(infer.margin_ratio, 3), entropy=round(infer.entropy, 3))
        gate = (infer.confidence >= self.cfg.min_soft_confidence
                and infer.chord_distance <= self.cfg.max_chord_distance
                and infer.margin_ratio <= self.cfg.max_margin_ratio)
        if not gate:
            return None, None, {"action": action, "type": "uncertain", **metrics}
        self.stats["inferred_gate_passes"] += 1
        next_cont = self.predict(continuous, action) if continuous is not None else None
        detail = {"action": action, "type": "inferred", "cluster": infer.state,
                  "cues": self.nodes[infer.state].cues, **metrics}
        if self.cfg.check_consistency:
            self.stats["consistency_checks"] += 1
            endpoint = self.engine.model.bind(self.nodes[infer.state].vector)
            similarity = float((endpoint - next_cont).cos().mean())
            hits, total, alternate = self._observed_path_agreement(source, actions, infer.state)
            step_agrees = similarity >= self.cfg.consistency_cos_threshold and self.readout(next_cont).state == infer.state
            agrees = step_agrees and (total == 0 or hits == total)
            self.stats["consistency_passes"] += int(agrees)
            detail.update(consistency="pass" if agrees else "warning",
                          phase_agreement=round(similarity, 3), path_agreement=f"{hits}/{total}",
                          alternate_path_matches=alternate)
            if not agrees:
                detail["type"] = "uncertain"
                return None, None, detail
        return infer.state, next_cont, detail

    def run_sequence(self, cluster, vector, continuous, actions):
        state, rows = cluster, []
        for index, _ in enumerate(actions):
            state, continuous, evidence = self.expand(cluster, state, vector, continuous, actions[:index + 1])
            rows.append(evidence)
            if state is None:
                break
            vector = self.nodes[state].vector
        return rows

    def beam(self, source, vector, continuous, actions):
        # Selection uses confidence and coverage. Rendering restores action-menu order.
        beam = [((), (source,), vector, continuous, (), 1.0)]
        result = []
        for level in range(self.cfg.rollout_depth):
            expanded = []
            depth_one = []
            for prefix, states, current, ongoing, rows, confidence in beam:
                for action in actions:
                    sequence = (*prefix, action)
                    target, new_cont, detail = self.expand(source, states[-1], current, ongoing, sequence)
                    if level == 0:
                        depth_one.append(detail)
                    if target is None or target in states:
                        continue
                    expanded.append((sequence, (*states, target), self.nodes[target].vector,
                                     new_cont, (*rows, detail), confidence * detail["confidence"]))
            expanded.sort(key=lambda branch: -branch[-1] * len(set(branch[1])))
            beam = expanded[:self.cfg.beam_width]
            if level == 0:
                result.extend(depth_one)
            else:
                menu_order = {name: i for i, name in enumerate(actions)}
                for sequence, _, _, _, rows, confidence in sorted(
                    beam, key=lambda branch: tuple(menu_order[action] for action in branch[0])
                ):
                    result.append({"sequence": sequence, "steps": rows, "confidence": round(confidence, 3)})
            if not beam:
                break
        return result


class UnifiedSlotMemory:
    name = "slot_memory"

    def __init__(self, config, embedder):
        self.cfg, self.embed = config, embedder
        self.visual_embed = build_embedder("lexical-hash-v1", embedder.width)
        self.reset(clear_all=True)

    def reset(self, *, clear_all):
        if clear_all:
            self.engine = PhaseDynamicsEngine(self.cfg, self.embed.width)
            self.buffer = PrioritizedTransitionBuffer(self.cfg, self.engine.rng)
            self.trainer = SlotReplayTrainer(self.engine, self.buffer, self.cfg)
            self.nodes = {}
            self.node_id = 0
            self.latest = None
        self.metrics = Counter()
        self.pending = 0
        self.trainer.metrics = {}

    def _vector(self, obs, perception):
        hud = " ".join(f"{k}={min(v, 2)}" for k, v in sorted(obs.inventory.items()) if v)
        vitals = " ".join(f"{k}={v // 3}" for k, v in sorted(obs.stats.items()))
        semantic = self.embed([f"{perception.signature()} {hud} {vitals}"])[0]
        visual = self.visual_embed([visual_features(obs.frames[-1].image_b64)])[0]
        return normalize(semantic + visual, dim=0)

    def _match(self, vector, nodes):
        if not nodes:
            return None
        ids = list(nodes)
        scores = torch.stack([nodes[key].vector for key in ids]) @ vector
        best = int(scores.argmax())
        return ids[best] if float(scores[best]) >= self.cfg.merge_threshold else None

    def _insert(self, vector, perception):
        key = self._match(vector, self.nodes)
        if key is None:
            key = self.node_id
            self.node_id += 1
            self.nodes[key] = GraphNode(vector, perception.signature())
        return key

    def _visible(self, obs):
        if self.latest is not None and obs.address < self.latest:
            raise ValueError("Slot reads must follow the stream's causal cursor")
        return [edge for edge in self.buffer.edges if edge.address < obs.address]

    def write_and_maintain(self, feedback):
        address = feedback.prev_obs.address
        if self.latest is not None and address <= self.latest:
            raise ValueError("Slot memory requires a strictly increasing transition address")
        if feedback.next_obs.address != (address[0], address[1] + 1):
            raise ValueError("Slot memory requires consecutive source and target observations")
        source = self._vector(feedback.prev_obs, feedback.prev_perception)
        target = self._vector(feedback.next_obs, feedback.next_perception)
        origin = self._insert(source, feedback.prev_perception)
        destination = self._insert(target, feedback.next_perception)
        edge = ObservedEdge(feedback.receipt(), origin, destination, source, target, feedback.action_name)
        if self.cfg.replay_sampler == "per":
            with torch.no_grad():
                history = list(islice(reversed(self.buffer.edges), self.cfg.replay_batch_size - 1))
                losses, _, _, _ = self.engine.batch_objective([edge, *history])
            self.buffer.prioritize(edge, float(losses[0]))
        if len(self.buffer.edges) == self.cfg.replay_capacity:
            evicted = self.buffer.edges[0]
        else:
            evicted = None
        self.buffer.edges.append(edge)
        if evicted is not None:
            live = {key for row in self.buffer.edges for key in (row.origin, row.destination)}
            for key in {evicted.origin, evicted.destination} - live:
                self.nodes.pop(key, None)
        self.latest = address
        self.pending += 1
        if self.pending >= self.cfg.memory_batch:
            self.trainer.train(self.cfg.online_replay_steps)
            self.pending = 0

    @torch.no_grad()
    def _context(self, obs, perception):
        edges = self._visible(obs)
        available = {key for edge in edges for key in (edge.origin, edge.destination)}
        nodes = {key: node for key, node in self.nodes.items() if key in available}
        vector = self._vector(obs, perception)
        source = self._match(vector, nodes)
        # An observed incoming receipt identifies the current cluster within the
        # episode without using a simulator coordinate or a future transition.
        if edges and edges[-1].address == (obs.episode_id, obs.step_id - 1):
            source = edges[-1].destination
        rollout = SlotGraphRolloutEngine(self.cfg, self.engine, nodes, edges)
        phase = self.engine.model.bind(vector) if not self.cfg.observed_only else None
        return rollout, source, vector, phase

    @torch.no_grad()
    def build_local_evidence(self, obs, perception):
        rollout, source, vector, phase = self._context(obs, perception)
        rows = rollout.beam(source, vector, phase, obs.legal_actions)
        self.metrics.update(rollout.stats)
        known = [row for row in rows if row.get("type") != "uncertain"]
        uncertain = [row["action"] for row in rows if row.get("type") == "uncertain"]
        self.metrics["depth2_plus_branches"] += sum("sequence" in row for row in rows)
        return known + ([{"uncertain_actions": uncertain}] if uncertain else [])

    @torch.no_grad()
    def search(self, obs, perception, query, top_k):
        visible = self._visible(obs)
        if not visible:
            return []
        cues = [f"{row.receipt['summary']} {self.nodes[row.origin].cues} "
                f"{self.nodes[row.destination].cues}" for row in visible]
        vectors = self.embed([f"{perception.query()} {query}", *cues])
        order = (vectors[1:] @ vectors[0]).argsort(descending=True, stable=True)[:top_k]
        return [{**visible[int(i)].receipt, "type": "observed"} for i in order]

    @torch.no_grad()
    def rollout(self, obs, perception, sequences, depth):
        runner, source, vector, phase = self._context(obs, perception)
        depth = min(depth, self.cfg.rollout_depth)
        rows = [{"sequence": seq[:depth], "steps": runner.run_sequence(source, vector, phase, seq[:depth])}
                for seq in sequences]
        self.metrics.update(runner.stats)
        self.metrics["depth2_plus_branches"] += sum(len(row["steps"]) > 1 for row in rows)
        return rows

    def on_episode_end(self, episode_id, trajectory, metrics):
        if self.pending:
            self.trainer.train(self.cfg.online_replay_steps)
            self.pending = 0
        self.trainer.train(self.cfg.episode_replay_steps, report=True)
        return {**self.metrics, **self.trainer.metrics,
                "optimizer_steps": self.engine.optimizer_steps, "observed_edges": len(self.buffer.edges),
                "inferred_gate_pass_rate": self.metrics["inferred_gate_passes"] / max(1, self.metrics["inferred_attempts"]),
                "consistency_pass_rate": self.metrics["consistency_passes"] / max(1, self.metrics["consistency_checks"])}
