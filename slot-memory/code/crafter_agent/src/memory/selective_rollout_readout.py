"""Two-level state retrieval and continuous, selective spherical rollouts."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
import torch

from ..core.state_card_and_memory_api import UniversalStateCard, VisualAnchor
from .spherical_slot_map import SphericalEdge, SphericalReplay, SphericalSlotConfig, jaccard, slot_logits


class ReadoutConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rollout_depth: int = Field(2, ge=1, le=3)
    beam_width: int = Field(4, ge=1)
    slot_sim_threshold: float = Field(.80, ge=-1, le=1)
    min_neighbor_count: int = Field(2, ge=1)
    min_support: float = Field(.60, ge=0, le=1)
    min_lift: float = Field(1.5, ge=1)
    min_delta_excess: float = Field(.20, ge=0, le=1)
    min_slot_displacement: float = Field(.08, gt=0, le=2)
    top_k_neighbors: int = Field(24, ge=1)
    whole_sim_threshold: float = Field(.88, ge=-1, le=1)
    whole_margin: float = Field(.08, ge=0, le=2)
    whole_confidence: float = Field(.55, ge=0, le=1)
    path_similarity: float = Field(.75, ge=-1, le=1)
    method: Literal["selective", "no_lift"] = "selective"


@dataclass(frozen=True)
class StateNode:
    id: int
    address: tuple[int, int]
    facts: frozenset[str]
    embedding: torch.Tensor
    card: object


@dataclass(frozen=True)
class DeltaReadout:
    mode: str
    confidence: float = 0.
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    preserved: tuple[str, ...] = ()
    changed_slots: int = 0
    target: int | None = None

    def evidence(self):
        row = {"type": self.mode}
        if self.mode != "uncertain":
            row.update(confidence=round(self.confidence, 3))
        if self.added or self.removed:
            row.update(added=self.added, removed=self.removed)
        if self.mode == "partial_delta":
            row["other_aspects"] = "UNSPECIFIED"
        return row


def delta(before, after, mode, confidence, *, target=None, changed_slots=0):
    added, removed, preserved = map(tuple, map(sorted, (after - before, before - after, before & after)))
    return DeltaReadout(mode, confidence, added, removed, preserved, changed_slots, target)


class SelectiveRolloutReadout:
    def __init__(self, cfg, nodes, coords, temperature):
        self.cfg, self.nodes, self.coords, self.temperature = cfg, nodes, coords, temperature
        self.background = Counter(fact for node in nodes for fact in node.facts)
        if coords is not None and len(nodes) >= 2:
            spread = 1.0 - coords.mean(0).norm(dim=-1)
            active = spread > 0.02
            self.active_slots = active if active.any() else torch.ones(
                coords.shape[1], dtype=torch.bool, device=coords.device)
        else:
            self.active_slots = None
        self.key_max_arity = Counter()
        for node in nodes:
            counts = Counter(fact.partition(":")[0] for fact in node.facts if ":" in fact)
            for key, count in counts.items():
                if count > self.key_max_arity[key]:
                    self.key_max_arity[key] = count

    def _support(self, similarities):
        sim, idx = similarities.topk(min(self.cfg.top_k_neighbors, len(similarities)))
        eligible = sim >= self.cfg.slot_sim_threshold
        sim, idx = sim[eligible], idx[eligible]
        if len(idx) < self.cfg.min_neighbor_count:
            return {}
        support = Counter()
        for w, index in zip((sim / self.temperature).softmax(0).tolist(), idx.tolist()):
            for fact in self.nodes[index].facts:
                support[fact] += w
        accepted = {}
        for fact, value in support.items():
            bg = self.background[fact] / len(self.nodes)
            distinctive = (value + .001) / (bg + .001) >= self.cfg.min_lift and value - bg >= self.cfg.min_delta_excess
            if value >= self.cfg.min_support and (distinctive or self.cfg.method == "no_lift"):
                accepted[fact] = value
        return accepted

    def decode(self, start, end, facts):
        if len(self.nodes) < self.cfg.min_neighbor_count or len(self.nodes) < 2:
            return DeltaReadout("uncertain")
        end_act = end[self.active_slots] if self.active_slots is not None else end
        coords_act = self.coords[:, self.active_slots] if self.active_slots is not None else self.coords
        logits = slot_logits(end_act.unsqueeze(0), coords_act, self.temperature)[0]
        top, positions = logits.topk(2)
        p = float(logits.softmax(0)[positions[0]])
        if (float(top[0]) * self.temperature >= self.cfg.whole_sim_threshold
                and float(top[0] - top[1]) * self.temperature >= self.cfg.whole_margin
                and p >= self.cfg.whole_confidence):
            node = self.nodes[int(positions[0])]
            # This is a learned match, even when the destination has been seen.
            matched = delta(facts, node.facts, "inferred_match", p, target=node.id)
            if not matched.added and not matched.removed:
                return DeltaReadout("no_change", p, preserved=matched.preserved, target=node.id)
            return matched
        if float(top[0]) * self.temperature >= self.cfg.whole_sim_threshold:
            # Ambiguous nearest neighbours (tied similarity / below whole_confidence)
            # still imply no change when every plausible match carries the same facts.
            sims = logits * self.temperature
            plausible = sims >= float(top[0]) * self.temperature - self.cfg.whole_margin
            plausible_nodes = [self.nodes[int(i)] for i in plausible.nonzero(as_tuple=True)[0]]
            if plausible_nodes and all(node.facts == facts for node in plausible_nodes):
                confidence = float(logits.softmax(0)[plausible].sum())
                return DeltaReadout("no_change", confidence, preserved=tuple(sorted(facts)),
                                    target=plausible_nodes[0].id)
        movement = 1 - (start * end).sum(-1)
        neighbors_end = (self.coords * end).sum(-1)
        neighbors_start = (self.coords * start).sum(-1)
        accepted, kept, removed = {}, set(), set()
        by_key = defaultdict(list)
        moved = movement >= self.cfg.min_slot_displacement
        for slot in range(len(moved)):
            if self.active_slots is not None and not bool(self.active_slots[slot]) and not bool(moved[slot]):
                continue
            new = self._support(neighbors_end[:, slot])
            if not new:
                continue
            if not bool(moved[slot]):
                kept.update(facts.intersection(new))
                continue
            old = self._support(neighbors_start[:, slot])
            additions = {fact: weight for fact, weight in new.items() if fact not in facts}
            for fact, weight in additions.items():
                key, sep, _ = fact.partition(":")
                if sep and self.key_max_arity.get(key, 1) == 1:
                    by_key[key].append((weight, fact))
                else:
                    accepted[fact] = max(accepted.get(fact, 0.), weight)
            # For set-valued or unkeyed atoms, require positive evidence for replacement.
            set_keys = {
                fact.partition(":")[0] for fact in additions
                if ":" in fact and self.key_max_arity.get(fact.partition(":")[0], 1) > 1
            }
            removed.update(fact for fact in facts.intersection(old)
                           if fact.partition(":")[0] in set_keys and fact not in new)
        for key, items in by_key.items():
            best_by_fact = {}
            for weight, fact in items:
                best_by_fact[fact] = max(best_by_fact.get(fact, 0.), weight)
            ranked = sorted(((weight, fact) for fact, weight in best_by_fact.items()), reverse=True)
            if len(ranked) >= 2 and ranked[0][0] - ranked[1][0] <= 1e-3:
                continue
            best_weight, best_fact = ranked[0]
            accepted[best_fact] = best_weight
            removed.update(fact for fact in facts if fact.partition(":")[0] == key and fact != best_fact)
        count = int(moved.sum())
        if accepted:
            return DeltaReadout("partial_delta", sum(accepted.values()) / len(accepted),
                                tuple(sorted(accepted)), tuple(sorted(removed)),
                                tuple(sorted(kept - removed)), count)
        if not count and kept:
            return DeltaReadout("no_change", self.cfg.min_support, preserved=tuple(sorted(kept)))
        return DeltaReadout("uncertain", preserved=tuple(sorted(kept)), changed_slots=count)


class SphericalSlotMemory:
    name = "slot_memory"

    def __init__(self, cfg, readout, embedder, *, exact_cos=.94, exact_jaccard=.85):
        self.cfg, self.readout, self.embed = cfg, readout, embedder
        self.exact_cos, self.exact_jaccard = exact_cos, exact_jaccard
        self.reset(clear_all=True)

    def reset(self, *, clear_all):
        if clear_all:
            self.replay = SphericalReplay(self.cfg, self.embed, self.exact_cos, self.exact_jaccard)
            self.nodes = {}
            self.next_id = 0
            self.last_address = None
        self.pending, self.skipped = 0, 0
        self._indexed = None

    def _find(self, embedding, facts):
        if not self.nodes or not facts:
            return None
        nodes = tuple(self.nodes.values())
        cosine = torch.stack([node.embedding for node in nodes]) @ embedding
        eligible = [(float(cosine[i]), node.id) for i, node in enumerate(nodes)
                    if float(cosine[i]) >= self.exact_cos and jaccard(facts, node.facts) >= self.exact_jaccard]
        return self.nodes[max(eligible)[1]] if eligible else None

    def _bind(self, card, embedding, address):
        facts = frozenset(card.normalized_facts())
        node = self._find(embedding, facts)
        if node is None:
            node = StateNode(self.next_id, address, facts, embedding, card)
            self.nodes[node.id] = node
            self.next_id += 1
        return node

    def record(self, previous, action, following, address, summary=""):
        if self.last_address is not None and address <= self.last_address:
            raise ValueError("Slot memory requires increasing transition addresses")
        self.last_address = address
        if not previous.valid or not following.valid:
            self.skipped += 1
            return
        src, tgt = self.embed.encode(previous), self.embed.encode(following)
        source = self._bind(previous, src, address)
        target = self._bind(following, tgt, (address[0], address[1] + 1))
        self.replay.append(SphericalEdge(address, source.id, target.id, src, tgt,
                                        frozenset(previous.normalized_facts()),
                                        frozenset(following.normalized_facts()), action, summary))
        self.pending += 1
        if self.pending >= self.cfg.memory_batch:
            self.replay.train(self.cfg.online_replay_steps)
            self.pending = 0
        if len(self.replay.buffer.edges) == self.cfg.replay_capacity:
            visible = {key for edge in self.replay.buffer.edges for key in (edge.source_id, edge.target_id)}
            self.nodes = {key: node for key, node in self.nodes.items() if key in visible}
        self._indexed = None

    def write_and_maintain(self, feedback):
        self.record(feedback.prev_perception, feedback.action_name, feedback.next_perception,
                    feedback.prev_obs.address, feedback.verified_summary)

    def on_episode_end(self, episode_id, trajectory, metrics):
        if self.pending:
            self.replay.train(self.cfg.online_replay_steps)
        result = self.replay.train(self.cfg.episode_replay_steps, report=True)
        self.pending = 0
        self._indexed = None
        return {**result, "optimizer_steps": self.replay.steps,
                "observed_edges": len(self.replay.buffer.edges), "invalid_card_edges": self.skipped}

    def _causal(self, address):
        if self.last_address is not None and address <= self.last_address:
            raise ValueError("Memory queries require the current observation or a later step")

    @torch.no_grad()
    def context(self, card):
        vector = self.embed.encode(card)
        source = self._find(vector, frozenset(card.normalized_facts()))
        if self._indexed is None:
            nodes = list(self.nodes.values())
            model = self.replay.model
            coords = model.encode(torch.stack([n.embedding for n in nodes])) if nodes else None
            index = defaultdict(list)
            addresses = {}
            seen_actions = set()
            for edge in self.replay.buffer.edges:
                index[edge.source_id, edge.action].append(edge)
                addresses[edge.address] = edge
                seen_actions.add(edge.action)
            self._indexed = (SelectiveRolloutReadout(self.readout, nodes, coords, self.cfg.soft_temperature),
                             index, addresses, frozenset(seen_actions))
        return source, self.replay.model.encode(source.embedding if source is not None else vector), self._indexed

    def _witnesses(self, source, actions, context):
        if source is None:
            return []
        _, graph, addresses = context[:3]
        found = []
        for edge in graph.get((source.id, actions[0]), []):
            sequence = [edge]
            for offset, action in enumerate(actions[1:], 1):
                nxt = addresses.get((edge.address[0], edge.address[1] + offset))
                if nxt is None or nxt.action != action or nxt.source_id != sequence[-1].target_id:
                    break
                sequence.append(nxt)
            if len(sequence) == len(actions):
                found.append(sequence[-1])
        return found

    def _forecast(self, actions, source, start, end, facts, context):
        reader, _, _ = context[:3]
        seen_actions = context[3] if len(context) > 3 else None
        witnesses = self._witnesses(source, actions, context)
        if witnesses:
            outcomes = Counter((edge.target_facts for edge in witnesses))
            after, count = outcomes.most_common(1)[0]
            # Keep the historical ambiguity visible rather than predicting a majority outcome with certainty.
            if len(outcomes) == 1:
                edge = witnesses[-1]
                agreement = None
                if len(actions) > 1 and self.replay.steps >= self.cfg.warmup_steps:
                    observed = self.replay.model.encode(edge.target)
                    agreement = float((observed * end).sum(-1).mean()) >= self.readout.path_similarity
                record = delta(facts, after, "observed", count / len(witnesses),
                               target=edge.target_id)
                details = {"episode_id": edge.address[0], "step_id": edge.address[1],
                           "summary": edge.summary}
                if agreement is not None:
                    details["path_agreement"] = agreement
                return record, details
            return DeltaReadout("uncertain"), {"observed_outcomes": len(outcomes)}
        if self.replay.steps < self.cfg.warmup_steps:
            return DeltaReadout("uncertain"), {}
        if seen_actions is not None and any(action not in seen_actions for action in actions):
            return DeltaReadout("uncertain"), {}
        prediction = reader.decode(start, end, facts)
        # Reordered paths support comparisons only when an alternative has
        # actually been witnessed from this source and its endpoint is compatible.
        if len(actions) >= 2 and prediction.target is not None:
            reordered = tuple(reversed(actions))
            alternatives = self._witnesses(source, reordered, context) if reordered != actions else []
            equivalent = [edge for edge in alternatives if edge.target_id == prediction.target]
            if equivalent:
                endpoint = self.replay.model.encode(equivalent[-1].target)
                agrees = float((endpoint * end).sum(-1).mean()) >= self.readout.path_similarity
                if not agrees:
                    return DeltaReadout("uncertain"), {"path_agreement": False}
                return prediction, {"path_agreement": True}
        return prediction, {}

    @torch.no_grad()
    def predict(self, card, actions):
        source, initial, context = self.context(card)
        end = initial
        for vector in self.replay.action_vectors(actions):
            end, _ = self.replay.model.step(end, vector)
        return self._forecast(actions, source, initial, end, frozenset(card.normalized_facts()), context)[0]

    @torch.no_grad()
    def rollout(self, obs, card, sequences, depth):
        self._causal(obs.address)
        if not card.valid:
            return []
        facts = frozenset(card.normalized_facts())
        source, initial, context = self.context(card)
        rows = []
        for sequence in sequences:
            actions = tuple(sequence[:min(depth, self.readout.rollout_depth)])
            end = initial
            for vector in self.replay.action_vectors(actions):
                end, _ = self.replay.model.step(end, vector)
            result, witness = self._forecast(actions, source, initial, end, facts, context)
            rows.append({"sequence": actions, **result.evidence(), **witness})
        return rows

    @torch.no_grad()
    def build_local_evidence(self, obs, card):
        self._causal(obs.address)
        if not card.valid:
            return []
        source, initial, context = self.context(card)
        facts = frozenset(card.normalized_facts())
        actions = obs.legal_actions
        action_order = {name: i for i, name in enumerate(actions)}
        vectors = self.replay.action_vectors(actions)
        beam = [((), initial)]
        depth0_rows, depth2_rows, unknown, no_change_actions = [], [], [], []
        for depth in range(self.readout.rollout_depth):
            candidates, unresolved = [], []
            for prefix, current in beam:
                coords, _ = self.replay.model.step(current.expand(len(actions), *current.shape), vectors)
                for action, end in zip(actions, coords):
                    sequence = (*prefix, action)
                    result, metadata = self._forecast(sequence, source, initial, end, facts, context)
                    if result.mode != "uncertain":
                        if depth == 0 and (
                            result.mode == "no_change"
                            or (result.mode == "observed" and not result.added and not result.removed and action == "noop")
                        ):
                            no_change_actions.append(action)
                            continue
                        entry = {"sequence": sequence, **result.evidence(), **metadata}
                        summary = metadata.get("summary", "")
                        expandable = (
                            bool(result.added or result.removed)
                            or ("effective" in summary and "ineffective" not in summary)
                        )
                        if depth == 0:
                            depth0_rows.append(entry)
                        if expandable:
                            candidates.append((sequence, end, result.confidence, entry))
                    else:
                        if depth == 0:
                            unknown.append(action)
                        novelty = float((1 - (current * end).sum(-1)).mean())
                        unresolved.append((sequence, end, novelty, None))
            candidates.sort(key=lambda candidate: -candidate[2])
            unresolved.sort(key=lambda candidate: -candidate[2])
            selected = candidates[:self.readout.beam_width]
            # Keep room for a novel intermediate that cannot yet be decoded.
            if depth + 1 < self.readout.rollout_depth and unresolved:
                available = max(1, self.readout.beam_width - len(selected))
                selected = selected[:self.readout.beam_width - available] + unresolved[:available]
            if depth:
                depth2_rows.extend(
                    item[3] for item in sorted(selected, key=lambda item: tuple(
                        action_order[action] for action in item[0]))
                    if item[3] is not None and item[3].get("type") != "no_change"
                )
            beam = [(sequence, end) for sequence, end, _, _ in selected]
            if not beam:
                break

        def _rank(entry):
            has_delta = bool(entry.get("added") or entry.get("removed"))
            summary = entry.get("summary", "")
            effective_obs = (entry.get("type") == "observed"
                             and "effective" in summary and "ineffective" not in summary)
            tier = 0 if has_delta else (1 if effective_obs else 2)
            return (tier, -float(entry.get("confidence", 0.0)), action_order[entry["sequence"][0]])

        depth0_rows.sort(key=_rank)
        rows = depth0_rows + depth2_rows
        if no_change_actions:
            rows.append({"no_change_actions": no_change_actions})
        if unknown:
            rows.append({"uncertain_actions": unknown})
        return rows

    @torch.no_grad()
    def search(self, obs, card, query, top_k):
        self._causal(obs.address)
        if not self.nodes or not card.valid:
            return []
        vector = self.embed.encode(card)
        if query.strip():
            vector = .75 * vector + .25 * self.embed([query])[0]
        nodes = tuple(self.nodes.values())
        matches = (torch.stack([n.embedding for n in nodes]) @ vector).argsort(descending=True)[:top_k]
        return [{"episode_id": nodes[i].address[0], "step_id": nodes[i].address[1],
                 "state_facts": sorted(nodes[i].facts), "type": "observed_card"}
                for i in matches.tolist()]

    def save(self, path):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.cfg.model_dump(),
            "readout": self.readout.model_dump(),
            "exact_cos": self.exact_cos,
            "exact_jaccard": self.exact_jaccard,
            "steps": self.replay.steps,
            "next_id": self.next_id,
            "last_address": self.last_address,
            "skipped": self.skipped,
            "pending": self.pending,
            "actions": {k: v.detach().cpu() for k, v in self.replay.actions.items()},
            "model_state": {k: v.detach().cpu() for k, v in self.replay.model.state_dict().items()},
            "optimizer_state": self.replay.optimizer.state_dict(),
            "nodes": [
                {
                    "id": node.id,
                    "address": node.address,
                    "facts": tuple(sorted(node.facts)),
                    "embedding": node.embedding.detach().cpu(),
                    "card": asdict(node.card) if hasattr(node.card, "__dataclass_fields__") else node.card,
                }
                for node in self.nodes.values()
            ],
            "edges": [
                {
                    "address": edge.address,
                    "source_id": edge.source_id,
                    "target_id": edge.target_id,
                    "source": edge.source.detach().cpu(),
                    "target": edge.target.detach().cpu(),
                    "source_facts": tuple(sorted(edge.source_facts)),
                    "target_facts": tuple(sorted(edge.target_facts)),
                    "action": edge.action,
                    "summary": edge.summary,
                    "priority": edge.priority,
                }
                for edge in self.replay.buffer.edges
            ],
        }
        torch.save(payload, target)

    def load(self, path):
        state = torch.load(Path(path), map_location="cpu", weights_only=False)
        raw_cfg = dict(state["config"])
        if "action_vector.weight" in state["model_state"]:
            raw_cfg.setdefault("encoder_type", "mlp")
            raw_cfg.setdefault("dynamics_type", "additive")
        loaded_cfg = SphericalSlotConfig.model_validate(raw_cfg)
        if loaded_cfg != self.cfg:
            self.cfg = loaded_cfg
        self.readout = ReadoutConfig.model_validate(state["readout"])
        self.exact_cos = float(state["exact_cos"])
        self.exact_jaccard = float(state["exact_jaccard"])
        self.reset(clear_all=True)
        self.replay.model.load_state_dict(state["model_state"])
        self.replay.optimizer.load_state_dict(state["optimizer_state"])
        self.replay.steps = int(state["steps"])
        self.replay.actions = dict(state.get("actions", {}))
        self.next_id = int(state["next_id"])
        self.last_address = tuple(state["last_address"]) if state["last_address"] is not None else None
        self.skipped = int(state["skipped"])
        self.pending = int(state.get("pending", 0))
        for item in state["nodes"]:
            raw_card = item["card"]
            if isinstance(raw_card, dict):
                anchor = raw_card.get("visual_anchor")
                if isinstance(anchor, dict):
                    anchor = VisualAnchor(**anchor)
                card_obj = UniversalStateCard(
                    raw_card["view_context"], tuple(raw_card["agent_state"]),
                    tuple(raw_card["world_facts"]), tuple(raw_card.get("uncertainties", ())),
                    raw_card.get("last_delta", ""), anchor, bool(raw_card.get("valid", True)),
                )
            else:
                card_obj = raw_card
            self.nodes[item["id"]] = StateNode(
                item["id"], tuple(item["address"]), frozenset(item["facts"]), item["embedding"], card_obj
            )
        for row in state["edges"]:
            self.replay.buffer.edges.append(SphericalEdge(
                tuple(row["address"]), row["source_id"], row["target_id"],
                row["source"], row["target"],
                frozenset(row["source_facts"]), frozenset(row["target_facts"]),
                row["action"], row.get("summary", ""), float(row.get("priority", 1.0)),
            ))
        self._indexed = None
        return self
