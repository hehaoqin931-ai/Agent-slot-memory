"""Shared action-conditioned phase learner, topological multigraph, and bounded transition replay."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import heapq

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from experiments.slot_memory_map.slot_memory import PhaseBinder, local_embedding
from experiments.slot_memory_map.transition_map import phase_features, wrap


Address = tuple[str, int]


def _is_blocked_feedback(feedback: str) -> bool:
    if not feedback:
        return False
    lowered = feedback.casefold()
    return '"result": "blocked"' in lowered or '"result":"blocked"' in lowered or lowered.strip() == "blocked"


@dataclass
class MemoryNode:
    vector: Tensor
    observation: Tensor
    text: str
    landmarks: list[dict]
    content: Tensor
    feedback: str = ""
    canonical: Tensor | None = None
    semantic: Tensor | None = None
    landmark_vector: Tensor | None = None
    schema_slots: dict[str, str] | None = None
    is_anchor: bool = True


@dataclass(frozen=True)
class MemoryEdge:
    source: Address
    action: str
    target: Address


class ActionSlotBinder(PhaseBinder):
    def __init__(self, width, action_width, slots):
        super().__init__(width, slots)
        self.control = nn.Linear(action_width, slots)
        self.transition = nn.Sequential(nn.Linear(3 * slots, 128), nn.GELU(), nn.Linear(128, slots))

    def predict(self, phase, action):
        control = self.control(action)
        delta = self.transition(torch.cat((phase_features(phase), control), dim=-1))
        return wrap(phase + control + delta)


class SlotBank:
    """A bank is owned by one episode or shared by serial episodes of one domain.

    Maintains both the exact per-step audit trace (`nodes`, `outgoing`) and a
    merged topological multigraph (`state_vectors`, `graph_edges`, `blocked_actions`)
    for cross-trajectory route stitching, loop closure, and multi-hop planning.
    """

    def __init__(self, updates, replay_capacity, replay_samples, merge_threshold: float = 0.985, *,
                 encoder=None, landmark_merge_threshold=0.88, spatial_merge_floor=0.78,
                 schema_merge_threshold=0.86, seed=0):
        self.embed = local_embedding()
        self.encoder = encoder
        self.landmark_merge_threshold = landmark_merge_threshold
        self.spatial_merge_floor = spatial_merge_floor
        self.state_landmarks = {}
        self.schema_merge_threshold = schema_merge_threshold
        self.macro_replay = deque(maxlen=replay_capacity)
        self.macro_traces = set()
        self.macro_edges = defaultdict(lambda: defaultdict(Counter))
        self.action_embed = local_embedding(128)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.binder = ActionSlotBinder(3 * self.embed.width, 2 * self.action_embed.width, 8)
        self.optimizer = torch.optim.AdamW(self.binder.parameters(), lr=0.003)
        self.generator = torch.Generator().manual_seed(seed)
        self.nodes: dict[Address, MemoryNode] = {}
        self.outgoing: dict[Address, MemoryEdge] = {}
        self.replay: deque[MemoryEdge] = deque(maxlen=replay_capacity)
        self.updates = updates
        self.replay_samples = replay_samples
        self.merge_threshold = merge_threshold
        self.optimizer_steps = 0
        self._action_cache: dict[str, Tensor] = {}
        self._index = None

        # Topological state-merged multigraph
        self._next_state_id = 0
        self.state_vectors: dict[str, Tensor] = {}
        self.state_members: dict[str, list[Address]] = defaultdict(list)
        self.address_to_state: dict[Address, str] = {}
        self.graph_edges: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        self.reversible_edges: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        self.blocked_actions: dict[str, set[str]] = defaultdict(set)
        self._recorded_edges: set[tuple[Address, str, Address]] = set()

    def state_dict(self) -> dict:
        def plain_counters(nested):
            return {key: {action: dict(counter) for action, counter in actions.items()}
                    for key, actions in nested.items()}
        return {
            'format': 'slotbank-v1',
            'nodes': {addr: {'vector': node.vector, 'observation': node.observation,
                             'text': node.text, 'landmarks': node.landmarks, 'content': node.content,
                             'feedback': node.feedback, 'canonical': node.canonical,
                             'semantic': node.semantic, 'landmark_vector': node.landmark_vector,
                             'schema_slots': node.schema_slots, 'is_anchor': node.is_anchor}
                      for addr, node in self.nodes.items()},
            'outgoing': dict(self.outgoing),
            'replay': list(self.replay),
            'macro_replay': list(self.macro_replay),
            'macro_traces': set(self.macro_traces),
            'macro_edges': plain_counters(self.macro_edges),
            'optimizer_steps': self.optimizer_steps,
            'next_state_id': self._next_state_id,
            'state_vectors': dict(self.state_vectors),
            'state_members': {key: list(value) for key, value in self.state_members.items()},
            'address_to_state': dict(self.address_to_state),
            'graph_edges': plain_counters(self.graph_edges),
            'reversible_edges': plain_counters(self.reversible_edges),
            'blocked_actions': {key: set(value) for key, value in self.blocked_actions.items()},
            'recorded_edges': set(self._recorded_edges),
            'state_landmarks': dict(self.state_landmarks),
            'binder': self.binder.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore a bank produced by state_dict.

        The incoming structures are deep-copied so multiple streams can warm-start
        from the same serialized state without sharing tensors or containers.
        """
        import copy
        if state.get('format') != 'slotbank-v1':
            raise ValueError(f"unsupported slot bank format: {state.get('format')}")
        state = copy.deepcopy(state)
        self.nodes = {addr: MemoryNode(**fields) for addr, fields in state['nodes'].items()}
        self.outgoing = dict(state['outgoing'])
        self.replay = deque(state['replay'], maxlen=self.replay.maxlen)
        self.macro_replay = deque(state['macro_replay'], maxlen=self.macro_replay.maxlen)
        self.macro_traces = set(state['macro_traces'])

        def nested_counters(plain):
            return defaultdict(lambda: defaultdict(Counter),
                               {key: defaultdict(Counter, {item: Counter(counter)
                                                           for item, counter in inner.items()})
                                for key, inner in plain.items()})
        self.macro_edges = nested_counters(state['macro_edges'])
        self.optimizer_steps = state['optimizer_steps']
        self._next_state_id = state['next_state_id']
        self.state_vectors = dict(state['state_vectors'])
        self.state_members = defaultdict(list, state['state_members'])
        self.address_to_state = dict(state['address_to_state'])
        self.graph_edges = nested_counters(state['graph_edges'])
        self.reversible_edges = nested_counters(state['reversible_edges'])
        self.blocked_actions = defaultdict(set, state['blocked_actions'])
        self._recorded_edges = set(state['recorded_edges'])
        self.state_landmarks = dict(state['state_landmarks'])
        self.binder.load_state_dict(state['binder'])
        self._index = None

    @staticmethod
    def _canonical_unit(node: MemoryNode) -> Tensor:
        vec = node.canonical if node.canonical is not None else node.observation
        norm = float(vec.norm())
        return vec / norm if norm > 1e-8 else vec

    @torch.inference_mode()
    def match_state(self, canonical_vector: Tensor, eligible_states: set[str] | None = None, *, landmark=None, schema=None) -> tuple[str | None, float]:
        ids = [sid for sid in self.state_vectors if eligible_states is None or sid in eligible_states]
        if schema is not None:
            ids = [sid for sid in ids if self._compatible_schema(schema, self.nodes[self.state_members[sid][0]])]
        if not ids:
            return None, 0.0
        norm = float(canonical_vector.norm())
        query = canonical_vector / norm if norm > 1e-8 else canonical_vector
        protos = torch.stack([self.state_vectors[sid] for sid in ids])
        sims = protos @ query
        accepted = sims >= (self.schema_merge_threshold if schema is not None else self.merge_threshold)
        if landmark is not None:
            for i, sid in enumerate(ids):
                anchor = self.state_landmarks.get(sid)
                if anchor is not None and float(anchor @ landmark) >= self.landmark_merge_threshold:
                    # Independently check the spatial half so semantic agreement
                    # cannot by itself merge two distinct headings.
                    spatial = nn.functional.cosine_similarity(query[256:], protos[i, 256:], dim=0)
                    accepted[i] |= sims[i] >= self.spatial_merge_floor and spatial >= self.spatial_merge_floor
        if accepted.any():
            best_idx = int(sims.masked_fill(~accepted, -torch.inf).argmax())
            return ids[best_idx], float(sims[best_idx])
        best_idx = int(sims.argmax())
        best_score = float(sims[best_idx])
        return None, best_score

    @staticmethod
    def _compatible_schema(schema, node):
        other = node.schema_slots
        if not node.is_anchor or other is None:
            return False
        if schema.get("view_exits") and other.get("view_exits") and schema["view_exits"] != other["view_exits"]:
            return False
        return not (schema.get("place_signature") and other.get("place_signature")
                    and schema["place_signature"] != other["place_signature"])

    def _assign_state(self, address: Address, node: MemoryNode) -> str:
        if address in self.address_to_state:
            return self.address_to_state[address]
        cvec = self._canonical_unit(node)
        state_id = None
        if node.is_anchor:
            state_id, _ = self.match_state(cvec, landmark=node.landmark_vector, schema=node.schema_slots)
        if state_id is None:
            state_id = f"S{self._next_state_id:04d}"
            self._next_state_id += 1
            self.state_vectors[state_id] = cvec
        else:
            # Running mean prototype keeps merged state stable across minor jitter.
            n = len(self.state_members[state_id])
            updated = self.state_vectors[state_id] * n + cvec
            unorm = float(updated.norm())
            if unorm > 1e-8:
                self.state_vectors[state_id] = updated / unorm
        self.address_to_state[address] = state_id
        self.state_members[state_id].append(address)
        if node.landmark_vector is not None:
            anchors = [self.nodes[item].landmark_vector for item in self.state_members[state_id]
                       if self.nodes[item].landmark_vector is not None]
            self.state_landmarks[state_id] = nn.functional.normalize(torch.stack(anchors).mean(0), dim=0)
        return state_id

    def _record_multigraph_edge(self, edge: MemoryEdge):
        triple = (edge.source, edge.action, edge.target)
        if triple in self._recorded_edges:
            return
        self._recorded_edges.add(triple)
        src_state = self.address_to_state[edge.source]
        dst_state = self.address_to_state[edge.target]
        dst_node = self.nodes[edge.target]
        if _is_blocked_feedback(dst_node.feedback):
            self.blocked_actions[src_state].add(edge.action)
            self.graph_edges[src_state][edge.action][src_state] += 1
            return
        self.graph_edges[src_state][edge.action][dst_state] += 1
        if edge.action in {"LEFT", "RIGHT"} and dst_state != src_state:
            inverse = "RIGHT" if edge.action == "LEFT" else "LEFT"
            self.reversible_edges[dst_state][inverse][src_state] += 1

    def action_vectors(self, actions):
        commands = [" ".join(action.casefold().split()) for action in actions]
        if not commands:
            return torch.empty((0, 2 * self.action_embed.width))
        missing = list(dict.fromkeys(c for c in commands if c not in self._action_cache))
        if missing:
            verbs = [command.partition(" ")[0] for command in missing]
            encoded = torch.cat((self.action_embed(missing), self.action_embed(verbs)), dim=-1)
            for cmd, vec in zip(missing, encoded):
                self._action_cache[cmd] = vec
        return torch.stack([self._action_cache[c] for c in commands])

    @torch.inference_mode()
    def index(self):
        if self._index is None:
            keys = list(self.nodes)
            vectors = torch.stack([self.nodes[key].vector for key in keys])
            observations = torch.stack([self.nodes[key].observation for key in keys])
            phases = self.binder.bind(vectors)
            self._index = keys, {key: i for i, key in enumerate(keys)}, phases, observations
        return self._index

    def add(self, nodes, edges, defer_training=False):
        rebind = any(address in self.nodes and (
            (node.landmark_vector is not None and self.nodes[address].landmark_vector is None)
            or (node.schema_slots is not None and node.schema_slots != self.nodes[address].schema_slots))
            for address, node in nodes.items())
        self.nodes.update(nodes)
        self.outgoing.update((edge.source, edge) for edge in edges)
        if rebind:
            self._rebuild_multigraph(reassign=True)
        for address, node in nodes.items():
            self._assign_state(address, node)
        for edge in edges:
            self._record_multigraph_edge(edge)
        self._index = None
        stats = {"new_edges": len(edges), "optimizer_steps": 0, "replayed_edges": 0,
                 "cross_episode_replayed_edges": 0, "mean_phase_shift_rad": 0.0}
        if defer_training:
            return stats
        if edges and self.updates:
            current_episode = edges[0].source[0]
            pool = [*self.replay, *self.macro_replay]
            older = [edge for edge in pool if edge.source[0] != current_episode]
            same_episode = [edge for edge in pool if edge.source[0] == current_episode]
            replay = self._sample(older, self.replay_samples)
            replay += self._sample(same_episode, self.replay_samples - len(replay))
            movement = self._fit(edges + replay, len(edges), self.updates)
            stats.update(optimizer_steps=self.updates, replayed_edges=len(replay),
                         cross_episode_replayed_edges=sum(e.source[0] != current_episode for e in replay),
                         mean_phase_shift_rad=movement)
        self.replay.extend(edges)
        return stats

    def consolidate(self, edges, replay_passes):
        """Learn the completed rollout once, then replay only earlier rollouts."""
        stats = {"new_edges": len(edges), "fresh_optimizer_steps": 0, "optimizer_steps": 0,
                 "replay_passes": 0, "replayed_edges": 0, "cross_episode_replayed_edges": 0,
                 "mean_phase_shift_rad": 0.0}
        if not edges:
            return stats
        if not self.updates:
            self.replay.extend(edges)
            return stats
        episode = edges[0].source[0]
        past = [*self.replay, *(edge for edge in self.macro_replay if edge.source[0] != episode)]
        fresh = [*edges, *(edge for edge in self.macro_replay if edge.source[0] == episode)]
        movement = self._fit(fresh, len(fresh), 1)
        stats.update(fresh_optimizer_steps=1, optimizer_steps=1, mean_phase_shift_rad=movement)
        batch = self._sample(past, self.replay_samples) if replay_passes else []
        if batch and replay_passes:
            self._fit(batch, len(batch), replay_passes)
            stats["optimizer_steps"] += replay_passes
            stats["replay_passes"] += replay_passes
            stats["replayed_edges"] += replay_passes * len(batch)
        stats["cross_episode_replayed_edges"] = stats["replayed_edges"]
        self.replay.extend(edges)
        self._index = None
        return stats

    def _sample(self, edges, count):
        if len(edges) <= count:
            return edges
        selection = torch.randperm(len(edges), generator=self.generator)[:count].tolist()
        return [edges[index] for index in selection]

    def _fit(self, edges, fresh_count, updates):
        keys = list(dict.fromkeys(key for edge in edges for key in (edge.source, edge.target)))
        rows = {key: i for i, key in enumerate(keys)}
        vectors = torch.stack([self.nodes[key].vector for key in keys])
        source = torch.tensor([rows[edge.source] for edge in edges])
        target = torch.tensor([rows[edge.target] for edge in edges])
        actions = self.action_vectors([edge.action for edge in edges])
        with torch.no_grad():
            before = self.binder.bind(vectors)
            # Duplicate public histories are equivalent candidates, not false negatives.
            _, groups = torch.unique(vectors, dim=0, return_inverse=True)
            aliases = groups[target, None] == groups[None, :]
        for _ in range(updates):
            phases = self.binder.bind(vectors)
            prediction = self.binder.predict(phases[source], actions)
            logits = phase_features(prediction) @ phase_features(phases).T / 0.08
            positives = logits.masked_fill(~aliases, -torch.inf)
            losses = (logits.logsumexp(dim=-1) - positives.logsumexp(dim=-1)
                      + (1 - (prediction - phases[target]).cos()).mean(dim=-1))
            loss = losses[:fresh_count].mean()
            if fresh_count < len(edges):
                loss = 0.5 * (loss + losses[fresh_count:].mean())
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        self.optimizer_steps += updates
        with torch.no_grad():
            return float(wrap(self.binder.bind(vectors) - before).abs().mean())

    def add_macro_edge(self, source, actions, target, *, train=False, defer_training=False):
        trace = (source, actions, target)
        if trace not in self.macro_traces:
            self.macro_traces.add(trace)
            self.macro_edges[self.address_to_state[source]][actions][self.address_to_state[target]] += 1
            if train and self.updates:
                example = MemoryEdge(source, " ; ".join(actions), target)
                self.macro_replay.append(example)
                if not defer_training:
                    self._fit([example], 1, self.updates)
                    return self.updates
        return 0

    def _rebuild_multigraph(self, *, reassign=False):
        old_assign = {} if reassign or self.encoder is not None else dict(self.address_to_state)
        old_vecs = dict(self.state_vectors)
        self.state_vectors = {}
        self.state_landmarks = {}
        self.state_members = defaultdict(list)
        self.address_to_state = {}
        self.graph_edges = defaultdict(lambda: defaultdict(Counter))
        self.reversible_edges = defaultdict(lambda: defaultdict(Counter))
        self.blocked_actions = defaultdict(set)
        self._recorded_edges = set()

        for address, node in self.nodes.items():
            sid = old_assign.get(address)
            if sid is not None:
                if sid not in self.state_vectors:
                    self.state_vectors[sid] = old_vecs.get(sid, self._canonical_unit(node))
                self.address_to_state[address] = sid
                self.state_members[sid].append(address)
            else:
                self._assign_state(address, node)
        for edge in self.outgoing.values():
            if edge.source in self.nodes and edge.target in self.nodes:
                self._record_multigraph_edge(edge)

        traces = self.macro_traces
        self.macro_traces = set()
        self.macro_edges.clear()
        for source, actions, target in sorted(traces):
            if source in self.nodes and target in self.nodes:
                self.add_macro_edge(source, actions, target)

    def finish_episode(self):
        # Keep actual edge endpoints together. The per-episode archive retains the full trace.
        keep = {key for edge in self.replay for key in (edge.source, edge.target)}
        keep.update(key for edge in self.macro_replay for key in (edge.source, edge.target))
        self.nodes = {key: node for key, node in self.nodes.items() if key in keep}
        self.outgoing = {edge.source: edge for edge in self.replay}
        self._rebuild_multigraph()
        self._index = None

    def eligible_states(self, current_episode: str, step: int) -> dict[str, Address]:
        """Return all topological states having at least one causal member (< step in current episode)."""
        reps: dict[str, Address] = {}
        for sid, members in self.state_members.items():
            for ep, idx in reversed(members):
                if (ep, idx) in self.nodes and (ep != current_episode or idx < step):
                    reps[sid] = (ep, idx)
                    break
        return reps

    @torch.inference_mode()
    def plan(
        self,
        start_states: list[str],
        goal_states: set[str],
        *,
        eligible_states: set[str] | None = None,
        max_hops: int = 16,
        allow_reversible: bool = True,
        allow_inferred: bool = False,
        warmup_steps: int = 32,
        ratio_gate: float = 0.7,
        candidate_actions: tuple[str, ...] | list[str] = (),
    ) -> dict | None:
        """Multi-hop Dijkstra planner over observed multigraph, reversible turns,
        and optional warmup+ratio-gated phase-inferred bridges (never written to graph).
        """
        if not start_states or not goal_states:
            return None
        valid_states = eligible_states if eligible_states is not None else set(self.state_vectors)
        goals = goal_states & valid_states
        if not goals:
            return None

        use_infer = (
            allow_inferred
            and self.optimizer_steps >= warmup_steps
            and len(valid_states) >= 2
            and bool(candidate_actions)
        )
        state_list = sorted(valid_states)
        state_phases = None
        state_phase_feats = None
        if use_infer:
            _, rows, phases, _ = self.index()
            rep_phases = []
            for sid in state_list:
                member = next(a for a in reversed(self.state_members[sid]) if a in rows)
                rep_phases.append(phases[rows[member]])
            state_phases = {sid: p for sid, p in zip(state_list, rep_phases)}
            state_phase_feats = phase_features(torch.stack(rep_phases))

        best_cost: dict[str, tuple[int, int]] = {}
        parent: dict[str, tuple[str, str, bool] | None] = {}
        heap: list[tuple[int, int, int, str]] = []
        tie = 0
        for s in start_states:
            if s in valid_states and s not in best_cost:
                best_cost[s] = (0, 0)
                parent[s] = None
                heapq.heappush(heap, (0, 0, tie, s))
                tie += 1

        slots = self.binder.slots
        while heap:
            inf_hops, hops, _, cur = heapq.heappop(heap)
            if (inf_hops, hops) > best_cost.get(cur, (max_hops + 1, max_hops + 1)):
                continue
            if cur in goals:
                actions, states = [], [cur]
                cursor = cur
                while (step_info := parent[cursor]) is not None:
                    prev_s, act, _ = step_info
                    actions.extend(reversed(act) if isinstance(act, tuple) else (act,))
                    states.append(prev_s)
                    cursor = prev_s
                actions.reverse()
                states.reverse()
                return {
                    "start_state": states[0],
                    "target_state": cur,
                    "actions": actions,
                    "states": states,
                    "inferred_hops": inf_hops,
                }
            if hops >= max_hops:
                continue

            tried = set()
            for action, outcomes in sorted(self.graph_edges.get(cur, {}).items()):
                tried.add(action)
                if action in self.blocked_actions.get(cur, ()):
                    non_self = [(dst, c) for dst, c in outcomes.items() if dst != cur and dst in valid_states]
                    if not non_self:
                        continue
                    dst = max(non_self, key=lambda item: item[1])[0]
                else:
                    candidates = [(dst, c) for dst, c in outcomes.items() if dst != cur and dst in valid_states]
                    if not candidates:
                        continue
                    dst = max(candidates, key=lambda item: item[1])[0]
                nxt_cost = (inf_hops, hops + 1)
                if nxt_cost < best_cost.get(dst, (max_hops + 1, max_hops + 1)):
                    best_cost[dst] = nxt_cost
                    parent[dst] = (cur, action, False)
                    heapq.heappush(heap, (nxt_cost[0], nxt_cost[1], tie, dst))
                    tie += 1

            for sequence, outcomes in sorted(self.macro_edges.get(cur, {}).items()):
                candidates = [(dst, count) for dst, count in outcomes.items()
                              if dst != cur and dst in valid_states]
                if not candidates or hops + len(sequence) > max_hops:
                    continue
                dst = max(candidates, key=lambda item: item[1])[0]
                nxt_cost = (inf_hops, hops + len(sequence))
                if nxt_cost < best_cost.get(dst, (max_hops + 1, max_hops + 1)):
                    best_cost[dst] = nxt_cost
                    parent[dst] = (cur, sequence, False)
                    heapq.heappush(heap, (*nxt_cost, tie, dst))
                    tie += 1

            if allow_reversible:
                for action, outcomes in sorted(self.reversible_edges.get(cur, {}).items()):
                    if action in tried or action in self.blocked_actions.get(cur, ()):
                        continue
                    candidates = [(dst, c) for dst, c in outcomes.items() if dst != cur and dst in valid_states]
                    if not candidates:
                        continue
                    dst = max(candidates, key=lambda item: item[1])[0]
                    tried.add(action)
                    nxt_cost = (inf_hops, hops + 1)
                    if nxt_cost < best_cost.get(dst, (max_hops + 1, max_hops + 1)):
                        best_cost[dst] = nxt_cost
                        parent[dst] = (cur, action, False)
                        heapq.heappush(heap, (nxt_cost[0], nxt_cost[1], tie, dst))
                        tie += 1

            if use_infer and state_phases is not None and state_phase_feats is not None:
                untried = [
                    a for a in candidate_actions
                    if a not in tried and a not in self.blocked_actions.get(cur, ())
                ]
                if untried:
                    act_vecs = self.action_vectors(untried)
                    src_phase = state_phases[cur].unsqueeze(0).expand(len(untried), -1)
                    preds = self.binder.predict(src_phase, act_vecs)
                    sims = phase_features(preds) @ state_phase_feats.T
                    top2_vals, top2_idx = sims.topk(min(2, len(state_list)), dim=-1)
                    top2_dist = (2.0 * (slots - top2_vals)).clamp_min(0.0).sqrt()
                    for idx_a, action in enumerate(untried):
                        if top2_dist.shape[-1] < 2:
                            continue
                        d1, d2 = float(top2_dist[idx_a, 0]), float(top2_dist[idx_a, 1])
                        dst = state_list[int(top2_idx[idx_a, 0])]
                        if dst != cur and d1 <= 0.65 and d1 <= ratio_gate * max(d2, 1e-6):
                            nxt_cost = (inf_hops + 1, hops + 1)
                            if nxt_cost < best_cost.get(dst, (max_hops + 1, max_hops + 1)):
                                best_cost[dst] = nxt_cost
                                parent[dst] = (cur, action, True)
                                heapq.heappush(heap, (nxt_cost[0], nxt_cost[1], tie, dst))
                                tie += 1
        return None

    def nearest_frontier(
        self,
        start_states: list[str],
        candidate_actions: tuple[str, ...] | list[str],
        *,
        eligible_states: set[str] | None = None,
        max_hops: int = 12,
        allow_reversible: bool = True,
    ) -> dict | None:
        """BFS along verified observed/reversible edges to the closest state with untried actions."""
        if not start_states or not candidate_actions:
            return None
        valid_states = eligible_states if eligible_states is not None else set(self.state_vectors)
        visited = set()
        queue = deque()
        for s in start_states:
            if s in valid_states and s not in visited:
                visited.add(s)
                queue.append((s, []))

        while queue:
            cur, path = queue.popleft()
            observed_acts = set(self.graph_edges.get(cur, {})) | self.blocked_actions.get(cur, set())
            untried = [a for a in candidate_actions if a not in observed_acts]
            if untried:
                return {
                    "target_state": cur,
                    "actions_to_frontier": path,
                    "untried_actions": untried,
                }
            if len(path) >= max_hops:
                continue
            neighbors = []
            for action, outcomes in sorted(self.graph_edges.get(cur, {}).items()):
                if action in self.blocked_actions.get(cur, ()):
                    continue
                cands = [(dst, c) for dst, c in outcomes.items() if dst != cur and dst in valid_states]
                if cands:
                    neighbors.append((action, max(cands, key=lambda item: item[1])[0]))
            if allow_reversible:
                seen_acts = {a for a, _ in neighbors}
                for action, outcomes in sorted(self.reversible_edges.get(cur, {}).items()):
                    if action in seen_acts or action in self.blocked_actions.get(cur, ()):
                        continue
                    cands = [(dst, c) for dst, c in outcomes.items() if dst != cur and dst in valid_states]
                    if cands:
                        neighbors.append((action, max(cands, key=lambda item: item[1])[0]))
            for action, dst in neighbors:
                if dst not in visited:
                    visited.add(dst)
                    queue.append((dst, [*path, action]))
        return None

    def graph_stats(self) -> dict:
        edge_count = sum(len(outcomes) for actions in self.graph_edges.values() for outcomes in actions.values())
        blocked_count = sum(len(acts) for acts in self.blocked_actions.values())
        return {
            "merged_states": len(self.state_vectors),
            "macro_edges": sum(len(outcomes) for edges in self.macro_edges.values()
                               for outcomes in edges.values()),
            "multigraph_edges": edge_count,
            "blocked_state_actions": blocked_count,
        }
