"""Causal trajectory ingest, topological relocalization, and evidence-backed reads."""

from __future__ import annotations

from collections import defaultdict, deque
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from .episodic_summary.contracts import Observation, Receipt, Trace
from .vlm_embedder import canonical as compose_canonical
from .slot_binding import MemoryEdge, MemoryNode, _is_blocked_feedback


_LOCOMOTION_COMMANDS = frozenset({"LEFT", "RIGHT", "FORWARD"})
_LOCOMOTION_RESULTS = frozenset({"moved", "blocked", "turned", "demonstration reached the turnaround"})
_EGO_DELTAS = ((1, 0), (0, 1), (-1, 0), (0, -1))
_MEMORY_NOTE = (
    "Memory evidence. Entries from prior episodes are examples. "
    "Verify the current state using this episode's observations."
)


SCHEMA_PREDICATES = ("place_signature", "view_exits", "salient_cues", "state_delta", "goal_signal")
_VISUAL_EXITS = {"ahead", "blocked_ahead", "left", "none", "right"}
_GOAL_SIGNALS = {"target_visible", "subgoal_ready", "dead_end"}


def parse_step_schema(facts, *, visual=False):
    slots = {key: set() for key in SCHEMA_PREDICATES}
    for fact in facts:
        key = fact.get("predicate", "salient_cues")
        if key not in slots:
            key = "salient_cues"
        value = fact.get("value", fact.get("text", "")).strip().casefold()
        separator = {"view_exits": "[,;]", "salient_cues": ";", "state_delta": ";",
                     "goal_signal": "[|,;]"}.get(key)
        for token in re.split(separator, value) if separator else [value]:
            token = re.sub(r"\s*([|:])\s*", r"\1", token.strip())
            token = re.sub(r"[\s-]+", "_", token)
            if (not token or (key == "goal_signal" and token not in _GOAL_SIGNALS)
                    or (visual and key == "view_exits" and token not in _VISUAL_EXITS)):
                continue
            slots[key].add(token)
    if len(slots["view_exits"]) > 1:
        slots["view_exits"].discard("none")
    joins = {"view_exits": ",", "salient_cues": ";", "state_delta": ";"}
    return {key: joins.get(key, "|").join(sorted(values)) for key, values in slots.items()}


def _schema_tokens(slots, *, visual=False):
    place, exits = slots["place_signature"], slots["view_exits"]
    tokens = [f"place:{place}"] if place else []
    tokens.extend(f"place_part:{part}" for part in place.split("|") if part)
    if exits:
        tokens.append(f"exits:{exits}")
        tokens.extend(f"exit_dir:{part}" for part in exits.split(","))
    for key in ("salient_cues", "state_delta"):
        for part in slots[key].split(";"):
            # Moving task objects are per-episode goal evidence, not map identity.
            if visual and "target_visible" in slots["goal_signal"].split("|") and key == "salient_cues":
                continue
            if part:
                tokens.append(f"{key}:{part}")
    return " ".join(tokens)


def _features(obs):
    if obs.text:
        return obs.text
    # Multi-scale spatial-chromatic + doorway edge-contrast descriptor on public RGB.
    # Never reads archive paths, private simulator state, or audit pose.
    with Image.open(obs.image) as image:
        rgb = image.convert("RGB")
        coarse = np.asarray(rgb.resize((16, 16), Image.Resampling.BOX), dtype=np.int32)
        w, h = rgb.size
        fovea_box = (w // 4, h // 4, (3 * w) // 4, (3 * h) // 4)
        fovea = np.asarray(rgb.crop(fovea_box).resize((8, 8), Image.Resampling.BOX), dtype=np.int32)
        gray8 = np.asarray(rgb.resize((8, 8), Image.Resampling.BOX), dtype=np.int32).mean(axis=-1)

    tokens = [
        f"g_{i}_{r // 32}_{g // 32}_{b // 32}"
        for i, (r, g, b) in enumerate(coarse.reshape(-1, 3))
    ]
    tokens.extend(
        f"f_{i}_{r // 24}_{g // 24}_{b // 24}"
        for i, (r, g, b) in enumerate(fovea.reshape(-1, 3))
    )
    gx = ((gray8[:, 1:] - gray8[:, :-1]) // 24).astype(np.int32).reshape(-1)
    gy = ((gray8[1:, :] - gray8[:-1, :]) // 24).astype(np.int32).reshape(-1)
    tokens.extend(f"gx_{i}_{int(v)}" for i, v in enumerate(gx))
    tokens.extend(f"gy_{i}_{int(v)}" for i, v in enumerate(gy))
    return " ".join(tokens)


def _feedback_result(raw_feedback) -> str:
    if isinstance(raw_feedback, dict):
        return str(raw_feedback.get("result") or "")
    if isinstance(raw_feedback, str) and raw_feedback.startswith("{"):
        try:
            parsed = json.loads(raw_feedback)
            if isinstance(parsed, dict):
                return str(parsed.get("result") or "")
        except json.JSONDecodeError:
            return ""
    return ""


def _is_pure_locomotion(action: str, raw_feedback) -> bool:
    cmd = action.strip().upper()
    if cmd not in _LOCOMOTION_COMMANDS:
        return False
    res = _feedback_result(raw_feedback)
    return not raw_feedback or res in _LOCOMOTION_RESULTS


class SlotSession:
    def __init__(
        self,
        episode_id,
        bank,
        read_graph,
        read_phase,
        action_hint=(),
        episode_replay_passes=None,
        *,
        warmup_steps: int = 32,
        phase_ratio_gate: float = 0.7,
        grid_step_navigation: bool = False,
        use_ego_return: bool = True,
        stitched_query: bool = False,
        stitch_threshold: float = 0.88,
        task_prefix: str = "",
        schema_only: bool = False,
        goal_fixed_across_episodes: bool = False,
        landmark_weight: float = 0.6,
        macro_max_hops: int = 8,
    ):
        self.episode_id = episode_id
        self.bank = bank
        self.encoder = bank.encoder if bank else None
        self.task_prefix = task_prefix
        self.schema_only = schema_only
        self.goal_fixed_across_episodes = goal_fixed_across_episodes
        self.schema_anchor_steps = set()
        self.schema_cursor = None
        self.landmark_weight = landmark_weight
        self.macro_max_hops = macro_max_hops
        self.aligned_features = {}
        self.initial_optimizer_steps = bank.optimizer_steps if bank else 0
        self.initial_replay_edges = len(bank.replay) if bank else 0
        self.episode_replay_passes = episode_replay_passes
        self.warmup_steps = warmup_steps
        self.phase_ratio_gate = phase_ratio_gate
        self.grid_step_navigation = grid_step_navigation
        self.use_ego_return = use_ego_return
        self.stitched_query = stitched_query
        self.stitch_threshold = stitch_threshold
        self.stitched_cursor = None
        self.consolidation = None
        self.read_graph = bank is not None and read_graph
        self.read_phase = bank is not None and read_phase
        self.action_hint = tuple(action_hint or ())
        self.observations = []
        self.actions = []
        self.inputs = []
        self.navigation_phases = []
        self.history = torch.zeros(bank.embed.width) if bank else None
        self.landmarks = {}
        self.segments = []
        self.indexed_through = -1
        self.previous_matches = []
        self.previous_states = []
        self.phase_reads = 0
        self.transition_reads = 0
        self.phase_reranked_reads = 0
        self.phase_gated_reads = 0

        # Intrinsic episode pose-graph integrated strictly from public 90-degree
        # LEFT/RIGHT/FORWARD commands and public moved/blocked/turned receipts.
        self._ego_valid = bool(grid_step_navigation)
        self._ego_pose = (0, 0, 0)
        self._ego_poses: list[tuple[int, int, int]] = []
        self._ego_open: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        self._ego_walls: dict[tuple[int, int], set[int]] = defaultdict(set)

    def _address(self, step):
        return self.episode_id, step

    def _update_ego_pose(self, index: int, action: str, raw_feedback):
        if not self._ego_valid:
            return
        if index == 0:
            self._ego_pose = (0, 0, 0)
            self._ego_poses.append(self._ego_pose)
            return
        cmd = action.strip().upper()
        res = _feedback_result(raw_feedback)
        x, y, h = self._ego_pose
        if cmd == "LEFT" and (not raw_feedback or res == "turned"):
            self._ego_pose = (x, y, (h + 1) % 4)
        elif cmd == "RIGHT" and (not raw_feedback or res == "turned"):
            self._ego_pose = (x, y, (h - 1) % 4)
        elif cmd == "FORWARD" and res == "blocked":
            self._ego_walls[(x, y)].add(h)
        elif cmd == "FORWARD" and res in {"moved", "demonstration reached the turnaround"}:
            dx, dy = _EGO_DELTAS[h]
            nx, ny = x + dx, y + dy
            self._ego_open[(x, y)].add((nx, ny))
            self._ego_open[(nx, ny)].add((x, y))
            self._ego_pose = (nx, ny, h)
        else:
            self._ego_valid = False
            return
        self._ego_poses.append(self._ego_pose)

    def _plan_ego_to_target(self, step: int, target_predicate) -> list[str] | None:
        if not self._ego_valid or step >= len(self._ego_poses):
            return None
        start = self._ego_poses[step]
        if target_predicate(start):
            return []
        visited = {start}
        queue = deque([(start, [])])
        while queue:
            (x, y, h), path = queue.popleft()
            candidates = [
                ("LEFT", (x, y, (h + 1) % 4)),
                ("RIGHT", (x, y, (h - 1) % 4)),
            ]
            dx, dy = _EGO_DELTAS[h]
            nxt_cell = (x + dx, y + dy)
            if nxt_cell in self._ego_open.get((x, y), ()):
                candidates.append(("FORWARD", (nxt_cell[0], nxt_cell[1], h)))
            for act, nxt in candidates:
                if nxt in visited:
                    continue
                new_path = [*path, act]
                if target_predicate(nxt):
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return None

    def _plan_ego_return(self, step: int) -> dict | None:
        actions = self._plan_ego_to_target(step, lambda pose: (pose[0], pose[1]) == (0, 0))
        if actions is None:
            return None
        if not actions:
            return {"mode": "at_start", "actions": [], "total_steps": 0, "verified": True}
        return {
            "mode": "return_to_start",
            "source": "egocentric_pose_graph",
            "next_action": actions[0],
            "actions": actions[:12],
            "total_steps": len(actions),
            "verified": True,
        }

    def _plan_ego_frontier(self, step: int) -> dict | None:
        if not self._ego_valid or step >= len(self._ego_poses):
            return None

        def is_unprobed_opening(pose: tuple[int, int, int]) -> bool:
            x, y, h = pose
            if h in self._ego_walls.get((x, y), ()):
                return False
            dx, dy = _EGO_DELTAS[h]
            return (x + dx, y + dy) not in self._ego_open.get((x, y), ())

        to_opening = self._plan_ego_to_target(step, is_unprobed_opening)
        if to_opening is None:
            return None
        full = [*to_opening, "FORWARD"]
        return {
            "mode": "explore_frontier",
            "next_action": full[0],
            "actions": full[:8],
            "total_steps": len(full),
            "verified": True,
        }

    def ingest(self, archive, step):
        for index in range(len(self.observations), step + 1):
            public = archive.read_observation(index)["public"]
            image = Path(public["frame_path"]) if public.get("frame_path") else None
            obs = Observation(index=index, text=public.get("text") or "", image=image)
            self.navigation_phases.append(str(public.get("navigation_phase") or ""))
            receipt_text = ""
            raw_feedback = ""
            action_name = ""
            if index:
                receipt = archive.read_transition(index - 1)
                action_name = receipt["action"]
                raw_feedback = public.get("feedback", "")
                feedback = raw_feedback
                if not isinstance(feedback, str):
                    feedback = json.dumps(feedback, sort_keys=True)
                self.actions.append(Receipt(action=action_name, feedback=feedback,
                                            terminated=receipt["terminated"],
                                            truncated=receipt["truncated"] or
                                            receipt.get("collector_truncated", False)))
                result = feedback or obs.text
                receipt_text = f"{action_name}\n{result[:512]}"
            self._update_ego_pose(index, action_name, raw_feedback)
            self.observations.append(obs)
            if self.bank is None:
                continue
            if self.schema_only:
                raw_vector, receipt_vector = self.bank.embed([obs.text, receipt_text])
            elif self.encoder is None:
                raw_vector, receipt_vector = self.bank.embed([_features(obs), receipt_text])
            else:
                feat = self.encoder.encode_observation(image, obs.text, self.task_prefix)
                self.aligned_features[index] = feat
                raw_vector = compose_canonical(feat.semantic, feat.spatial)
                receipt_vector = self.encoder.encode_text_full(receipt_text)
            # Decouple spatial loop closure from unbounded trajectory history:
            # pure locomotion steps keep path-invariant visual/state addresses so
            # revisiting a junction from another route maps to the same node & phase.
            if index and not _is_pure_locomotion(action_name, raw_feedback):
                self.history = 0.9 * self.history + receipt_vector
                hist_norm = float(self.history.norm())
                hist_part = 0.6 * (self.history / hist_norm) if hist_norm > 1e-8 else torch.zeros_like(raw_vector)
                vector = torch.cat((raw_vector, 0.6 * receipt_vector, hist_part))
                canonical = F.normalize(raw_vector + 0.4 * receipt_vector, dim=0, eps=1e-8)
            else:
                zeros = torch.zeros_like(raw_vector)
                vector = torch.cat((raw_vector, zeros, zeros))
                canonical = raw_vector
            self.inputs.append((vector, raw_vector, canonical))

    def trace(self, state):
        kind = state["spec"]["environment"].removeprefix("fake_")
        return Trace(episode_id=state["episode_id"], domain=kind,
                     goal=state["task_text"] or "Complete the task.",
                     observations=self.observations, actions=self.actions,
                     complete=bool(state["end_reason"]))

    def commit(self, start, end, patch, allowed, written_at):
        if start != max(0, self.indexed_through) or not start <= end < len(self.observations):
            raise ValueError("slot windows must be contiguous and use archived observations")
        for fact in (patch or {}).get("facts", []):
            match = re.fullmatch(r"obs_(\d+)", fact["subject"])
            predicate = fact["predicate"]
            if not match or (predicate not in SCHEMA_PREDICATES
                             and not re.fullmatch(r"landmark_[1-9]\d*", predicate)):
                continue
            index = int(match[1])
            valid = {f"obs:{index}", f"action:{index - 1}"} if index else {"obs:0"}
            evidence = fact["evidence"]
            if (not start <= index <= end or not isinstance(fact["value"], str)
                    or not evidence or not set(evidence) <= (valid & allowed)):
                continue
            if index and f"action:{index - 1}" in evidence and not self.actions[index - 1].feedback:
                continue
            item = {"step": index, "text": fact["value"], "evidence": evidence, "written_at": written_at}
            if predicate in SCHEMA_PREDICATES:
                item["predicate"] = predicate
            if not any(old["text"] == item["text"] and old["evidence"] == evidence
                       and old.get("predicate") == item.get("predicate")
                       for old in self.landmarks.get(index, [])):
                self.landmarks.setdefault(index, []).append(item)

        stats = self._bind_window(start, end) if self.bank is not None else {}
        if (self.schema_only or self.encoder is not None) and self.macro_max_hops:
            anchors = sorted(self.schema_anchor_steps if self.schema_only else
                             (i for i in self.landmarks if i <= end))
            for source, target in zip(anchors, anchors[1:]):
                receipts = self.actions[source:target]
                if (start <= target and 1 < target - source <= self.macro_max_hops
                        and all(_is_pure_locomotion(r.action, r.feedback)
                                and not _is_blocked_feedback(r.feedback) for r in receipts)):
                    updates = self.bank.add_macro_edge(
                        self._address(source), tuple(r.action for r in receipts), self._address(target),
                        train=self.schema_only, defer_training=self.episode_replay_passes is not None,
                    )
                    stats["optimizer_steps"] += updates
        self.indexed_through = end
        self.schema_cursor = None
        self.segments.append({"start": start, "end": end, "written_at": written_at,
                              "summary_accepted": patch is not None, **stats})
        return stats

    def _unpack_input(self, index: int):
        entry = self.inputs[index]
        if len(entry) == 3:
            return entry
        vector, observation = entry
        return vector, observation, observation

    def _bind_window(self, start, end):
        nodes = {}
        for i in range(start, end + 1):
            vector, observation, canonical = self._unpack_input(i)
            landmarks = self.landmarks.get(i, [])
            text = self.observations[i].text
            feedback = self.actions[i - 1].feedback if i else ""
            content = "\n".join([text, feedback] + [item["text"] for item in landmarks]).strip()
            content_vector = self.bank.embed([content])[0] if content else observation
            semantic = landmark_vector = schema = None
            anchor = True
            if self.schema_only:
                visual = not text
                schema = parse_step_schema(landmarks, visual=visual)
                tokens = _schema_tokens(schema, visual=visual)
                observation = self.bank.embed([tokens or text])[0]
                tail = vector[self.bank.embed.width:]
                canonical = F.normalize(observation + (0.4 / 0.6) * tail[:observation.numel()], dim=0)
                vector = torch.cat((observation, tail))
                self.inputs[i] = (vector, observation, canonical)
                content_vector = self.bank.embed([content])[0] if content else observation
                incoming = self.actions[i - 1].action if i else ""
                outgoing = self.actions[i].action if i < end else ""
                anchor = bool(i == 0 or schema["salient_cues"] or schema["state_delta"]
                              or schema["goal_signal"]
                              or (schema["place_signature"]
                                  and not schema["place_signature"].startswith(("corridor", "hallway_straight")))
                              or set(schema["view_exits"].split(",")) & {"left", "right", "blocked_ahead"}
                              or any(command.upper() in {"LEFT", "RIGHT"} for command in (incoming, outgoing))
                              or (text and not schema["place_signature"]))
                if anchor:
                    self.schema_anchor_steps.add(i)
                else:
                    self.schema_anchor_steps.discard(i)
            if self.encoder is not None:
                feat = self.aligned_features[i]
                semantic = feat.semantic
                if landmarks and self.landmark_weight:
                    landmark_vector = self.encoder.encode_text_semantic(
                        "; ".join(item["text"] for item in landmarks)
                    )
                    weight = self.landmark_weight
                    semantic = F.normalize((1 - weight) * semantic + weight * landmark_vector, dim=0)
                    anchored = compose_canonical(semantic, feat.spatial)
                    canonical = F.normalize(anchored + canonical - observation, dim=0)
                    vector = torch.cat((canonical, vector[observation.numel():]))
                content_vector = torch.cat((semantic, torch.zeros_like(semantic)))
            nodes[self._address(i)] = MemoryNode(
                vector, observation, text, landmarks, content_vector, feedback, canonical=canonical,
                semantic=semantic, landmark_vector=landmark_vector, schema_slots=schema, is_anchor=anchor,
            )
        edges = [MemoryEdge(self._address(i), self.actions[i].action, self._address(i + 1))
                 for i in range(start, end)]
        return self.bank.add(nodes, edges, defer_training=self.episode_replay_passes is not None)

    def consolidate(self):
        if self.episode_replay_passes is not None:
            edges = [self.bank.outgoing[self._address(i)] for i in range(self.indexed_through)]
            self.consolidation = self.bank.consolidate(edges, self.episode_replay_passes)
        return self.consolidation

    def _match_current_state(self, step, eligible_ids):
        if self.schema_only:
            sid, _ = self._dead_reckon_from_last_anchor(step)
            if sid is not None:
                return sid, 1.0
            return None, 0.0
        _, _, canonical = self._unpack_input(step)
        node = self.bank.nodes.get(self._address(step))
        if node is not None and node.landmark_vector is not None:
            return self.bank.match_state(node.canonical, eligible_ids, landmark=node.landmark_vector)
        return self.bank.match_state(canonical, eligible_ids)

    def _dead_reckon_from_last_anchor(self, step):
        anchor = min(self.indexed_through, step)
        if anchor < 0:
            return None, ()
        state = self.bank.address_to_state.get(self._address(anchor))
        receipts = self.actions[anchor:step]
        if any(_is_blocked_feedback(receipt.feedback) for receipt in receipts):
            return None, ()
        commands = tuple(receipt.action for receipt in receipts)
        while state is not None and commands:
            routes = [seq[len(commands):] for seq in self.bank.macro_edges.get(state, {})
                      if len(seq) > len(commands) and seq[:len(commands)] == commands]
            if routes and len(set(routes)) == 1:
                return None, routes[0]
            completed = [(seq, set(outcomes)) for seq, outcomes in self.bank.macro_edges.get(state, {}).items()
                         if commands[:len(seq)] == seq]
            if len(completed) == 1 and len(completed[0][1]) == 1:
                seq, outcomes = completed[0]
                state, commands = next(iter(outcomes)), commands[len(seq):]
                continue
            action, commands = commands[0], commands[1:]
            outcomes = self.bank.graph_edges.get(state, {}).get(action, {})
            if not outcomes and action not in self.bank.blocked_actions.get(state, ()):
                outcomes = self.bank.reversible_edges.get(state, {}).get(action, {})
            state = next(iter(outcomes)) if len(outcomes) == 1 else None
        return state, ()

    def _goal_score(self, address, query):
        node = self.bank.nodes[address]
        if node.schema_slots is not None and not node.text:
            visible = "target_visible" in node.schema_slots["goal_signal"].split("|")
            return float(visible and (address[0] == self.episode_id or self.goal_fixed_across_episodes))
        return float(node.content @ query)

    def _goal_candidates(self, eligible_map, start_states, query, step):
        scores = []
        for sid, representative in eligible_map.items():
            if sid in start_states:
                continue
            members = self.bank.state_members[sid] if self.schema_only else [representative]
            for address in members:
                if address[0] == self.episode_id and address[1] >= step:
                    continue
                score = self._goal_score(address, query)
                if score >= 0.25:
                    scores.append((score, sid, address))
        selected = {}
        for _, sid, address in sorted(scores, reverse=True):
            selected.setdefault(sid, address)
            if len(selected) == 3:
                break
        return selected

    def _goal_query(self, goal):
        if self.encoder is not None:
            return self.encoder.encode_text_full(goal)
        return self.bank.embed([goal])[0]

    def _current_place_and_plan(self, step: int, goal: str):
        eligible_map = self.bank.eligible_states(self.episode_id, step)
        eligible_ids = set(eligible_map)
        matched_state, match_sim = self._match_current_state(step, eligible_ids)
        start_states = [matched_state] if matched_state else ([] if self.schema_only else list(self.previous_states[:2]))
        if self.schema_only and matched_state is not None:
            eligible_ids.add(matched_state)

        blocked = set()
        tried = set()
        visits = 0
        if matched_state:
            blocked.update(self.bank.blocked_actions.get(matched_state, ()))
            tried.update(self.bank.graph_edges.get(matched_state, {}))
            visits = sum(
                1 for ep, idx in self.bank.state_members.get(matched_state, ())
                if ep != self.episode_id or idx < step
            )
        if self._ego_valid and step < len(self._ego_poses):
            x, y, h = self._ego_poses[step]
            if h in self._ego_walls.get((x, y), ()):
                blocked.add("FORWARD")
            dx, dy = _EGO_DELTAS[h]
            if (x + dx, y + dy) in self._ego_open.get((x, y), ()):
                tried.add("FORWARD")

        place = None
        if matched_state or blocked or tried:
            place = {
                "state_id": matched_state,
                "prior_visits": visits,
                "match_similarity": round(match_sim, 3) if matched_state else None,
                "blocked_actions": sorted(blocked),
                "tried_actions": sorted(tried - blocked),
            }

        is_return = (
            (step < len(self.navigation_phases) and self.navigation_phases[step] == "return")
            or "return to the starting location" in goal.casefold()
            or "navigate back to its starting location" in goal.casefold()
        )
        plan = None
        if self.schema_only and step > self.indexed_through:
            _, remaining = self._dead_reckon_from_last_anchor(step)
            if self.schema_cursor is not None:
                origin, prior = self.schema_cursor
                taken = self.actions[origin:step]
                prefix = tuple(receipt.action for receipt in taken)
                if (prefix == prior[:len(taken)] and 0 < len(taken) < len(prior)
                        and not any(_is_blocked_feedback(receipt.feedback) for receipt in taken)):
                    remaining = prior[len(taken):]
            if remaining:
                plan = {"mode": "in_transit", "source": "action_cursor", "next_action": remaining[0],
                        "actions": list(remaining), "total_steps": len(remaining)}
        if plan is not None:
            return place, plan, blocked, tried
        if is_return:
            plan = self._plan_ego_return(step) if self.use_ego_return else None
            if plan is None and start_states:
                origin_state = self.bank.address_to_state.get((self.episode_id, 0))
                if origin_state and origin_state in eligible_ids:
                    res = self.bank.plan(
                        start_states, {origin_state}, eligible_states=eligible_ids,
                        allow_reversible=True, allow_inferred=self.read_phase,
                        warmup_steps=self.warmup_steps, ratio_gate=self.phase_ratio_gate,
                        candidate_actions=self.action_hint,
                    )
                    if res and res["actions"]:
                        plan = {
                            "mode": "return_to_start",
                            "source": "slot_graph",
                            "next_action": res["actions"][0],
                            "actions": res["actions"][:12],
                            "total_steps": len(res["actions"]),
                            "inferred_hops": res["inferred_hops"],
                            "verified": res["inferred_hops"] == 0,
                        }
        else:
            if start_states and eligible_ids and goal:
                query = self._goal_query(goal)
                target_addresses = self._goal_candidates(eligible_map, start_states, query, step)
                target_set = set(target_addresses)
                if target_set:
                    res = self.bank.plan(
                        start_states, target_set, eligible_states=eligible_ids,
                        allow_reversible=True, allow_inferred=self.read_phase,
                        warmup_steps=self.warmup_steps, ratio_gate=self.phase_ratio_gate,
                        candidate_actions=self.action_hint,
                    )
                    if res and res["actions"]:
                        rep = target_addresses[res["target_state"]]
                        end_node = self.bank.nodes[rep]
                        plan = {
                            "mode": "goal_route",
                            "next_action": res["actions"][0],
                            "actions": res["actions"][:10],
                            "total_steps": len(res["actions"]),
                            "inferred_hops": res["inferred_hops"],
                            "target_state": res["target_state"],
                            "landmarks_at_end": [x["text"] for x in end_node.landmarks[:2]],
                        }
            if plan is None and not self.schema_only:
                plan = self._plan_ego_frontier(step)
            if plan is None and start_states and self.action_hint:
                fr = self.bank.nearest_frontier(
                    start_states, self.action_hint, eligible_states=eligible_ids,
                )
                if fr:
                    seq = [*fr["actions_to_frontier"], fr["untried_actions"][0]]
                    plan = {
                        "mode": "explore_frontier",
                        "next_action": seq[0],
                        "actions": seq[:8],
                        "untried_at_frontier": fr["untried_actions"],
                    }
        if plan is None and self.schema_only and not is_return:
            plan = self._plan_ego_frontier(step)
        if self.schema_only and step == self.indexed_through and plan and plan.get("actions"):
            self.schema_cursor = (step, tuple(plan["actions"]))
        return place, plan, blocked, tried

    def fetch(self, step, goal, recent_window):
        matches, ranking = self._rank(step) if self.bank is not None else ([], {})
        history = [item for i in sorted(self.landmarks, reverse=True) if i < step
                   for item in self.landmarks[i] if item["written_at"] <= step][:8]
        feedback = []
        for i in range(step - 1, max(-1, step - recent_window - 1), -1):
            outcome = self.actions[i].feedback or self.observations[i + 1].text
            if outcome:
                evidence = f"action:{i}" if self.actions[i].feedback else f"obs:{i + 1}"
                feedback.append({"step": i + 1, "action": self.actions[i].action,
                                 "reported_outcome": outcome[:200], "evidence": evidence})
            if len(feedback) == 4:
                break
        context = {"recent_receipts": feedback, "historical_matches": matches}
        if self.read_graph and self.stitched_query:
            from .stitched_map import stitched_route

            plan = None
            if self.stitched_cursor is not None:
                start, previous = self.stitched_cursor
                taken = self.actions[start:step]
                if (len(taken) < len(previous['actions']) and
                        [r.action for r in taken] == previous['actions'][:len(taken)] and
                        not any(_is_blocked_feedback(r.feedback) for r in taken)):
                    actions = previous['actions'][len(taken):]
                    plan = {**previous, 'actions': actions, 'next_action': actions[0],
                            'estimated_steps': previous['estimated_steps'] - len(taken),
                            'total_steps': previous['total_steps'] - len(taken)}
            if plan is None:
                current = (self.episode_id, step)
                sources = [current] if current in self.bank.nodes else self.previous_matches[:1]
                plan, audit = stitched_route(self.bank, self.episode_id, step, sources,
                                             read_phase=self.read_phase, threshold=self.stitch_threshold)
                ranking.update(audit)
                self.stitched_cursor = (step, plan) if plan else None
            if plan:
                context["recommended_plan"] = plan
            else:
                context["observed_routes"] = self._routes(goal, step, local_only=True)
        elif self.read_graph:
            place, plan, blocked, tried_here = self._current_place_and_plan(step, goal)
            if plan is not None:
                context["recommended_plan"] = plan
            if place is not None:
                context["current_place"] = place
            context["observed_routes"] = self._routes(goal, step)
            if self.action_hint:
                matched_states = {
                    self.bank.address_to_state[key]
                    for key in self.previous_matches
                    if key in self.bank.address_to_state
                }
                if place and place.get("state_id"):
                    matched_states.add(place["state_id"])
                if matched_states or blocked or tried_here:
                    tried_all = set(tried_here) | set(blocked)
                    for sid in matched_states:
                        tried_all.update(self.bank.graph_edges.get(sid, {}))
                        tried_all.update(self.bank.blocked_actions.get(sid, ()))
                    context["untried_in_recorded_matches"] = sorted(set(self.action_hint) - tried_all)
        context["historical_landmarks"] = history
        return context, ranking

    @torch.inference_mode()
    def _rank(self, step):
        keys, _, phases, observations = self.bank.index()
        eligible = [i for i, (episode, index) in enumerate(keys)
                    if episode != self.episode_id or index < step]
        audit = {"optimizer_steps": self.bank.optimizer_steps, "warmup_steps": self.warmup_steps,
                 "phase_used": False, "transition_used": False, "phase_gate_passed": False,
                 "direct_distance_ratio": None, "prediction_distance_ratio": None,
                 "top_without_phase": [], "phase_changed_ranking": False, "selected": []}
        if not eligible:
            self.previous_matches = []
            self.previous_states = []
            return [], audit
        candidates = [keys[i] for i in eligible]
        vector, raw, _ = self._unpack_input(step)
        raw_scores = (observations[eligible] @ raw).clamp(-1, 1)
        if self.schema_only and step > self.indexed_through and not self.observations[step].text:
            state, _ = self._dead_reckon_from_last_anchor(step)
            self.previous_matches = []
            self.previous_states = [state] if state else []
            return [], audit

        # Multigraph + trace successor support
        observed = set()
        if step and self.read_graph:
            last_action = self.actions[step - 1].action
            for address in self.previous_matches:
                edge = self.bank.outgoing.get(address)
                if edge and edge.action == last_action and not _is_blocked_feedback(self.bank.nodes[edge.target].feedback):
                    observed.add(edge.target)
            target_states = set()
            for sid in self.previous_states:
                for dst_sid, count in self.bank.graph_edges.get(sid, {}).get(last_action, {}).items():
                    if count > 0 and (dst_sid != sid or last_action not in self.bank.blocked_actions.get(sid, ())):
                        target_states.add(dst_sid)
            if target_states:
                for cand in candidates:
                    if self.bank.address_to_state.get(cand) in target_states:
                        observed.add(cand)

        bonus = torch.tensor([0.1 if key in observed else 0.0 for key in candidates]) if observed else torch.zeros_like(raw_scores)
        baseline = raw_scores + bonus
        scores = baseline.clone()
        direct = predicted = None
        slots = self.bank.binder.slots

        if self.bank.optimizer_steps and self.read_phase:
            peer_phases = phases[eligible]
            query = self.bank.binder.bind(vector)
            direct_cos = (peer_phases - query).cos()
            direct = direct_cos.mean(dim=-1)
            self.phase_reads += 1

            direct_dists = (2.0 * (slots - direct_cos.sum(dim=-1))).clamp_min(0.0).sqrt()
            if len(candidates) >= 2:
                d_top2 = direct_dists.topk(2, largest=False).values
                direct_ratio = 1.0 if float(d_top2[1]) <= 1e-6 else float(d_top2[0] / float(d_top2[1]))
            else:
                direct_ratio = 0.0

            warmed_up = self.bank.optimizer_steps >= self.warmup_steps
            direct_pass = warmed_up and direct_ratio <= self.phase_ratio_gate
            audit.update(phase_used=True, query_phase_rad=query.tolist(),
                         direct_distance_ratio=round(direct_ratio, 4))

            pred_pass = False
            if step:
                command = self.actions[step - 1].action
                prior = self.bank.binder.bind(self._unpack_input(step - 1)[0])
                forecast = self.bank.binder.predict(prior, self.bank.action_vectors([command])[0])
                pred_cos = (peer_phases - forecast).cos()
                predicted = pred_cos.mean(dim=-1)
                self.transition_reads += 1
                pred_dists = (2.0 * (slots - pred_cos.sum(dim=-1))).clamp_min(0.0).sqrt()
                if len(candidates) >= 2:
                    p_top2 = pred_dists.topk(2, largest=False).values
                    pred_ratio = 1.0 if float(p_top2[1]) <= 1e-6 else float(p_top2[0] / float(p_top2[1]))
                else:
                    pred_ratio = 0.0
                pred_pass = warmed_up and pred_ratio <= self.phase_ratio_gate
                audit.update(transition_used=True, predicted_phase_rad=forecast.tolist(),
                             executed_action=command,
                             prediction_distance_ratio=round(pred_ratio, 4))

            if direct_pass:
                scores = 0.45 * raw_scores + 0.55 * direct + bonus
            if pred_pass and predicted is not None:
                scores = 0.75 * scores + 0.25 * predicted

            gate_passed = bool(direct_pass or pred_pass)
            audit["phase_gate_passed"] = gate_passed
            if not gate_passed:
                self.phase_gated_reads += 1

        count = min(3, len(candidates))
        without_phase = baseline.topk(count).indices.tolist()
        order = scores.topk(count).indices.tolist()
        audit["top_without_phase"] = [candidates[i] for i in without_phase]
        audit["phase_changed_ranking"] = direct is not None and without_phase != order
        self.phase_reranked_reads += int(audit["phase_changed_ranking"])
        self.previous_matches = []
        self.previous_states = []
        matches = []
        for i in order:
            # Before training (or before warmup), weak raw matches have no independent support.
            if self.bank.optimizer_steps < self.warmup_steps and raw_scores[i] < 0.45 and candidates[i] not in observed:
                if not self.bank.optimizer_steps:
                    continue
            episode, index = candidates[i]
            cand = candidates[i]
            sid = self.bank.address_to_state.get(cand)
            self.previous_matches.append(cand)
            if sid and sid not in self.previous_states:
                self.previous_states.append(sid)
            node = self.bank.nodes[cand]
            audit["selected"].append({"episode_id": episode, "step": index,
                "state_id": sid,
                "observation_similarity": float(raw_scores[i]),
                "phase_similarity": float(direct[i]) if direct is not None else None,
                "prediction_similarity": float(predicted[i]) if predicted is not None else None,
                "observed_successor": cand in observed})
            evidence = {"episode_id": episode, "step": index, "state_id": sid,
                        "score": round(float(scores[i]), 3),
                        "origin": "current_episode" if episode == self.episode_id else "prior_episode",
                        "landmarks": node.landmarks[:2], "observation_excerpt": node.text[:320]}
            if node.feedback:
                evidence["incoming_feedback"] = node.feedback[:200]
            matches.append(evidence)
        return matches, audit

    def _routes(self, goal, step, *, local_only=False):
        query = self._goal_query(goal)
        routes = []
        seen_signatures = set()

        # 1. Stitched multi-hop routes over the topological multigraph
        eligible_map = self.bank.eligible_states(self.episode_id, step)
        eligible_ids = set(eligible_map)
        matched_state, _ = self._match_current_state(step, eligible_ids)
        start_states = [matched_state] if matched_state else ([] if self.schema_only else list(self.previous_states[:1]))
        if self.schema_only and matched_state is not None:
            eligible_ids.add(matched_state)
        if not local_only and start_states and eligible_ids:
            target_addresses = self._goal_candidates(eligible_map, start_states, query, step)
            top_goals = set(target_addresses)
            if top_goals:
                plan = self.bank.plan(
                    start_states, top_goals, eligible_states=eligible_ids,
                    max_hops=8, allow_reversible=True, allow_inferred=self.read_phase,
                    warmup_steps=self.warmup_steps, ratio_gate=self.phase_ratio_gate,
                    candidate_actions=self.action_hint,
                )
                if plan and plan["actions"]:
                    start_addr = eligible_map.get(plan["start_state"], self._address(min(step, self.indexed_through)))
                    end_addr = target_addresses[plan["target_state"]]
                    end_node = self.bank.nodes[end_addr]
                    sig = tuple(plan["actions"])
                    seen_signatures.add(sig)
                    stitched = start_addr[0] != end_addr[0]
                    routes.append({
                        "episode_id": start_addr[0],
                        "from_step": start_addr[1],
                        "to_step": end_addr[1],
                        "target_episode_id": end_addr[0],
                        "origin": "stitched_multigraph" if stitched else (
                            "current_episode" if start_addr[0] == self.episode_id else "prior_episode"
                        ),
                        "actions": plan["actions"],
                        "inferred_hops": plan["inferred_hops"],
                        "landmarks_at_end": [x["text"] for x in end_node.landmarks[:2]],
                        "observation_at_end": (end_node.feedback or end_node.text)[:240],
                    })

        # 2. Direct single-episode trace continuations for provenance parity
        for start in self.previous_matches:
            cursor, path, reached = start, [], []
            for _ in range(6):
                edge = self.bank.outgoing.get(cursor)
                if (not edge or (edge.target[0] == self.episode_id and edge.target[1] > step)
                        or (local_only and _is_blocked_feedback(self.bank.nodes[edge.target].feedback))):
                    break
                cursor = edge.target
                path.append(edge.action)
                reached.append(cursor)
            if reached:
                target = reached[-1] if local_only else max(reached, key=lambda key: self._goal_score(key, query))
                if not local_only and self.schema_only and self._goal_score(target, query) < 0.25:
                    continue
                actions = path[:reached.index(target) + 1]
                sig = tuple(actions)
                if sig in seen_signatures:
                    continue
                seen_signatures.add(sig)
                node = self.bank.nodes[target]
                routes.append({"episode_id": start[0], "from_step": start[1], "to_step": target[1],
                               "origin": "current_episode" if start[0] == self.episode_id else "prior_episode",
                               "actions": actions,
                               "landmarks_at_end": [x["text"] for x in node.landmarks[:2]],
                               "observation_at_end": (node.feedback or node.text)[:240]})
        return routes

    def export(self):
        result = {"segments": self.segments, "landmarks": self.landmarks}
        if self.bank is None:
            return result
        _, rows, phases, _ = self.bank.index()
        consolidation = self.consolidation or {}
        stats = {"inherited_optimizer_steps": self.initial_optimizer_steps,
                 "inherited_replay_edges": self.initial_replay_edges,
                 "optimizer_steps": self.bank.optimizer_steps - self.initial_optimizer_steps,
                 "warmup_steps": self.warmup_steps,
                 "phase_ratio_gate": self.phase_ratio_gate,
                 "phase_reads": self.phase_reads, "transition_reads": self.transition_reads,
                 "phase_reranked_reads": self.phase_reranked_reads,
                 "phase_gated_reads": self.phase_gated_reads,
                 "fresh_optimizer_steps": consolidation.get("fresh_optimizer_steps", 0),
                 "replay_passes": consolidation.get("replay_passes", 0),
                 "cross_episode_replayed_edges": (consolidation.get("cross_episode_replayed_edges", 0)
                     + sum(s["cross_episode_replayed_edges"] for s in self.segments)),
                 **self.bank.graph_stats()}
        return {**result, "consolidation": self.consolidation,
                "bank_state_members": [[episode, step, state]
                                       for (episode, step), state in self.bank.address_to_state.items()],
                "nodes": [{"step": i, "observation_ref": f"obs:{i}",
                           "state_id": self.bank.address_to_state.get(self._address(i)),
                           "schema_slots": self.bank.nodes[self._address(i)].schema_slots,
                           "is_anchor": self.bank.nodes[self._address(i)].is_anchor,
                           "phase": phases[rows[self._address(i)]].tolist()}
                          for i in range(self.indexed_through + 1)],
                "observed_edges": [{"source": i, "target": i + 1, "action": self.actions[i].action,
                                    "receipt_ref": f"action:{i}"}
                                   for i in range(self.indexed_through)],
                "trained_edges": (consolidation.get("new_edges", 0)
                                  + sum(s["new_edges"] for s in self.segments if s["optimizer_steps"])),
                "binding": stats}


def _pack_context(context: dict, budget: int, wrapper_bytes: int) -> dict:
    priority_order = (
        "memory_note",
        "recommended_plan",
        "current_place",
        "demonstrations",
        "demonstration_landmarks",
        "untried_in_recorded_matches",
        "historical_matches",
        "observed_routes",
        "recent_receipts",
        "historical_landmarks",
    )
    ordered_keys = [k for k in priority_order if k in context] + [
        k for k in context if k not in priority_order
    ]
    packed: dict = {}
    for key in ordered_keys:
        value = context[key]
        if not value:
            continue
        if isinstance(value, list):
            for item in value:
                candidate = {**packed, key: packed.get(key, []) + [item]}
                if len(json.dumps(candidate, ensure_ascii=False).encode()) + wrapper_bytes <= budget:
                    packed = candidate
        else:
            candidate = {**packed, key: value}
            if len(json.dumps(candidate, ensure_ascii=False).encode()) + wrapper_bytes <= budget:
                packed = candidate
    return packed


def attach_context(messages, context, budget):
    if not any(context.values()):
        return messages

    # 1. Prefer replacing the native `memory = null` header slot in visual navigation prompts
    # so the VLM reads cognitive-map plans and relocalization in its native memory contract.
    native_marker = "\nmemory = null"
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if message["role"] != "user":
            continue
        content = message["content"]
        if isinstance(content, list):
            for j, block in enumerate(content):
                if isinstance(block, dict) and block.get("type") == "text" and native_marker in block.get("text", ""):
                    with_note = {"memory_note": _MEMORY_NOTE, **context}
                    # Wrapper overhead replaces `null` (4 bytes) with the JSON payload.
                    packed = _pack_context(with_note, budget, wrapper_bytes=0)
                    if not packed or set(packed) == {"memory_note"}:
                        return messages
                    rendered = json.dumps(packed, ensure_ascii=False)
                    new_block = {
                        **block,
                        "text": block["text"].replace(native_marker, f"\nmemory = {rendered}", 1),
                    }
                    new_content = content[:j] + [new_block] + content[j + 1:]
                    return messages[:i] + [{**message, "content": new_content}] + messages[i + 1:]
        elif isinstance(content, str) and native_marker in content:
            with_note = {"memory_note": _MEMORY_NOTE, **context}
            packed = _pack_context(with_note, budget, wrapper_bytes=0)
            if not packed or set(packed) == {"memory_note"}:
                return messages
            rendered = json.dumps(packed, ensure_ascii=False)
            new_text = content.replace(native_marker, f"\nmemory = {rendered}", 1)
            return messages[:i] + [{**message, "content": new_text}] + messages[i + 1:]

    # 2. Text environments without a `memory = null` header slot receive the structured block.
    header = f"\n\n{_MEMORY_NOTE}\n"
    packed = _pack_context(context, budget, wrapper_bytes=len(header.encode()))
    if not packed:
        return messages
    text = header + json.dumps(packed, ensure_ascii=False)
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if message["role"] == "user":
            content = message["content"]
            addition = content + text if isinstance(content, str) else content + [{"type": "text", "text": text}]
            return messages[:i] + [{**message, "content": addition}] + messages[i + 1:]
    raise ValueError("actor prompt needs a user message for slot context")
