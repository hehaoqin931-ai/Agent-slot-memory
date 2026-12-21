import asyncio
import json

import pytest
import torch

from langgraph_agent.cli import scripted_response
from langgraph_agent.config import Endpoint, Episode, RuntimeConfig
from langgraph_agent.episodic_summary.contracts import Receipt
from langgraph_agent.inference import ScriptedTransport
from langgraph_agent.runtime import AgentRuntime
from langgraph_agent.slot_binding import MemoryEdge, MemoryNode, SlotBank
from langgraph_agent.slot_context import SlotSession


@pytest.mark.parametrize("kind", ["fake_scienceworld", "fake_miniworld"])
def test_slot_runtime_uses_real_edges_and_causal_landmarks(tmp_path, kind):
    received = []
    rejected = []

    def reply(request):
        received.append(request)
        if request.purpose != "slot_writer":
            if kind == "fake_scienceworld" and request.metadata["step"] == 1:
                return json.dumps({"action": "look"})
            return scripted_response(request)
        start, target = request.metadata["batch_range"]
        if start == 2:
            rejected.append(target)
            return "malformed"
        return json.dumps({
            "entities": [{"ref": f"obs_{target}", "kind": "observation",
                          "label": f"Observation {target}", "evidence": [f"obs:{target}"]}],
            "facts": [{"subject": f"obs_{target}", "predicate": "landmark_1",
                       "value": f"mock cue {target}", "evidence": [f"obs:{target}"]}],
            "attention": [], "uncertainties": [],
        })

    async def run():
        cfg = RuntimeConfig([Endpoint("stub", "http://stub/v1", "stub")],
                            memory_representation="slot", memory_batch=2, slot_encoder_backend="hash_fallback",
                            slot_prompt_version="landmark_v2")
        runtime = AgentRuntime(cfg, tmp_path, ScriptedTransport(reply))
        try:
            return await runtime.run([Episode("test", kind, max_steps=3)])
        finally:
            await runtime.close()

    result = asyncio.run(run())
    assert result["successes"] == 1, result["results"]
    path = tmp_path / "episodes" / "test"
    memory = json.loads((path / "slot_memory.json").read_text())
    assert [edge["source"] for edge in memory["observed_edges"]] == [0, 1, 2]
    assert memory["segments"][-1]["summary_accepted"] is False
    assert rejected == [3, 3]
    assert memory["trained_edges"] == 3
    assert memory["segments"][1]["mean_phase_shift_rad"] > 0
    assert memory["binding"]["optimizer_steps"] == 4
    if kind == "fake_scienceworld":
        assert memory["observed_edges"][1]["action"] == "look"
    events = list(map(json.loads, (path / "events.jsonl").read_text().splitlines()))
    fetches = [event for event in events if event["kind"] == "memory_fetch"]
    assert [event["step"] for event in fetches] == [0, 1, 2]
    assert fetches[2]["context"]["observed_routes"]
    assert fetches[2]["ranking"]["phase_used"] and fetches[2]["ranking"]["transition_used"]
    assert all(match["prediction_similarity"] is not None for match in fetches[2]["ranking"]["selected"])
    assert all(cue["written_at"] <= event["step"] for event in fetches
               for cue in event["context"]["historical_landmarks"])
    assert "AUDIT_ONLY_DO_NOT_PROMPT" not in str([request.audit_messages for request in received])
    assert any("Memory evidence" in str(request.audit_messages) for request in received
               if request.purpose == "actor" and request.metadata["step"] > 0)


@pytest.mark.parametrize("scope,replay_samples,phase_read", [
    ("episode", 4, True), ("continual", 4, True), ("continual", 0, True), ("continual", 4, False),
])
def test_sequential_episodes_inherit_binding_and_replay_only_past(tmp_path, scope, replay_samples, phase_read):
    received = []

    def reply(request):
        received.append(request)
        if request.purpose == "actor":
            return json.dumps({"action": ["open cupboard", "pick up glass cup", "inventory"][
                request.metadata["step"]]})
        return scripted_response(request)

    async def run():
        cfg = RuntimeConfig([Endpoint("stub", "http://stub/v1", "stub")],
                            memory_representation="slot", slot_scope=scope, memory_batch=2,
                            slot_read_phase=phase_read, slot_replay_samples=replay_samples)
        runtime = AgentRuntime(cfg, tmp_path, ScriptedTransport(reply))
        try:
            return await runtime.run([Episode(eid, "fake_scienceworld", max_steps=3)
                                      for eid in ("first", "second")])
        finally:
            await runtime.close()

    summary = asyncio.run(run())
    assert summary["successes"] == 2, summary["results"]
    shared = scope == "continual"
    assert summary["environment_workers"] == (1 if shared else 2)
    first, second = (row["slot_binding"] for row in summary["results"])
    assert first["inherited_optimizer_steps"] == 0
    assert first["cross_episode_replayed_edges"] == 0
    assert second["inherited_optimizer_steps"] == (first["optimizer_steps"] if shared else 0)
    assert second["inherited_replay_edges"] == (3 if shared else 0)
    assert bool(second["cross_episode_replayed_edges"]) == (shared and bool(replay_samples))
    assert second["trained_edges"] == 3
    folder = tmp_path / "episodes" / "second"
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    first_fetch = next(event for event in events if event["kind"] == "memory_fetch")
    assert first_fetch["step"] == 0
    assert first_fetch["ranking"]["phase_used"] == (shared and phase_read)
    assert not first_fetch["ranking"]["transition_used"]
    matches = first_fetch["context"]["historical_matches"]
    assert bool(matches) == shared
    assert all(item["episode_id"] == "first" for item in matches)
    actor = next(request for request in received if request.purpose == "actor"
                 and request.metadata["episode_id"] == "second" and request.metadata["step"] == 0)
    assert ('"episode_id": "first"' in str(actor.audit_messages)) == shared
    if shared:
        assert all(route["episode_id"] == "first" for route in first_fetch["context"]["observed_routes"])
    if not phase_read:
        assert second["phase_reads"] == second["transition_reads"] == 0


def test_action_phase_disambiguates_equal_public_observations():
    bank = SlotBank(updates=32, replay_capacity=8, replay_samples=0)
    same_scene = bank.embed(["Counter and cupboards in the kitchen."])[0]

    def node(history):
        vector = torch.cat((same_scene, bank.embed([history])[0], torch.zeros_like(same_scene)))
        return MemoryNode(vector, same_scene, history, [], same_scene)

    empty, glass, metal = (node(history) for history in ("empty hands", "holding glass cup", "holding metal cup"))
    gather_glass, gather_metal = "pick up glass cup", "pick up metal cup"
    nodes = {("glass", 0): empty, ("glass", 1): glass, ("metal", 0): empty, ("metal", 1): metal}
    edges = [MemoryEdge((eid, 0), action, (eid, 1))
             for eid, action in [("glass", gather_glass), ("metal", gather_metal)]]
    bank.add(nodes, edges)

    # A new rollout has the same public scene and ambiguous current features.
    # Only the actual prior action differs between the two probes.
    for action, expected in [(gather_glass, "glass"), (gather_metal, "metal")]:
        reader = SlotSession("query", bank, read_graph=False, read_phase=True)
        reader.inputs = [(empty.vector, same_scene), ((glass.vector + metal.vector) / 2, same_scene)]
        reader.actions = [Receipt(action=action)]
        matches, audit = reader._rank(step=1)
        assert audit["transition_used"]
        assert (matches[0]["episode_id"], matches[0]["step"]) == (expected, 1)
        assert all(abs(item["observation_similarity"] - 1.0) < 1e-5 for item in audit["selected"])


def test_multigraph_stitches_cross_episode_routes_and_tracks_blocked_actions():
    bank = SlotBank(updates=4, replay_capacity=32, replay_samples=8)

    def make_node(scene_text, landmarks=None, feedback=""):
        obs_vec = bank.embed([scene_text])[0]
        zeros = torch.zeros_like(obs_vec)
        vec = torch.cat((obs_vec, zeros, zeros))
        lms = landmarks or []
        content_txt = "\n".join([scene_text, feedback, *(x["text"] for x in lms)]).strip()
        content_vec = bank.embed([content_txt])[0]
        return MemoryNode(vec, obs_vec, scene_text, lms, content_vec, feedback=feedback, canonical=obs_vec)

    node_a = make_node("stone entry hall with torch")
    node_b_ep1 = make_node("central four-way stone junction")
    node_b_blocked = make_node("central four-way stone junction", feedback='{"result": "blocked"}')
    node_b_ep2 = make_node("central four-way stone junction")
    node_c = make_node(
        "treasure chamber with golden key vault",
        landmarks=[{"step": 1, "text": "golden key vault", "evidence": ["obs:1"], "written_at": 1}],
    )

    # Episode 1: A --north--> B, then B --west--> blocked (stays at B)
    bank.add(
        {("ep1", 0): node_a, ("ep1", 1): node_b_ep1, ("ep1", 2): node_b_blocked},
        [MemoryEdge(("ep1", 0), "north", ("ep1", 1)), MemoryEdge(("ep1", 1), "west", ("ep1", 2))],
    )
    bank.finish_episode()

    # Episode 2: B --east--> C (independent trajectory starting at junction B)
    bank.add(
        {("ep2", 0): node_b_ep2, ("ep2", 1): node_c},
        [MemoryEdge(("ep2", 0), "east", ("ep2", 1))],
    )
    bank.finish_episode()

    state_a = bank.address_to_state[("ep1", 0)]
    state_b1 = bank.address_to_state[("ep1", 1)]
    state_b2 = bank.address_to_state[("ep2", 0)]
    state_c = bank.address_to_state[("ep2", 1)]
    assert state_b1 == state_b2, "junction B across episodes must merge into one topological state"
    assert "west" in bank.blocked_actions[state_b1]
    assert state_c in bank.graph_edges[state_b1]["east"]

    stitched = bank.plan([state_a], {state_c})
    assert stitched is not None
    assert stitched["actions"] == ["north", "east"]
    assert stitched["inferred_hops"] == 0

    # Episode 3 starts at A: fetch must recommend the stitched multi-hop route A -> B -> C
    session = SlotSession(
        "ep3", bank, read_graph=True, read_phase=False,
        action_hint=["north", "south", "east", "west"],
    )
    session.observations = [type("Obs", (), {"text": "stone entry hall with torch", "image": None})()]
    session.inputs = [(node_a.vector, node_a.observation, node_a.observation)]
    ctx_a, _ = session.fetch(step=0, goal="reach the golden key vault", recent_window=4)
    assert ctx_a["recommended_plan"]["mode"] == "goal_route"
    assert ctx_a["recommended_plan"]["actions"] == ["north", "east"]
    assert ctx_a["recommended_plan"]["next_action"] == "north"
    assert any(r["origin"] == "stitched_multigraph" and r["actions"] == ["north", "east"]
               for r in ctx_a["observed_routes"])

    # At junction B: blocked ("west") and tried ("east") actions are merged from both prior episodes
    session_b = SlotSession(
        "ep3_at_b", bank, read_graph=True, read_phase=False,
        action_hint=["north", "south", "east", "west"],
    )
    session_b.observations = [type("Obs", (), {"text": "central four-way stone junction", "image": None})()]
    session_b.inputs = [(node_b_ep1.vector, node_b_ep1.observation, node_b_ep1.observation)]
    ctx_b, _ = session_b.fetch(step=0, goal="explore new corridor", recent_window=4)
    assert ctx_b["current_place"]["state_id"] == state_b1
    assert ctx_b["current_place"]["blocked_actions"] == ["west"]
    assert ctx_b["current_place"]["tried_actions"] == ["east"]
    assert ctx_b["untried_in_recorded_matches"] == ["north", "south"]


def _extract_native_memory_payload(audit_messages) -> dict:
    for msg in reversed(audit_messages):
        if msg["role"] != "user":
            continue
        blocks = msg["content"] if isinstance(msg["content"], list) else [{"type": "text", "text": msg["content"]}]
        for block in blocks:
            text = block.get("text", "") if isinstance(block, dict) else ""
            if "\nmemory = {" in text:
                after = text.split("\nmemory = ", 1)[1]
                line = after.splitlines()[0]
                return json.loads(line)
    raise AssertionError(f"native memory header missing in {audit_messages}")


def test_return_navigation_closed_loop_minigrid_and_miniworld_topology(tmp_path):
    pytest.importorskip("minigrid")
    import math
    from langgraph_agent.navigation_slot_eval import DEFAULT_MANIFEST, arm_config, episodes_for, load_manifest
    from langgraph_agent.return_navigation import room_actions
    from vlm_miniworld_lora_ppo.config import EnvConfig
    from vlm_miniworld_lora_ppo.junction_env import next_cell
    from vlm_miniworld_lora_ppo.maze import MazeGeometry

    # 1. End-to-end AgentRuntime closed-loop return test on pinned MiniGrid manifest episode:
    # the scripted Actor has zero access to simulator pose and strictly follows memory.recommended_plan.next_action.
    manifest = load_manifest(DEFAULT_MANIFEST, domains=("minigrid", "miniworld"))
    spec = episodes_for(manifest, "minigrid", limit=1)[0]
    spec.options["navigation_protocol"] = "return"
    spec.task = "Watch the outbound demonstration. Then return to the starting location."

    actor_plans = []

    def blind_map_follower(request):
        if request.purpose == "slot_writer":
            return '{"entities":[],"facts":[],"uncertainties":[],"attention":[]}'
        payload = _extract_native_memory_payload(request.audit_messages)
        plan = payload["recommended_plan"]
        actor_plans.append(plan)
        return json.dumps({"action": plan["next_action"]})

    async def run_return():
        cfg = arm_config("slot_episode", "http://stub")
        cfg.environment_workers = 1
        runtime = AgentRuntime(cfg, tmp_path, ScriptedTransport(blind_map_follower))
        try:
            return await runtime.run([spec])
        finally:
            await runtime.close()

    summary = asyncio.run(run_return())
    assert summary["infra_errors"] == 0, summary["results"]
    assert summary["successes"] == 1, summary["results"]
    assert actor_plans and all(p["mode"] == "return_to_start" and p["verified"] for p in actor_plans)

    # 2. MiniWorld 90-degree pinned room-step return verification without OpenGL
    mw_spec = episodes_for(manifest, "miniworld", limit=1)[0]
    mw_cfg = EnvConfig(**mw_spec.options["env_config"])
    geometry = MazeGeometry(mw_cfg)
    outbound = room_actions(geometry, mw_spec.options)
    assert len(outbound) > 8

    bank = SlotBank(updates=2, replay_capacity=64, replay_samples=8)
    session = SlotSession("mw-ret", bank, read_graph=True, read_phase=False,
                          action_hint=["LEFT", "RIGHT", "FORWARD"], grid_step_navigation=True)
    cell = tuple(mw_spec.options["start"])
    heading = float(mw_spec.options["heading"])
    session._update_ego_pose(0, "", "")
    step_idx = 0
    for idx, act in enumerate(outbound, start=1):
        if act == "FORWARD":
            cell = next_cell(cell, heading)
            fb = {"result": "demonstration reached the turnaround" if idx == len(outbound) else "moved"}
        else:
            heading += math.pi / 2 if act == "LEFT" else -math.pi / 2
            fb = {"result": "turned"}
        session._update_ego_pose(idx, act, fb)
        step_idx = idx
    assert cell == tuple(mw_spec.options["goal"])

    return_forward_moves = 0
    for _ in range(len(outbound) + 8):
        plan = session._plan_ego_return(step_idx)
        assert plan is not None
        if plan["mode"] == "at_start":
            break
        act = plan["next_action"]
        step_idx += 1
        if act == "FORWARD":
            target = next_cell(cell, heading)
            assert target in geometry.adjacency[cell]
            cell = target
            return_forward_moves += 1
            session._update_ego_pose(step_idx, act, {"result": "moved"})
        else:
            heading += math.pi / 2 if act == "LEFT" else -math.pi / 2
            session._update_ego_pose(step_idx, act, {"result": "turned"})
    assert cell == tuple(mw_spec.options["start"])
    assert return_forward_moves == geometry.bfs_distance(tuple(mw_spec.options["goal"]), tuple(mw_spec.options["start"]))


def test_loop_closure_path_invariance_and_multiscale_visual_features(tmp_path):
    import numpy as np
    from PIL import Image
    from langgraph_agent.episodic_summary.contracts import Observation
    from langgraph_agent.slot_context import _features

    # 1. Multi-scale 16x16 + fovea + edge-contrast descriptor separates sub-8x8 doorway patterns
    # that have identical 8x8 block averages (where legacy 8x8 RGB pooling collided).
    img_vertical_door = np.full((64, 64, 3), 120, dtype=np.uint8)
    for col in range(0, 64, 8):
        img_vertical_door[:, col:col + 4] = [200, 40, 40]
        img_vertical_door[:, col + 4:col + 8] = [40, 200, 200]
    img_uniform = np.full((64, 64, 3), 120, dtype=np.uint8)

    p1, p2 = tmp_path / "door.png", tmp_path / "flat.png"
    Image.fromarray(img_vertical_door).save(p1)
    Image.fromarray(img_uniform).save(p2)
    feat_door = _features(Observation(index=0, text="", image=p1))
    feat_flat = _features(Observation(index=0, text="", image=p2))
    assert feat_door != feat_flat

    # 2. Loop closure: arriving at the same junction via two completely different locomotion histories
    # produces identical node vectors, canonical vectors, topological state_id, and bound phases.
    class StubArchive:
        def __init__(self, frames, actions):
            self.frames = frames
            self.actions = actions

        def read_observation(self, index):
            fb = {"result": "turned" if self.actions[index - 1] in {"LEFT", "RIGHT"} else "moved"} if index else {}
            return {"public": {"frame_path": str(self.frames[index]), "text": "", "feedback": fb}}

        def read_transition(self, index):
            return {"action": self.actions[index], "terminated": False, "truncated": False}

    junction_img = tmp_path / "junction.png"
    corridor_img = tmp_path / "corridor.png"
    Image.fromarray(img_vertical_door).save(junction_img)
    Image.fromarray(np.full((64, 64, 3), 60, dtype=np.uint8)).save(corridor_img)

    bank = SlotBank(updates=4, replay_capacity=32, replay_samples=8)
    s_short = SlotSession("short", bank, read_graph=True, read_phase=True, grid_step_navigation=True)
    arch_short = StubArchive([corridor_img, corridor_img, junction_img], ["FORWARD", "FORWARD"])
    s_short.ingest(arch_short, 2)
    s_short.commit(0, 2, None, set(), written_at=2)

    s_detour = SlotSession("detour", bank, read_graph=True, read_phase=True, grid_step_navigation=True)
    detour_actions = ["LEFT", "FORWARD", "RIGHT", "FORWARD", "RIGHT", "FORWARD", "LEFT"]
    arch_detour = StubArchive([corridor_img] * len(detour_actions) + [junction_img], detour_actions)
    s_detour.ingest(arch_detour, len(detour_actions))
    s_detour.commit(0, len(detour_actions), None, set(), written_at=len(detour_actions))

    vec_short, _, can_short = s_short.inputs[2]
    vec_detour, _, can_detour = s_detour.inputs[-1]
    assert torch.allclose(vec_short, vec_detour)
    assert torch.allclose(can_short, can_detour)
    assert bank.address_to_state[("short", 2)] == bank.address_to_state[("detour", len(detour_actions))]
    with torch.inference_mode():
        p_short = bank.binder.bind(vec_short)
        p_detour = bank.binder.bind(vec_detour)
    assert torch.allclose(p_short, p_detour)


def test_warmup_and_chord_distance_ratio_gating_prevent_negative_transfer():
    bank = SlotBank(updates=2, replay_capacity=16, replay_samples=0)
    v_true = bank.embed(["bright red goal room with beacon"])[0]
    v_dist = bank.embed(["dark stone corridor dead end"])[0]
    zeros = torch.zeros_like(v_true)
    n_true = MemoryNode(torch.cat((v_true, zeros, zeros)), v_true, "red goal", [], v_true, canonical=v_true)
    n_dist = MemoryNode(torch.cat((v_dist, zeros, zeros)), v_dist, "dead end", [], v_dist, canonical=v_dist)
    bank.add({("ep", 0): n_true, ("ep", 1): n_dist}, [MemoryEdge(("ep", 0), "FORWARD", ("ep", 1))])
    assert 0 < bank.optimizer_steps < 32

    # Adversarially perturb binder weights so raw untrained/under-trained phase cosine
    # strongly favors the wrong distractor ("ep", 1) over the visual match ("ep", 0).
    with torch.no_grad():
        for param in bank.binder.parameters():
            param.zero_()
    bank._index = None

    # Under warmup (optimizer_steps=2 < warmup_steps=32): phase gate MUST block override
    # and match slot_graph_only ordering with zero negative transfer.
    session = SlotSession("probe", bank, read_graph=True, read_phase=True, warmup_steps=32, phase_ratio_gate=0.7)
    session.inputs = [(n_true.vector, v_true, v_true)]
    matches, audit = session._rank(step=0)
    assert audit["phase_used"] is True
    assert audit["phase_gate_passed"] is False
    assert audit["phase_changed_ranking"] is False
    assert session.phase_gated_reads == 1
    assert (matches[0]["episode_id"], matches[0]["step"]) == ("ep", 0)

    # Even after warmup (optimizer_steps >= 32), zeroed/equidistant phases have d1/d2 == 1.0 > 0.7,
    # so chord-distance ratio gate ALSO blocks phase corruption!
    bank.optimizer_steps = 64
    bank._index = None
    matches_post, audit_post = session._rank(step=0)
    assert audit_post["phase_gate_passed"] is False
    assert audit_post["direct_distance_ratio"] > 0.7
    assert audit_post["phase_changed_ranking"] is False
    assert (matches_post[0]["episode_id"], matches_post[0]["step"]) == ("ep", 0)


def test_native_memory_header_contract_and_byte_budget(tmp_path):
    actor_requests = []
    budget = 750

    def reply(request):
        if request.purpose == "actor":
            actor_requests.append(request)
        return scripted_response(request)

    async def run():
        cfg = RuntimeConfig(
            [Endpoint("stub", "http://stub/v1", "stub")],
            memory_representation="slot",
            memory_batch=1,
            memory_bytes=budget,
        )
        runtime = AgentRuntime(cfg, tmp_path, ScriptedTransport(reply))
        try:
            return await runtime.run([Episode("contract", "fake_miniworld", max_steps=3)])
        finally:
            await runtime.close()

    summary = asyncio.run(run())
    assert summary["successes"] == 1
    step_gt0 = [r for r in actor_requests if r.metadata["step"] > 0]
    assert step_gt0
    for req in step_gt0:
        user_msg = next(m for m in reversed(req.audit_messages) if m["role"] == "user")
        header_text = user_msg["content"][0]["text"]
        assert "\nmemory = null" not in header_text
        assert "\nmemory = {" in header_text
        assert header_text.index("\nmemory = {") < header_text.index("\noutput_schema:")
        # Ensure no legacy trailing duplicate memory block was appended at the end
        if len(user_msg["content"]) > 1:
            tail_texts = [b.get("text", "") for b in user_msg["content"][1:] if isinstance(b, dict)]
            assert not any("Memory evidence." in t for t in tail_texts)
        payload = _extract_native_memory_payload(req.audit_messages)
        encoded = json.dumps(payload, ensure_ascii=False).encode()
        assert len(encoded) <= budget
        assert "memory_note" in payload
        assert "recommended_plan" in payload
        assert "current_place" in payload


def test_aligned_anchor_commit_and_macro_rebuild():
    from langgraph_agent.episodic_summary.contracts import Observation
    from langgraph_agent.vlm_embedder import AlignedFeatures, canonical

    class Encoder:
        @staticmethod
        def encode_text_semantic(text):
            return torch.eye(256)[2 if text == "exit" else 0]

    bank = SlotBank(0, 32, 0, encoder=Encoder())
    session = SlotSession("ep", bank, True, False)
    basis = torch.eye(256)
    for step, semantic in enumerate((basis[0], basis[1], basis[2])):
        feat = AlignedFeatures(semantic, basis[3])
        address = canonical(feat.semantic, feat.spatial)
        session.observations.append(Observation(index=step, text=""))
        session.aligned_features[step] = feat
        session.inputs.append((torch.cat((address, torch.zeros(1024))), address, address))
    session.actions.extend([Receipt(action="FORWARD", feedback='{"result":"moved"}',
                                   terminated=False, truncated=False)] * 2)
    session.commit(0, 0, None, set(), 0)
    assert bank.nodes["ep", 0].landmark_vector is None
    patch = {"facts": [
        {"subject": f"obs_{step}", "predicate": "landmark_1", "value": label,
         "evidence": [f"obs:{step}"]}
        for step, label in ((0, "entrance"), (2, "exit"))
    ]}
    session.commit(0, 2, patch, {"obs:0", "obs:2"}, 2)
    assert bank.nodes["ep", 0].landmarks[0]["written_at"] == 2
    bank.finish_episode()
    start, end = (bank.address_to_state["ep", step] for step in (0, 2))
    assert bank.macro_edges[start]["FORWARD", "FORWARD"][end] == 1
    bank.graph_edges.clear()
    assert bank.plan([start], {end}, max_hops=1) is None
    assert bank.plan([start], {end}, max_hops=2)["actions"] == ["FORWARD", "FORWARD"]


def test_landmark_match_preserves_heading():
    from langgraph_agent.vlm_embedder import canonical

    bank = SlotBank(0, 16, 0)
    basis = torch.eye(256)
    source = canonical(basis[0], basis[2])
    cue = basis[0]
    node = MemoryNode(torch.zeros(1536), source, "", [], source,
                      canonical=source, landmark_vector=cue)
    bank.add({("ep", 0): node}, [])
    near = canonical(torch.nn.functional.normalize(basis[0] + 0.5 * basis[1], dim=0), basis[2])
    other_heading = canonical(basis[0], basis[3])
    assert bank.match_state(near)[0] is None
    assert bank.match_state(near, landmark=cue)[0] == bank.address_to_state["ep", 0]
    assert bank.match_state(other_heading, landmark=cue)[0] is None


def test_slot_writer_sends_all_nine_frames(tmp_path):
    from PIL import Image
    from langgraph_agent.episodic_summary.contracts import Observation, Trace
    from langgraph_agent.episodic_summary.writer import Settings, SummaryWriter, empty_memory

    path = tmp_path / "frame.png"
    Image.new("RGB", (4, 4)).save(path)
    trace = Trace(episode_id="ep", domain="miniworld", goal="Find the exit.",
                  observations=[Observation(index=i, text="", image=path) for i in range(9)],
                  actions=[Receipt(action="FORWARD", feedback="", terminated=False,
                                   truncated=False)] * 8, complete=False)
    writer = SummaryWriter(lambda *_: None, Settings(prompt_version="landmark_v2", max_frames=9))
    _, frames, _ = writer._request(trace, 0, 8, empty_memory(), [], "", [])
    assert [index for index, _ in frames] == list(range(9))


def _schema_trace(bank, episode, steps, actions=None, **options):
    from langgraph_agent.episodic_summary.contracts import Observation

    session = SlotSession(episode, bank, True, False, schema_only=True, **options)
    session.observations = [Observation(index=i, text="") for i in range(len(steps))]
    zero = torch.zeros(512)
    session.inputs = [(torch.zeros(1536), zero, zero)] * len(steps)
    session.actions = [
        Receipt(action=action, feedback=json.dumps({"result": "moved" if action == "FORWARD" else "turned"}),
                terminated=False, truncated=False)
        for action in (actions if actions is not None else ["FORWARD"] * (len(steps) - 1))
    ]
    return session


def _schema_commit(session, steps, start=0, end=None):
    end = len(steps) - 1 if end is None else end
    facts = [{"subject": f"obs_{i}", "predicate": key, "value": value, "evidence": [f"obs:{i}"]}
             for i in range(start, end + 1) for key, value in steps[i].items()]
    return session.commit(start, end, {"facts": facts}, {f"obs:{i}" for i in range(start, end + 1)}, end)


def test_schema_anchors_guard_heading_and_fold_corridors_into_trained_macros():
    bank = SlotBank(1, 64, 0)
    first = {"place_signature": "T Junction|Gray Brick", "view_exits": "left, ahead"}
    reordered = {"place_signature": "t_junction|gray_brick", "view_exits": "ahead,left"}
    rotated = {**reordered, "view_exits": "ahead,right"}
    hallway = {"place_signature": "corridor|white_wall", "view_exits": "ahead"}
    end = {"place_signature": "room|blue_brick"}
    steps = [first, hallway, end]
    session = _schema_trace(bank, "first", steps)
    _schema_commit(session, steps)
    other = [reordered, rotated, hallway, {"place_signature": "room|red_brick"}]
    second = _schema_trace(bank, "second", other, ["LEFT", "FORWARD", "FORWARD"])
    _schema_commit(second, other)
    state = bank.address_to_state
    assert state["first", 0] == state["second", 0] != state["second", 1]
    assert state["first", 1] != state["second", 2]
    assert bank.reversible_edges[state["second", 1]]["RIGHT"][state["second", 0]] == 1
    assert bank.macro_edges[state["first", 0]]["FORWARD", "FORWARD"][state["first", 2]] == 1
    assert any(edge.action == "FORWARD ; FORWARD" for edge in bank.macro_replay)
    assert torch.equal(session.inputs[1][1], bank.nodes["first", 1].observation)


def test_schema_cursor_replays_unique_macro_and_aborts_on_collision():
    bank = SlotBank(0, 64, 0)
    steps = [{"place_signature": f"room|{i}"} for i in range(8)]
    session = _schema_trace(bank, "ep", steps, ["FORWARD"] * 4 + ["LEFT", "FORWARD", "FORWARD"])
    _schema_commit(session, steps, end=4)
    bank.add_macro_edge(("ep", 4), ("LEFT", "FORWARD", "FORWARD", "RIGHT"), ("ep", 0))
    plans = [session.fetch(i, "Return to the starting location.", 4)[0]["recommended_plan"]["next_action"]
             for i in (5, 6, 7)]
    assert plans == ["FORWARD", "FORWARD", "RIGHT"]
    session.actions[5] = Receipt(action="FORWARD", feedback='{"result":"blocked"}',
                                 terminated=False, truncated=False)
    assert "recommended_plan" not in session.fetch(6, "Return to the starting location.", 4)[0]


def test_schema_dynamic_goal_isolated_and_same_episode_route_supported():
    bank = SlotBank(0, 64, 0)
    steps = [{"place_signature": "landing|granite"},
             {"place_signature": "doorway|brick", "goal_signal": "target_visible"},
             {"place_signature": "junction|blue"}]
    prior = _schema_trace(bank, "old", steps, ["FORWARD", "LEFT"])
    _schema_commit(prior, steps)
    fresh = [{**steps[0]}, {"place_signature": "doorway|brick"}, steps[2]]
    next_episode = _schema_trace(bank, "new", fresh, ["FORWARD", "LEFT"])
    _schema_commit(next_episode, fresh)
    assert not next_episode._goal_candidates(bank.eligible_states("new", 2), [],
                                             next_episode._goal_query("red cube"), 2)
    current = _schema_trace(bank, "current", steps, ["FORWARD", "LEFT"])
    _schema_commit(current, steps)
    plan = current.fetch(2, "red cube", 4)[0]["recommended_plan"]
    assert plan["mode"] == "goal_route" and plan["next_action"] == "RIGHT"


@pytest.mark.parametrize("kind", ["fake_scienceworld", "fake_miniworld", "minigrid"])
def test_schema_runtime_uses_supported_evidence_and_no_sidecar(tmp_path, monkeypatch, kind):
    from dataclasses import replace
    from langgraph_agent import vlm_embedder
    from langgraph_agent.navigation_slot_eval import DEFAULT_MANIFEST, episodes_for, load_manifest

    def forbidden(*args, **kwargs):
        pytest.fail("schema_only loaded a sidecar encoder")

    monkeypatch.setattr(vlm_embedder, "VLMAlignedEncoder", forbidden)
    if kind == "minigrid":
        pytest.importorskip("minigrid")
        spec = episodes_for(load_manifest(DEFAULT_MANIFEST), kind, 1)[0]
        spec.options.update(navigation_protocol="return", return_decision_limit=2)
        spec = replace(spec, task="Return to the starting location.")
    else:
        spec = Episode("test", kind, max_steps=3)

    def reply(request):
        if request.purpose != "slot_writer":
            return scripted_response(request)
        _, target = request.metadata["batch_range"]
        evidence = [f"obs:{target}"]
        return json.dumps({
            "entities": [{"ref": f"obs_{target}", "kind": "observation",
                          "label": f"Observation {target}", "evidence": evidence}],
            "facts": [{"subject": f"obs_{target}", "predicate": "place_signature",
                       "value": "room|gray_brick", "evidence": evidence}],
            "attention": [], "uncertainties": [],
        })

    async def run():
        cfg = RuntimeConfig([Endpoint("stub", "http://stub/v1", "stub")], memory_representation="slot",
                            actor_mode="json_line")
        runtime = AgentRuntime(cfg, tmp_path, ScriptedTransport(reply))
        try:
            return await runtime.run([spec])
        finally:
            await runtime.close()

    result = asyncio.run(run())
    assert result["infra_errors"] == 0, result["results"]
    archive = tmp_path / "episodes" / spec.episode_id / "slot_memory.json"
    memory = json.loads(archive.read_text())
    assert any(node["schema_slots"]["place_signature"] == "room|gray_brick" for node in memory["nodes"])
