import asyncio
from dataclasses import replace
import json

import httpx
import pytest
import torch

from crafter_agent.src.agent.config import load_yaml
from crafter_agent.src.core.state_card_and_memory_api import CanonicalFactEmbedder, UniversalStateCard
from crafter_agent.src.memory.embedder import build_embedder
from crafter_agent.src.memory.selective_rollout_readout import (
    ReadoutConfig, SelectiveRolloutReadout, SphericalSlotMemory, StateNode,
)
from crafter_agent.src.memory.spherical_slot_map import SphericalSlotConfig, SphericalSlotMapModel, slot_logits, unit_sphere
from crafter_agent.src.probes.composition import World
from crafter_agent.src.vlm.client import VLMClient
from crafter_agent.unified_v3 import BASE, run_config


def card(*facts, **metadata):
    return UniversalStateCard("synthetic grid", (), facts, **metadata)


def test_atomic_facts_ignore_order_duplicates_and_transition_metadata():
    encoder = CanonicalFactEmbedder(build_embedder("lexical-hash-v1", 64))
    a = card("light: blue", "animal: deer")
    b = replace(a, world_facts=(" Animal : Deer ", "Light: blue", "light: blue"),
                last_delta="just changed light", uncertainties=("behind wall",))
    assert torch.equal(encoder.encode(a), encoder.encode(b))
    assert a.normalized_facts() == b.normalized_facts()


def test_shared_mean_logits_and_unit_spheres():
    model = SphericalSlotMapModel(8, 8, SphericalSlotConfig(seed=2))
    x, action = torch.randn(4, 8), torch.randn(4, 8)
    encoded = model.encode(x)
    predicted, residual = model.step(encoded, action)
    assert predicted.shape == residual.shape == (4, 16, 4)
    assert torch.allclose(encoded.norm(dim=-1), torch.ones_like(encoded[..., 0]), atol=1e-6)
    assert torch.allclose(predicted.norm(dim=-1), torch.ones_like(predicted[..., 0]), atol=1e-6)
    limited = slot_logits(encoded[:, :1], predicted[:, :1], .08)
    replicated = slot_logits(encoded[:, :1].repeat(1, 16, 1), predicted[:, :1].repeat(1, 16, 1), .08)
    assert torch.allclose(limited, replicated, atol=3e-6)
    aliases = torch.eye(4, dtype=torch.bool)
    aliases[0, 1] = True
    _, masked, _, _, _, _ = model.objective(x, action, x, aliases, torch.ones(4))
    _, unmasked, _, _, _, _ = model.objective(x, action, x, aliases & torch.eye(4, dtype=torch.bool), torch.ones(4))
    assert masked[0] < unmasked[0] and torch.allclose(masked[1:], unmasked[1:])



def test_degenerate_slot_normalization_keeps_unit_norm():
    zeros = torch.zeros(3, 4)
    assigned = unit_sphere(zeros)
    assert torch.equal(assigned.norm(dim=-1), torch.ones(3))
    fallback = -assigned
    assert torch.equal(unit_sphere(zeros, fallback=fallback), fallback)


def test_selective_reads_novel_combinations_and_rejects_background_and_sparse_factors():
    east = torch.tensor([1., 0.])
    west = -east
    north = torch.tensor([0., 1.])
    south = -north
    facts = [
        ("color: red", "animal: wolf"),
        ("color: red", "animal: bear"),
        ("color: blue", "animal: deer"),
        ("color: blue", "animal: deer", "rare: fog"),
    ]
    coords = torch.stack([torch.stack(pair) for pair in ((east, west), (east, south),
                                                        (west, east), (west, east))])
    nodes = [StateNode(i, (0, i), frozenset((*atoms, "health: full")), torch.ones(1), card(*atoms))
             for i, atoms in enumerate(facts)]
    cfg = ReadoutConfig(whole_sim_threshold=.96)
    engine = SelectiveRolloutReadout(cfg, nodes, coords, .08)
    before = torch.stack((west, east))
    after = torch.stack((east, east))
    result = engine.decode(before, after, nodes[-1].facts)
    assert result.mode == "partial_delta"
    assert result.added == ("color: red",)
    assert "animal: deer" in result.preserved and "health: full" not in result.added
    # One neighbor cannot invent a rare fact.
    sparse = engine.decode(torch.stack((north, north)), torch.stack((south, south)), frozenset())
    assert sparse.mode == "uncertain"


def test_continuous_rollout_does_not_snap_an_intermediate_point():
    encoder = CanonicalFactEmbedder(build_embedder("lexical-hash-v1", 16))
    memory = SphericalSlotMemory(SphericalSlotConfig(slots=2, slot_dim=2, warmup_steps=0), ReadoutConfig(), encoder)
    start = torch.tensor([[1., 0.], [0., 1.]])
    intermediate = torch.tensor([[.8, .6], [0., 1.]])
    outputs = [intermediate, -start]
    inputs = []

    class ScriptedModel:
        def step(self, z, action):
            inputs.append(z.clone())
            return outputs[len(inputs) - 1], None

    memory.context = lambda _: (None, start, (None, {}, {}))
    memory.replay.model = ScriptedModel()
    memory._forecast = lambda actions, source, initial, end, facts, context: (end, {})
    result = memory.predict(card("test: value"), ("first", "second"))
    assert torch.equal(inputs[1], intermediate) and torch.equal(result, -start)


def test_probe_manifests_hold_out_states_and_edges():
    for name in ("A1", "A2", "A3"):
        world = World(name, 0)
        held, training, cases = world.manifest()
        assert all(src not in held and dst not in held for src, _, dst in training)
        train = set(training)
        edges = [case for case in cases if case.group == "held_edge"]
        assert all((case.source, case.actions[0], case.target) not in train for case in edges)
        assert any(len(case.actions) == 3 for case in cases)
        if name == "A1":
            assert len(held) == 16 and len(edges) == 64


def test_real_http_wire_contract_with_mock_server(tmp_path):
    sent, kinds = [], []

    def reply(request):
        payload = json.loads(request.content)
        mode = "summary" if "view_context" in payload["structured_outputs"]["json"].get("properties", {}) else "actor"
        sent.append((mode, payload))
        schema = payload["structured_outputs"]["json"]
        assert sum(part["type"] == "image_url" for part in payload["messages"][1]["content"]) == 4
        assert "player_pos" not in request.content.decode()
        if mode == "summary":
            content = {"view_context": "clearing", "agent_state": ["health: 9"],
                       "world_facts": ["north: tree"], "last_delta": ""}
        elif "oneOf" in schema:
            content = {"thought": "", "call": "act", "args": {"rationale": "", "action_name": "move_left"}}
        else:
            content = {"rationale": "", "action_name": "move_left"}
        kinds.append(mode)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)},
                                                       "finish_reason": "stop"}], "usage": {}})

    config = load_yaml([BASE])
    config["experiment"].update(seeds=[100], episodes_per_seed=2, max_steps_per_episode=2)
    config["memory"]["backend"] = "none"
    config["vlm"].update(invocation_mode="react", enable_thinking=True)
    mock_transport = httpx.MockTransport(reply)
    actor = VLMClient("actor", "http://127.0.0.1:8000/v1", backend="vllm", transport=mock_transport)
    summary = VLMClient("summary", "http://127.0.0.1:8001/v1", backend="vllm", transport=mock_transport)
    result = asyncio.run(run_config(config, tmp_path / "run", mock=True,
                                    actor_transport=actor, summary_transport=summary))
    assert kinds == ["summary", "actor", "summary", "actor", "summary"] * 2
    assert all(meta["thinking_token_budget"] == 1024 and meta["max_tokens"] == 1344
               for kind, meta in sent if kind == "actor")
    assert all("thinking_token_budget" not in meta for kind, meta in sent if kind == "summary")
    assert [item["summary_terminal"]["requests"] for item in result["episodes"]] == [1, 1]
    assert all((meta["model"], meta["chat_template_kwargs"]["enable_thinking"]) ==
               (kind, kind == "actor") for kind, meta in sent)


def test_failed_summary_is_not_admitted_to_slot_learning():
    encoder = CanonicalFactEmbedder(build_embedder("lexical-hash-v1", 16))
    memory = SphericalSlotMemory(SphericalSlotConfig(), ReadoutConfig(), encoder)
    source = card("health: 9")
    target = card("health: 8", valid=False)
    memory.record(source, "move", target, (0, 0))
    assert not memory.nodes and not memory.replay.buffer.edges and memory.skipped == 1


def test_spherical_per_replays_observed_selfloops_and_changes():
    encoder = CanonicalFactEmbedder(build_embedder("lexical-hash-v1", 32))
    cfg = SphericalSlotConfig(slots=4, slot_dim=4, online_replay_steps=0, episode_replay_steps=32,
                              replay_batch_size=8, warmup_steps=0)
    memory = SphericalSlotMemory(cfg, ReadoutConfig(), encoder)
    blue, red = card("color: blue", "animal: bear"), card("color: red", "animal: bear")
    for i in range(8):
        source = blue if i % 2 == 0 else red
        memory.record(source, "stay" if i % 3 == 0 else "switch", source if i % 3 == 0 else (
            red if i % 2 == 0 else blue), (0, i))
    metrics = memory.on_episode_end(0, (), {})
    assert metrics["optimizer_steps"] == 32 and metrics["loss_after"] < metrics["loss_before"]
    assert metrics["selfloop_count"] == 3 and metrics["changed_count"] == 5


@pytest.mark.parametrize("mode", ("auto_inject", "react"))
def test_v3_slot_observation_contract_through_real_crafter(tmp_path, mode):
    config = load_yaml([BASE])
    config["experiment"].update(seeds=[100], episodes_per_seed=2, max_steps_per_episode=3)
    config["vlm"]["invocation_mode"] = mode
    config["slot_memory"].update(online_replay_steps=1, episode_replay_steps=1, memory_batch=2, warmup_steps=1)
    report = asyncio.run(run_config(config, tmp_path / mode, mock=True))
    assert len(report["episodes"]) == 2
    assert all(row["parse_error_rate"] == 0 and row["summary_terminal"]["requests"] == 1
               for row in report["episodes"])
    assert [row["memory"]["observed_edges"] for row in report["episodes"]] == [3, 6]


def test_v3_actor_budget_reserves_json_tokens_and_preserves_thinking_off():
    from crafter_agent.src.vlm.unified_cognitive_loop import OutputBudgetPolicy

    off = OutputBudgetPolicy(enable_thinking=False, enforce_thinking_budget=True)
    on = OutputBudgetPolicy(enable_thinking=True, enforce_thinking_budget=True)
    assert off.generation_kwargs("auto") == {"thinking": False, "temperature": .2, "max_tokens": 192}
    assert on.generation_kwargs("auto") == {
        "thinking": True, "temperature": .2, "max_tokens": 1280, "thinking_token_budget": 1024,
    }
    assert on.generation_kwargs("react")["max_tokens"] - on.generation_kwargs("react")["thinking_token_budget"] == 320


def test_summary_omits_counters_sanitizes_leaks_and_retries_truncation():
    from crafter_agent.src.core.perception_and_memory_api import ActorObservation, Frame
    from crafter_agent.src.vlm.client import Reply
    from crafter_agent.src.vlm.decoupled_summary_and_actor import SummaryVLM

    replies = iter([
        Reply(finish_reason="length", final_text='{"view_context":"grass'),
        Reply(
            finish_reason="stop",
            final_text=json.dumps({
                "view_context": "episode_14",
                "agent_state": ["health: 9", "health_0"],
                "world_facts": ["episode_14", "step_50", "wood_0", "north: tree"],
                "uncertainties": [],
                "last_delta": "",
            }),
        ),
    ])
    calls = []

    class Transport:
        async def generate(self, messages, **kwargs):
            calls.append(messages)
            return next(replies)

    obs = ActorObservation(
        episode_id=14, step_id=50,
        frames=(Frame("img0"), Frame("img1", "move_right", "move_right: effective")),
        stats={"health": 9, "food": 9, "drink": 9, "energy": 9},
        inventory={"sapling": 0, "wood": 2},
        achievements={"collect_wood": 1},
    )
    summarizer = SummaryVLM(Transport(), domain="crafter", goal="Survive",
                            recent_window=8, entity_cap=40, tokens=256, max_retries=1)
    card_out, metrics = asyncio.run(summarizer.summarize(obs))
    hud_text = calls[0][1]["content"][-1]["text"]
    hud = json.loads(hud_text.removeprefix("Visible HUD: "))
    assert "episode" not in hud and "step" not in hud
    assert hud["inventory"] == {"wood": 2}
    assert metrics.requests == 2 and metrics.repairs == 1 and metrics.parse_failures == 0
    assert card_out.valid is True
    assert card_out.view_context == "local view"
    assert card_out.agent_state == ("health: 9", "health_0")
    assert card_out.world_facts == ("north: tree",)


def test_action_schema_places_action_name_before_rationale():
    from crafter_agent.src.vlm.unified_cognitive_loop import action_schema

    schema = action_schema(["noop", "do"])
    assert list(schema["properties"]) == ["action_name", "rationale"]


def test_stratified_replay_and_uniformity_resist_selfloop_collapse_and_roundtrip_save(tmp_path):
    encoder = CanonicalFactEmbedder(build_embedder("lexical-hash-v1", 32))
    cfg = SphericalSlotConfig(
        slots=4, slot_dim=4, online_replay_steps=0, episode_replay_steps=64,
        replay_batch_size=16, warmup_steps=0, seed=7,
    )
    memory = SphericalSlotMemory(cfg, ReadoutConfig(), encoder)
    blue = card("color: blue", "animal: bear")
    red = card("color: red", "animal: bear")
    for i in range(18):
        src = blue if i % 2 == 0 else red
        memory.record(src, "noop", src, (0, i), "noop: ineffective")
    memory.record(blue, "paint_red", red, (0, 18), "paint_red: effective")
    memory.record(red, "paint_blue", blue, (0, 19), "paint_blue: effective")

    metrics = memory.on_episode_end(0, (), {})
    assert metrics["util_mean_norm"] < 0.75
    assert metrics["changed_top1"] >= 0.5
    assert metrics["changed_mean_displacement"] > 0.05

    ckpt = tmp_path / "slot_memory.pt"
    memory.save(ckpt)
    restored = SphericalSlotMemory(SphericalSlotConfig(), ReadoutConfig(), encoder)
    restored.load(ckpt)
    assert len(restored.nodes) == len(memory.nodes)
    assert len(restored.replay.buffer.edges) == len(memory.replay.buffer.edges)
    assert restored.predict(blue, ("paint_red",)) == memory.predict(blue, ("paint_red",))


def test_no_change_evidence_is_folded_and_scored_without_noop_hijack(tmp_path):
    from crafter_agent.src.agent.continual_and_probe_runner import ContinualAndProbeRunner
    from crafter_agent.src.core.perception_and_memory_api import ActorObservation, Frame, StepTransitionFeedback

    east = torch.tensor([1., 0.])
    west = -east
    same_facts = frozenset({"front: tree", "health: 9"})
    coords = torch.stack([torch.stack((east, west)), torch.stack((east, west))])
    nodes = [
        StateNode(0, (0, 0), same_facts, torch.ones(1), card("front: tree", "health: 9")),
        StateNode(1, (0, 1), same_facts, torch.ones(1), card("front: tree", "health: 9")),
    ]
    engine = SelectiveRolloutReadout(ReadoutConfig(whole_sim_threshold=.88), nodes, coords, .08)
    decoded = engine.decode(torch.stack((east, west)), torch.stack((east, west)), same_facts)
    assert decoded.mode == "no_change"

    encoder = CanonicalFactEmbedder(build_embedder("lexical-hash-v1", 16))
    memory = SphericalSlotMemory(
        SphericalSlotConfig(slots=2, slot_dim=2, online_replay_steps=0, episode_replay_steps=0, warmup_steps=100),
        ReadoutConfig(rollout_depth=1), encoder,
    )
    start_card = card("front: tree", "health: 9")
    next_card = card("front: grass", "health: 9")
    obs0 = ActorObservation(0, 0, (Frame("a"),), {"health": 9}, {}, {}, ("noop", "move_right", "do"))
    obs1 = ActorObservation(0, 1, (Frame("b"),), {"health": 9}, {}, {}, ("noop", "move_right", "do"))
    memory.record(start_card, "noop", start_card, (0, 0), "noop: ineffective")
    memory.record(start_card, "do", next_card, (0, 1), "do: effective")

    obs_q = ActorObservation(1, 0, (Frame("c"),), {"health": 9}, {}, {}, ("noop", "move_right", "do"))
    rows = memory.build_local_evidence(obs_q, start_card)
    assert rows[0]["sequence"] == ("do",)
    assert rows[1] == {"no_change_actions": ["noop"]}
    assert rows[2] == {"uncertain_actions": ["move_right"]}

    runner = ContinualAndProbeRunner(lambda h: None, lambda _: None, seed_workers=1, max_steps=10, output=tmp_path)
    fb = StepTransitionFeedback(obs0, start_card, "noop", obs1, start_card, 0.0, False,
                                "noop: ineffective", False, {}, {}, ())
    ev_block = "<MEMORY_EVIDENCE>\n" + "\n".join(json.dumps(r) for r in rows) + "\n</MEMORY_EVIDENCE>"
    diag = runner.episode_diagnostics([fb], [{"decision": {"evidence": [ev_block]}}],
                                      type("M", (), {"requests": 1, "parse_failures": 0})())
    assert diag["selective_readout"]["responded"] == 1


def test_unseen_action_abstains_instead_of_hallucinating():
    encoder = CanonicalFactEmbedder(build_embedder("lexical-hash-v1", 32))
    cfg = SphericalSlotConfig(slots=4, slot_dim=4, online_replay_steps=0, episode_replay_steps=16,
                              replay_batch_size=4, warmup_steps=0, seed=3)
    memory = SphericalSlotMemory(cfg, ReadoutConfig(), encoder)
    s0 = card("color: blue", "animal: bear")
    s1 = card("color: red", "animal: bear")
    memory.record(s0, "paint_red", s1, (0, 0))
    memory.record(s1, "paint_blue", s0, (0, 1))
    memory.on_episode_end(0, (), {})
    pred = memory.predict(s0, ("never_seen_action",))
    assert pred.mode == "uncertain"


def test_functional_key_mutual_exclusion_prevents_duplicate_values():
    east = torch.tensor([1., 0.])
    west = -east
    north = torch.tensor([0., 1.])
    south = -north
    facts = [
        ("color: red", "animal: wolf"),
        ("color: red", "animal: wolf"),
        ("color: green", "animal: deer"),
        ("color: green", "animal: deer"),
        ("color: blue", "animal: deer"),
        ("color: blue", "animal: deer"),
    ]
    coords = torch.stack([
        torch.stack((east, west)),
        torch.stack((east, north)),
        torch.stack((north, east)),
        torch.stack((north, south)),
        torch.stack((west, east)),
        torch.stack((west, east)),
    ])
    nodes = [StateNode(i, (0, i), frozenset(atoms), torch.ones(1), card(*atoms))
             for i, atoms in enumerate(facts)]
    engine = SelectiveRolloutReadout(ReadoutConfig(whole_sim_threshold=.98), nodes, coords, .08)
    decoded = engine.decode(torch.stack((west, east)), torch.stack((east, east)), nodes[-1].facts)
    assert decoded.mode == "partial_delta"
    color_additions = [f for f in decoded.added if f.startswith("color:")]
    assert len(color_additions) == 1
    assert color_additions == ["color: red"]
    assert "color: blue" in decoded.removed


def test_a1_seed0_slot64_learns_compositional_rotations():
    from crafter_agent.src.probes.composition import _slot_model, evaluate

    world = World("A1", 0)
    _, training, cases = world.manifest()
    embed = build_embedder("lexical-hash-v1", 256)
    memory, metrics = _slot_model(world, training, "slot64", 128, embed)
    assert metrics["changed_top1"] >= 0.9
    assert metrics["util_mean_norm"] < 0.35
    scores, _, _ = evaluate(world, cases, lambda case, noisy: memory.predict(world.card(case.source), case.actions), noisy=False)
    assert scores["held_state"]["readout_fact_f1"] >= 0.75


