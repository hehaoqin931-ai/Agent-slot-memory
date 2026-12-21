import asyncio
from dataclasses import asdict
import json
import random
from types import SimpleNamespace

import pytest
import torch

from crafter_agent.src.agent.config import load_yaml
from crafter_agent.src.core.perception_and_memory_api import (
    DIRECTIONS, PerceptionOutput, StepTransitionFeedback, evidence_block,
)
from crafter_agent.src.env.unified_crafter import UnifiedCrafterEnv
from crafter_agent.src.memory.embedder import build_embedder
from crafter_agent.src.memory.slot_per_rollout import (
    GraphNode, ObservedEdge, PrioritizedTransitionBuffer, SlotGraphRolloutEngine,
    UnifiedSlotConfig, UnifiedSlotMemory,
)
from crafter_agent.src.memory.unified_baselines import NoMemory, TextMemoryAdapter
from crafter_agent.src.vlm.client import Reply
from crafter_agent.src.vlm.unified_cognitive_loop import (
    PERCEPTION_SCHEMA, OutputBudgetPolicy, SafeDecisionParser, SchemaViolation, UnifiedCognitiveActor,
    perception_messages, react_calls, react_schema, terse_schema,
)
from crafter_agent.unified import BACKENDS, BASE, Experiment, matrix_spec, paired_report, run_config

pytestmark = pytest.mark.filterwarnings("ignore:.*:DeprecationWarning")


def perception(tile):
    return PerceptionOutput("north", tile, dict.fromkeys(DIRECTIONS, tile), (), "")


@pytest.fixture
def env():
    result = UnifiedCrafterEnv(5)
    yield result
    result.close()


def test_four_images_and_no_audit_position(env):
    obs, audit = env.reset(0, 101)
    other, _ = env.reset(1, 101)
    assert obs.frames == other.frames  # same-seed resets recreate the same initial world
    assert "player_pos" in asdict(audit)
    assert "player_pos" not in asdict(obs)
    prompt = perception_messages(obs)
    parts = prompt[1]["content"]
    assert sum(part["type"] == "image_url" for part in parts) == 4
    assert "player_pos" not in str(prompt) and str(audit.player_pos) not in str(prompt)
    with pytest.raises(ValueError):
        SafeDecisionParser().parse(
            json.dumps({**asdict(perception("grass")), "nearby_visible": ["oak"]}), PERCEPTION_SCHEMA)


class ScriptedTransport:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.thinking_param_supported = True

    async def generate(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        reply = next(self.responses)
        return reply if isinstance(reply, Reply) else Reply(final_text=json.dumps(reply))

    async def close(self):
        pass


def envelope(call, args):
    return {"thought": "test", "call": call, "args": args}


class SearchMemory(NoMemory):
    def search(self, obs, perception, query, top_k):
        return [{"summary": f"Observed water near {query}"}, {"summary": "x" * 1000}]


def test_react_repairs_do_not_consume_tool_turns_and_evidence_budget(env):
    obs, _ = env.reset(0, 42)
    transport = ScriptedTransport([
        asdict(perception("water")), {"call": "act", "args": {"action_name": "do", "rationale": ""}},
        *[envelope("memory_search", {"query": name}) for name in ("sand", "grass", "tree")],
        envelope("act", {"action_name": "do", "rationale": ""}),
    ])
    actor = UnifiedCognitiveActor(transport, SearchMemory(), invocation_mode="react",
                                  budget_policy=OutputBudgetPolicy(), count_tokens=len, memory_budget=260)

    async def run():
        p, prefix, _ = await actor.perceive(obs)
        return await actor.step_decide(obs, p, prefix)

    trace = asyncio.run(run())
    assert trace.action_name == "do" and trace.metrics.repairs == 1
    assert trace.metrics.schema_invalid_replies == 1 and trace.metrics.invalid_json_replies == 0
    assert trace.tool_turns == 3 and sum(map(len, trace.evidence)) == trace.memory_tokens <= 260
    assert react_calls(transport.calls[-1]["schema"]) == ("act",)
    images = transport.calls[0]["messages"][:2]
    assert all(call["messages"][:2] == images for call in transport.calls)



def test_react_union_contains_complete_disjoint_envelopes():
    schema = react_schema(("do", "noop"), force_act=False)
    parser = SafeDecisionParser()

    assert set(schema) == {"oneOf"}
    for branch in schema["oneOf"]:
        assert branch["type"] == "object"
        assert set(branch["required"]) == {"thought", "call", "args"}
        assert branch["additionalProperties"] is False

    valid = [
        envelope("act", {"action_name": "do", "rationale": ""}),
        envelope("memory_search", {"query": "water"}),
        envelope("memory_rollout", {"sequences": [["do", "noop"]], "depth": 2}),
    ]
    for item in valid:
        assert parser.parse(json.dumps(item), schema) == item

    invalid = [
        {"call": "act", "args": {"action_name": "do", "rationale": ""}},
        envelope(["act"], {"action_name": "do", "rationale": ""}),
        envelope("act", {"action_name": "unlisted", "rationale": ""}),
        envelope("memory_search", {"rationale": "wrong branch"}),
        envelope("memory_search", {"query": "water", "top_k": True}),
        envelope("memory_rollout", {"sequences": [["unlisted"]]}),
        {**valid[0], "extra": True},
    ]
    for item in invalid:
        with pytest.raises(SchemaViolation):
            parser.parse(json.dumps(item), schema)
    forced = react_schema(("do", "noop"), force_act=True)
    assert parser.parse(json.dumps(valid[0]), forced) == valid[0]
    with pytest.raises(SchemaViolation):
        parser.parse(json.dumps(valid[1]), forced)


def test_thinking_only_truncation_retries_with_extra_budget(env):
    obs, _ = env.reset(0, 42)
    transport = ScriptedTransport([asdict(perception("water")),
                                  Reply(finish_reason="length", reasoning_text="test"),
                                  Reply(final_text=json.dumps({"rationale": "", "action_name": "noop"}))])
    actor = UnifiedCognitiveActor(transport, NoMemory(), invocation_mode="auto_inject",
                                  budget_policy=OutputBudgetPolicy(enable_thinking=True), count_tokens=len)

    async def run():
        p, prefix, _ = await actor.perceive(obs)
        return await actor.step_decide(obs, p, prefix)

    trace = asyncio.run(run())
    assert trace.action_name == "noop"
    assert trace.metrics.parse_failures == 0
    assert trace.metrics.reasoning_only_truncations == 1
    assert trace.metrics.repairs == 1
    assert len(transport.calls) == 3
    assert all(call["thinking"] for call in transport.calls)
    assert transport.calls[-1]["max_tokens"] == transport.calls[-2]["max_tokens"] + 256


def test_truncated_auto_rationale_retries_with_terse_schema(env):
    obs, _ = env.reset(0, 42)
    transport = ScriptedTransport([
        asdict(perception("water")),
        Reply(finish_reason="length", final_text='{"rationale":"Let us think differently: ' + "x" * 200),
        {"rationale": "", "action_name": "do"},
    ])
    actor = UnifiedCognitiveActor(transport, NoMemory(), invocation_mode="auto_inject",
                                  budget_policy=OutputBudgetPolicy(), count_tokens=len)

    async def run():
        p, prefix, _ = await actor.perceive(obs)
        return await actor.step_decide(obs, p, prefix)

    trace = asyncio.run(run())
    assert trace.action_name == "do"
    assert trace.metrics.parse_failures == 0
    assert trace.metrics.invalid_json_replies == 1
    assert trace.metrics.repairs == 1
    first_decision, retry = transport.calls[1], transport.calls[2]
    assert retry["schema"]["properties"]["rationale"] == {"type": "string", "const": ""}
    assert retry["schema"]["properties"]["action_name"] == first_decision["schema"]["properties"]["action_name"]
    assert retry["max_tokens"] == first_decision["max_tokens"] + 256
    assert "Keep analysis, thought and rationale empty." in retry["messages"][-1]["content"]


def test_terse_schema_reaches_react_branch_fields():
    terse = terse_schema(react_schema(("do", "noop"), force_act=False))
    branches = {branch["properties"]["call"]["const"]: branch for branch in terse["oneOf"]}
    assert branches["act"]["properties"]["thought"] == {"type": "string", "const": ""}
    assert branches["act"]["properties"]["args"]["properties"]["rationale"] == {"type": "string", "const": ""}
    assert branches["memory_search"]["properties"]["thought"] == {"type": "string", "const": ""}
    assert branches["memory_search"]["properties"]["args"]["properties"]["query"] == {"type": "string"}


def test_nested_coordinates_and_instructions_are_filtered():
    rows = [{"steps": [{"summary": "Move east next."}]},
            {"steps": [{"summary": "at (23, 4)"}]},
            {"steps": [{"best_action": "move_left"}]},
            {"steps": [{"summary": "Stone was observed."}]}]
    block, tokens, _ = evidence_block(rows, 200, len)
    assert len(block) == tokens and "Stone was observed." in block
    assert "23" not in block and "Move east" not in block and "best_action" not in block


@pytest.mark.parametrize("name", BACKENDS)
def test_backend_reset_and_public_feedback(env, name):
    embed = build_embedder("lexical-hash-v1", 32)
    if name == "slot_memory":
        bank = UnifiedSlotMemory(UnifiedSlotConfig(episode_replay_steps=0, online_replay_steps=0), embed)
    elif name == "none":
        bank = NoMemory()
    else:
        bank = TextMemoryAdapter(name, embed, None, {})
    obs, _ = env.reset(0, 42)
    for _ in range(3):
        nxt, _, reward, done, receipt = env.step("noop")
        bank.write_and_maintain(StepTransitionFeedback(
            obs, perception("grass"), "noop", nxt, perception("water"), reward, done, **receipt))
        obs = nxt
    next_episode, _ = env.reset(1, 42)
    bank.reset(clear_all=False)
    rows = bank.search(next_episode, perception("water"), "observed", 4)
    assert bool(rows) == (name != "none")
    assert "player_pos" not in str(rows) and "pos:" not in str(rows)
    bank.reset(clear_all=True)
    assert not bank.search(next_episode, perception("water"), "observed", 4)


def test_per_prefers_surprise_and_runs_fixed_update_budget(env):
    cfg = UnifiedSlotConfig(episode_replay_steps=20, replay_batch_size=8, online_replay_steps=0)
    buffer = PrioritizedTransitionBuffer(cfg, random.Random(42))
    high, low = [ObservedEdge({"episode_id": 0, "step_id": index}, 0, 1,
                              torch.zeros(1), torch.ones(1), "do") for index in range(2)]
    buffer.prioritize(high, 2.0)
    buffer.prioritize(low, 0.0)
    buffer.edges.extend((high, low))
    assert sum(row is high for _ in range(100) for row in buffer.sample(.4)[0]) > 180

    bank = UnifiedSlotMemory(cfg, build_embedder("lexical-hash-v1", 32))
    obs, _ = env.reset(0, 100)
    for action in ("move_left", "move_right", "do", "noop"):
        nxt, _, reward, done, receipt = env.step(action)
        bank.write_and_maintain(StepTransitionFeedback(
            obs, perception("grass"), action, nxt, perception("water"), reward, done, **receipt))
        obs = nxt
    metrics = bank.on_episode_end(0, [], {})
    assert metrics["optimizer_steps"] == 20 and metrics["loss_after"] < metrics["loss_before"]
    assert len(bank.buffer.edges) == 4


def test_phase_scale_and_observed_vs_inferred_edges():
    class Model:
        def bind(self, vector):
            return vector

        def predict(self, phase, action):
            return torch.zeros_like(phase) + .25

    cfg = UnifiedSlotConfig(warmup_steps=0, check_consistency=True)
    engine = SimpleNamespace(model=Model(), optimizer_steps=100,
                             actions=lambda names: torch.zeros(len(names), 1))
    zero, quarter, distant = torch.zeros(8), torch.full((8,), .25), torch.full((8,), 1.1)
    nodes = {i: GraphNode(vector, "cue") for i, vector in enumerate((zero, quarter, distant))}
    receipt = {"episode_id": 0, "step_id": 0, "action": "do", "summary": "Seen", "effective": True}
    edge = ObservedEdge(receipt, 0, 1, zero, quarter, "do")
    rollout = SlotGraphRolloutEngine(cfg, engine, nodes, [edge])
    forecast = rollout.readout(quarter)
    assert forecast.state == 1 and forecast.confidence > .9
    assert rollout.run_sequence(0, zero, zero, ["do"])[0]["type"] == "observed"
    assert rollout.run_sequence(0, zero, zero, ["move_left"])[0]["type"] == "inferred"
    assert rollout.run_sequence(0, zero, zero, ["do", "move_left"])[1]["consistency"] == "pass"
    assert len(rollout.observed) == 1



def test_projected_and_continuous_disagreement_downgrades_inference():
    class Model:
        def bind(self, vector):
            return vector

        def predict(self, phase, action):
            return phase + .25

    cfg = UnifiedSlotConfig(warmup_steps=0, consistency_cos_threshold=.97)
    engine = SimpleNamespace(model=Model(), optimizer_steps=100,
                             actions=lambda names: torch.zeros(len(names), 1))
    zero, observed, expected = torch.zeros(8), torch.ones(8), torch.full((8,), 1.25)
    nodes = {i: GraphNode(vector, "cue") for i, vector in enumerate((zero, observed, expected))}
    receipt = {"episode_id": 0, "step_id": 0, "action": "do", "summary": "Seen", "effective": True}
    rollout = SlotGraphRolloutEngine(cfg, engine, nodes, [ObservedEdge(receipt, 0, 1, zero, observed, "do")])
    rows = rollout.run_sequence(0, zero, zero, ["do", "move_left"])
    assert rows[1]["type"] == "uncertain" and rows[1]["consistency"] == "warning"
    assert rollout.stats["inferred_gate_passes"] == 1
    assert rollout.stats["consistency_passes"] == 0


def test_streams_parallel_seed_isolation_and_pairing(tmp_path):
    config = load_yaml([BASE])
    config["experiment"].update(seeds=[42, 43], episodes_per_seed=4, max_steps_per_episode=3)
    config["slot_memory"].update(episode_replay_steps=1, online_replay_steps=1, memory_batch=2)
    result = asyncio.run(run_config(config, tmp_path / "run", mock=True))
    assert len(result["episodes"]) == 8
    for seed in (42, 43):
        rows = [row for row in result["episodes"] if row["seed"] == seed]
        assert [row["episode_id"] for row in rows] == list(range(4))
        assert [row["memory"]["observed_edges"] for row in rows] == [3, 6, 9, 12]
        raw = tmp_path / "run" / f"seed-{seed}" / "episode-00"
        assert "player_pos" in (raw / "audit.json").read_text()
        assert "player_pos" not in (raw / "trajectory.jsonl").read_text()
    report = paired_report({"a": result, "b": result}, [("test", "a", "b")])
    assert report and all(row["n"] == 2 and row["paired_diff"] == 0 for row in report)
    for left_family, left, right in matrix_spec("all")[1]:
        assert left_family in "ABC" and {left, right} <= matrix_spec("all")[0].keys()


def test_cross_seed_design_pairs_the_final_layout():
    spec = Experiment(name="cross", protocol="cross_seed_continual", seeds=[8, 9, 10],
                      episodes_per_seed=3, max_steps_per_episode=4, seed_workers=2)
    sequences = spec.streams()
    assert all(len(set(sequence)) == 3 and sequence[-1] == seed for seed, sequence in sequences.items())
    assert len(set(sequence[0] for sequence in sequences.values())) == 3



def test_legacy_slot_checkpoints_keep_their_coordinate_mode(tmp_path):
    from crafter_agent.src.memory.slot_memory_backend import SlotMemoryBackend, SlotMemoryConfig

    embed = build_embedder("lexical-hash-v1", 32)
    original = SlotMemoryBackend(SlotMemoryConfig(), embed)
    checkpoint = tmp_path / "legacy.pt"
    original.save(checkpoint)
    state = torch.load(checkpoint, weights_only=True)
    state["config"].pop("use_coordinates")
    torch.save(state, checkpoint)
    original.load(checkpoint)
    with pytest.raises(ValueError, match="configuration mismatch"):
        SlotMemoryBackend(SlotMemoryConfig(use_coordinates=False), embed).load(checkpoint)


def test_langgraph_native_crafter_same_seed_bridge(tmp_path):
    pytest.importorskip("langgraph")
    from langgraph_agent.config import Endpoint, Episode, RuntimeConfig
    from langgraph_agent.inference import ScriptedTransport as LangGraphTransport
    from langgraph_agent.runtime import AgentRuntime

    def respond(request):
        return '{"action_name":"move_left"}'

    async def run():
        config = RuntimeConfig([Endpoint("mock", "http://mock/v1", "mock")],
                               slot_scope="continual", memory_representation="slot",
                               slot_invocation_mode="nonthinking_inject", slot_nonthinking_style="action_only",
                               slot_framework_options={"continual_mode": "within_seed_continual",
                                                       "online_updates": 1, "episode_replay_passes": 1})
        runtime = AgentRuntime(config, tmp_path / "graph", LangGraphTransport(respond))
        try:
            await runtime.run([Episode(i, "crafter", seed=seed, max_steps=2)
                               for i, seed in (("a", 42), ("b", 42), ("c", 43))])
            banks = runtime.framework.banks
            assert banks[("crafter", "", 42)][0] == 1 and banks[("crafter", "", 43)][0] == 0
            for _, bank in banks.values():
                assert bank.observed_edges and all(node.pos is None for node in bank.nodes.values())
        finally:
            await runtime.close()

    asyncio.run(run())
