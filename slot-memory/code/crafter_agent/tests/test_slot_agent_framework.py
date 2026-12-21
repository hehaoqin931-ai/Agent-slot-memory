import asyncio
from base64 import b64decode
from io import BytesIO
import json

import httpx
from PIL import Image
import pytest
import torch

from crafter_agent.__main__ import mock_policy
from crafter_agent.src.agent.orchestrator import AgentOrchestrator
from crafter_agent.src.core.schemas import ActionDecision, CRAFTER_ACTIONS, StepObservation, ToolCallRequest
from crafter_agent.src.core.verifier import GroundTruthVerifier
from crafter_agent.src.env.crafter_wrapper import CrafterEnvWrapper
from crafter_agent.src.memory.embedder import build_embedder
from crafter_agent.src.memory.factory import BASELINES, make_memory
from crafter_agent.src.memory.slot_memory_backend import SlotMemoryBackend, SlotMemoryConfig
from crafter_agent.src.memory.slot_tools import SlotToolExecutor
from crafter_agent.src.vlm.client import MockTransport, Reply, VLMClient
from crafter_agent.src.vlm.policy import ModeConfig, decide


def observation(step, *, position=(3, 1), text="grass", **fields):
    values = dict(episode_id=0, step_id=step, image_b64="", player_pos=position,
                  facing=(1, 0), stats={"health": 9}, inventory={}, achievements={},
                  hud_summary="", public_text=text, legal_actions=CRAFTER_ACTIONS)
    return StepObservation(**(values | fields))


def decision(action):
    return ActionDecision(action_name=action, action_id=CRAFTER_ACTIONS.index(action),
                          current_subgoal="", memory_check="forged wood +99", precondition_check="",
                          reasoning="you should execute make_iron_sword", raw_response="")


def verify(before, action, after):
    return GroundTruthVerifier().verify(before, decision(action), after, 0, False)


def kernel(**fields):
    options = dict(online_updates=1, episode_replay_passes=2, memory_batch=2, warmup_steps=1)
    return SlotMemoryBackend(SlotMemoryConfig(**(options | fields)), build_embedder("lexical-hash-v1", 128))


def test_seed_rebuild_and_verifier():
    env = CrafterEnvWrapper()
    try:
        first = env.reset(0, 42)
        env.step(1)
        again = env.reset(1, 42)
        assert first.image_b64 == again.image_b64
        assert Image.open(BytesIO(b64decode(again.image_b64))).size == (256, 256)
    finally:
        env.close()
    assert not verify(observation(0), "move_left", observation(1)).action_effective
    assert not verify(observation(0), "make_wood_pickaxe", observation(1)).action_effective
    assert verify(observation(0), "do", observation(1, inventory={"wood": 1})).action_effective
    assert verify(observation(0), "move_right", observation(1, stats={"health": 7})).importance == 9


def test_verified_replay_reset_checkpoint_and_historical_reads(tmp_path):
    bank = kernel()
    with pytest.raises(ValueError):
        SlotMemoryConfig(online_updates=0, episode_replay_passes=0)
    a, b = observation(0), observation(1, inventory={"wood": 1})
    c = observation(2, inventory={"wood_pickaxe": 1}, text="table")
    for row in (verify(a, "do", b), verify(b, "make_wood_pickaxe", c)):
        bank.write_and_maintain(row)
    bank.on_episode_end(0, [], {})
    assert bank.engine.optimizer_steps >= 3
    assert len(bank.replay) == 2
    assert all(node.step_id < b.step_id for node in bank.locate_state(b))
    assert all(item.step_id <= b.step_id for item in bank.search_rules(b, "pickaxe"))
    assert not bank.phase_ready(a)
    with pytest.raises(ValueError, match="deterministic"):
        bank.write_and_maintain(verify(a, "do", b).model_copy(update={"inventory_delta": {"wood": 99}}))
    path = tmp_path / "kernel.pt"
    bank.save(path)
    loaded = kernel()
    loaded.load(path)
    row = bank.nodes[(0, 1)].vector
    torch.testing.assert_close(bank.engine.model.bind(row), loaded.engine.model.bind(row), atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="embedding"):
        SlotMemoryBackend(bank.cfg, build_embedder("lexical-hash-v1", 64)).load(path)
    loaded.reset()
    assert not loaded.nodes and not loaded.observed_edges and len(loaded.replay) == 2
    assert any(item.scope == "semantic" for item in loaded.rules.items)
    torch.testing.assert_close(bank.engine.model.bind(row), loaded.engine.model.bind(row))


def test_four_read_only_tools_and_observed_first():
    bank = kernel()
    a = observation(0, text="grass")
    b = observation(1, text="table", position=(4, 1))
    c = observation(2, text="grass")
    bank.write_and_maintain(verify(a, "move_right", b))
    bank.write_and_maintain(verify(b, "move_left", c))
    obs = observation(3, text="grass")
    executor = SlotToolExecutor(bank, obs, budget=None)
    before = {name: parameter.detach().clone() for name, parameter in bank.engine.model.named_parameters()}

    def tool(name, **kwargs):
        return executor.execute(ToolCallRequest(call_id="t", tool_name=name, arguments=kwargs))

    assert tool("slot_locate_state", top_k=2).payload["matches"]
    outcomes = tool("slot_query_outcomes", candidate_actions=["move_right", "do"], mode="observed_only")
    assert [item["evidence_type"] for item in outcomes.payload["outcomes"]] == ["observed", "uncertain"]
    assert tool("slot_query_outcomes", mode="observed_only", candidate_actions=["do", "move_right"]).status == "cached_duplicate"
    assert tool("slot_trace_path", target_query="table").payload["found"]
    assert tool("slot_search_rules", query="missing").status == "ok"
    assert tool("slot_query_outcomes", candidate_actions=["illegal"]).status == "invalid_args"
    assert len(bank.replay) == len(bank.observed_edges) == 2
    for name, parameter in bank.engine.model.named_parameters():
        assert torch.equal(before[name], parameter)


@pytest.mark.parametrize("mode,protocol", [
    ("passive_structured", "structured_json_react"),
    ("nonthinking_inject", "structured_json_react"),
    ("react_tool_call", "structured_json_react"),
    ("react_tool_call", "native_tools"),
])
def test_actual_crafter_mock_actor(tmp_path, mode, protocol):
    cfg = ModeConfig(mode=mode, react_protocol=protocol)
    result = asyncio.run(AgentOrchestrator(kernel(), cfg, mock_policy(cfg), output=tmp_path,
                                          max_steps=8).run([42, 43]))
    assert [row["survival_steps"] for row in result["episodes"]] == [8, 8]
    assert all(row["parse_error_rate"] == 0 for row in result["episodes"])
    if mode == "react_tool_call":
        assert all(row["avg_vlm_calls_per_step"] == 2 for row in result["episodes"])
        assert all(row["avg_memory_tokens"] <= 600 for row in result["episodes"])
    assert (tmp_path / "run.json").is_file()
    assert len((tmp_path / "episodes/0001/trajectory.jsonl").read_text().splitlines()) == 8


def test_compact_thinking_truncation_and_react_hard_limit():
    mode = ModeConfig(mode="nonthinking_inject", enable_thinking=True)
    mock = MockTransport(lambda request: Reply(
        final_text="<think>incomplete", finish_reason="length") if not mock.calls[:-1] else
        '{"action_name":"do","mem_ref":"none","subgoal":"Explore"}')
    outcome = asyncio.run(decide(mode, observation(0), kernel(), mock))
    assert outcome.calls == 2 and outcome.decision.reasoning_only_truncation == 1
    assert all(request["thinking"] is False and request["max_tokens"] == 96 for request in mock.calls)
    bad = dict(thought="query", decision_type="tool_call", env_action=None,
               tool_call=dict(name="slot_locate_state", arguments={}))
    forced = MockTransport(lambda _: json.dumps(bad))
    result = asyncio.run(decide(ModeConfig(mode="react_tool_call"), observation(0), kernel(), forced))
    assert result.calls == 4
    assert result.decision.parse_error and result.decision.action_name == "noop"
    assert result.decision.react_trace.forced_termination
    assert result.decision.react_trace.duplicate_calls_blocked == 2
    assert result.memory_tokens <= 600


def test_vlm_client_retries_transient_errors_and_respects_attempt_budget():
    calls = []
    responses = [
        httpx.Response(503, json={"error": "busy"}),
        httpx.Response(200, content=b'{"choices": [truncated'),
        httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}),
    ]

    def handler(request):
        calls.append(request)
        return responses[len(calls) - 1]

    async def invoke(max_attempts):
        client = VLMClient(
            "test", "http://example.test/v1", transport=httpx.MockTransport(handler),
            max_attempts=max_attempts, retry_backoff_s=0,
        )
        try:
            return await client.generate(
                [{"role": "user", "content": "test"}], thinking=False,
                temperature=0, max_tokens=32,
            )
        finally:
            await client.close()

    result = asyncio.run(invoke(3))
    assert result.final_text == "ok" and len(calls) == 3

    calls.clear()
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(invoke(1))
    assert len(calls) == 1


def test_openai_transport_thinking_probe_and_tool_schema():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "chat_template_kwargs" in body:
            return httpx.Response(400, json={"error": "Unknown chat_template_kwargs"})
        return httpx.Response(200, json={"choices": [{
            "message": {"content": "<think>hidden", "tool_calls": []}, "finish_reason": "length"}]})

    async def invoke():
        client = VLMClient("test", "http://example.test/v1", transport=httpx.MockTransport(handler))
        try:
            result = await client.generate([{"role": "user", "content": "test"}], thinking=False,
                                           temperature=0, max_tokens=32)
            assert client.thinking_param_supported is False
            return result
        finally:
            await client.close()

    result = asyncio.run(invoke())
    assert not result.final_text and result.reasoning_text
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in bodies[1]


@pytest.mark.parametrize("name", [*BASELINES, "slot_memory"])
def test_backend_contract(name, tmp_path):
    def backend():
        return make_memory(name, ModeConfig(), embedding_name="lexical-hash-v1",
                           slot_config={"online_updates": 1, "episode_replay_passes": 1})

    memory = backend()
    a, b = observation(0), observation(1, inventory={"wood": 1})
    receipt = verify(a, "do", b)
    memory.write_and_maintain(receipt)
    memory.on_episode_end(0, [receipt], {})
    path = tmp_path / "memory"
    memory.save(path)
    restored = backend()
    restored.load(path)
    recall = restored.recall(b, "wood")
    assert recall.token_estimate <= 600 and "you should execute" not in recall.formatted_prompt_block
    restored.reset()


@pytest.mark.parametrize("mode", ["nonthinking_inject", "react_tool_call"])
def test_langgraph_integration(tmp_path, mode):
    from langgraph_agent.config import Endpoint, Episode, RuntimeConfig
    from langgraph_agent.inference import ScriptedTransport
    from langgraph_agent.runtime import AgentRuntime

    def response(req):
        if mode == "nonthinking_inject":
            assert not req.options.thinking
            return '{"mem_ref":"none","subgoal":"Move","action_name":"FORWARD"}'
        if req.purpose == "actor":
            return json.dumps(dict(thought="locate", decision_type="tool_call", env_action=None,
                tool_call=dict(name="slot_locate_state", arguments={})))
        return json.dumps(dict(thought="move", decision_type="env_action", tool_call=None,
            env_action=dict(action_name="FORWARD", reasoning="", current_subgoal="",
                            precondition_check="", memory_check="")))

    async def run():
        cfg = RuntimeConfig([Endpoint("mock", "http://unused", "mock")], memory_representation="slot",
                            slot_invocation_mode=mode, slot_framework_options={"episode_replay_passes": 1})
        runtime = AgentRuntime(cfg, tmp_path, transport=ScriptedTransport(response))
        try:
            return await runtime.run([Episode("episode", "fake_minigrid", max_steps=3)])
        finally:
            await runtime.close()

    result = asyncio.run(run())
    assert result["infra_errors"] == 0, result["results"]
    assert result["transitions"] == 3
    assert result["results"][0]["requests"] == (6 if mode == "react_tool_call" else 3)


def test_double_gate_and_soft_projection_do_not_write_to_graph(monkeypatch):
    from types import SimpleNamespace
    from crafter_agent.src.memory.slot_memory_backend import Node

    bank = kernel(warmup_steps=0, soft_temperature=0.08)
    obs = observation(4)
    nodes = [
        Node(0, 1, "near", torch.zeros(8), torch.zeros(8), None, ()),
        Node(0, 2, "far", torch.full((8,), 1.0), torch.zeros(8), None, ()),
    ]
    monkeypatch.setattr(bank.engine, "model", SimpleNamespace(
        bind=lambda rows: rows, predict=lambda phase, action: phase))
    node, distance, ratio, probs = bank._infer(obs, torch.zeros(8), "do", nodes)
    assert node.state == "near" and distance < 1e-4 and ratio < 0.1
    assert sum(probs.values()) == pytest.approx(1)
    nodes[1].vector = torch.zeros(8)
    node, _, ratio, _ = bank._infer(obs, torch.zeros(8), "do", nodes)
    assert node is None and ratio == 1.0
    assert not bank.observed_edges and not bank.replay
