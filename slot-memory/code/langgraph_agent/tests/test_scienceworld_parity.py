"""The LangGraph binding must assemble the same ScienceWorld requests as the
text_agent runner. Expected messages are built by calling the text_agent
builders directly, never by copying their strings into this file.
"""
import asyncio
import importlib
import json
import os

import pytest

from langgraph_agent.bindings import PromptBinding
from langgraph_agent.config import Endpoint, Episode, GenerationOptions, RuntimeConfig
from langgraph_agent.inference import ScriptedTransport
from langgraph_agent.runtime import AgentRuntime
from langgraph_agent.scienceworld import run_suite

prompts = importlib.import_module("text_agent.agent.prompts")
def _has_menu_checkout():
    if not hasattr(prompts, "ACTOR_SYSTEM_PROMPT_V2"):
        return False
    try:
        importlib.import_module("text_agent.agent.menu")
    except ImportError:
        return False
    import inspect
    return "menu" in inspect.signature(prompts.build_actor_messages).parameters
HAS_V2 = _has_menu_checkout()
HAS_V3 = hasattr(prompts, "ACTOR_SYSTEM_PROMPT_V3")
requires_v2 = pytest.mark.skipif(
    not HAS_V2, reason="text_agent prompt v2 is not on sys.path; set TEXT_AGENT_PATH")
requires_v3 = pytest.mark.skipif(
    not HAS_V3, reason="text_agent prompt v3 is not on sys.path; set TEXT_AGENT_PATH")


class StubArchive:
    def __init__(self, observations, transitions):
        self.observations = observations
        self.transitions = transitions

    def read_observation(self, index):
        return {"public": {"text": self.observations[index]}}

    def read_transition(self, index):
        return self.transitions[index]


OBS = ["You are in the kitchen. There is a fridge, a stove and a counter.",
       "You move to the hallway.",
       "You see a table with an apple on it."]
TRANSITIONS = [
    {"action": "look around", "after": {"text": OBS[1]}, "audit": {"score": 0}},
    {"action": "go to hallway", "after": {"text": OBS[2]}, "audit": {"score": 0}},
]
ADMISSIBLE = ["look around", "inventory", "take apple from table",
              "go to kitchen", "focus on the stove", "wait"]


def make_state(step=2, admissible=None):
    return {
        "episode_id": "sw-find-animal-dev-v00",
        "step": step,
        "task_text": "Your task is to find a living thing. It is a small animal.",
        "observation": {"text": OBS[step], "admissible": ADMISSIBLE if admissible is None else admissible},
        "memory_snapshot": None,
        "spec": {"max_steps": 100, "task": "find-animal", "variation": 0},
    }


def make_binding(**overrides):
    cfg = RuntimeConfig([Endpoint("a", "http://a/v1", "m")], window=8, memory_enabled=False,
                        text_agent_path=os.environ.get("TEXT_AGENT_PATH"), **overrides)
    return PromptBinding("scienceworld", cfg), cfg


def expected_recent(step):
    from text_agent.agent.render import render_recent
    from text_agent.contracts import Transition
    history = [Transition(i + 1, t["action"], t["after"]["text"])
               for i, t in enumerate(TRANSITIONS[:step])]
    return render_recent(history, OBS[step], 8)


@requires_v2
def test_v2_free_form_actor_matches_text_agent_exactly():
    binding, _ = make_binding(prompt_version="v2", action_mode="free_form")
    state = make_state()
    messages, audit = binding.actor(StubArchive(OBS, TRANSITIONS), state)
    expected = prompts.build_actor_messages(
        state["task_text"], expected_recent(2), None, None,
        prompt_version="v2", scene=OBS[0], menu=None)
    assert messages == expected
    assert audit == expected


@requires_v2
def test_v2_empty_window_and_scene_match_text_agent():
    binding, _ = make_binding(prompt_version="v2")
    state = make_state(step=0)
    state["observation"]["text"] = OBS[0]
    messages, _ = binding.actor(StubArchive(OBS, TRANSITIONS), state)
    recent = "(no commands executed yet; the scene above is the current observation)"
    expected = prompts.build_actor_messages(
        state["task_text"], recent, None, None, prompt_version="v2",
        scene=OBS[0], menu=None)
    assert messages == expected


@requires_v2
def test_v2_menu_mode_matches_menu_module():
    binding, _ = make_binding(prompt_version="v2", action_mode="admissible_menu")
    state = make_state()
    messages, _ = binding.actor(StubArchive(OBS, TRANSITIONS), state)
    from text_agent.agent import menu as menu_mod
    recent = expected_recent(2)
    focus = "\n".join([state["task_text"], recent])
    menu = menu_mod.render_selected(menu_mod.select(ADMISSIBLE, "\n".join([focus, OBS[0]]), focus))
    expected = prompts.build_actor_messages(
        state["task_text"], recent, None, None, prompt_version="v2",
        scene=OBS[0], menu=menu)
    assert messages == expected
    assert "Menu of commands" in messages[1]["content"]


@requires_v2
def test_v2_recovery_matches_text_agent_exactly():
    binding, _ = make_binding(prompt_version="v2")
    state = make_state()
    repair = {"text": "not json at all", "error": "not_json"}
    messages, _ = binding.actor(StubArchive(OBS, TRANSITIONS), state, repair)
    expected = prompts.build_recovery_messages(
        state["task_text"], expected_recent(2), None, None, prompt_version="v2",
        scene=OBS[0], previous_text="not json at all", error_kind="not_json", menu=None)
    assert messages == expected


@requires_v2
def test_admissible_exact_passes_commands_and_normalizes_in_v2():
    binding, _ = make_binding(prompt_version="v2", action_mode="admissible_exact")
    state = make_state()
    messages, _ = binding.actor(StubArchive(OBS, TRANSITIONS), state)
    expected = prompts.build_actor_messages(
        state["task_text"], expected_recent(2), None, ADMISSIBLE,
        prompt_version="v2", scene=OBS[0], menu=None)
    assert messages == expected
    assert binding.validate_action('{"action":"Look  Around."}', state)[0] == "look around"


@requires_v3
def test_v3_single_line_actor_matches_text_agent():
    binding, _ = make_binding(prompt_version="v3", action_mode="free_form")
    state = make_state()
    messages, audit = binding.actor(StubArchive(OBS, TRANSITIONS), state)
    expected = prompts.build_actor_messages(
        state["task_text"], expected_recent(2), None, None,
        prompt_version="v3", scene=OBS[0], menu=None)
    assert messages == expected
    assert "single line and nothing else" in messages[0]["content"]
    assert "Do not write reasoning" in messages[0]["content"]


@requires_v3
def test_v3_recovery_matches_text_agent_exactly():
    binding, _ = make_binding(prompt_version="v3")
    state = make_state()
    repair = {"text": "not json at all", "error": "not_json"}
    messages, _ = binding.actor(StubArchive(OBS, TRANSITIONS), state, repair)
    expected = prompts.build_recovery_messages(
        state["task_text"], expected_recent(2), None, None, prompt_version="v3",
        scene=OBS[0], previous_text="not json at all", error_kind="not_json", menu=None)
    assert messages == expected


@requires_v3
def test_v3_is_free_form_off_only(tmp_path):
    from langgraph_agent.scienceworld import condition_name, run_suite
    with pytest.raises(ValueError, match="prompt_version"):
        make_binding(prompt_version="v3", action_mode="admissible_menu")[1].validate()
    cfg = RuntimeConfig([Endpoint("a", "http://a/v1", "m")], prompt_version="v3",
                        memory_enabled=False)
    assert condition_name(cfg, "off") == "off__free_form__short_window__v3"
    with pytest.raises(ValueError, match="thinking off"):
        asyncio.run(run_suite([Episode("x", "fake_scienceworld", max_steps=1)],
                              cfg, tmp_path / "v3", ["on"]))


def test_v1_rejects_extra_fields_without_v2_guards():
    binding, _ = make_binding(prompt_version="v1")
    state = make_state()
    with pytest.raises(Exception) as excinfo:
        binding.validate_action('{"action":"look around","why":"x"}', state)
    assert getattr(excinfo.value, "kind", "") == "extra_fields"
    assert binding.validate_action('{"action":"look around"}', state)[0] == "look around"


@requires_v2
def test_v2_fenced_reply_is_accepted():
    binding, _ = make_binding(prompt_version="v2")
    state = make_state()
    text = '```json\n{"action":"inventory"}\n```'
    assert binding.validate_action(text, state)[0] == "inventory"


def run_fake_episode(tmp_path, **cfg_overrides):
    calls = []

    def reply(request):
        calls.append(request.purpose)
        if request.purpose in {"actor", "actor_repair"}:
            return "not JSON"
        return "{}"

    cfg = RuntimeConfig([Endpoint("a", "http://a/v1", "m")], **cfg_overrides)
    runtime = AgentRuntime(cfg, tmp_path / "run", ScriptedTransport(reply))
    return runtime, calls


def test_two_recovery_attempts_then_format_failure(tmp_path):
    async def check():
        runtime, calls = run_fake_episode(tmp_path, recovery_retries=2)
        try:
            summary = await runtime.run([Episode("ep", "fake_scienceworld", max_steps=3)])
            result = summary["results"][0]
            assert result["step"] == 0, result
            assert result["end_reason"] == "format_failure", result
            assert result["protocol"]["parse_errors"]
            assert calls == ["actor", "actor_repair", "actor_repair"]
        finally:
            await runtime.close()
    asyncio.run(check())


def test_fallback_action_runs_after_exhausted_repairs(tmp_path):
    async def check():
        runtime, calls = run_fake_episode(tmp_path, recovery_retries=1, fallback_action="advance")
        try:
            summary = await runtime.run([Episode("ep", "fake_scienceworld", max_steps=1)])
            result = summary["results"][0]
            assert result["step"] == 1
            assert result["fallback_used"] is True
            assert result["end_reason"] == "budget_truncated"
            assert calls == ["actor", "actor_repair"]
        finally:
            await runtime.close()
    asyncio.run(check())


def test_recovered_reply_is_counted_and_executed(tmp_path):
    def reply(request):
        if request.purpose == "actor":
            return "not JSON"
        if request.purpose == "actor_repair":
            return '{"action":"advance"}'
        return "{}"

    async def check():
        runtime = AgentRuntime(RuntimeConfig([Endpoint("a", "http://a/v1", "m")]),
                               tmp_path, ScriptedTransport(reply))
        try:
            summary = await runtime.run([Episode("ep", "fake_scienceworld", max_steps=1)])
            result = summary["results"][0]
            assert result["step"] == 1
            assert result["protocol"]["recovered"] is True
        finally:
            await runtime.close()
    asyncio.run(check())


@requires_v2
def test_suite_writes_baseline_compatible_records(tmp_path):
    async def check():
        cfg = RuntimeConfig([Endpoint("a", "http://a/v1", "m")], prompt_version="v2",
                            memory_enabled=False, window=8)
        specs = [Episode(f"fake-{i}", "fake_scienceworld", max_steps=3,
                         options={"success_after": 3}) for i in range(2)]
        transport = lambda arm: ScriptedTransport(
            lambda req: '{"action":"advance"}' if req.purpose == "actor" else '{}', delay_s=0.0)
        job = await run_suite(specs, cfg, tmp_path / "suite", ["off"],
                              transport_factory=transport)
        condition = "off__free_form__short_window__v2"
        lines = (tmp_path / "suite/episodes.jsonl").read_text().splitlines()
        assert len(lines) == 2
        record = json.loads(lines[0])
        assert record["condition"] == condition
        assert record["steps"] == 3
        assert record["success"] is True
        assert (tmp_path / "suite/summary.json").is_file()
        assert (tmp_path / "suite/summary.md").is_file()
        assert job["arms"][condition]["successes"] == 2
    asyncio.run(check())


def test_suite_reports_infra_errors_separately(tmp_path, monkeypatch):
    def failed_environment(*args):
        raise RuntimeError("JVM startup fixture")

    monkeypatch.setattr("langgraph_agent.runtime.EnvProcess", failed_environment)
    cfg = RuntimeConfig([Endpoint("a", "http://a/v1", "m")])
    job = asyncio.run(run_suite([Episode("ep", "scienceworld")], cfg, tmp_path, ["off"],
                                transport_factory=lambda arm: ScriptedTransport(lambda req: "{}")))
    assert job["status"] == "infra_error"
    assert job["infra_errors"] == 1
    record = json.loads((tmp_path / "episodes.jsonl").read_text())
    assert record["end_reason"] == "infra_error"
    assert "JVM startup fixture" in record["infra_error"]
