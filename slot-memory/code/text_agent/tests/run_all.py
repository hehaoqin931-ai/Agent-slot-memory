"""Dependency-free contract tests. Run: python -m text_agent.tests.run_all"""

from __future__ import annotations

import json
import traceback

from ..agent.memory import MemoryScheduler, validate_snapshot
from ..agent import menu
from ..agent.parsing import ActionParseError, parse_action
from ..agent.prompts import build_actor_messages, build_recovery_messages
from ..agent.render import render_recent
from ..agent.runner import EpisodeConfig, run_episode
from ..agent.policy import ScriptedPolicy
from ..contracts import EpisodeSpec, Transition
from ..envs.fake import FakeEnv
from ..eval.manifests import build_scienceworld_manifest, load_manifest, sha256_of
from ..eval.metrics import aggregate
from ..inference.client import OpenAICompatClient


def test_parse_action_accepts_single_object():
    assert parse_action('{"action":"look around"}') == "look around"
    assert parse_action('  {"action": "go north"}  ') == "go north"


def test_parse_action_rejects_bad_shapes():
    cases = {
        "": "empty",
        "look": "not_json_object",
        '{"action":"look"}\n{"action":"go"}': "multi_line",
        '{"action":"look","why":"x"}': "extra_fields",
        '{"action":3}': "not_string",
        '{"action":"  "}': "empty_action",
        '```json\n{"action":"look"}\n```': "multi_line",
        '{"action":"a\\nb"}': "newline_in_action",
    }
    for text, kind in cases.items():
        try:
            parse_action(text)
        except ActionParseError as exc:
            assert exc.kind == kind, (text, exc.kind, kind)
        else:
            raise AssertionError(f"expected {kind} for {text!r}")


def test_parse_action_admissible():
    assert parse_action('{"action":"open door"}', ["open door", "look"]) == "open door"
    try:
        parse_action('{"action":"dance"}', ["open door"])
    except ActionParseError as exc:
        assert exc.kind == "not_admissible"
    else:
        raise AssertionError("expected not_admissible")


def test_parse_action_v2_guards():
    fenced = '```json\n{"action":"look around"}\n```'
    assert parse_action(fenced, strip_fence=True) == "look around"
    try:
        parse_action(fenced)
    except ActionParseError as exc:
        assert exc.kind == "multi_line"
    else:
        raise AssertionError("v1 parsing must keep rejecting fences")

    for text in ('{"action":"one environment command"}', '{"action":"<command>"}'):
        try:
            parse_action(text, reject_placeholder=True)
        except ActionParseError as exc:
            assert exc.kind == "placeholder", (text, exc.kind)
        else:
            raise AssertionError(f"expected placeholder rejection for {text!r}")

    assert (
        parse_action(
            '{"action":"Focus On  Thermometer."}',
            ["focus on thermometer"],
            normalize_admissible=True,
        )
        == "focus on thermometer"
    )
    try:
        parse_action('{"action":"dance"}', ["look"], normalize_admissible=True)
    except ActionParseError as exc:
        assert exc.kind == "not_admissible"
    else:
        raise AssertionError("expected not_admissible")


def test_prompt_v2_messages():
    messages = build_actor_messages(
        "Boil water.",
        "Step 1\nExecuted command: look around\nObserved result: kitchen",
        admissible=["look around", "focus on stove"],
        prompt_version="v2",
        scene="You are in the kitchen.",
    )
    system, user = messages[0]["content"], messages[-1]["content"]
    assert "Command grammar" in system
    assert "No known action matches that input." in system
    assert '{"action":"look around"}' in system
    assert "Do not copy them" in system
    assert "one environment command" not in system + user
    assert "You are in the kitchen." in user
    assert "Executed command: look around" in user
    assert "copy exactly one line" in user and "focus on stove" in user

    free = build_actor_messages("Boil water.", "r", prompt_version="v2", scene="s")
    assert "none supplied" in free[-1]["content"]

    recovery = build_recovery_messages(
        "Boil water.",
        "r",
        prompt_version="v2",
        scene="s",
        previous_text='{"action":"one environment command"}',
        error_kind="placeholder",
    )
    tail = recovery[-1]["content"]
    assert "not executed" in tail and "placeholder" in tail
    assert '{"action":"one environment command"}' in tail
    assert len(recovery[-1]["content"]) > len(free[-1]["content"])


def test_prompt_v2_menu_variant():
    messages = build_actor_messages(
        "Boil water.",
        "r",
        prompt_version="v2",
        scene="You are in the kitchen.",
        menu="MENU BODY",
    )
    system, user = messages[0]["content"], messages[-1]["content"]
    assert "copy exactly one of them" not in system
    assert "shows a command menu" in system
    assert "MENU BODY" in user and "Admissible commands" not in user
    try:
        EpisodeConfig(action_mode="admissible_menu")
    except ValueError:
        pass
    else:
        raise AssertionError("admissible_menu must require prompt v2")
    assert (
        EpisodeConfig(action_mode="admissible_menu", prompt_version="v2").condition_name("off")
        == "off__admissible_menu__short_window__v2"
    )


def test_menu_sanitize_drops_malformed():
    raw = [
        "look around",
        "inventory",
        "wait",
        "wait1",
        "task",
        "reset",
        "connect agent to air",
        "connect agent to door to kitchen",
        "go to door to kitchen",
        "go to kitchen",
        "dance",
        "look around",
        "take " + "x" * 90,
        "heat kettle in the kitchen",
    ]
    context = "This room is called the kitchen. Task: heat water in the kettle."
    cleaned = menu.sanitize(raw)
    assert "wait1" not in cleaned and "task" not in cleaned and "reset" not in cleaned
    assert "connect agent to air" not in cleaned and "go to door to kitchen" not in cleaned
    assert "dance" not in cleaned and cleaned.count("look around") == 1
    assert not any(len(line) > menu.MAX_LINE_CHARS for line in cleaned)
    groups = menu.select(raw, context)
    offered = {line for lines in groups.values() for line in lines}
    assert "look around" in offered and "inventory" in offered and "wait" in offered
    assert "go to kitchen" in groups["move"]
    assert "heat kettle in the kitchen" not in offered  # room name in a non-move line
    text = menu.render_selected(groups)
    assert text.startswith(menu.HEADER) and text.endswith(menu.FOOTER)
    assert "wait1" not in text and "connect agent" not in text


def test_menu_caps_total_lines():
    raw = [f"take object{i} from table" for i in range(100)]
    raw += [f"look at thing{i}" for i in range(50)]
    groups = menu.select(raw, "Task: take object1 from table", focus="Task: take object1 from table")
    assert len(groups["act"]) <= menu.GROUP_CAPS["act"]
    assert len(groups["inspect"]) <= menu.GROUP_CAPS["inspect"]
    text = menu.render_selected(groups, max_lines=20)
    assert len(text.splitlines()) <= 20 + 2  # header + footer
    empty = menu.select([], "Task: x")
    assert menu.render_selected(empty) == menu.EMPTY_MENU


def test_runner_menu_mode_is_hint_only():
    env = FakeEnv(admissible=True)
    policy = ScriptedPolicy(['{"action":"dance"}', '{"action":"win"}'])
    cfg = EpisodeConfig(action_mode="admissible_menu", prompt_version="v2", record_prompts=True)
    record = run_episode(_spec(limit=4), env, policy, cfg, "cond", "off")
    env.close()
    # "dance" is outside the menu and still executes: the menu is not a whitelist.
    assert record["success"] and record["steps"] == 2
    assert record["protocol"]["menu_steps"] == 2
    assert record["protocol"]["admissible_failures"] == 0
    prompt = record["_request_log"][0]["prompt"]
    assert "command menu" in prompt[0]["content"]
    assert menu.HEADER in prompt[-1]["content"]
    assert "copy exactly one line" not in prompt[-1]["content"]


def test_runner_menu_mode_counts_menu_hits():
    env = FakeEnv(admissible=True)
    policy = ScriptedPolicy(['{"action":"go north"}', '{"action":"win"}'])
    cfg = EpisodeConfig(action_mode="admissible_menu", prompt_version="v2")
    record = run_episode(_spec(limit=4), env, policy, cfg, "cond", "off")
    env.close()
    assert record["success"] and record["protocol"]["menu_hits"] == 1


def test_condition_name_keeps_v1_paths():
    assert EpisodeConfig().condition_name("off") == "off__free_form__short_window"
    assert (
        EpisodeConfig(prompt_version="v2").condition_name("on")
        == "on__free_form__short_window__v2"
    )


def test_scheduler_timing():
    scheduler = MemoryScheduler(window=8, batch=4)
    assert scheduler.due(11) is None
    assert scheduler.due(12) == (1, 4)
    scheduler.advance(4)
    assert scheduler.due(15) is None
    assert scheduler.due(16) == (5, 8)


def _snapshot(through=4, evidence=None):
    return {
        "through_step": through,
        "known_facts": [
            {
                "subject": "pot",
                "relation": "location",
                "value": "sink",
                "status": "observed",
                "evidence_steps": evidence or [1, 3],
            }
        ],
        "completed_subgoals": [],
        "tested_actions": [],
        "open_questions": [],
    }


def test_snapshot_validation():
    allowed = {1, 2, 3, 4}
    validate_snapshot(_snapshot(), allowed, 1024)
    for bad in (_snapshot(evidence=[9]), _snapshot(through=7)):
        try:
            validate_snapshot(bad, allowed, 1024)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected snapshot rejection: {bad}")
    extra = _snapshot()
    extra["notes"] = "x"
    try:
        validate_snapshot(extra, allowed, 1024)
    except ValueError:
        pass
    else:
        raise AssertionError("expected extra-key rejection")


def _spec(limit=3):
    return EpisodeSpec("fake-0", "fake", "fake", 0, "dev", step_limit=limit)


def test_runner_success_and_atomic_steps():
    env = FakeEnv()
    policy = ScriptedPolicy(['{"action":"look"}', '{"action":"win"}'])
    record = run_episode(_spec(), env, policy, EpisodeConfig(), "cond", "off")
    assert record["success"] and record["steps"] == 2 and record["end_reason"] == "success"
    assert len(record["transitions"]) == 2
    env.close()


def test_runner_recovery_and_invalid_output():
    env = FakeEnv()
    policy = ScriptedPolicy(["garbage", '{"action":"look"}'])
    record = run_episode(_spec(), env, policy, EpisodeConfig(), "cond", "off")
    assert record["protocol"]["recovered"] and record["steps"] == 1
    env.close()

    env = FakeEnv()
    policy = ScriptedPolicy(["garbage", "still garbage"])
    record = run_episode(_spec(), env, policy, EpisodeConfig(), "cond", "off")
    assert record["end_reason"] == "format_failure" and record["steps"] == 0
    assert len(record["transitions"]) == 0
    env.close()


def test_runner_admissible_and_truncation():
    env = FakeEnv(admissible=True)
    policy = ScriptedPolicy(['{"action":"dance"}', '{"action":"look"}'])
    record = run_episode(
        _spec(), env, policy, EpisodeConfig(action_mode="admissible_exact"), "cond", "off"
    )
    assert record["protocol"]["admissible_failures"] == 1
    env.close()

    env = FakeEnv()
    policy = ScriptedPolicy(['{"action":"look"}', '{"action":"look"}'])
    record = run_episode(_spec(limit=2), env, policy, EpisodeConfig(), "cond", "off")
    assert record["end_reason"] == "budget_truncated" and record["steps"] == 2
    env.close()


def test_runner_v2_recovery_carries_previous_reply():
    env = FakeEnv()
    policy = ScriptedPolicy(['{"action":"one environment command"}', '{"action":"win"}'])
    cfg = EpisodeConfig(prompt_version="v2", recovery_retries=2, record_prompts=True)
    record = run_episode(_spec(), env, policy, cfg, "cond", "off")
    assert record["success"] and record["steps"] == 1
    assert record["protocol"]["recovered"] is True
    log = record["_request_log"]
    assert log[0]["parse_error"] == "placeholder"
    assert "one environment command" in log[1]["prompt"][-1]["content"]
    assert "not executed" in log[1]["prompt"][-1]["content"]
    assert record["task_text"] == "fake task"
    assert record["initial_observation"] == "You are in a small room."
    env.close()


def test_runner_v2_retry_budget_and_fallback():
    env = FakeEnv()
    policy = ScriptedPolicy(["garbage", "garbage", '{"action":"win"}'])
    record = run_episode(
        _spec(), env, policy, EpisodeConfig(prompt_version="v2", recovery_retries=2), "cond", "off"
    )
    assert record["success"] and record["steps"] == 1 and record["protocol"]["recovered"]
    env.close()

    env = FakeEnv()
    record = run_episode(
        _spec(),
        env,
        ScriptedPolicy(["garbage", "garbage", "garbage"]),
        EpisodeConfig(prompt_version="v2", recovery_retries=0, fallback_action="look"),
        "cond",
        "off",
    )
    assert record["steps"] == 3 and record["protocol"]["fallbacks"] == 3
    assert record["end_reason"] == "budget_truncated"
    env.close()


def test_public_info_audit_free_form():
    messages = build_actor_messages("Task: boil water", "Step 0 (initial observation)\nObserved result: x")
    user = messages[-1]["content"]
    assert "not provided" in user and "Current admissible commands" in user
    assert "Earlier memory:\nnull" in user
    assert "admissible list" not in user.lower()
    assert "expert" not in user.lower() and "private" not in user.lower()


def test_memory_write_timing_in_runner():
    calls = []

    class Writer:
        def write(self, task_text, previous, transitions, batch_range):
            calls.append((len(transitions), batch_range))
            return {
                "through_step": batch_range[1],
                "known_facts": [],
                "completed_subgoals": [],
                "tested_actions": [],
                "open_questions": [],
            }, None

    env = FakeEnv()
    policy = ScriptedPolicy(lambda _i: '{"action":"look"}')
    cfg = EpisodeConfig(memory_mode="text_memory")
    record = run_episode(_spec(limit=20), env, policy, cfg, "cond", "off", Writer())
    env.close()
    # N=8, K=4: first write after 12 transitions (before the step-13 decision),
    # then after 16 (before the step-17 decision).
    assert calls[0] == (12, (1, 4)) and calls[1] == (16, (5, 8)), calls
    assert record["memory"]["writes"] == len(calls)


def test_render_marks_current():
    assert "initial observation" in render_recent([], "hello")
    assert render_recent([], "hello", empty_text="(none)") == "(none)"
    text = render_recent([Transition(1, "look", "old")], "new")
    assert "(current observation)" in text and "Executed command: look" in text


class _FakeAdapter:
    def task_names(self):
        return ["boil", "melt"]

    def split_variations(self, split, task=None):
        return [0, 1, 2]

    def max_variations(self, task):
        return 3


def test_manifest_roundtrip():
    manifest = build_scienceworld_manifest(_FakeAdapter(), variations_per_task=2)
    assert len(manifest["episodes"]) == 4
    assert manifest["episode_sha256"] == sha256_of(manifest["episodes"])
    path = "/tmp/text_agent_manifest_test.json"
    with open(path, "w") as handle:
        json.dump(manifest, handle)
    loaded = load_manifest(path)
    assert len(loaded["episodes"]) == 4


def test_metrics():
    records = [
        {"condition": "a", "task": "t", "success": True, "score": 100, "steps": 5,
         "end_reason": "success", "protocol": {}, "generation": {"requests": 5}},
        {"condition": "a", "task": "t", "success": False, "score": 0, "steps": 3,
         "end_reason": "budget_truncated", "protocol": {}, "generation": {"requests": 3}},
    ]
    summary = aggregate(records)
    assert summary["conditions"]["a"]["success_rate"] == 0.5


def test_think_tag_split():
    payload = {
        "choices": [
            {
                "message": {"content": "reasoning here</think" + ">{\"action\":\"look\"}"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    }
    result = OpenAICompatClient._parse_response(payload, 1.0, "think_tag", "reasoning_content")
    assert result.final_text == '{"action":"look"}' and result.reasoning_text == "reasoning here"


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
