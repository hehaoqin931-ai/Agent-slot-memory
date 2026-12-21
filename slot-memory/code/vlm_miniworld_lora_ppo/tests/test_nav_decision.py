"""Model-free tests for the decomposed decision process.

Covers the phase prompt, the optional execution state, native thinking parsing,
few-shot demonstrations and the added behaviour metrics.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import vlm_miniworld_lora_ppo.env as env_module
import vlm_miniworld_lora_ppo.run_nav_baseline as runner
from vlm_miniworld_lora_ppo import eval_nav
from vlm_miniworld_lora_ppo.config import load_config
from vlm_miniworld_lora_ppo.maze import MazeGeometry
from vlm_miniworld_lora_ppo.nav_agent import NavAgent, split_thinking
from vlm_miniworld_lora_ppo.nav_execution import ExecutionState
from vlm_miniworld_lora_ppo.nav_history import History
from vlm_miniworld_lora_ppo.nav_memory import NavMemoryConfig
from vlm_miniworld_lora_ppo.nav_prompts import (ACTOR_SYSTEM, ACTOR_SYSTEM_DECOMPOSED,
                                               FEWSHOT_DEMONSTRATIONS, PHASES,
                                               THINKING_NOTE, build_actor_messages,
                                               render_system)

CFG = NavMemoryConfig()


def _frame(value: int = 0) -> np.ndarray:
    return np.full((8, 8, 3), value, np.uint8)


def _history(length: int = 4) -> History:
    history = History()
    history.start(_frame(0))
    for index in range(length - 1):
        history.append("LEFT" if index % 2 else "FORWARD", _frame(index + 1))
    return history


def _texts(messages) -> str:
    return " ".join(item.get("text", "") for item in messages[1]["content"]
                    if item.get("type") == "text")


def _answer(**over) -> str:
    payload = {"observation": "open floor ahead", "belief_update": "opening aligned",
               "decision_note": "keep turning", "phase": "align_entry",
               "action": "LEFT"}
    payload.update(over)
    return json.dumps(payload)


@dataclass
class Reply:
    text: str
    prompt_tokens: int = 5
    output_tokens: int = 3
    seconds: float = 0.0


class Backend:
    def __init__(self, replies):
        self.replies = list(replies)
        self.budgets: list[int] = []
        self.thinking: list[bool] = []

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def generate_batch(self, batch, max_new_tokens, enable_thinking=False):
        self.budgets.append(max_new_tokens)
        self.thinking.append(enable_thinking)
        out = [self.replies.pop(0) for _ in batch]
        return [Reply(item) if isinstance(item, str) else item for item in out]


class PathEnv:
    """MiniWorld stand-in whose truth cell and displacement follow a script."""

    def __init__(self, cfg, cells, moves, heading_deg=0.0):
        self.geometry = MazeGeometry(cfg)
        self.cells = list(cells)
        self.moves = list(moves)
        self.heading_deg = heading_deg
        self.position = np.array([0.75, 0.0, 0.75])
        self.cell = cells[0]
        self.index = 0
        self.success = False

    def reset(self, *, seed=None, options=None):
        self.index = 0
        self.position = np.array([0.75, 0.0, 0.75])
        self.cell = self.cells[0]
        return _frame(0), self.info(0.0, False)

    def step(self, action):
        moved = self.moves[self.index]
        self.position = self.position + np.array([moved, 0.0, 0.0])
        self.cell = self.cells[self.index]
        self.index += 1
        return (_frame(self.index % 255), 0.0, False, False,
                self.info(moved, False))

    def info(self, moved, truncated):
        return {"agent_xy": self.position.copy(),
                "heading": math.radians(self.heading_deg),
                "cell": self.cell, "target_visible": False, "discovered": False,
                "success": self.success, "delta_area": moved,
                "reward_explore": 0.0, "reward_goal": 0.0, "coverage": 0.05,
                "start": (0, 0), "goal": (7, 7), "truncated": truncated}

    def close(self):
        pass


def _args(tmp_path: Path, **over):
    base = dict(condition="short_window", split="test", episodes=1, n_envs=1,
                max_steps=6, seed=0, target=runner.DEFAULT_TARGET,
                snapshot_bytes=12 * 1024, cue_chars=120, evidence_max=8,
                actor_max_new_tokens=160, summarizer_max_new_tokens=640,
                context_tokens=4096, save_frames=False, argv=[],
                decision_prompt="decomposed", execution_state_enabled=False,
                thinking_enabled=False, thinking_max_new_tokens=1024,
                few_shot_enabled=False, summary_k=0, max_images=8, max_num_seqs=0,
                out=str(tmp_path / "run"), run_name="run")
    base.update(over)
    return SimpleNamespace(**base)


def _run(monkeypatch, tmp_path, env=None, backend=None, **over):
    monkeypatch.setattr(env_module, "make_env", lambda cfg: env or PathEnv(
        cfg, [(0, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0)],
        [0.0, 0.15, 0.0, 0.0, 0.0, 0.0]))
    args = _args(tmp_path, **over)
    cfg = load_config(None)
    backend = backend or runner.ScriptedNavBackend()
    return runner.run_condition(cfg, args, Path(args.out), backend,
                                {"backend": "scripted"})


# -- prompts ---------------------------------------------------------------
def test_original_prompt_adds_no_execution_state():
    messages, images = build_actor_messages(_history().window(4), None)
    assert messages[0]["content"] == render_system(ACTOR_SYSTEM)
    assert messages[1]["content"][0]["text"].startswith(
        f"Target: {runner.DEFAULT_TARGET}\nmemory = null\noutput_schema:")
    assert "execution_state" not in _texts(messages)
    assert len(images) == 4


def test_window_reports_env_feedback_next_to_each_action():
    history = History()
    history.start(_frame(0))
    history.append("FORWARD", _frame(1), {"result": "moved"})
    history.append("LEFT", _frame(2), {"result": "blocked"})
    messages, _ = build_actor_messages(history.window(4), None)
    texts = _texts(messages)
    assert ('executed_action=FORWARD env_feedback={"result": "moved"}') in texts
    assert ('executed_action=LEFT env_feedback={"result": "blocked"}') in texts


def test_thinking_note_caps_the_reasoning_region():
    messages, _ = build_actor_messages(_history().window(4), None,
                                       decision_prompt="decomposed", thinking=True)
    assert messages[0]["content"].endswith(THINKING_NOTE)
    assert "about six sentences" in THINKING_NOTE
    assert "forced FORWARD" in THINKING_NOTE


def test_decomposed_prompt_adds_phases_and_evidence_check():
    messages, images = build_actor_messages(_history().window(4), None,
                                            decision_prompt="decomposed")
    assert messages[0]["content"] == render_system(ACTOR_SYSTEM_DECOMPOSED)
    system = messages[0]["content"]
    for phase in PHASES:
        assert phase in system
    assert "o_{i+1}" in system
    assert "env_feedback is the only reliable evidence" in system
    assert "\"phase\"" in _texts(messages)
    assert len(images) == 4


def test_execution_state_block_and_subgoal_schema():
    state = {"phase": "align_entry", "subgoal_active": True, "subgoal_id": 1,
             "target_cue": "opening right of center", "ref_frame": 2,
             "completion_condition": "opening centered", "expected_change": "turn",
             "steps_on_subgoal": 2}
    messages, _ = build_actor_messages(_history().window(4), None,
                                       decision_prompt="decomposed",
                                       execution_state=state)
    text = _texts(messages)
    assert "execution_state = " in text
    assert "\"subgoal_id\": 1" in text
    assert "\"subgoal\"" in text


def test_few_shot_has_explicit_episode_boundary():
    messages, _ = build_actor_messages(_history().window(4), None,
                                       decision_prompt="decomposed", few_shot=True)
    text = _texts(messages)
    assert FEWSHOT_DEMONSTRATIONS in text
    assert "End of demonstrations. A new episode begins" in text
    assert text.index("End of demonstrations") < text.index("frame 1")


def test_thinking_note_and_marker_split():
    messages, _ = build_actor_messages(_history().window(4), None,
                                       decision_prompt="decomposed", thinking=True)
    assert messages[0]["content"].endswith(THINKING_NOTE)
    thinking, answer = split_thinking("step by step\n<｜end▁of▁thinking｜>\n{\"action\": \"LEFT\"}")
    assert thinking == "step by step\n"
    assert answer.strip() == "{\"action\": \"LEFT\"}"
    thinking, answer = split_thinking("reason <｜end▁of▁thinking｜>{}")
    assert thinking == "reason " and answer == "{}"
    thinking, answer = split_thinking(
        "checking the response now\n</think>\n{\"action\": \"LEFT\"}")
    assert thinking.endswith("response now\n")
    assert answer.strip() == "{\"action\": \"LEFT\"}"
    assert split_thinking("the response is plain text") == ("", "the response is plain text")
    assert split_thinking("no marker") == ("", "no marker")


# -- parsing ---------------------------------------------------------------
def test_parser_reads_only_the_final_answer():
    raw = ('Example: {"action": "RIGHT"}\nreasoning about the view\n'
           '<｜end▁of▁thinking｜>\n' + _answer())
    agent = NavAgent(Backend([raw]), CFG, thinking_enabled=True,
                     decision_prompt="decomposed",
                     thinking_max_new_tokens=2048)
    decision = agent.act_batch([{"window": _history().window(4), "memory": None}])[0]
    assert decision.action_name == "LEFT"
    assert decision.payload["action"] == "LEFT"
    assert "Example" in decision.thinking and "Example" in decision.raw
    assert "Example" not in decision.answer
    assert decision.hit_token_limit is False
    assert agent.backend.budgets == [2048]
    assert agent.backend.thinking == [True]


def test_truncated_reply_falls_back_to_forward_without_retry():
    agent = NavAgent(Backend([Reply("still reasoning", output_tokens=1024)]), CFG,
                     thinking_enabled=True, decision_prompt="decomposed",
                     thinking_max_new_tokens=1024)
    decision = agent.act_batch([{"window": _history().window(4), "memory": None}])[0]
    assert not decision.invalid
    assert decision.action_name == "FORWARD" and decision.action == 2
    assert decision.fallback
    assert decision.hit_token_limit
    assert len(agent.backend.budgets) == 1
    assert any("falling back to FORWARD" in problem for problem in decision.problems)


def test_unclosed_reply_within_budget_is_repaired():
    replies = [Reply("still reasoning", output_tokens=300),
               Reply("briefly\n</think>\n" + _answer())]
    agent = NavAgent(Backend(replies), CFG, thinking_enabled=True,
                     decision_prompt="decomposed", thinking_max_new_tokens=1024)
    decision = agent.act_batch([{"window": _history().window(4), "memory": None}])[0]
    assert decision.repaired and decision.action_name == "LEFT"
    assert len(agent.backend.budgets) == 2


def test_unclosed_thinking_region_is_never_parsed_as_the_answer():
    raw = '{"action": "RIGHT"}\nstill reasoning about the doorway'
    replies = [Reply(raw, output_tokens=300) for _ in range(2)]
    agent = NavAgent(Backend(replies), CFG, thinking_enabled=True,
                     decision_prompt="decomposed", thinking_max_new_tokens=1024)
    decision = agent.act_batch([{"window": _history().window(4), "memory": None}])[0]
    assert decision.invalid and decision.action_name is None
    assert any("no final answer" in problem for problem in decision.problems)
    assert decision.thinking_closed is False


def test_missing_phase_is_recorded_but_the_action_survives():
    payload = {"observation": "x", "belief_update": "x", "decision_note": "x",
               "action": "FORWARD"}
    agent = NavAgent(Backend([json.dumps(payload)]), CFG,
                     decision_prompt="decomposed")
    decision = agent.act_batch([{"window": _history().window(4), "memory": None}])[0]
    assert decision.action_name == "FORWARD" and not decision.invalid
    assert decision.phase is None
    assert any("phase is missing" in problem for problem in decision.problems)


# -- execution state -------------------------------------------------------
def test_execution_state_ids_and_steps_are_program_owned():
    state = ExecutionState()
    state.reset()
    state.update("inspect_area", {"status": "new", "target_cue": "opening",
                                  "ref_frame": 1,
                                  "completion_condition": "centered",
                                  "expected_change": "turn"})
    assert (state.subgoal_id, state.steps_on_subgoal, state.active) == (1, 1, True)
    state.update("align_entry", {"status": "continue", "target_cue": "opening",
                                 "ref_frame": 2,
                                 "completion_condition": "centered",
                                 "expected_change": "turn"})
    assert (state.subgoal_id, state.steps_on_subgoal) == (1, 2)
    state.update("recover_blocked", {"status": "done", "target_cue": "",
                                     "ref_frame": 0,
                                     "completion_condition": "",
                                     "expected_change": ""})
    assert state.active is False and state.steps_on_subgoal == 0
    state.update("align_entry", {"status": "continue", "target_cue": "new",
                                 "ref_frame": 3,
                                 "completion_condition": "c",
                                 "expected_change": "e"})
    assert (state.subgoal_id, state.steps_on_subgoal) == (2, 1)
    state.reset()
    assert state.snapshot()["subgoal_id"] == 0 and state.snapshot()["phase"] is None


def test_execution_state_requires_the_decomposed_prompt():
    with pytest.raises(ValueError):
        NavAgent(Backend([]), CFG, execution_state_enabled=True)
    with pytest.raises(ValueError):
        NavAgent(Backend([]), CFG, few_shot_enabled=True)


def test_disabled_baseline_never_reads_execution_state(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, decision_prompt="original")
    steps = [json.loads(line) for line in
             (Path(result["output"]) / "steps.jsonl").read_text().splitlines()]
    assert steps
    assert all(entry["execution_state_before"] is None for entry in steps)
    assert all(entry["actor"]["phase"] is None for entry in steps)
    assert result["nav_config"]["execution_state_enabled"] is False


def test_execution_state_is_cleared_between_episodes(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, episodes=2, execution_state_enabled=True)
    episodes = result["episodes"]
    assert len(episodes) == 2
    steps = [json.loads(line) for line in
             (Path(result["output"]) / "steps.jsonl").read_text().splitlines()]
    first_of_second = [entry for entry in steps
                       if entry["episode"] == episodes[1]["index"]]
    assert first_of_second
    assert first_of_second[0]["execution_state_before"]["subgoal_id"] == 0


def test_flags_run_end_to_end_with_thinking_and_few_shot(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, decision_prompt="decomposed",
                  execution_state_enabled=True, thinking_enabled=True,
                  thinking_max_new_tokens=2048, few_shot_enabled=True)
    episode = result["episodes"][0]
    assert episode["phase_counts"].get("inspect_area", 0) > 0
    assert episode["actor_thinking_tokens"] > 0
    assert episode["subgoal_starts"] > 0
    assert result["nav_config"]["thinking_max_new_tokens"] == 2048
    steps = [json.loads(line) for line in
             (Path(result["output"]) / "steps.jsonl").read_text().splitlines()]
    assert steps[0]["actor"]["thinking"]
    assert steps[0]["actor"]["thinking_tokens"] > 0
    assert "hit_token_limit_rate" in result["summary"]


# -- new behaviour metrics -------------------------------------------------
def test_runner_reports_left_start_progress_and_stalls(monkeypatch, tmp_path):
    cells = [(0, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0)]
    moves = [0.0, 0.5, 0.0, 0.0, 0.5, 0.0]
    result = _run(monkeypatch, tmp_path, decision_prompt="original", max_steps=6,
                  env=PathEnv(load_config(None).env, cells, moves))
    episode = result["episodes"][0]
    assert episode["left_start"] is True
    assert episode["left_start_step"] == 2
    assert episode["repeated_blocked"] >= 1
    assert episode["forward_progress"] >= 1
    assert episode["longest_no_progress"] >= 2


def test_eval_metrics_use_recorded_moves_and_cells():
    cfg = load_config(None)
    geometry = MazeGeometry(cfg.env)
    cells = [(0, 0), (0, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0)]
    moves = [0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0]
    actions = ["LEFT", "RIGHT", "FORWARD", "FORWARD", "FORWARD", "FORWARD", "LEFT"]
    neighbor = geometry.adjacency[(0, 0)][0]
    center = geometry.cell_center(neighbor)
    heading = math.degrees(math.atan2(-(center[1] - 0.75), center[0] - 0.75))
    truth = []
    for index, (cell, action, moved) in enumerate(zip(cells, actions, moves)):
        truth.append({"episode": 0, "step": index, "action": action,
                      "moved": moved,
                      "truth": {"cell": list(cell), "agent_xy": [0.75, 0.75],
                                "heading_deg": heading, "target_visible": False,
                                "discovered": False, "success": False,
                                "coverage": 0.05}})
    record = {"index": 0, "condition": "short_window", "success": False, "steps": 7,
              "termination": "step_budget", "coverage": 0.05, "start": [0, 0],
              "cursor": 0, "through_step": None}
    metrics = eval_nav.episode_metrics(record, truth, [], [], geometry, cfg.env)
    assert metrics["left_start"] is True and metrics["left_start_step"] == 3
    assert metrics["forward_progress"] == 2
    assert abs(metrics["progress_m"] - 1.0) < 1e-6
    assert metrics["repeated_blocked"] == 1
    assert metrics["longest_no_progress"] == 2
    assert metrics["doorway_attempts"] >= 1
    assert metrics["doorway_successes"] <= metrics["doorway_attempts"]
    assert metrics["actor_thinking_tokens"] == 0
