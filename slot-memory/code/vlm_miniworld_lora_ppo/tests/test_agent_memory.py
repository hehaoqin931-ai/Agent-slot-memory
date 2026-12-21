"""Model-free tests for the summariser memory and the long-episode runner."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from vlm_miniworld_lora_ppo import run_long_episode
from vlm_miniworld_lora_ppo.agent_memory import (EpisodeWindow, LongEpisodeAgent,
                                                MemoryConfig, Round, actor_messages,
                                                empty_memory, parse_action,
                                                sanitise_memory, summarizer_messages)
from vlm_miniworld_lora_ppo.config import EnvConfig, load_config
from vlm_miniworld_lora_ppo.maze import MazeGeometry

CFG = MemoryConfig(window_rounds=2, compress_every=2, memory_token_cap=512)


@dataclass
class Reply:
    text: str
    prompt_tokens: int = 5
    output_tokens: int = 3
    seconds: float = 0.0


class FakeBackend:
    def __init__(self, replies, count=None):
        self.replies = list(replies)
        self.batches = []
        self.count = count or (lambda text: len(text.split()))

    def count_tokens(self, text: str) -> int:
        return self.count(text)

    def generate_batch(self, batch, max_new_tokens):
        self.batches.append({"size": len(batch), "max_new_tokens": max_new_tokens})
        out = []
        for _ in batch:
            text = self.replies.pop(0) if self.replies else ""
            out.append(Reply(text))
        return out


def _frame(value: int = 0) -> np.ndarray:
    return np.full((8, 8, 3), value, np.uint8)


def _round(step: int, value: int = 0) -> Round:
    return Round(step=step, frame=_frame(value), obs_sha1=f"sha{step}",
                 raw_output='{"action": "forward"}', action=2, action_name="forward",
                 feedback={"blocked": False, "target_visible": False, "success": False},
                 observation_summary="wall ahead")


VALID_MEMORY = {
    "goal_status": {"state": "unseen", "evidence_steps": []},
    "current_belief": {"description": "north corridor", "confidence": 0.4,
                       "source_steps": [3]},
    "landmarks": ["junction with two doors"],
    "topological_edges": [],
    "visited_or_tested": [],
    "frontiers": ["door on the right"],
    "failed_actions_and_corrections": [],
    "uncertainties": [],
    "supersedes_steps": [],
}


# -- context assembly ------------------------------------------------------
def test_no_memory_prompt_is_the_window_without_the_memory_block():
    window = [_round(1), _round(2)]
    with_memory, images_with = actor_messages(empty_memory(), window, _frame(9), 3, 20, CFG)
    without, images_without = actor_messages(None, window, _frame(9), 3, 20, CFG)

    assert len(images_with) == len(images_without) == 3
    assert with_memory[0] == without[0]
    assert with_memory[1]["content"][0]["type"] == "text"
    assert "Compact memory" in with_memory[1]["content"][0]["text"]
    assert with_memory[1]["content"][1:] == without[1]["content"]
    assert "Compact memory" not in json.dumps(without)


def test_summariser_sees_public_records_only():
    messages, images = summarizer_messages(empty_memory(), [_round(1)], CFG)
    text = json.dumps(messages)
    assert len(images) == 1
    assert "agent_xy" not in text and "coverage" not in text


def test_public_feedback_drops_simulator_truth():
    cfg = EnvConfig()
    info = {"agent_xy": np.array([3.0, 4.0]), "heading": 1.0, "cell": (1, 1),
            "target_visible": True, "discovered": True, "success": False,
            "delta_area": 0.25, "coverage": 0.5, "start": (0, 0), "goal": (7, 7)}
    feedback = run_long_episode.public_feedback(np.array([3.0, 4.0]), info, 2, cfg)
    assert set(feedback) == {"blocked", "target_visible", "success"}
    blocked = run_long_episode.public_feedback(np.array([3.0, 4.0]), info, 2, cfg)
    assert blocked["blocked"] is True
    moved = run_long_episode.public_feedback(
        np.array([3.0, 4.0 - cfg.forward_step]), info, 2, cfg)
    assert moved["blocked"] is False


# -- window ----------------------------------------------------------------
def test_window_evicts_old_rounds_and_reports_when_to_compress():
    window = EpisodeWindow(CFG)
    flags = [window.push(_round(step)) for step in range(5)]
    assert flags == [False, False, False, True, True]
    assert [r.step for r in window.rounds] == [3, 4]
    assert [r.step for r in window.pending] == [0, 1, 2]
    assert [r.step for r in window.evict()] == [0, 1, 2]
    assert window.pending == []


# -- parsing and schema ----------------------------------------------------
def test_parse_action_accepts_json_and_rejects_free_text():
    assert parse_action({"action": "LEFT"}) == (0, "left")
    assert parse_action({"action": 2}) == (2, "forward")
    assert parse_action(None, "forward") == (2, "forward")
    assert parse_action({"action": "jump"}) is None
    assert parse_action(None, "I will turn left") is None


def test_sanitise_trims_lists_and_coerces_bad_fields():
    payload = dict(VALID_MEMORY)
    payload["landmarks"] = [f"l{i}" for i in range(20)]
    payload["goal_status"] = {"state": "maybe", "evidence_steps": ["x", 4]}
    payload["current_belief"] = {"description": "d" * 500, "confidence": 7.0,
                                 "source_steps": [1]}
    clean, problems = sanitise_memory(payload, CFG)
    assert len(clean["landmarks"]) == CFG.list_cap
    assert clean["goal_status"]["state"] == "unknown"
    assert clean["goal_status"]["evidence_steps"] == [4]
    assert clean["current_belief"]["confidence"] == 1.0
    assert len(clean["current_belief"]["description"]) == CFG.string_cap
    assert any("truncated" in problem for problem in problems)


def test_actor_repairs_one_bad_reply_and_counts_it():
    backend = FakeBackend([
        '{"action": "jump"}',
        '{"action": "right"}',
        '{"action": "left"}',
    ])
    agent = LongEpisodeAgent(backend, CFG)
    responses = agent.act_batch([
        {"memory": None, "window": [], "frame": _frame(), "step": 0, "cap": 20},
        {"memory": None, "window": [], "frame": _frame(), "step": 0, "cap": 20},
    ])
    assert [r.action for r in responses] == [0, 1]
    assert responses[0].parse_ok and responses[0].repaired
    assert responses[0].prompt_tokens == 10
    assert not responses[1].repaired
    assert [batch["size"] for batch in backend.batches] == [2, 1]


def test_actor_fallback_action_matches_its_label():
    backend = FakeBackend(["no json", "still no json"])
    agent = LongEpisodeAgent(backend, CFG)
    response = agent.act_batch([
        {"memory": None, "window": [], "frame": _frame(), "step": 0, "cap": 20},
    ])[0]
    assert not response.parse_ok and response.repaired
    assert response.action_name == "forward"
    assert response.action == 2


# -- summariser ------------------------------------------------------------
def test_summariser_keeps_old_memory_when_the_reply_is_unparsable():
    backend = FakeBackend(["no json here", "still no json"])
    agent = LongEpisodeAgent(backend, CFG)
    memory = empty_memory()
    new_memory, meta = agent.summarize(memory, [_round(0), _round(1)])
    assert new_memory is memory
    assert meta["ok"] is False and meta["reason"] == "unparsable"
    assert meta["prompt_tokens"] == 10
    assert len(backend.batches) == 2


def test_summariser_repairs_an_over_cap_memory_and_then_accepts_it():
    count = lambda text: 100 if "north corridor" in text else 5  # noqa: E731
    backend = FakeBackend([
        json.dumps(VALID_MEMORY),
        json.dumps({**VALID_MEMORY, "current_belief": {"description": "short",
                                                       "confidence": 0.2,
                                                       "source_steps": []}}),
    ], count=count)
    small_cap = MemoryConfig(window_rounds=2, compress_every=2, memory_token_cap=12)
    agent = LongEpisodeAgent(backend, small_cap)
    memory = empty_memory()
    new_memory, meta = agent.summarize(memory, [_round(0), _round(1)])
    assert meta["ok"] is True and meta["repaired"] is True
    assert meta["prompt_tokens"] == 10
    assert new_memory["current_belief"]["description"] == "short"


def test_summariser_rejects_a_second_over_cap_memory():
    count = lambda text: 100 if "north corridor" in text else 5  # noqa: E731
    backend = FakeBackend([json.dumps(VALID_MEMORY), json.dumps(VALID_MEMORY)],
                          count=count)
    small_cap = MemoryConfig(window_rounds=2, compress_every=2, memory_token_cap=5)
    agent = LongEpisodeAgent(backend, small_cap)
    memory = empty_memory()
    new_memory, meta = agent.summarize(memory, [_round(0), _round(1)])
    assert new_memory is memory
    assert meta["ok"] is False and meta["reason"] == "over_cap"
    assert meta["prompt_tokens"] == 10


# -- runner ----------------------------------------------------------------
class FakeEnv:
    def __init__(self, cfg=None):
        self.cfg = cfg or EnvConfig()
        self.geometry = MazeGeometry(self.cfg)
        self.pos = np.array([1.5, 0.0, 1.5])
        self.dir = 0.0
        self.count = 0
        self.closed = False

    @property
    def agent_xy(self):
        return np.array([float(self.pos[0]), float(self.pos[2])], np.float64)

    def reset(self, *, seed=None, options=None):
        self.count = 0
        self.pos = np.array([1.5, 0.0, 1.5])
        self.dir = 0.0
        return _frame(0), self.info(False)

    def step(self, action):
        self.count += 1
        if action == 2:
            self.pos[2] += 0.15
        elif action == 0:
            self.dir += math.radians(15.0)
        truncated = self.count >= 6
        return _frame(self.count % 255), 0.0, False, truncated, self.info(truncated)

    def info(self, truncated):
        return {"agent_xy": self.agent_xy.copy(), "heading": self.dir,
                "cell": (0, min(self.count, 7)), "target_visible": False,
                "discovered": False, "success": False, "delta_area": 0.0,
                "reward_explore": 0.0, "reward_goal": 0.0, "coverage": 0.1,
                "start": (0, 0), "goal": (7, 7), "truncated": truncated}

    def close(self):
        self.closed = True


class RecordingBackend(FakeBackend):
    def __init__(self):
        super().__init__([])
        self.summariser_calls = 0

    def generate_batch(self, batch, max_new_tokens):
        self.batches.append({"size": len(batch), "max_new_tokens": max_new_tokens})
        out = []
        for messages, _images in batch:
            if str(messages[0]["content"]).startswith("You maintain a compact memory"):
                self.summariser_calls += 1
                text = json.dumps(VALID_MEMORY)
            else:
                text = json.dumps({"observation_summary": "corridor",
                                   "belief_update": "unknown",
                                   "decision_note": "advance",
                                   "action": "forward"})
            out.append(Reply(text, prompt_tokens=64))
        return out


def _args(**over):
    base = dict(memory="structured", split="test", episodes=2, n_envs=2, max_steps=6,
                window_rounds=2, compress_every=2, context_tokens=4096,
                memory_tokens=512, list_cap=8, string_cap=160,
                actor_max_new_tokens=96, summarizer_max_new_tokens=320,
                save_frames=False, dry_run=True, seed=0, out=None, argv=[])
    base.update(over)
    return SimpleNamespace(**base)


def _run(monkeypatch, tmp_path, backend, **over):
    monkeypatch.setattr(run_long_episode, "make_env", lambda cfg: FakeEnv(cfg))
    cfg = load_config(None)
    return run_long_episode.run_memory_study(cfg, _args(**over), tmp_path, backend,
                                             {"backend": "fake"})


def test_runner_summarises_every_two_evictions(monkeypatch, tmp_path):
    backend = RecordingBackend()
    result = _run(monkeypatch, tmp_path, backend)
    assert result["summary"]["episodes"] == 2
    assert result["summary"]["mean_compressions"] == 2.0
    assert backend.summariser_calls == 4
    assert result["episodes"][0]["memory"] == "structured"
    assert result["episodes"][0]["steps"] == 6
    lines = (tmp_path / "steps.jsonl").read_text().splitlines()
    assert len(lines) == 12
    for line in lines:
        payload = json.loads(line)
        assert set(payload["feedback"]) == {"blocked", "target_visible", "success"}
        actor = json.dumps(payload["actor"])
        assert "agent_xy" not in actor and "goal" not in actor
    compressions = (tmp_path / "compressions.jsonl").read_text().splitlines()
    assert len(compressions) == 4
    assert json.loads(compressions[0])["pending_steps"] == [0, 1]


def test_runner_no_memory_arm_never_summarises(monkeypatch, tmp_path):
    backend = RecordingBackend()
    result = _run(monkeypatch, tmp_path, backend, memory="none")
    assert backend.summariser_calls == 0
    assert result["summary"]["memory"] == "none"
    assert result["summary"]["mean_compressions"] == 0.0
    assert (tmp_path / "compressions.jsonl").read_text() == ""
    assert all(episode["compressions"] == 0 for episode in result["episodes"])
    assert all(episode["memory"] == "none" for episode in result["episodes"])


def test_runner_counts_steps_over_the_context_budget(monkeypatch, tmp_path):
    backend = RecordingBackend()
    result = _run(monkeypatch, tmp_path, backend, context_tokens=10)
    assert result["summary"]["steps_over_budget"] == 12
    assert result["summary"]["max_actor_prompt_tokens"] == 64
