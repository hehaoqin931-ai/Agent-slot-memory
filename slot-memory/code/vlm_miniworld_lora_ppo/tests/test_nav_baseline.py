"""Acceptance tests for the navigation baseline (spec §7 cases 1-8).

Model-free: a scripted backend and a fake MiniWorld stand in for the frozen
VLM, so these tests check the interface, timing and validation contracts
rather than model behaviour.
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
from vlm_miniworld_lora_ppo.nav_agent import NavAgent
from vlm_miniworld_lora_ppo.nav_history import History
from vlm_miniworld_lora_ppo.nav_memory import (Batch, MemoryStore, NavMemoryConfig,
                                              PatchError)
from vlm_miniworld_lora_ppo.nav_prompts import (ACTOR_SYSTEM, SUMMARIZER_SYSTEM,
                                               action_semantics, build_actor_messages,
                                               render_system)
from vlm_miniworld_lora_ppo.nav_scheduler import MemoryScheduler

CFG = NavMemoryConfig()


def _frame(value: int = 0) -> np.ndarray:
    return np.full((8, 8, 3), value, np.uint8)


def _trace(length: int) -> History:
    history = History()
    history.start(_frame(0))
    for index in range(length):
        history.append("FORWARD" if index % 3 else "LEFT", _frame((index + 1) % 255))
    return history


def _snapshot(**over) -> dict:
    base = {"schema_version": 1, "memory_version": 1, "through_step": 4,
            "last_place_hypothesis": None, "places": [], "exits": [], "edges": [],
            "goal_sightings": [], "failed_attempts": []}
    base.update(over)
    return base


VALID_PATCH = {
    "through_step": 4,
    "upsert": {
        "last_place_hypothesis": {"place_id": "P1", "status": "tentative",
                                  "evidence_steps": [2, 4]},
        "places": [{"id": "P1", "status": "tentative",
                    "cue": "wall with a narrow opening on the right",
                    "ref_frame": 2, "evidence_steps": [2]}],
        "exits": [{"id": "X1", "place_id": "P1", "status": "untried",
                   "cue": "right of center in frame 2", "ref_frame": 2,
                   "evidence_steps": [2]}],
        "edges": [], "goal_sightings": [], "failed_attempts": [],
    },
    "clear_last_place_hypothesis": False,
    "delete": [],
}


@dataclass
class Reply:
    text: str
    prompt_tokens: int = 5
    output_tokens: int = 3
    seconds: float = 0.0


class FakeBackend:
    def __init__(self, replies=(), count=None):
        self.replies = list(replies)
        self.batches = []
        self.count = count or (lambda text: len(text.split()))

    def count_tokens(self, text: str) -> int:
        return self.count(text)

    def generate_batch(self, batch, max_new_tokens, enable_thinking=False):
        self.batches.append({"size": len(batch), "max_new_tokens": max_new_tokens,
                             "enable_thinking": enable_thinking})
        out = []
        for _ in batch:
            text = self.replies.pop(0) if self.replies else ""
            out.append(Reply(text))
        return out


class SpyBackend(runner.ScriptedNavBackend):
    def __init__(self):
        super().__init__()
        self.seen = []

    def generate_batch(self, batch, max_new_tokens, enable_thinking=False):
        for messages, images in batch:
            self.seen.append({"system": messages[0]["content"],
                              "content": messages[1]["content"],
                              "images": [np.asarray(image).copy() for image in images]})
        return super().generate_batch(batch, max_new_tokens, enable_thinking)


class FakeEnv:
    """MiniWorld stand-in exposing the info contract used by the adapter."""

    def __init__(self, cfg, goal=(7, 7), coverage=0.05, step_forward=None,
                 truncate_at=10**9):
        self.cfg = cfg
        self.geometry = MazeGeometry(cfg)
        self.goal = goal
        self.coverage = coverage
        self.step_forward = cfg.forward_step if step_forward is None else step_forward
        self.truncate_at = truncate_at
        self.count = 0
        self.pos = np.array([1.5, 0.0, 1.5])
        self.cell = (0, 0)
        self.success = False

    def reset(self, *, seed=None, options=None):
        self.count = 0
        self.pos = np.array([1.5, 0.0, 1.5])
        self.cell = (0, 0)
        self.success = False
        self.seed = seed
        return _frame(0), self.info(False)

    def step(self, action):
        self.count += 1
        moved = 0.0
        if action == 2:
            self.pos[2] += self.step_forward
            moved = self.step_forward
        truncated = self.count >= self.truncate_at
        return _frame(self.count % 255), 0.0, False, truncated, self.info(
            truncated, moved)

    def info(self, truncated, moved=0.0):
        return {"agent_xy": self.pos.copy(), "heading": 0.0, "cell": self.cell,
                "target_visible": False, "discovered": False,
                "success": self.success, "delta_area": 0.0,
                "reward_explore": 0.0, "reward_goal": 0.0,
                "coverage": self.coverage, "start": (0, 0), "goal": self.goal,
                "truncated": truncated}

    def close(self):
        pass


def _args(tmp_path: Path, **over):
    base = dict(condition="short_window", split="test", episodes=1, n_envs=1,
                max_steps=12, seed=0, target=runner.DEFAULT_TARGET,
                snapshot_bytes=12 * 1024, cue_chars=120, evidence_max=8,
                actor_max_new_tokens=160, summarizer_max_new_tokens=640,
                summary_max_chars=600, summary_section_chars=140,
                summary_k=0, max_images=8, max_num_seqs=0,
                context_tokens=4096, save_frames=False, argv=[],
                decision_prompt="original", execution_state_enabled=False,
                thinking_enabled=False, thinking_max_new_tokens=1024,
                few_shot_enabled=False,
                out=str(tmp_path / "run"), run_name="run")
    base.update(over)
    return SimpleNamespace(**base)


def _run(monkeypatch, tmp_path, backend=None, env=None, **over):
    monkeypatch.setattr(env_module, "make_env",
                        lambda cfg: env or FakeEnv(cfg))
    args = _args(tmp_path, **over)
    cfg = load_config(None)
    backend = backend or runner.ScriptedNavBackend()
    return runner.run_condition(cfg, args, Path(args.out), backend,
                                {"backend": "scripted"})


# -- 1. alignment and bounds ----------------------------------------------
def test_window_bounds_and_early_frames():
    history = _trace(12)
    t0 = History()
    t0.start(_frame(0))
    window = t0.window(4)
    assert window.indices == (0,)
    assert window.actions == ()

    recent = history.window(4)
    assert recent.indices == (9, 10, 11, 12)
    assert len(recent.actions) == 3


def test_first_write_times_match_the_spec_table():
    commits = {}
    for k in (4, 1):
        scheduler = MemoryScheduler(k=k)
        seen = []
        for t in range(0, 15):
            selection = scheduler.select(max(0, t - 3))
            if selection is not None:
                seen.append((t, selection.batch.start_frame, selection.batch.end_frame))
                scheduler.advance(selection)
        commits[k] = seen
    assert commits[4][0] == (7, 0, 4)
    assert commits[4][1] == (11, 4, 8)
    assert commits[1][0] == (4, 0, 1)


def test_actor_prompt_for_t0_is_the_initial_frame_only():
    history = History()
    history.start(_frame(0))
    messages, images = build_actor_messages(history.window(4), None)
    assert messages[0]["content"] == render_system(ACTOR_SYSTEM)
    assert len(images) == 1
    texts = [item["text"] for item in messages[1]["content"] if item["type"] == "text"]
    assert "memory = null" in texts[0]
    assert texts[1] == "frame 0"


def test_short_window_never_summarises(monkeypatch, tmp_path):
    backend = runner.ScriptedNavBackend()
    result = _run(monkeypatch, tmp_path, backend, condition="short_window")
    assert result["summary"]["snapshot_calls_per_episode"] == 0
    assert (Path(result["output"]) / "summaries.jsonl").read_text() == ""


def test_full_budget_produces_one_result_per_episode(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, max_steps=384, condition="text_k4")
    assert len(result["episodes"]) == 1
    episode = result["episodes"][0]
    assert episode["steps"] == 384
    assert episode["termination"] == "step_budget"
    assert episode["truncated"] is True


# -- 2. identical recent input -------------------------------------------
def test_same_trace_gives_identical_recent_input(monkeypatch, tmp_path):
    backend_a = runner.ScriptedNavBackend()
    first = _run(monkeypatch, tmp_path / "a", backend_a, condition="short_window",
                 max_steps=8, out=str(tmp_path / "a"))
    backend_b = runner.ScriptedNavBackend()
    second = _run(monkeypatch, tmp_path / "b", backend_b, condition="text_k4",
                  max_steps=8, out=str(tmp_path / "b"))
    steps_a = [json.loads(line) for line in
               (Path(first["output"]) / "steps.jsonl").read_text().splitlines()]
    steps_b = [json.loads(line) for line in
               (Path(second["output"]) / "steps.jsonl").read_text().splitlines()]
    assert len(steps_a) == len(steps_b)
    for a, b in zip(steps_a, steps_b):
        assert a["window"] == b["window"]
        assert a["window_sha1"] == b["window_sha1"]
        assert a["window_actions"] == b["window_actions"]


def test_memory_only_adds_the_snapshot_block():
    history = _trace(6)
    window = history.window(4)
    memory = _snapshot()
    with_memory, images_with = build_actor_messages(window, memory)
    without, images_without = build_actor_messages(window, None)
    assert [image.tolist() for image in images_with] == \
        [image.tolist() for image in images_without]
    assert with_memory[1]["content"][1:] == without[1]["content"][1:]
    assert "memory = null" in without[1]["content"][0]["text"]
    assert "memory = {" in with_memory[1]["content"][0]["text"]


# -- 3. no extra environment information ----------------------------------
def test_prompts_do_not_depend_on_evaluator_truth(monkeypatch, tmp_path):
    spy_a, spy_b = SpyBackend(), SpyBackend()
    _run(monkeypatch, tmp_path / "a", spy_a, env=FakeEnv(load_config(None).env,
                                                          goal=(7, 7), coverage=0.42),
         condition="text_k4", max_steps=8, out=str(tmp_path / "a"))
    _run(monkeypatch, tmp_path / "b", spy_b, env=FakeEnv(load_config(None).env,
                                                          goal=(0, 7), coverage=0.91),
         condition="text_k4", max_steps=8, out=str(tmp_path / "b"))
    assert spy_a.seen and spy_b.seen
    assert len(spy_a.seen) == len(spy_b.seen)
    for a, b in zip(spy_a.seen, spy_b.seen):
        assert a["system"] == b["system"]
        assert json.dumps(a["content"]) == json.dumps(b["content"])
        assert [image.tolist() for image in a["images"]] == \
            [image.tolist() for image in b["images"]]

    for item in spy_a.seen:
        user = json.dumps(item["content"])
        for key in ("agent_xy", "coverage", "target_visible", "discovered",
                    "\"cell\"", "\"goal\"", "\"start\""):
            assert key not in user, key
    cfg_env = load_config(None).env
    motion = action_semantics(cfg_env.turn_step_deg, cfg_env.forward_step)
    assert spy_a.seen[0]["system"] == render_system(ACTOR_SYSTEM, motion)
    assert any(item["system"] == SUMMARIZER_SYSTEM for item in spy_a.seen)


def test_env_feedback_reports_contact_without_pose():
    env_cfg = load_config(None).env
    assert runner._env_feedback("FORWARD", env_cfg.forward_step, env_cfg) == \
        {"result": "moved"}
    assert runner._env_feedback("FORWARD", 0.0, env_cfg) == {"result": "blocked"}
    assert runner._env_feedback("LEFT", 0.0, env_cfg) == \
        {"result": "turned", "degrees": int(env_cfg.turn_step_deg)}


def test_env_feedback_enters_the_next_prompt_only(monkeypatch, tmp_path):
    spy = SpyBackend()
    result = _run(monkeypatch, tmp_path, spy, condition="short_window",
                  max_steps=4)
    steps = [json.loads(line) for line in
             (Path(result["output"]) / "steps.jsonl").read_text().splitlines()]
    assert steps[0]["window_feedbacks"] == []
    assert steps[1]["window_feedbacks"] == [{"result": "moved"}]
    assert steps[1]["window_feedbacks"][0] not in steps[0]["window_feedbacks"]
    user = json.dumps(spy.seen[1]["content"])
    assert "env_feedback=" in user
    assert "executed_action=" in user
    for key in ("agent_xy", "heading", "coverage", "target_visible"):
        assert key not in user, key


# -- 4. failure recovery ---------------------------------------------------
def test_empty_patch_commits_and_advances():
    store = MemoryStore(CFG)
    agent = NavAgent(FakeBackend([json.dumps({"through_step": 4, "upsert": {},
                                              "clear_last_place_hypothesis": False,
                                              "delete": []})]), CFG)
    outcome = agent.summarize(store, _trace(4), Batch(0, 4))
    assert outcome.ok and not outcome.changed
    assert store.version == 1
    assert store.snapshot["through_step"] == 4


def test_invalid_json_retries_then_skips():
    store = MemoryStore(CFG)
    backend = FakeBackend(["not json", "still not json"])
    outcome = NavAgent(backend, CFG).summarize(store, _trace(4), Batch(0, 4))
    assert not outcome.ok and outcome.reason == "unparsable"
    assert outcome.retried and outcome.calls == 2
    assert store.version == 0
    assert len(backend.batches) == 2


def test_timeout_retries_then_skips():
    class TimeoutBackend(FakeBackend):
        def generate_batch(self, batch, max_new_tokens, enable_thinking=False):
            raise TimeoutError("simulated timeout")

    store = MemoryStore(CFG)
    outcome = NavAgent(TimeoutBackend(), CFG).summarize(store, _trace(4), Batch(0, 4))
    assert not outcome.ok and outcome.reason == "exception"
    assert outcome.calls == 0 and store.version == 0


@pytest.mark.parametrize("mutate, needle", [
    (lambda patch: patch["upsert"]["edges"].append(
        {"id": "E1", "from_place_id": "P1", "to_place_id": "P9", "exit_id": None,
         "cue": "x", "evidence_steps": [3, 4]}), "unknown place"),
    (lambda patch: patch["upsert"]["places"][0].update(evidence_steps=[2, 9]),
     "must lie in"),
    (lambda patch: patch["upsert"].update(places=[
        {"id": "X2", "status": "tentative", "cue": "x", "ref_frame": 2,
         "evidence_steps": [2]}]), "needs prefix P"),
])
def test_unknown_refs_and_out_of_range_evidence_are_rejected(mutate, needle):
    patch = json.loads(json.dumps(VALID_PATCH))
    mutate(patch)
    store = MemoryStore(CFG)
    with pytest.raises(PatchError) as exc:
        store.apply(patch, Batch(0, 4))
    assert any(needle in problem for problem in exc.value.problems)


def test_capacity_overflow_is_rejected_then_skipped():
    big = json.loads(json.dumps(VALID_PATCH))
    big["upsert"]["places"][0]["cue"] = "x" * 100
    cfg = NavMemoryConfig(snapshot_bytes=300)
    store = MemoryStore(cfg)
    outcome = NavAgent(FakeBackend([json.dumps(big), json.dumps(big)]),
                       cfg).summarize(store, _trace(4), Batch(0, 4))
    assert not outcome.ok and outcome.reason == "validation"
    assert any("over the 300 cap" in problem for problem in outcome.problems)
    assert store.version == 0


def test_a_batch_is_committed_at_most_once():
    scheduler = MemoryScheduler(k=4)
    selection = scheduler.select(4)
    assert selection is not None
    scheduler.advance(selection)
    assert scheduler.select(4) is None
    assert scheduler.select(3) is None


def test_persistent_failure_skips_batch_and_keeps_cursor_moving(monkeypatch, tmp_path):
    class AlwaysBad(runner.ScriptedNavBackend):
        def generate_batch(self, batch, max_new_tokens, enable_thinking=False):
            out = []
            for messages, _images in batch:
                if str(messages[0]["content"]).startswith("You write persistent"):
                    out.append(Reply("no json"))
                else:
                    out.append(Reply(json.dumps({"observation": "", "belief_update": "",
                                                 "decision_note": "", "action": "FORWARD"})))
            return out

    result = _run(monkeypatch, tmp_path, AlwaysBad(), condition="text_k4", max_steps=12)
    episode = result["episodes"][0]
    assert episode["skipped_batches"] >= 1
    assert episode["snapshot_calls"] == episode["skipped_batches"]
    assert episode["memory_versions"] == 0
    assert episode["cursor"] > 0
    assert episode["through_step"] is None


# -- 5. repeated forward ----------------------------------------------------
def test_localised_failure_record_is_valid():
    patch = json.loads(json.dumps(VALID_PATCH))
    patch["upsert"]["failed_attempts"] = [
        {"id": "F1", "place_id": "P1", "action": "FORWARD",
         "view_cue": "close to a continuous wall, opening to the right",
         "outcome": "likely_no_progress", "evidence_steps": [3, 4]}]
    store = MemoryStore(CFG)
    candidate, changed = store.apply(patch, Batch(0, 4))
    assert changed and candidate["failed_attempts"][0]["place_id"] == "P1"

    bad = json.loads(json.dumps(patch))
    bad["upsert"]["failed_attempts"][0]["outcome"] = "blocked_room"
    with pytest.raises(PatchError) as exc:
        store.apply(bad, Batch(0, 4))
    assert any("outcome must be one of" in problem for problem in exc.value.problems)


# -- 6. cross-window exit choice -------------------------------------------
def test_exit_written_early_is_still_readable_later():
    store = MemoryStore(CFG)
    agent = NavAgent(FakeBackend([json.dumps(VALID_PATCH)]), CFG)
    history = _trace(8)
    outcome = agent.summarize(store, history, Batch(0, 4))
    assert outcome.ok
    # The exit cue came from frame 2, now far outside the four-frame window.
    window = history.window(4)
    assert window.indices == (5, 6, 7, 8)
    messages, _ = build_actor_messages(window, store.snapshot)
    text = json.dumps(messages[1]["content"])
    assert "right of center in frame 2" in text
    assert "untried" in text
    assert "X1" in text


# -- 7. optional events -----------------------------------------------------
def test_events_wait_for_their_transition_and_dedupe():
    scheduler = MemoryScheduler(k=4, events_enabled=True)
    event = {"type": "possible_passage", "support_end_frame": 5}
    assert scheduler.offer_events([event], [3, 4, 5]) == [event]
    assert scheduler.offer_events([event], [3, 4, 5]) == []
    assert scheduler.select(4) is not None and scheduler.select(4).trigger == "k"
    scheduler.advance(scheduler.select(4))
    selection = scheduler.select(5)               # T4 has just left the window
    assert selection is not None and selection.trigger == "event"
    assert selection.batch.start_frame == 4 and selection.batch.end_frame == 5
    scheduler.advance(selection)
    assert scheduler.queued == []
    assert scheduler.offer_events([event], [5]) == []


def test_initial_frame_event_binds_the_first_transition():
    scheduler = MemoryScheduler(k=4, events_enabled=True)
    event = {"type": "suspected_goal", "support_end_frame": 0}
    scheduler.offer_events([event], [0])
    assert scheduler.select(0) is None
    selection = scheduler.select(1)
    assert selection is not None and selection.trigger == "event"
    assert selection.batch.start_frame == 0 and selection.batch.end_frame == 1


# -- invalid actor output ends the episode without an env step ------------
def test_invalid_actor_output_ends_episode_without_a_step(monkeypatch, tmp_path):
    class InvalidActor(runner.ScriptedNavBackend):
        def generate_batch(self, batch, max_new_tokens, enable_thinking=False):
            out = []
            for messages, _images in batch:
                if str(messages[0]["content"]).startswith("You write persistent"):
                    out.append(Reply(json.dumps({"through_step": 0, "upsert": {},
                                                 "clear_last_place_hypothesis": False,
                                                 "delete": []})))
                else:
                    out.append(Reply("I will turn left"))
            return out

    result = _run(monkeypatch, tmp_path, InvalidActor(), condition="short_window",
                  episodes=2, max_steps=12)
    assert result["summary"]["invalid_actor_episodes"] == 2
    assert all(episode["steps"] == 0 for episode in result["episodes"])
    assert all(episode["termination"] == "invalid_actor_output"
               for episode in result["episodes"])
    assert (Path(result["output"]) / "truth.jsonl").read_text() == ""


# -- 8. end-to-end ----------------------------------------------------------
def test_end_to_end_dry_run_and_report(monkeypatch, tmp_path):
    short = _run(monkeypatch, tmp_path / "short", condition="short_window",
                 episodes=2, n_envs=2, max_steps=8, out=str(tmp_path / "short"))
    text = _run(monkeypatch, tmp_path / "text", condition="text_k4",
                episodes=2, n_envs=2, max_steps=8, out=str(tmp_path / "text"))
    for result in (short, text):
        out = Path(result["output"])
        assert (out / "steps.jsonl").exists()
        assert (out / "truth.jsonl").exists()
        assert (out / "summaries.jsonl").exists()
        assert (out / "result.json").exists()
        for line in (out / "steps.jsonl").read_text().splitlines():
            payload = json.loads(line)
            actor = json.dumps(payload["actor"])
            assert "agent_xy" not in actor and "coverage" not in actor
        for line in (out / "truth.jsonl").read_text().splitlines():
            assert "truth" in json.loads(line)

    report = eval_nav.main(["--short", str(tmp_path / "short"),
                            "--text", str(tmp_path / "text"),
                            "--out", str(tmp_path / "report")])
    assert report["short"]["episodes"] == 2 and report["text"]["episodes"] == 2
    assert report["paired"]["summary"]["episodes"] == 2
    assert (tmp_path / "report" / "report.md").read_text().startswith(
        "# Navigation baseline report")


def test_pair_queue_shards_keep_global_indices_and_headings():
    pairs = [((i // 10, i % 10), ((i + 1) // 10, (i + 1) % 10)) for i in range(120)]
    full = list(runner.pair_queue(pairs, 100, 0))
    assert [index for index, _ in full] == list(range(100))
    # 4 x 25 shards concatenate into the exact full selection; per-pair seeds
    # and headings derive from the global index, so arms stay paired per pair
    shards = [list(runner.pair_queue(pairs, 25, rank * 25)) for rank in range(4)]
    assert [item for shard in shards for item in shard] == full
    cfg = load_config(None).env
    assert runner._heading(cfg, 57) == \
        math.radians(cfg.turn_step_deg) * (57 % cfg.scan_turns)
    # episodes=0 keeps the legacy full-split behaviour
    assert list(runner.pair_queue(pairs, 0, 7)) == list(enumerate(pairs))
