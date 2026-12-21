"""Tests for the paired memory-study analyser on synthetic run directories."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from vlm_miniworld_lora_ppo import analyze_memory_study as ana


def _step(episode: int, step: int, action: int, xy, *, parse_ok=True, visible=False,
          memory_sha1=None, prompt=100, output=10, cell=None, heading=0.0,
          blocked=False) -> dict:
    return {
        "episode": episode, "step": step, "frame_sha1": f"f{step}",
        "memory_mode": "structured" if memory_sha1 else "none",
        "memory_sha1": memory_sha1,
        "window_steps": [step],
        "actor": {"raw_output": "{}", "payload": {}, "action": action,
                  "parse_ok": parse_ok, "repaired": False,
                  "prompt_tokens": prompt, "output_tokens": output,
                  "seconds": 0.1},
        "feedback": {"blocked": blocked, "target_visible": visible, "success": False},
        "audit": {"agent_xy": list(xy), "heading_deg": heading,
                  "cell": list(cell) if cell is not None
                  else [int(xy[0]) * 4, int(xy[1]) * 4],
                  "coverage": 0.0, "delta_area": 0.0},
    }


def _episode(index: int, steps: int, *, success: bool, discovered: bool,
             coverage: float, compressions: int = 0, parse_failures: int = 0,
             memory=None) -> dict:
    return {
        "index": index, "start": [index, 0], "goal": [7, 7], "steps": steps,
        "success": success, "discovered": discovered, "coverage": coverage,
        "rooms_visited": 3, "revisits": 1, "collisions": 0, "visible_steps": 1,
        "reward_explore": coverage, "reward_goal": 0.0, "truncated": False,
        "heading_deg": 0.0, "memory": "structured" if memory else "none",
        "compressions": compressions, "compression_failures": 0,
        "parse_failures": parse_failures, "repaired": 0, "steps_over_budget": 0,
        "max_actor_prompt_tokens": 900, "actor_prompt_tokens": 800,
        "actor_output_tokens": 8, "summary_prompt_tokens": 0,
        "summary_output_tokens": 0, "final_memory": memory, "seconds": 1.0,
    }


def _write_arm(root: Path, arm: str, episodes: list[dict], steps: list[dict],
               compressions: list[dict] | None = None) -> Path:
    arm_dir = root / arm
    arm_dir.mkdir(parents=True)
    result = {
        "memory": arm, "model": {"model_class": "FakeVL"},
        "memory_config": {"window_rounds": 4, "compress_every": 8,
                          "context_token_budget": 4096, "memory_token_cap": 512},
        "summary": {"summary_tokens_per_episode": 120.0 if arm == "structured" else None},
        "episodes": episodes, "config_hash": "x", "output": str(arm_dir),
    }
    (arm_dir / "result.json").write_text(json.dumps(result))
    (arm_dir / "steps.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in steps))
    (arm_dir / "compressions.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in (compressions or [])))
    return arm_dir


@pytest.fixture()
def runs(tmp_path):
    s_eps = [_episode(0, 4, success=True, discovered=True, coverage=0.30,
                      compressions=1, memory={"north": "corridor"}),
             _episode(1, 6, success=False, discovered=False, coverage=0.10,
                      compressions=1, parse_failures=1, memory={"north": "wall"})]
    n_eps = [_episode(0, 5, success=False, discovered=True, coverage=0.20),
             _episode(1, 6, success=False, discovered=False, coverage=0.10)]
    s_steps = [
        _step(0, 0, 2, (0, 0), visible=False, memory_sha1="m0"),
        _step(0, 1, 2, (0, 0.15), visible=True, memory_sha1="m0"),
        _step(0, 2, 0, (0, 0.30), memory_sha1="m1"),
        _step(0, 3, 1, (0, 0.30), memory_sha1="m1", prompt=5000),
        _step(1, 0, 1, (1, 0), memory_sha1="m2", parse_ok=False),
        _step(1, 1, 1, (1, 0), memory_sha1="m2"),
    ]
    n_steps = [
        _step(0, 0, 1, (0, 0), visible=False),
        _step(0, 1, 1, (0, 0), visible=False),
        _step(0, 2, 2, (0, 0.15), visible=True),
        _step(1, 0, 0, (1, 0)),
        _step(1, 1, 0, (1, 0)),
        _step(1, 2, 0, (1, 0)),
    ]
    _write_arm(tmp_path, "structured", s_eps, s_steps,
               [{"episode": 0, "ok": True, "memory_tokens": 60, "reason": None},
                {"episode": 1, "ok": False, "memory_tokens": None,
                 "reason": "over_cap"}])
    _write_arm(tmp_path, "none", n_eps, n_steps)
    return tmp_path


def test_paired_report_aggregates_and_deltas(runs):
    report = ana.analyse(runs, None, None)
    assert report["paired"]["episodes"] == 2
    assert report["paired"]["success_delta"] == pytest.approx(0.5)
    assert report["paired"]["discovery_delta"] == pytest.approx(0.0)
    assert report["paired"]["mean_coverage_delta"] == pytest.approx(0.05)
    assert report["paired"]["mean_steps_delta"] == pytest.approx(-0.5)
    assert report["paired"]["coverage_wins"] == 1
    s = report["structured"]
    assert s["parse_failures"] == 1
    assert s["steps_over_budget"] == 1
    assert s["compressions"]["calls"] == 2
    assert s["compressions"]["failure_reasons"] == {"over_cap": 1}
    assert s["compressions"]["memory_tokens_max"] == 60
    assert report["none"]["compressions"]["calls"] == 0
    assert report["memory_config"]["context_token_budget"] == 4096


def test_step_stats_expose_collapse_and_memory_signals(runs):
    report = ana.analyse(runs, None, None)
    rows = {int(e["index"]): e for e in report["episodes"]}
    assert rows[0]["structured"]["first_visible_step"] == 1
    s_steps = ana._steps_by_episode(ana._read_jsonl(runs / "structured" / "steps.jsonl"))
    stats = ana._episode_step_stats(s_steps[0], 4096)
    assert stats["actions"] == {"left": 1, "right": 1, "forward": 2}
    assert stats["memory_updates"] == 1
    n_steps = ana._steps_by_episode(ana._read_jsonl(runs / "none" / "steps.jsonl"))
    collapsed = ana._episode_step_stats(n_steps[1], 4096)
    assert collapsed["longest_still_run"] == 2
    assert collapsed["still_share"] == pytest.approx(2 / 3)
    assert collapsed["unique_cells"] == 1


def test_markdown_contains_paired_table_and_memory_appendix(runs):
    report = ana.analyse(runs, None, None)
    text = ana.render_markdown(report)
    assert "structured" in text and "none" in text
    assert "| 0 |" in text and "| 1 |" in text
    assert "覆盖率胜出回合：structured 1/2" in text
    assert "结构化臂最终记忆" in text
    assert "north" in text


def test_episode_mismatch_is_rejected(tmp_path):
    _write_arm(tmp_path, "structured", [_episode(0, 2, success=False,
                                                discovered=False, coverage=0.0)],
               [_step(0, 0, 2, (0, 0), memory_sha1="m")])
    _write_arm(tmp_path, "none", [_episode(1, 2, success=False,
                                          discovered=False, coverage=0.0)],
               [_step(1, 0, 2, (0, 0))])
    with pytest.raises(ValueError, match="indices differ"):
        ana.analyse(tmp_path, None, None)


def test_snapshot_with_partial_tail_line_is_tolerated(tmp_path):
    arm = _write_arm(tmp_path, "structured",
                     [_episode(0, 2, success=False, discovered=False, coverage=0.0)],
                     [_step(0, 0, 2, (0, 0), memory_sha1="m")])
    path = arm / "steps.jsonl"
    path.write_text(path.read_text() + '{"episode": 0, "step": 1, "act')
    rows = ana._read_jsonl(path)
    assert len(rows) == 1


def test_missing_arm_reports_the_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="result.json"):
        ana.analyse(tmp_path, None, None)


def test_behaviour_metrics_on_known_trace():
    rows = [
        _step(0, 0, 2, (0, 0), cell=(0, 0)),
        _step(0, 1, 2, (0, 0.15), cell=(0, 0)),
        _step(0, 2, 0, (0, 0.30), cell=(0, 1)),
        _step(0, 3, 1, (0, 0.30), cell=(0, 1)),
    ]
    stats = ana._episode_step_stats(rows, 4096)
    assert stats["move_steps"] == 2
    assert stats["path_length"] == pytest.approx(0.30)
    assert stats["net_displacement"] == pytest.approx(0.30)
    assert stats["unique_cells"] == 2
    assert stats["unique_edges"] == 1
    assert stats["still_step_share"] == pytest.approx(0.5)
    assert stats["max_dwell"] == 2
    assert stats["longest_same_action"] == 2
    assert stats["longest_same_action_name"] == "forward"
    assert stats["longest_forward_run"] == 2
    assert stats["steps_to_first_move"] == 1
    assert stats["steps_to_second_cell"] == 2
    assert stats["new_cells_by_quartile"] == [1, 0, 1, 0]
    assert stats["full_spins"] == pytest.approx(0.0)
    assert stats["heading_bins"] == 1
    assert stats["coverage_by_quartile"] == [0.0] * 4


def test_turn_structure_histogram_and_wall_retry():
    rows = [
        _step(0, 0, "forward", (0, 0), heading=0.0, cell=(0, 0)),
        _step(0, 1, "forward", (0, 0), heading=0.0, cell=(0, 0), blocked=True),
        _step(0, 2, "left", (0, 0), heading=15.0, cell=(0, 0)),
        _step(0, 3, "forward", (0, 0), heading=15.0, cell=(0, 0), blocked=True),
        _step(0, 4, "right", (0, 0), heading=0.0, cell=(0, 0)),
        _step(0, 5, "forward", (0, 0), heading=0.0, cell=(0, 0)),
    ]
    stats = ana._episode_step_stats(rows, 4096)
    assert stats["action_counts"] == {"left": 1, "right": 1, "forward": 4}
    assert stats["turn_histogram"] == {"-15": 1, "0": 3, "15": 1}
    assert stats["turn_action_match_rate"] == pytest.approx(1.0)
    assert stats["turn_sign_run_max"] == 1
    assert stats["turn_sign_switch_rate"] == pytest.approx(1.0)
    assert stats["no_forward_run_max"] == 1
    assert stats["post_block_next"] == {"left": 0.5, "right": 0.5, "forward": 0.0}
    retry = stats["retry_after_block"]
    assert retry["n"] == 2
    assert retry["still_blocked"] == 1
    assert retry["rotation_p50"] == pytest.approx(15.0)
    assert retry["rotation_max"] == pytest.approx(15.0)


def test_goal_geometry_and_backtracks():
    rows = [
        _step(0, 0, 2, (0, 0), cell=(0, 0)),
        _step(0, 1, 2, (0, 0.15), cell=(0, 0)),
        _step(0, 2, 0, (0, 0.30), cell=(0, 1)),
        _step(0, 3, 0, (0, 0.15), cell=(0, 0)),
        _step(0, 4, 0, (0, 0.30), cell=(0, 1)),
    ]
    geo = ana._goal_geometry(rows, {"goal": [7, 7]})
    assert geo["start"] == pytest.approx((49 + 49) ** 0.5)
    assert geo["min"] <= geo["final"]
    assert geo["min_step"] == 2
    assert geo["closer_share"] == pytest.approx(2 / 4)
    stats = ana._episode_step_stats(rows, 4096)
    assert stats["immediate_backtracks"] == 2


def test_memory_trajectory_tracks_goal_states_and_lags():
    compressions = [
        {"episode": 0, "step": 11, "ok": True, "memory_tokens": 155,
         "memory": {"goal_status": {"state": "unseen"},
                    "current_belief": {"confidence": 0.0, "source_steps": [0, 7]},
                    "failed_actions_and_corrections": [{"action": "forward"}]}},
        {"episode": 0, "step": 19, "ok": True, "memory_tokens": 180,
         "memory": {"goal_status": {"state": "seen"},
                    "current_belief": {"confidence": 0.6, "source_steps": [10, 11, 12]},
                    "landmarks": [{"name": "corridor"}]}},
    ]
    traj = ana._memory_trajectory(compressions)
    ep = traj["episodes"][0]
    assert ep["goal_timeline"] == [[11, "unseen"], [19, "seen"]]
    assert ep["nonempty_calls"]["landmarks"] == 1
    assert ep["nonempty_calls"]["failed"] == 1
    assert ep["distinct_memories"] == 2
    assert ep["lag"]["p50"] == pytest.approx(5.5)
    assert traj["goal_states"] == {"unseen": 1, "seen": 1}
    assert traj["nonempty_share"]["landmarks"] == pytest.approx(0.5)


def test_action_agreement_between_arms(tmp_path):
    episodes = [dict(_episode(0, 3, success=False, discovered=False, coverage=0.0))]
    steps = [_step(0, 0, 1, (0, 0)), _step(0, 1, 2, (0, 0.15)),
             _step(0, 2, 0, (0, 0.30))]
    _write_arm(tmp_path, "structured", episodes, steps,
               [{"episode": 0, "ok": True, "memory_tokens": 40, "reason": None}])
    _write_arm(tmp_path, "none", episodes,
               [_step(0, 0, 1, (0, 0)), _step(0, 1, 2, (0, 0.15)),
                _step(0, 2, 2, (0, 0.30))])
    report = ana.analyse(tmp_path, None, None)
    agree = report["action_agreement"]
    assert agree["steps"] == 3
    assert agree["agree_rate"] == pytest.approx(2 / 3)
    assert agree["structured_forward_none_turn"] == 0
    assert agree["none_forward_structured_turn"] == 1
    assert agree["per_episode"][0]["agree_rate"] == pytest.approx(2 / 3)


def test_markdown_reports_fine_grained_sections(runs):
    text = ana.render_markdown(ana.analyse(runs, None, None))
    for heading in ("行为细化", "目标几何", "每步动作一致性", "四分位曲线",
                    "记忆演化", "prompt token p50"):
        assert heading in text
