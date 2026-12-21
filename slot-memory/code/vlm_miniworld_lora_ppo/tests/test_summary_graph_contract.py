from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from langgraph_agent.ppo_rollout import PPORolloutGraph
from vlm_miniworld_lora_ppo.policy import LoRALinear
from vlm_miniworld_lora_ppo.run_summary_ppo import _load_cfg
from vlm_miniworld_lora_ppo.experiment_contract import environment_contract


def test_graph_is_batched_and_stops_before_environment_on_bad_scores():
    calls = []
    def memory(state):
        calls.append("memory")
        return {"histories": ["episode-a", "episode-b"]}
    def actor(state):
        calls.append("actor")
        assert len(state["histories"]) == 2
        return {"served": [{"action": 0}, {"action": 1}]}
    def score(state):
        calls.append("score")
        raise RuntimeError("bad behavior probability")
    def execute(state):
        calls.append("execute")
        return {"decision_count": 2}
    graph = PPORolloutGraph(memory, actor, score, execute)
    with pytest.raises(RuntimeError, match="bad behavior probability"):
        graph.step(0, 7)
    assert calls == ["memory", "actor", "score"]


def test_graph_executes_once_and_does_not_export_pixel_state():
    steps = []
    graph = PPORolloutGraph(
        lambda s: {"histories": [np.ones((8,8,3)), np.zeros((8,8,3))]},
        lambda s: {"served": [{"action": 0}, {"action": 1}]},
        lambda s: {"values": [1., 2.]},
        lambda s: steps.append(s["policy_version"]) or {"decision_count": 2})
    assert graph.step(0, 9) == {"decision_count": 2}
    assert steps == [9]


def test_merged_lora_matches_bf16_export_and_has_adapter_gradients():
    torch.manual_seed(5)
    base = torch.nn.Linear(4, 3, bias=True).to(torch.bfloat16)
    layer = LoRALinear(base, rank=2, alpha=4)
    with torch.no_grad():
        layer.lora_B.normal_(0, .01)
    layer.forward_mode = "merged"
    x = torch.randn(2, 4).to(torch.bfloat16)
    expected_weight = (base.weight.float() + layer.scale *
                       (layer.lora_B @ layer.lora_A)).to(base.weight.dtype)
    expected = torch.nn.functional.linear(x, expected_weight, base.bias)
    result = layer(x)
    assert torch.equal(result, expected)
    result.float().square().sum().backward()
    assert base.weight.grad is None
    for p in (layer.lora_A, layer.lora_B):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_default_training_uses_latest_marked_environment():
    cfg, env, _ = _load_cfg(None)
    assert (env.action_mode, env.forward_step, env.turn_step_deg) == ("junction", 3.25, 90.)
    assert env.room_step and env.scan_turns == 4
    assert cfg.actor_lora_forward == "merged"
    # Ratios are torch/torch, so the served/torch guard is catastrophic-only and
    # the reload is gated on how the served distribution moved.
    assert cfg.ratio_logp_tol >= 1.0 and cfg.ratio_prob_tol >= .5
    assert 0 < cfg.reload_change_ratio_min < 1 < cfg.reload_change_ratio_max
    assert cfg.reload_change_cosine_min >= .5
    contract = environment_contract(env)
    assert contract["marker_count"] == 44
    assert contract == environment_contract(env)


def test_full_run_config_is_step_bounded_at_sixty_four_step_rollouts():
    from pathlib import Path
    config = (Path(__file__).resolve().parents[1] / "configs"
              / "miniworld_summary_actor_ppo_full.json")
    cfg, _, _ = _load_cfg(str(config))
    assert cfg.total_global_episodes == 0
    assert cfg.total_global_steps == 1048576
    assert cfg.rollout_steps == 64
    for world in (8, 16):
        cfg.validate(world)


def test_full_run_config_uses_the_measured_throughput_point():
    from pathlib import Path
    config = (Path(__file__).resolve().parents[1] / "configs"
              / "miniworld_summary_actor_ppo_full.json")
    cfg, _, _ = _load_cfg(str(config))
    assert cfg.n_envs_per_rank == 64
    assert cfg.vllm_max_num_seqs >= cfg.n_envs_per_rank
    assert cfg.microbatch == 16
    # Scoring and PPO must batch at the same cap: BF16 reduction order depends on
    # the batch shape, so a cap mismatch feeds straight into the torch/torch ratio.
    assert cfg.rollout_scoring_microbatch == cfg.microbatch


def test_real_marked_environment_runs_through_ppo_graph(tmp_path):
    pytest.importorskip("miniworld")
    from vlm_miniworld_lora_ppo.env import make_env
    from vlm_miniworld_lora_ppo.config import PpoConfig
    from vlm_miniworld_lora_ppo.summary_ppo import (MemoryRunner, FrozenSummaryWriter,
                                                  collect_rollout)
    from vlm_miniworld_lora_ppo.tests.test_summary_ppo import FakeActor, FakePolicy
    cfg, env_cfg, _ = _load_cfg(None)
    from dataclasses import replace
    cfg = replace(cfg, memory_mode="nomem", rollout_steps=3, n_envs_per_rank=1)
    env = make_env(env_cfg)
    ppo = PpoConfig(k=4, episode_cap=1024)
    pairs = [((0,0),(7,7))]
    runner = MemoryRunner(env, env_cfg, ppo, np.random.default_rng(1), pairs,
                          seed=1, worker=0, memory_cfg=cfg, task_id=0)
    try:
        runner.start({"task_id": 0, "pair": pairs[0], "heading": 0., "seed": 1})
        before = env.agent_xy.copy()
        chains, metrics = collect_rollout(FakePolicy(), FakeActor((2,0,1)),
            FrozenSummaryWriter(None, memory_mode="nomem"), [runner], cfg, ppo,
            pairs, 1, 1, StringIO(), StringIO(), tmp_path)
        assert metrics["steps"] == env.step_count == 3
        assert np.linalg.norm(env.agent_xy - before) == pytest.approx(1.)
        assert len(chains[0].transitions) == 3
        assert runner.memory.history.frames[-1].image.shape == (224,224,3)
    finally:
        env.close()


def test_cli_pins_the_gpu_before_the_first_cuda_query(monkeypatch, tmp_path):
    # The driver reads CUDA_VISIBLE_DEVICES at cuInit. The build fingerprint used
    # to query torch.cuda first, freezing the full 8-card list, so every rank stayed
    # on physical GPU 0 and NCCL aborted with "Duplicate GPU detected".
    from vlm_miniworld_lora_ppo import run_summary_ppo as cli
    import vlm_miniworld_lora_ppo.summary_ppo as summary_ppo

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    monkeypatch.setattr(summary_ppo, "_PINNED_DEVICE_INDEX", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "2")

    seen = {}

    def fingerprint(out_dir):
        seen["visible"] = cli.os.environ["CUDA_VISIBLE_DEVICES"]
        return {}

    monkeypatch.setattr(cli, "_build_fingerprint", fingerprint)
    monkeypatch.setattr(cli, "run_preflight", lambda *a, **k: {"status": "ok"})
    cli.main(["preflight", "--model", str(model), "--out", str(tmp_path / "out")])
    assert seen["visible"] == "2"
