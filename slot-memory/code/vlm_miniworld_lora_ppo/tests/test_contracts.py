"""Model-free contract tests: geometry, reward, GAE, slicing, LoRA, PPO bookkeeping."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn as nn

from vlm_miniworld_lora_ppo import ppo
from vlm_miniworld_lora_ppo.config import EnvConfig, LoraConfig, PpoConfig, RunConfig
from vlm_miniworld_lora_ppo.data import iter_slices, task_split
from vlm_miniworld_lora_ppo.maze import (MazeGeometry, build_layout, target_visible,
                                        visible_fraction)
from vlm_miniworld_lora_ppo.policy import LoRALinear, is_lora_target
from vlm_miniworld_lora_ppo.rewards import AreaGrid, AreaTracker

CFG = EnvConfig()


@pytest.fixture(scope="module")
def geometry():
    return MazeGeometry(CFG)


@pytest.fixture(scope="module")
def area_grid(geometry):
    return AreaGrid(geometry, CFG.area_grid)


def test_layout_is_a_deterministic_tree(geometry):
    assert len(geometry.edges) == CFG.rows * CFG.cols - 1
    assert build_layout(CFG.layout_seed) == geometry.edges
    assert geometry.layout_sha256 == MazeGeometry(CFG).layout_sha256
    assert geometry.walkable_area > CFG.rows * CFG.cols * CFG.room_size ** 2
    for start in ((0, 0), (7, 7), (3, 4)):
        for goal in ((7, 0), (0, 7), (4, 3)):
            path = geometry.bfs_path(start, goal)
            assert path[0] == start and path[-1] == goal
            for a, b in zip(path, path[1:]):
                assert b in geometry.adjacency[a] and a in geometry.adjacency[b]


def test_cell_centres_and_nearest_cell(geometry):
    for cell in ((0, 0), (3, 5), (7, 7)):
        centre = geometry.cell_center(cell)
        pos = np.array([centre[0], 0.0, centre[1]])
        assert geometry.nearest_cell(pos) == cell
        assert geometry.room_of(pos) == cell


def test_visibility_is_occluded_by_walls():
    target = np.array([2.0, 0.0])
    clear = np.zeros((0, 2, 3))
    wall = np.array([[[1.0, 0.0, -1.0], [1.0, 0.0, 1.0]]])
    assert visible_fraction((0.0, 0.0), 0.0, target, clear, 60.0) == 1.0
    assert target_visible((0.0, 0.0), 0.0, target, clear, CFG)
    assert visible_fraction((0.0, 0.0), 0.0, target, wall, 60.0) == 0.0
    assert not target_visible((0.0, 0.0), 0.0, target, wall, CFG)
    behind = math.pi
    assert visible_fraction((0.0, 0.0), behind, target, clear, 60.0) == 0.0


def test_area_reward_counts_first_visit_only(geometry, area_grid):
    tracker = AreaTracker(area_grid)
    start_xy = np.array([0.5, 0.0, 0.5])
    tracker.reset(start_xy)
    assert tracker.update(start_xy) == 0.0
    first = tracker.update(np.array([0.5, 0.0, 1.1]))
    assert first > 0.0
    assert tracker.update(np.array([0.5, 0.0, 1.1])) == 0.0
    assert tracker.update(start_xy) == 0.0
    assert 0.0 < tracker.coverage <= 1.0
    far = tracker.update(np.array([CFG.room_size * 2 + 0.5, 0.0, 0.5]))
    assert far > 0.0
    total = tracker.accumulated
    assert tracker.coverage == pytest.approx(total / area_grid.a_ref)


def test_gae_uses_explicit_boundaries():
    def transition(reward, value, next_value, terminated=False, truncated=False):
        return ppo.Transition(frames=[], actions=[], action=0, old_logprob=0.0,
                              old_value=value, reward=reward, reward_explore=0.0,
                              reward_goal=0.0, terminated=terminated, truncated=truncated,
                              next_value=next_value)

    cfg = PpoConfig(gamma=0.5, lam=1.0)
    terminated = [transition(1.0, 0.5, 1.0), transition(2.0, 1.0, 0.0, terminated=True)]
    assert ppo.compute_gae([terminated], cfg) == 2
    assert terminated[1].advantage == pytest.approx(1.0)
    assert terminated[0].advantage == pytest.approx(1.5)
    assert terminated[0].returns == pytest.approx(2.0)

    truncated = [transition(1.0, 0.5, 1.0), transition(2.0, 1.0, 0.5, truncated=True)]
    ppo.compute_gae([truncated], cfg)
    assert truncated[1].advantage == pytest.approx(1.25)
    assert truncated[0].advantage == pytest.approx(1.0 + 0.5 * 1.25)
    assert truncated[1].returns == pytest.approx(1.25 + 1.0)


def test_launcher_strips_flags_and_maps_gpus(monkeypatch):
    from vlm_miniworld_lora_ppo.run_primus import _rank_gpu, _strip_arg

    argv = ["--stage", "ppo-vllm", "--out", "/x", "--nproc-per-node", "2",
            "--run-name", "a"]
    assert _strip_arg(_strip_arg(argv, "--out"), "--nproc-per-node") == [
        "--stage", "ppo-vllm", "--run-name", "a"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    assert _rank_gpu(0, 2) == "4" and _rank_gpu(1, 2) == "6"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert _rank_gpu(1, 2) == "1"


def test_launcher_substitutes_rank_into_paths(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from vlm_miniworld_lora_ppo import run_primus

    seen = []

    class FakeProc:
        pid = 1
        returncode = 0

        def __init__(self, cmd, **kwargs):
            seen.append(cmd)

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

        def terminate(self):
            pass

    monkeypatch.setattr(run_primus.subprocess, "Popen", FakeProc)
    cfg = RunConfig(ppo=PpoConfig(seed=0))
    argv = ["--stage", "ppo-vllm-eval", "--adapter",
            "/d/rank{rank}/ppo_vllm/ppo_vllm.pt", "--out", "/x",
            "--nproc-per-node", "2"]
    run_primus.launch_ranks(cfg, tmp_path / "out",
                            SimpleNamespace(nproc_per_node=2, stage="ppo-vllm-eval",
                                            eval_offset=-1, eval_episodes=25), argv)
    adapters = [cmd[cmd.index("--adapter") + 1] for cmd in seen]
    assert adapters == ["/d/rank0/ppo_vllm/ppo_vllm.pt",
                        "/d/rank1/ppo_vllm/ppo_vllm.pt"]
    # eval shards share the seed and split the permutation, so arms pair per pair
    for cmd in seen:
        assert cmd[cmd.index("--ppo-seed") + 1] == "0"
    offsets = [int(cmd[cmd.index("--eval-offset") + 1]) for cmd in seen]
    assert offsets == [0, 25]


def test_slices_match_action_count():
    episode = {"refs": [["p", 0, f"{i}.png"] for i in range(6)],
               "actions": [0, 1, 2, 0, 2]}
    slices = list(iter_slices({"frame_ref": episode["refs"],
                               "actions": episode["actions"]}, k=4))
    assert len(slices) == len(episode["actions"])
    refs, actions, label, t = slices[4]
    assert len(refs) == 4 and len(actions) == 3
    assert refs[-1] == episode["refs"][4]
    assert actions == episode["actions"][1:4]
    assert label == episode["actions"][4] and t == 4
    first = slices[0][0]
    assert len(first) == 1


def test_split_is_deterministic_and_disjoint(geometry):
    splits = task_split(geometry, RunConfig().data)
    total = sum(len(v) for v in splits.values())
    assert total == 64 * 63
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert task_split(geometry, RunConfig().data) == splits


def test_lora_whitelist_excludes_gdn_and_vision():
    assert is_lora_target("model.layers.0.self_attn.q_proj")
    assert is_lora_target("model.layers.7.self_attn.o_proj")
    assert is_lora_target("model.layers.3.mlp.gate_proj")
    assert is_lora_target("model.layers.3.mlp.down_proj")
    assert not is_lora_target("model.layers.1.linear_attn.in_proj_qkvz")
    assert not is_lora_target("model.layers.1.linear_attn.out_proj")
    assert not is_lora_target("model.visual.blocks.0.attn.qkv")
    assert not is_lora_target("model.embed_tokens")
    assert not is_lora_target("lm_head")
    assert not is_lora_target("model.layers.2.mlp.gate_proj.bias_weight")


def test_lora_zero_update_matches_base():
    base = nn.Linear(6, 5)
    wrapped = LoRALinear(base, rank=4, alpha=8)
    x = torch.randn(3, 6)
    assert torch.allclose(wrapped(x), base(x))
    with torch.no_grad():
        wrapped.lora_B.normal_()
    assert not torch.allclose(wrapped(x), base(x))


def test_config_rejects_user_contract_violations():
    RunConfig().validate()
    assert CFG.turn_step_deg == 45.0 and CFG.forward_step == 0.5
    assert replace(CFG, turn_step_deg=15.0, forward_step=0.15).validate() is None
    with pytest.raises(AssertionError):
        replace(CFG, turn_step_deg=10.0).validate()
    with pytest.raises(AssertionError):
        replace(CFG, forward_step=0.25).validate()
    with pytest.raises(AssertionError):
        replace(CFG, rows=6).validate()
    with pytest.raises(AssertionError):
        replace(CFG, rows=5, cols=8).validate()
    assert replace(CFG, rows=5, cols=5).validate() is None
    with pytest.raises(AssertionError):
        replace(CFG, step_penalty=-0.1).validate()


class FakeOut:
    def __init__(self, logits, value):
        self.logits = logits
        self.value = value
        self.hidden = torch.zeros(len(logits), 4)

    def log_probs(self):
        return torch.log_softmax(self.logits, -1)

    def probs(self):
        return torch.softmax(self.logits, -1)

    def entropy(self):
        p = self.probs()
        return -(p * torch.log(p.clamp_min(1e-12))).sum(-1)


class FakePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(3))
        self.model = nn.Identity()

    def trainable_parameters(self):
        return [self.bias]

    def forward_histories(self, histories, output_hidden=True):
        logits = self.bias.expand(len(histories), 3)
        return FakeOut(logits, torch.zeros(len(histories)))


class FakeEnv:
    """Three-step episodes; odd resets truncate, even resets terminate."""

    def __init__(self):
        self.agent = type("Agent", (), {"pos": np.zeros(3)})()
        self.reset_count = 0
        self.steps = 0
        self.terminate = False
        self.success = False
        self.reward_explore = 0.0
        self.reward_goal = 0.0

    def reset(self, *, seed=None, options=None):
        self.reset_count += 1
        self.steps = 0
        self.terminate = self.reset_count % 2 == 0
        self.success = False
        self.reward_explore = 0.0
        self.reward_goal = 0.0
        self.agent.pos = np.zeros(3)
        return np.zeros((4, 4, 3), np.uint8), {"target_visible": False,
                                              "discovered": False, "coverage": 0.0}

    def step(self, action):
        self.steps += 1
        self.reward_explore += 0.01
        terminated = truncated = False
        if self.steps < 3:
            pass
        elif self.terminate:
            terminated = True
            self.success = True
            self.reward_goal = 0.5
        else:
            truncated = True
        info = {"reward_explore": self.reward_explore, "reward_goal": self.reward_goal,
                "success": self.success, "delta_area": 0.01, "truncated": truncated}
        reward = 0.01 + (0.5 if terminated else 0.0)
        return (np.zeros((4, 4, 3), np.uint8), reward, terminated, truncated, info)


def test_collect_rollout_reward_components_and_boundaries(monkeypatch):
    monkeypatch.setattr(ppo, "forward_grouped",
                        lambda policy, histories, chunk=8: FakeOut(
                            torch.zeros(len(histories), 3), torch.full((len(histories),), 0.5)))
    policy = FakePolicy()
    cfg = EnvConfig()
    envs = [FakeEnv(), FakeEnv()]
    runners = [ppo.EpisodeRunner(env, cfg, k=3, rng=np.random.default_rng(i),
                                 train_pairs=[((0, 0), (1, 1))], seed=i, worker=i)
               for i, env in enumerate(envs)]
    for runner in runners:
        runner._last_explore = 0.0
        runner._last_goal = 0.0
    stats = {"episodes": 0, "success": 0, "steps": 0}
    chains = ppo.collect_rollout(policy, runners, steps=12, stats=stats)
    transitions = [t for chain in chains for t in chain]
    assert transitions
    for chain in chains:
        assert chain[-1].terminated or chain[-1].truncated
        for a, b in zip(chain, chain[1:]):
            assert a.episode == b.episode
    explores = {}
    goals = {}
    counts = {}
    for t in transitions:
        explores[t.episode] = explores.get(t.episode, 0.0) + t.reward_explore
        goals[t.episode] = goals.get(t.episode, 0.0) + t.reward_goal
        counts[t.episode] = counts.get(t.episode, 0) + 1
    for episode, count in counts.items():
        assert explores[episode] == pytest.approx(0.01 * count)
    assert all(value in (0.0, 0.5) for value in goals.values())
    assert max(goals.values()) == pytest.approx(0.5)
    for t in transitions:
        if t.terminated:
            assert t.next_value == 0.0
        if t.truncated:
            assert t.next_value == pytest.approx(0.5)
    assert stats["episodes"] >= 2


def test_ppo_update_moves_parameters_and_keeps_probability_contract(monkeypatch):
    monkeypatch.setattr(ppo, "forward_grouped",
                        lambda policy, histories, chunk=8: FakeOut(
                            policy.bias.expand(len(histories), 3),
                            torch.zeros(len(histories))))
    policy = FakePolicy()
    bias = policy.bias.detach().clone()
    logp = torch.log_softmax(bias, -1)
    transitions = []
    for action, advantage in ((0, 1.0), (2, -1.0), (1, 0.5), (0, -0.5)):
        transitions.append(ppo.Transition(frames=[], actions=[], action=action,
                                          old_logprob=float(logp[action]), old_value=0.0,
                                          reward=0.0, reward_explore=0.0, reward_goal=0.0,
                                          terminated=True, truncated=False,
                                          advantage=advantage, returns=0.0))
    cfg = PpoConfig(epochs=1, minibatch=4, microbatch=2, lr_lora=0.1, lr_value=0.1)
    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=0.1)
    stats = ppo.ppo_update(policy, [transitions], cfg, optimizer,
                           np.random.default_rng(0), logger=lambda *_: None)
    assert stats["transitions"] == 4
    assert math.isfinite(stats["policy_loss"])
    assert stats["ratio_deviation"] < 1e-6
    assert not torch.equal(policy.bias.detach(), bias)
    with pytest.raises(RuntimeError):
        ppo.ratio_check(policy, transitions, logp_tol=1e-3, prob_tol=1e-3)


def _fresh_transition(action: int, old_logprob: float) -> ppo.Transition:
    return ppo.Transition(frames=[], actions=[], action=action, old_logprob=old_logprob,
                          old_value=0.0, reward=0.0, reward_explore=0.0, reward_goal=0.0,
                          terminated=False, truncated=False)


def test_ratio_check_tolerates_kernel_roundoff_but_reports_it(monkeypatch):
    policy = FakePolicy()
    policy.bias.data = torch.tensor([2.0, 0.5, 0.0])
    logp = torch.log_softmax(policy.bias.detach(), -1)
    transitions = [_fresh_transition(0, float(logp[0]))]
    report = ppo.ratio_check(policy, transitions)
    assert report["ratio_deviation"] < 1e-6 and report["prob_deviation"] < 1e-6
    transitions[0].old_logprob = float(logp[0]) + 0.06
    report = ppo.ratio_check(policy, transitions)
    assert report["ratio_deviation"] == pytest.approx(0.06, abs=1e-4)
    assert report["prob_deviation"] < 0.15


def test_ratio_check_rejects_broken_probability_contract(monkeypatch):
    policy = FakePolicy()
    policy.bias.data = torch.tensor([2.0, 0.5, 0.0])
    # a grossly shifted log-prob on a confident action breaks both bounds
    with pytest.raises(RuntimeError, match="probability contract is broken"):
        ppo.ratio_check(policy, [_fresh_transition(0, math.log(0.55))])
    # a wrong scoring path can also move the mass on the sampled action only
    with pytest.raises(RuntimeError, match="probability contract is broken"):
        ppo.ratio_check(policy, [_fresh_transition(2, -2.9)])


class FakeSftPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(8, 3)
        self.model = nn.Identity()
        self.device = torch.device("cpu")

    def trainable_parameters(self):
        return list(self.emb.parameters())

    def forward_histories(self, histories, output_hidden=True):
        index = torch.tensor([len(frames) % 8 for frames, _ in histories])
        return FakeOut(self.emb(index), torch.zeros(len(histories)))


class FakeStore:
    def get(self, ref):
        return np.zeros((4, 4, 3), np.uint8)


def test_sft_overfits_toy_mapping():
    from vlm_miniworld_lora_ppo.config import SftConfig
    from vlm_miniworld_lora_ppo.sft import SftSample, evaluate_samples, train_sft

    samples = [SftSample(refs=[0] * (1 + i % 4), actions=[0] * (i % 4),
                         label=(1 + i % 4) % 3, episode=i, step=i) for i in range(64)]
    policy = FakeSftPolicy()
    store = FakeStore()
    before = evaluate_samples(policy, samples, store, "cpu")
    result = train_sft(policy, samples, SftConfig(epochs=4, microbatch=2, grad_accum=2,
                                                  lr=0.5, seed=0), store,
                       logger=lambda *_: None)
    after = evaluate_samples(policy, samples, store, "cpu")
    assert result["updates"] >= 4
    assert after["ce"] < before["ce"]
    assert after["accuracy"] > before["accuracy"]


def test_preflight_writes_report_without_clobbering_out(monkeypatch, tmp_path):
    import json

    import vlm_miniworld_lora_ppo.run_primus as run_primus
    from vlm_miniworld_lora_ppo.config import ModelConfig

    class Probe:
        geometry = type("G", (), {"layout_sha256": "sha", "edges": [1, 2],
                                  "walkable_area": 1.0})()
        area_grid = type("A", (), {"a_ref": 1.0})()
        wall_segs = []

        def __init__(self):
            self.agent = type("Agent", (), {"dir": 0.0})()
            self.agent_xy = np.zeros(2)

        def reset(self, *, seed=None, options=None):
            self.agent.dir = 0.0
            self.agent_xy = np.zeros(2)
            return np.zeros((CFG.obs_size, CFG.obs_size, 3), np.uint8), {
                "target_visible": False}

        def step(self, action):
            if action == 0:
                self.agent.dir += math.radians(15.0)
            elif action == 2:
                self.agent_xy = self.agent_xy + np.array([0.15, 0.0])
            return (np.zeros((CFG.obs_size, CFG.obs_size, 3), np.uint8), 0.0,
                    False, False, {"target_visible": False, "delta_area": 0.0,
                                   "coverage": 0.0})

    class Body(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(3, 4))

        def forward(self, x):
            return x @ self.weight.t()

    class PreflightPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Body()
            self.value_head = nn.Module()
            self.action_ids = torch.tensor([0, 1, 2])
            self.builder = type("B", (), {
                "tokenizer": object(),
                "template": staticmethod(lambda frames, actions: "prompt")})()

        def audit(self):
            return {"unexpected_trainable": [], "targets": ["lora"]}

        def lora_parameters(self):
            return [self.model.weight]

        def zero_grad(self, set_to_none=True):
            self.model.weight.grad = None

        def forward_histories(self, histories, output_hidden=True):
            logits = self.model(torch.ones(len(histories), 4))
            return FakeOut(logits, torch.zeros(len(histories)))

    monkeypatch.setattr(run_primus, "check_action_boundary", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(run_primus, "forward_grouped",
                        lambda policy, histories, chunk=8: policy.forward_histories(histories))
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen3_5"}')
    cfg = RunConfig(model=ModelConfig(model_path=str(model_dir), device="cpu"))
    out = tmp_path / "run"
    report = run_primus.stage_preflight(PreflightPolicy(), cfg, out, [Probe()])
    saved = json.loads((out / "preflight.json").read_text())
    assert report["action_token_ids"] == [0, 1, 2]
    assert saved["stage"] == "preflight" and saved["grad_nonzero"] > 0
    assert saved["model_type"] == "qwen3_5"


def test_evaluate_policy_reports_paired_episodes(monkeypatch):
    import vlm_miniworld_lora_ppo.evaluate as evaluate

    class EvalEnv(FakeEnv):
        geometry = None
        agent_xy = property(lambda self: np.array([float(self.steps), 0.0]))

        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            info.update({"coverage": 0.25 * self.steps, "target_visible": self.steps == 2,
                         "discovered": self.steps >= 2})
            return obs, reward, terminated, truncated, info

    monkeypatch.setattr(evaluate, "forward_grouped",
                        lambda policy, histories, chunk=8: FakeOut(
                            torch.zeros(len(histories), 3), torch.zeros(len(histories))))
    env = EvalEnv()
    env.geometry = type("G", (), {"nearest_cell": staticmethod(lambda pos: (int(pos[0]), 0))})()
    result = evaluate.evaluate_policy(FakePolicy(), [env], [((0, 0), (1, 1)),
                                                           ((0, 1), (2, 2))],
                                      EnvConfig(), k=4, mode="argmax",
                                      logger=lambda *_: None)
    assert result["summary"]["episodes"] == 2
    assert 0.0 <= result["summary"]["success_rate"] <= 1.0
    assert result["summary"]["mean_steps"] == pytest.approx(3.0)
    assert all(episode["steps"] == 3 for episode in result["episodes"])
