"""Model-free tests for the vLLM PPO loop: prompt, penalty, GAE, export, sampler."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vlm_miniworld_lora_ppo.config import EnvConfig, PpoConfig
from vlm_miniworld_lora_ppo.nav_prompts import ACTION_PREFILL
from vlm_miniworld_lora_ppo.policy import LoRALinear, PolicyOutput
from vlm_miniworld_lora_ppo.ppo_vllm import (Chain, PpoPromptBuilder, Runner,
                                             STATE_BLOCKED, STATE_MOVED,
                                             STATE_TURNED, Transition,
                                             VllmSampler, _verify_prompt_tokens,
                                             assign_pairs, collect_rollout,
                                             compute_gae, export_merged_weights,
                                             ppo_update, rescore)


class _FakeTokenizer:
    pad_token = None
    eos_token = "<eos>"
    padding_side = "right"


class _RecordingProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.messages = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt,
                            enable_thinking=False):
        assert tokenize is False and add_generation_prompt is True
        assert enable_thinking is False
        self.messages.append(messages)
        return "<rendered>"

    def __call__(self, text=None, images=None, **kwargs):
        batch = len(text) if isinstance(text, list) else 1
        ids = torch.arange(1, 5).repeat(batch, 1)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _frame(value: int = 0) -> np.ndarray:
    return np.full((8, 8, 3), value, np.uint8)


def _history(frames: int = 2, actions=None):
    actions = list(actions or [])
    while len(actions) < frames - 1:
        actions.append("LEFT")
    frames_list = [_frame(i) for i in range(frames)]
    feedbacks = [STATE_TURNED for _ in actions]
    return frames_list, actions, feedbacks


def test_prompt_interleaves_state_line_before_next_frame():
    processor = _RecordingProcessor()
    builder = PpoPromptBuilder(processor)
    frames, actions, feedbacks = _history(3, ["FORWARD", "LEFT"])
    feedbacks = [STATE_BLOCKED, STATE_TURNED]
    messages = builder.messages(frames, actions, feedbacks)
    content = messages[-1]["content"]
    types = [item["type"] for item in content]
    assert types == ["text", "text", "image", "text", "text", "image", "text",
                     "text", "image"]
    texts = [item["text"] for item in content if item["type"] == "text"]
    assert texts[2] == "action=FORWARD state=blocked"
    assert texts[4] == "action=LEFT state=turned"
    assert "target_visible" not in " ".join(texts)
    assert "coverage" not in " ".join(texts)
    assert messages[0]["role"] == "system"


def test_prompt_rejects_malformed_history():
    builder = PpoPromptBuilder(_RecordingProcessor())
    with pytest.raises(ValueError):
        builder.messages([_frame()], ["LEFT"], [])


def test_template_appends_the_action_prefill():
    builder = PpoPromptBuilder(_RecordingProcessor())
    frames, actions, feedbacks = _history(1, [])
    text = builder.template(frames, actions, feedbacks)
    assert text == "<rendered>" + ACTION_PREFILL
    assert builder.template(frames, actions, feedbacks, with_prefill=False) == "<rendered>"


class _FakeEnv:
    """Deterministic 1-D env: FORWARD advances unless ``blocked`` is set."""

    def __init__(self, blocked: bool = False, gain_after: int | None = None):
        self.blocked = blocked
        self.gain_after = gain_after
        self.steps = 0
        self.x = 0.0
        self.explore = 0.0

    def reset(self, seed=None, options=None):
        self.steps, self.x, self.explore = 0, 0.0, 0.0
        return _frame(0), self._info(0.0)

    def _info(self, delta):
        return {"agent_xy": np.array([self.x, 0.0]), "delta_area": delta,
                "reward_explore": self.explore, "reward_goal": 0.0,
                "success": False, "coverage": 0.0}

    def step(self, action):
        self.steps += 1
        delta = 0.0
        if action == 2 and not self.blocked:
            self.x += 0.5
            if self.gain_after is None or self.steps == self.gain_after:
                delta = 0.5
                self.explore += 0.1
        return _frame(self.steps), 0.0, False, False, self._info(delta)


def _runner(env, cfg: PpoConfig | None = None) -> Runner:
    cfg = cfg or PpoConfig()
    return Runner(env, EnvConfig(), cfg, np.random.default_rng(0),
                  [((0, 0), (7, 7))], seed=1, worker=0)


def test_runner_symbols_distinguish_moved_blocked_and_turned():
    moving = _runner(_FakeEnv())
    moving.start()
    assert moving.act("FORWARD")["state"] == STATE_MOVED
    assert moving.act("LEFT")["state"] == STATE_TURNED
    stuck = _runner(_FakeEnv(blocked=True))
    stuck.start()
    assert stuck.act("FORWARD")["state"] == STATE_BLOCKED


def test_runner_penalty_fires_then_respects_the_cooldown():
    runner = _runner(_FakeEnv())
    runner.start()
    penalties = [runner.act("LEFT")["penalty"] for _ in range(30)]
    charged = [i for i, value in enumerate(penalties) if value < 0.0]
    # window of 8 with 6 repeats: first charge on decision 8, then 16 quiet
    assert charged[0] == 7
    assert all(penalties[i] == 0.0 for i in range(8, 24))
    assert charged[1] == 24
    assert penalties[7] == pytest.approx(-runner.ppo.penalty_value)


def test_runner_penalty_stays_quiet_while_the_gain_is_in_the_window():
    env = _FakeEnv(gain_after=1)  # the single FORWARD gains area once
    runner = _runner(env)
    runner.start()
    runner.act("FORWARD")
    penalties = [runner.act("LEFT")["penalty"] for _ in range(8)]
    # the gained step older than the 8-decision window no longer suppresses it
    assert all(value == 0.0 for value in penalties[:7])
    assert penalties[7] < 0.0


def test_compute_gae_stops_at_the_terminal_boundary():
    gamma = cfg_gamma = 1.0
    cfg = PpoConfig(gamma=cfg_gamma, lam=1.0)
    chain = Chain(transitions=[
        Transition(frames=[], actions=[], feedbacks=[], action=0, episode=0, step=0,
                   reward=1.0, old_value=0.5, next_value=0.5),
        Transition(frames=[], actions=[], feedbacks=[], action=0, episode=0, step=1,
                   reward=2.0, old_value=0.5, next_value=0.0, terminated=True),
    ], end_history=None, terminal=True, end_value=0.0)
    other = Chain(transitions=[
        Transition(frames=[], actions=[], feedbacks=[], action=0, episode=1, step=0,
                   reward=5.0, old_value=1.0, next_value=0.0, terminated=True),
    ], end_history=None, terminal=True)
    compute_gae([chain, other], cfg)
    # the terminal step contributes its own delta only ...
    assert chain.transitions[1].advantage == pytest.approx(2.0 + 0.0 - 0.5)
    # ... while the step before it bootstraps through it
    assert chain.transitions[0].advantage == pytest.approx(1.0 + 0.5 - 0.5 + 1.5)
    assert chain.transitions[0].returns == pytest.approx(3.0)
    # advantage accumulation resets for every chain
    assert other.transitions[0].advantage == pytest.approx(4.0)


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = LoRALinear(nn.Linear(4, 2, bias=False), rank=2, alpha=4)

    @property
    def config(self):
        return SimpleNamespace(tie_word_embeddings=False)


def test_export_merged_weights_folds_the_lora_delta(tmp_path: Path):
    torch.manual_seed(0)
    model = _Tiny()
    with torch.no_grad():
        model.proj.base.weight.copy_(torch.arange(8, dtype=torch.float32).reshape(2, 4))
        model.proj.lora_A.copy_(torch.randn(2, 4))
        model.proj.lora_B.copy_(torch.randn(2, 2))
    expected = (model.proj.base.weight.detach()
                + model.proj.scale * (model.proj.lora_B.detach() @ model.proj.lora_A.detach()))
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    target = tmp_path / "merged"
    report = export_merged_weights(SimpleNamespace(model=model), source, target, shards=2)
    assert report["merged"] == 1
    from safetensors.torch import load_file
    shards = sorted(target.glob("model-*.safetensors"))
    assert 1 <= len(shards) <= 2
    tensors = {}
    for shard in shards:
        tensors.update(load_file(str(shard)))
    assert set(tensors) == {"proj.weight"}
    assert torch.allclose(tensors["proj.weight"], expected)
    index = json.loads((target / "model.safetensors.index.json").read_text())
    assert index["weight_map"]["proj.weight"] in {p.name for p in shards}
    assert (target / "config.json").exists()


class _FakePolicy(nn.Module):
    """Shares the trainer-side interface the rollout/update loop touches."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.model = nn.Identity()
        self.head = nn.Linear(4, 3)
        self.value = nn.Linear(4, 1)
        self.action_ids = torch.tensor([0, 1, 2])
        self.builder = PpoPromptBuilder(_RecordingProcessor())
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    def forward_histories(self, histories, output_hidden: bool = True):
        hidden = torch.ones(len(histories), 4)
        return PolicyOutput(logits=self.head(hidden),
                            value=self.value(hidden).squeeze(-1), hidden=hidden)

    def lora_parameters(self):
        return list(self.head.parameters())

    def value_parameters(self):
        return list(self.value.parameters())

    def trainable_parameters(self):
        return self.lora_parameters() + self.value_parameters()


class _CyclicSampler:
    def __init__(self):
        self.step = 0
        self.last_prompt_tokens = []

    def sample(self, histories, builder, ids, temperature, seed=None):
        chosen = [(self.step + i) % 3 for i in range(len(histories))]
        self.step += len(histories)
        return chosen


def test_rollout_rescore_and_update_loop_runs_end_to_end():
    policy = _FakePolicy()
    envs = [_FakeEnv(blocked=True), _FakeEnv(blocked=True)]
    cfg = PpoConfig(n_envs=2, rollout_steps=6, minibatch=4, microbatch=2,
                    epochs=1, total_steps=6, target_kl=10.0)
    runners = [Runner(env, EnvConfig(), cfg, np.random.default_rng(i),
                      [((0, 0), (7, 7))], seed=i) for i, env in enumerate(envs)]
    for runner in runners:
        runner.start()
    stats = {"episodes": 0, "success": 0, "steps": 0, "episode_steps": 0,
             "penalty_events": 0, "blocked": 0, "coverage_sum": 0.0,
             "episode_reward": 0.0, "return_sum": 0.0}
    chains = collect_rollout(_CyclicSampler(), policy, runners, 6, 1.0, stats)
    assert stats["steps"] == 12 and stats["blocked"] == 4
    assert all(len(chain.transitions) == 6 for chain in chains)
    before = [p.detach().clone() for p in policy.trainable_parameters()]
    assert rescore(policy, chains, microbatch=4) == 12
    assert all(np.isfinite(t.old_logprob) for c in chains for t in c.transitions)
    compute_gae(chains, cfg)
    assert all(np.isfinite(t.advantage) for c in chains for t in c.transitions)
    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=1e-2)
    update = ppo_update(policy, chains, cfg, optimizer, np.random.default_rng(0),
                        logger=lambda *_: None)
    assert update["updates"] == 3  # one epoch, two 4-wide minibatches
    assert update["action_fraction"] == pytest.approx([1 / 3] * 3)
    assert update["stop"] == "epochs"
    assert any(not torch.equal(a, b) for a, b in
               zip(before, policy.trainable_parameters()))


def test_trainer_offload_parks_the_policy_while_the_engine_is_alive(
        tmp_path: Path, monkeypatch):
    import vlm_miniworld_lora_ppo.ppo_vllm as ppo_mod

    events = []

    class _Policy(_FakePolicy):
        def __init__(self):
            super().__init__()
            self.model = _Tiny()
            self.device = torch.device("cuda")  # pretended home card

        def forward_histories(self, histories, output_hidden: bool = True):
            events.append(("forward", self.device.type))
            return super().forward_histories(histories, output_hidden)

    class _Sampler:
        def __init__(self):
            self.llm = None
            self.last_prompt_tokens = [[1, 2, 3, 4]]
            self.step = 0

        def sample(self, histories, builder, ids, temperature, seed=None):
            chosen = [(self.step + i) % 3 for i in range(len(histories))]
            self.step += len(histories)
            return chosen

        def close(self):
            pass

    def factory(model_dir, cfg, logger=None):
        events.append(("engine", policy.device.type))
        return _Sampler()

    def fake_move(p, device, logger=None):
        events.append(("move", torch.device(device).type))
        p.device = torch.device(device)

    monkeypatch.setattr(ppo_mod, "move_trainer", fake_move)
    policy = _Policy()
    envs = [_FakeEnv(blocked=True), _FakeEnv(blocked=True)]
    cfg = PpoConfig(n_envs=2, rollout_steps=6, minibatch=4, microbatch=2,
                    epochs=1, total_steps=6, target_kl=10.0, trainer_offload=True)
    report = ppo_mod.train_ppo_vllm(policy, EnvConfig(), cfg, [((0, 0), (7, 7))],
                                    tmp_path, tmp_path, seed=0,
                                    logger=lambda *_: None, sampler_factory=factory,
                                    envs=envs)
    assert report["updates"] == 1
    # the engine never coexists with a resident trainer ...
    assert events[:2] == [("move", "cpu"), ("engine", "cpu")]
    # ... and every rescore runs on the card again
    forwards = [dev for kind, dev in events if kind == "forward"]
    assert forwards and set(forwards) == {"cuda"}
    assert policy.device.type == "cuda"


class _FakeCompletion:
    def __init__(self, token_ids):
        self.token_ids = list(token_ids)
        self.text = "LEFT"


class _FakeOutput:
    def __init__(self, token_ids, prompt_tokens=6):
        self.outputs = [_FakeCompletion(token_ids)]
        self.prompt_token_ids = list(range(prompt_tokens))


class _FakeEngine:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def generate(self, requests, params, use_tqdm=False):
        self.calls.append((requests, params, use_tqdm))
        return self.outputs


@pytest.fixture
def fake_vllm(monkeypatch):
    module = SimpleNamespace(SamplingParams=lambda **kwargs: dict(kwargs))
    monkeypatch.setitem(sys.modules, "vllm", module)
    return module


def test_sampler_maps_tokens_to_actions_and_passes_constraints(fake_vllm):
    ids = [11, 12, 13]
    engine = _FakeEngine([_FakeOutput([12]), _FakeOutput([13])])
    sampler = VllmSampler("unused", PpoConfig(), engine=engine)
    builder = PpoPromptBuilder(_RecordingProcessor())
    actions = sampler.sample([_history(2), _history(2)], builder, ids,
                             temperature=1.0, seed=7)
    assert actions == [1, 2]
    requests, params, use_tqdm = engine.calls[0]
    assert use_tqdm is False
    assert params == {"temperature": 1.0, "max_tokens": 1,
                      "allowed_token_ids": ids, "skip_special_tokens": True,
                      "seed": 7}
    assert requests[0]["prompt"].endswith(ACTION_PREFILL)
    assert len(requests[0]["multi_modal_data"]["image"]) == 2
    assert sampler.last_prompt_tokens == [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]]


def test_sampler_rejects_non_candidate_or_multi_token_outputs(fake_vllm):
    ids = [11, 12, 13]
    builder = PpoPromptBuilder(_RecordingProcessor())
    bad_token = VllmSampler("x", PpoConfig(), engine=_FakeEngine([_FakeOutput([99])]))
    with pytest.raises(RuntimeError):
        bad_token.sample([_history(2)], builder, ids, 1.0)
    multi = VllmSampler("x", PpoConfig(), engine=_FakeEngine([_FakeOutput([11, 12])]))
    with pytest.raises(RuntimeError):
        multi.sample([_history(2)], builder, ids, 1.0)
    wrong_count = VllmSampler("x", PpoConfig(), engine=_FakeEngine([]))
    with pytest.raises(RuntimeError):
        wrong_count.sample([_history(2)], builder, ids, 1.0)


def test_verify_prompt_tokens_compares_processor_ids_with_vllm(fake_vllm):
    sampler = VllmSampler("x", PpoConfig(), engine=_FakeEngine([]))
    policy = SimpleNamespace(builder=PpoPromptBuilder(_RecordingProcessor()),
                             device=torch.device("cpu"), dtype=torch.float32)
    sampler.last_prompt_tokens = [[1, 2, 3, 4]]
    assert _verify_prompt_tokens(sampler, policy, _history(2)) == {"prompt_tokens": 4}
    sampler.last_prompt_tokens = [[1, 2, 9, 4]]
    with pytest.raises(RuntimeError):
        _verify_prompt_tokens(sampler, policy, _history(2))


def _pair_list(count: int) -> list:
    return [((i // 15, i % 15), ((i + 7) // 15, (i + 7) % 15)) for i in range(count)]


def test_assign_pairs_shards_partition_one_shared_selection():
    pairs = _pair_list(120)
    full = assign_pairs(pairs, 100, 0)
    assert len(full) == 100 and len(set(full)) == 100
    # the first 24 of a 100-pair selection match the standalone 24-pair eval
    assert assign_pairs(pairs, 24, 0) == full[:24]
    # 4 x 25 shards concatenate into the exact full selection, in order
    shards = [assign_pairs(pairs, 25, 0, rank * 25) for rank in range(4)]
    assert [pair for shard in shards for pair in shard] == full
    # a re-run reproduces the same shard, so temperature arms pair per (start, goal)
    assert assign_pairs(pairs, 25, 0, 50) == shards[2]


def test_assign_pairs_rejects_out_of_range_slices():
    pairs = _pair_list(10)
    with pytest.raises(ValueError):
        assign_pairs(pairs, 8, 0, offset=5)
    with pytest.raises(ValueError):
        assign_pairs(pairs, 0, 0)


def test_staged_export_publishes_only_a_verified_directory(tmp_path: Path):
    from vlm_miniworld_lora_ppo.ppo_vllm import (export_merged_weights_staged,
                                                 prune_merged_staging,
                                                 verify_merged_dir)

    torch.manual_seed(0)
    policy = SimpleNamespace(model=_Tiny())
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    stage_root = tmp_path / "versions"

    first = export_merged_weights_staged(policy, source, stage_root, "v00001", shards=2)
    published = Path(first["dir"])
    assert published == stage_root / "v00001"
    assert not (stage_root / "v00001.partial").exists()
    assert json.loads((published / "COMPLETE.json").read_text())["tag"] == "v00001"
    assert first["verification"]["tensors"] == 1
    assert verify_merged_dir(published)["shards"] == first["verification"]["shards"]

    second = export_merged_weights_staged(policy, source, stage_root, "v00002", shards=2)
    assert prune_merged_staging(stage_root, prefix="v", keep=["v00002"]) == ["v00001"]
    assert not published.exists() and Path(second["dir"]).is_dir()
    assert prune_merged_staging(tmp_path / "absent", prefix="v", keep=[]) == []

    # A truncated shard must fail before any engine is pointed at the directory.
    next(Path(second["dir"]).glob("model-*.safetensors")).write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty"):
        verify_merged_dir(second["dir"])
    (tmp_path / "no-index").mkdir()
    with pytest.raises(RuntimeError, match="no index"):
        verify_merged_dir(tmp_path / "no-index")


def test_staged_export_failure_publishes_nothing(tmp_path: Path, monkeypatch):
    from vlm_miniworld_lora_ppo import ppo_vllm

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(ppo_vllm, "export_merged_weights", boom)
    stage_root = tmp_path / "versions"
    with pytest.raises(RuntimeError, match="disk full"):
        ppo_vllm.export_merged_weights_staged(SimpleNamespace(model=_Tiny()),
                                              tmp_path / "source", stage_root, "v00001")
    assert not (stage_root / "v00001").exists()
