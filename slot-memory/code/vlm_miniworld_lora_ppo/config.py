"""Experiment configuration.

Everything user-fixed lives in ``EnvConfig``/``PolicyConfig`` defaults and is
guarded by ``validate``: 45 deg turns, 0.5 m forward (v2 main arm; the 15 deg /
0.15 m arm is a CLI override), frozen GDN, no CoT. All other numbers are
engineering defaults, not approved training budgets.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ACTION_NAMES = ("left", "right", "forward")
NUM_ACTIONS = 3


@dataclass(frozen=True)
class EnvConfig:
    rows: int = 8
    cols: int = 8
    room_size: float = 3.0
    gap: float = 0.25
    layout_seed: int = 20261119
    forward_step: float = 0.5
    forward_drift: float = 0.0
    turn_step_deg: float = 45.0
    action_mode: str = "primitive"
    # ``room_step`` makes FORWARD an all-or-nothing move between adjacent room
    # centres: it crosses the doorway and lands exactly on the next centre, or
    # it stays put when no doorway is ahead.
    room_step: bool = False
    obs_size: int = 224
    episode_cap: int = 8192
    area_grid: float = 0.5
    beta: float = 0.25
    goal_reward: float = 1.0
    fov_deg: float = 60.0
    min_visible_fraction: float = 0.6
    navigation_align_deg: float = 7.5
    waypoint_tolerance: float = 0.22
    route_tolerance: float = 0.35
    scan_turns: int = 24
    stuck_limit: int = 6
    # Official MiniWorld time cost: the episode pays ``step_penalty * steps /
    # episode_cap`` in total, charged uniformly per step.
    step_penalty: float = 0.2

    @property
    def pitch(self) -> float:
        return self.room_size + self.gap

    def validate(self) -> None:
        assert self.action_mode in ("primitive", "junction")
        assert self.turn_step_deg in ((45.0, 90.0) if self.action_mode == "junction" else (15.0, 45.0))
        allowed_forward = ((0.15, 0.5, 1.0, self.pitch) if self.action_mode == "junction"
                           else (0.15, 0.5))
        assert self.forward_step in allowed_forward
        if self.room_step:
            assert self.action_mode == "junction", "room_step needs the junction maze"
            assert self.turn_step_deg == 90.0, "room_step is a 4-neighbour grid action set"
            assert abs(self.forward_step - self.pitch) < 1e-9, \
                "room_step FORWARD must cross exactly one room"
        assert self.forward_drift == 0.0, "nominal-motion teacher needs zero drift"
        assert self.rows == self.cols and self.rows in (5, 8), \
            "maze is the 8x8 scenario or the simpler 5x5 layout"
        assert self.step_penalty >= 0.0
        assert self.obs_size == 224
        assert self.episode_cap >= 512
        assert 0.0 < self.min_visible_fraction <= 1.0
        assert self.beta >= 0.0


@dataclass(frozen=True)
class LoraConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.0


@dataclass(frozen=True)
class ModelConfig:
    model_path: str = ""
    lora: LoraConfig = field(default_factory=LoraConfig)
    dtype: str = "bfloat16"
    device: str = "cuda"
    max_history: int = 16
    value_hidden: int = 0  # 0 = read from model config
    gradient_checkpointing: bool = False


@dataclass(frozen=True)
class SftConfig:
    k: int = 4
    lr: float = 1e-4
    weight_decay: float = 0.0
    epochs: int = 3
    max_updates: int = 0  # 0 = epochs only
    microbatch: int = 4
    grad_accum: int = 4
    max_grad_norm: float = 1.0
    overfit_samples: int = 128
    val_every: int = 200
    seed: int = 0


@dataclass(frozen=True)
class PpoConfig:
    k: int = 4
    lr_lora: float = 1e-5
    lr_value: float = 1e-4
    gamma: float = 0.9999
    lam: float = 0.98
    clip: float = 0.2
    epochs: int = 2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    target_kl: float = 0.02
    n_envs: int = 32
    rollout_steps: int = 256
    minibatch: int = 128
    microbatch: int = 4
    rescore_microbatch: int = 8
    max_grad_norm: float = 0.5
    total_steps: int = 655360
    save_every: int = 32768
    seed: int = 0
    # vLLM rollout: sampling temperature and engine memory budget. The trainer
    # copy stays resident unless ``trainer_offload`` parks it on the host while
    # the engine is alive (needed once weights alone approach card capacity).
    temperature: float = 1.0
    vllm_gpu_memory_utilization: float = 0.40
    vllm_max_model_len: int = 8192
    vllm_max_images: int = 8
    # 0 keeps the engine default (1024); GDN checkpoints on cards with a small
    # KV budget need a smaller cap or graph capture refuses to start.
    vllm_max_num_seqs: int = 0
    trainer_offload: bool = False
    # RL episodes end at this cap; data/eval keep their own limits.
    episode_cap: int = 4096
    # Repeat-without-progress penalty: in the last ``penalty_window`` decisions
    # no first-visit area was gained and ``penalty_same`` of them used the same
    # action; charge ``penalty_value`` once, then stay silent for
    # ``penalty_cooldown`` decisions.
    penalty_window: int = 8
    penalty_same: int = 6
    penalty_value: float = 0.005
    penalty_cooldown: int = 16
    eval_episodes: int = 24
    # bf16 kernels round differently across batch shapes, and Qwen3.5's
    # gated-delta-net blocks turn that into several tenths of a nat (0.8B 0.52,
    # 4B 1.6 with padded batches). The guard only has to catch a different
    # prompt/image/weight set, so it fires on catastrophic disagreement.
    ratio_logp_tol: float = 3.0
    ratio_prob_tol: float = 0.8


@dataclass(frozen=True)
class DataConfig:
    k: int = 4
    split: tuple[float, float, float] = (0.75, 0.15, 0.10)
    shard_size: int = 2000
    png_compress_level: int = 1
    pilot_episodes: int = 16
    train_episodes: int = 64
    val_episodes: int = 12
    test_episodes: int = 24
    seed: int = 20261124
    heading_choices: int = 24


@dataclass(frozen=True)
class RunConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sft: SftConfig = field(default_factory=SftConfig)
    ppo: PpoConfig = field(default_factory=PpoConfig)
    data: DataConfig = field(default_factory=DataConfig)
    output_dir: str = ""
    run_name: str = "miniworld_qwen35_lora"

    def validate(self) -> None:
        self.env.validate()
        assert self.sft.k <= self.env.episode_cap
        assert self.ppo.k <= self.model.max_history
        assert self.ppo.minibatch > 0 and self.ppo.n_envs > 0
        assert self.ppo.rollout_steps > 0 and self.ppo.microbatch > 0
        assert self.ppo.rescore_microbatch > 0
        assert self.ppo.episode_cap >= 2 * self.ppo.k
        assert self.ppo.temperature >= 0.0
        assert 0.0 < self.ppo.vllm_gpu_memory_utilization < 1.0
        assert self.ppo.penalty_window > 1
        assert 1 <= self.ppo.penalty_same <= self.ppo.penalty_window
        assert self.ppo.penalty_value >= 0.0 and self.ppo.penalty_cooldown >= 0
        assert self.model.lora.rank > 0

    def to_dict(self) -> dict:
        return asdict(self)

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=list)
        return hashlib.sha256(payload.encode()).hexdigest()

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> RunConfig:
    """Load a JSON config, then apply dotted overrides like ``env.beta=0.1``."""
    payload: dict = {}
    if path:
        payload = json.loads(Path(path).read_text())
    for key, value in (overrides or {}).items():
        section, _, name = key.partition(".")
        if not name:
            payload[key] = value
        else:
            payload.setdefault(section, {})[name] = value
    cfg = RunConfig(
        env=EnvConfig(**payload.get("env", {})),
        model=ModelConfig(**{**payload.get("model", {}),
                             "lora": LoraConfig(**payload.get("model", {}).get("lora", {}))}),
        sft=SftConfig(**payload.get("sft", {})),
        ppo=PpoConfig(**payload.get("ppo", {})),
        data=DataConfig(**payload.get("data", {})),
        output_dir=payload.get("output_dir", ""),
        run_name=payload.get("run_name", "miniworld_qwen35_lora"),
    )
    cfg.validate()
    return cfg
