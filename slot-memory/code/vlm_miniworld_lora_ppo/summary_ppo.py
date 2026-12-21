"""Frozen-summary, actor-only PPO for MiniWorld (vLLM served).

Actor sampling and summary rewrites are served by vLLM engines that reuse the
``json_summary`` zero-shot evaluation contract verbatim: the actor sees four
frames, the executed actions, env feedback and the committed four-section
summary; the writer sees nine frames and eight transitions of a frozen
checkpoint. The optional ``egocentric_map`` mode replaces the writer with an
immutable rendered map image in each decision history. A PyTorch copy of the
same weights provides values, gradients and the served-distribution check.
Ranks run independent environments and synchronise LoRA/value gradients after
every minibatch, including the existing two-node/16-rank topology.
"""
from __future__ import annotations

import faulthandler
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .config import DataConfig, EnvConfig, LoraConfig, ModelConfig, PpoConfig, RunConfig
from .experiment_contract import environment_contract
from .data import task_split
from .maze import MazeGeometry
from .nav_history import Frame, History
from .nav_prompts import ACTION_WORDS, DEFAULT_TARGET, build_summary_messages
from .nav_summary import SummaryConfig, SummaryStore
from .policy import LoRALinear
from .served_weights import verify_served_lora_weights
from .ppo_vllm import (Runner, build_ppo_policy, export_merged_weights,
                       export_merged_weights_staged, prune_merged_staging)
from .serving import (JsonLinePromptBuilder, VllmActorSampler, VllmSummarySampler,
                      env_semantics, split_history)
from .vlm_backend import cuda_memory_state

# Calibratable leak gate for the hot-swap lifecycle: total allocated drift over a
# run of reloads, and the fitted slope per reload. Reported as evidence in
# ``final.json`` rather than raised, so one run yields the real numbers.
RELOAD_DRIFT_LIMIT_GIB = 1.0
RELOAD_SLOPE_LIMIT_GIB = 0.05


@dataclass(frozen=True)
class SummaryPPOConfig:
    core_frames: int = 4
    writer_transitions: int = 8
    max_summary_chars: int = 600
    section_chars: int = 140
    writer_max_new_tokens: int = 320
    episode_cap: int = 1024
    total_global_episodes: int = 65536  # 0 = no episode cap; steps then bound the run
    total_global_steps: int = 0  # optional hard step cap; 0 disables it
    n_envs_per_rank: int = 32
    rollout_steps: int = 64
    local_minibatch: int = 32  # global minibatch = local_minibatch * world_size
    microbatch: int = 1
    ppo_epochs: int = 2
    lr_lora: float = 1e-5
    lr_value: float = 1e-4
    gamma: float = 0.9999
    lam: float = 0.98
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    target_kl: float = 0.02
    max_grad_norm: float = 0.5
    temperature: float = 1.0
    seed: int = 101
    max_model_len: int = 8192
    memory_mode: str = "frozen_summary"
    map_max_pixels: int = 512
    actor_gpu_mem: float = 0.32
    writer_gpu_mem: float = 0.26
    actor_kv_gib: float = 3.0
    writer_kv_gib: float = 8.0
    vllm_max_num_seqs: int = 0
    # Importance ratios are torch/torch (``score_rollout_values`` replaces
    # ``old_logprob``), so the served/torch gap no longer enters PPO. It only has
    # to catch a different prompt, image set or weight version. Measured on r6:
    # absolute gap max 0.3477 nat, and the gap itself drifts by up to 0.3296 nat
    # between consecutive updates, so no tight cross-backend gate is defensible.
    ratio_logp_tol: float = 3.0
    ratio_prob_tol: float = 0.8
    # A reload is verified by how the served distribution *moved* relative to the
    # torch copy, not by its absolute cross-backend value. r6 measured norm ratio
    # 0.63-1.24 and cosine 0.75-0.99 over 19 swaps; a stale or half-written merge
    # collapses the ratio towards 0 or rotates the change away from torch.
    reload_change_ratio_min: float = 0.4
    reload_change_ratio_max: float = 2.5
    reload_change_cosine_min: float = 0.5
    actor_lora_forward: str = "merged"
    rollout_scoring_microbatch: int = 1
    # engine lifecycle: one resident actor engine, hot-swapped after every update
    enable_actor_prefix_caching: bool = False
    keep_merged_versions: int = 1
    reload_logp_p99: float = 0.02
    reload_logp_max: float = 0.05
    checkpoint_every_global_steps: int = 65536
    stage_deadline_seconds: float = 3600.0
    diag_barrier_seconds: float = 1800.0
    # Only time in a learner collective, after ranks rendezvous on CPU. Keep
    # this separate from the long startup/rollout timeout of the default group.
    learner_collective_seconds: float = 300.0
    # Trainable-summary variants. Defaults reproduce the frozen-writer arm exactly:
    # actor LoRA + value head trained, writer served greedy from its checkpoint.
    #   A: train_actor=True,  train_writer=True  (both LoRA sets updated)
    #   B: train_actor=False, train_writer=True  (actor policy frozen, critic trainable)
    train_actor: bool = True
    train_writer: bool = False
    writer_temperature: float = 1.0
    writer_lr: float = 1e-5
    writer_lora_rank: int = 16
    writer_lora_alpha: float = 32.0
    writer_lora_dropout: float = 0.0
    writer_ppo_epochs: int = 2
    writer_local_minibatch: int = 8
    writer_microbatch: int = 1
    writer_clip: float = 0.2
    writer_entropy_coef: float = 0.01
    writer_target_kl: float = 0.02
    writer_max_grad_norm: float = 0.5
    writer_gradient_checkpointing: bool = True
    enable_writer_prefix_caching: bool = False

    def validate(self, world_size: int) -> None:
        if self.core_frames != 4 or self.writer_transitions != 8:
            raise ValueError("the initial protocol fixes K=4 and writer batch=8")
        if self.memory_mode not in ("frozen_summary", "nomem", "egocentric_map"):
            raise ValueError("memory_mode must be frozen_summary, nomem or egocentric_map")
        if self.map_max_pixels < 121 or self.map_max_pixels > 512:
            raise ValueError("map_max_pixels must be between 121 and 512")
        if self.episode_cap != 1024:
            raise ValueError("the initial protocol fixes the episode cap at 1024")
        if self.n_envs_per_rank < 1 or self.rollout_steps < 1:
            raise ValueError("environment and rollout counts must be positive")
        if self.total_global_episodes < 0 or world_size < 1:
            raise ValueError("episode budget and world size must be nonnegative/positive")
        if self.total_global_steps < 0:
            raise ValueError("the optional step cap must be nonnegative")
        if self.total_global_episodes == 0 and self.total_global_steps <= 0:
            raise ValueError("an uncapped episode budget needs a positive step cap")
        if self.local_minibatch < 1 or self.microbatch < 1:
            raise ValueError("minibatch sizes must be positive")
        if self.rollout_scoring_microbatch < 1:
            raise ValueError("rollout_scoring_microbatch must be positive")
        if self.temperature != 1.0:
            raise ValueError("training temperature is fixed at 1.0")
        if self.actor_lora_forward not in ("merged", "additive"):
            raise ValueError("actor_lora_forward must be merged or additive")
        if self.actor_kv_gib <= 0 or self.writer_kv_gib <= 0:
            raise ValueError("vLLM KV cache sizes must be positive")
        if self.keep_merged_versions < 1:
            raise ValueError("at least one merged weight version must be retained")
        if self.reload_logp_p99 <= 0 or self.reload_logp_max < self.reload_logp_p99:
            raise ValueError("the reload parity gate needs 0 < p99 <= max")
        if not 0 < self.reload_change_ratio_min < self.reload_change_ratio_max:
            raise ValueError("the reload change gate needs 0 < ratio_min < ratio_max")
        if not -1.0 <= self.reload_change_cosine_min <= 1.0:
            raise ValueError("the reload change cosine bound must lie in [-1, 1]")
        if self.checkpoint_every_global_steps < 0:
            raise ValueError("the checkpoint step threshold must be nonnegative")
        if self.stage_deadline_seconds <= 0 or self.diag_barrier_seconds <= 0:
            raise ValueError("stage and barrier deadlines must be positive")
        if (not math.isfinite(self.learner_collective_seconds)
                or self.learner_collective_seconds <= 0):
            raise ValueError("learner collective deadline must be finite and positive")
        if not self.train_actor and not self.train_writer:
            raise ValueError("at least one of the actor policy or the writer must be trainable")
        if self.train_writer:
            if self.memory_mode != "frozen_summary":
                raise ValueError("a trainable writer requires memory_mode=frozen_summary")
            if self.writer_temperature != 1.0:
                raise ValueError("the trainable writer samples at T=1.0")
            if self.writer_lr <= 0 or self.writer_lora_rank < 1:
                raise ValueError("writer learning rate and LoRA rank must be positive")
            if self.writer_ppo_epochs < 1 or self.writer_local_minibatch < 1:
                raise ValueError("writer PPO epochs and minibatch must be positive")
            if self.writer_microbatch != 1:
                raise ValueError("writer scoring is one continuation per forward: Qwen3.5 "
                                 "mixes GDN and full attention, so padded rows are unsafe")
            if self.writer_clip <= 0 or self.writer_target_kl <= 0:
                raise ValueError("writer clip and KL target must be positive")
            if self.writer_max_grad_norm <= 0:
                raise ValueError("writer gradient clip must be positive")


@dataclass
class EpisodeMemory:
    """Episode trace in the evaluation's ``History``/``SummaryStore`` types.

    The actor window and writer cadence mirror ``run_nav_baseline`` exactly: the
    actor sees the last ``core_frames`` frames, and a write batch is requested
    once ``first_window_frame - cursor >= writer_transitions``. Unlike the old
    bridge protocol, the cursor never delays what the actor sees.
    """
    task_id: int
    history: History = field(default_factory=History)
    summary: SummaryStore | None = None
    cursor: int = 0
    writer_calls: int = 0
    writer_commits: int = 0
    writer_failures: int = 0
    map_snapshot: dict | None = None

    @property
    def t(self) -> int:
        return self.history.t if self.history.frames else 0

    def reset(self, task_id: int, frame: np.ndarray, with_summary: bool,
              summary_cfg: SummaryConfig) -> None:
        self.task_id = int(task_id)
        self.history = History()
        self.history.start(np.ascontiguousarray(frame, dtype=np.uint8))
        self.summary = SummaryStore(summary_cfg) if with_summary else None
        self.map_snapshot = None
        self.cursor = 0
        self.writer_calls = self.writer_commits = self.writer_failures = 0

    def append(self, frame: np.ndarray, action: str, feedback: dict | None) -> None:
        self.history.append(str(action),
                            np.ascontiguousarray(frame, dtype=np.uint8),
                            feedback=feedback)

    def first_window_frame(self, core_frames: int = 4) -> int:
        return self.history.window(core_frames).first_index

    def due_range(self, core_frames: int = 4, batch: int = 8):
        first = self.first_window_frame(core_frames)
        if first - self.cursor >= batch:
            return self.cursor, self.cursor + batch
        return None

    def context(self, core_frames: int = 4):
        """Exactly ``(frames, actions, feedbacks, summary, first_index)``."""
        window = self.history.window(core_frames)
        summary = self.summary.text if self.summary and self.summary.text else None
        if self.map_snapshot is not None:
            summary = dict(self.map_snapshot)  # PNG bytes are immutable
        return ([frame.image for frame in window.frames], list(window.actions),
                list(window.feedbacks), summary, window.first_index)

    def advance_nomem(self, core_frames: int = 4, batch: int = 8) -> bool:
        due = self.due_range(core_frames, batch)
        if due is None:
            return False
        self.cursor = due[1]
        return True

    def snapshot(self) -> dict:
        from .map_memory import digest, metadata
        result = {"task_id": self.task_id, "step": self.t, "cursor": self.cursor,
                "summary": self.summary.text if self.summary else None,
                "summary_version": self.summary.version if self.summary else 0,
                "summary_sha256": _text_hash(self.summary.text if self.summary else "")}
        if self.map_snapshot is not None:
            result.update(memory_mode='egocentric_map', map_metadata=metadata(self.map_snapshot),
                          map_sha256=digest(self.map_snapshot))
        return result


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _frame_hash(frame: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(frame, dtype=np.uint8).tobytes()).hexdigest()


class FrameArchive:
    """Content-addressed lossless frame store for replay references."""
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def add(self, frame: np.ndarray) -> str:
        digest = _frame_hash(frame)
        path = self.root / digest[:2] / f"{digest}.png"
        if not path.exists():
            from PIL import Image
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp.png")
            Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8)).save(
                temporary, format="PNG", compress_level=1)
            if path.exists():
                temporary.unlink(missing_ok=True)
            else:
                temporary.replace(path)
        return digest


def timeline_context(state: EpisodeMemory, t: int,
                     core_frames: int = 4, batch: int = 8):
    """Pure index helper used by tests and preflight."""
    if t < 0:
        raise ValueError("t must be nonnegative")
    q = max(0, t - core_frames + 1)
    c = state.cursor
    due = (c, c + batch) if q - c >= batch else None
    return {"t": t, "q": q, "cursor": c, "due": due,
            "actor_start": q, "actor_frame_count_after_write": min(t + 1, core_frames)}


def make_pair_pool(env_cfg: EnvConfig, data_cfg: DataConfig,
                   exclude_pairs=()) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Use the deterministic train split and remove all known held-out pairs."""
    excluded = {(tuple(x[0]), tuple(x[1])) for x in exclude_pairs}
    pairs = [p for p in task_split(MazeGeometry(env_cfg), data_cfg)["train"]
             if (tuple(p[0]), tuple(p[1])) not in excluded]
    if not pairs:
        raise ValueError("training pair pool is empty after exclusions")
    return pairs


def load_exclusion_pairs(path: str | None) -> list:
    if not path:
        return []
    payload = json.loads(Path(path).read_text())
    pairs = payload.get("pairs", payload) if isinstance(payload, dict) else payload
    if not isinstance(pairs, list):
        raise ValueError("exclusion manifest must contain a list of pairs")
    return pairs


def episode_spec(task_id: int, pairs, seed: int, env_cfg: EnvConfig) -> dict:
    if not pairs:
        raise ValueError("empty pair pool")
    pair = pairs[(int(task_id) // env_cfg.scan_turns) % len(pairs)]
    heading_index = int(task_id) % env_cfg.scan_turns
    return {"task_id": int(task_id), "pair": pair,
            "heading": math.radians(env_cfg.turn_step_deg) * heading_index,
            "seed": int(seed) * 1_000_000 + int(task_id) + 1}


class MemoryRunner:
    """Summary state layered over the existing MiniWorld PPO reward runner."""
    def __init__(self, env, env_cfg: EnvConfig, ppo_cfg: PpoConfig,
                 rng: np.random.Generator, pairs, seed: int, worker: int,
                 memory_cfg: SummaryPPOConfig, task_id: int):
        self.base = Runner(env, env_cfg, ppo_cfg, rng, pairs, seed, worker)
        self.env_cfg = env_cfg
        self.cfg = memory_cfg
        self.summary_cfg = SummaryConfig(max_chars=memory_cfg.max_summary_chars,
                                         section_chars=memory_cfg.section_chars,
                                         max_new_tokens=memory_cfg.writer_max_new_tokens)
        self.memory = EpisodeMemory(task_id=task_id)
        self.next_task_id = task_id
        self.episode_success = False
        self.episode_discovered = False
        self.episode_start = None
        self.episode_heading = 0.0

    @property
    def episode(self): return self.base.episode
    @property
    def step_index(self): return self.base.step_index
    @property
    def env(self): return self.base.env

    def start(self, spec: dict) -> None:
        self.base.start(pair=spec["pair"], heading=spec["heading"],
                        reset_seed=spec["seed"])
        frame = self.base.frames[-1]
        self.memory.reset(spec["task_id"], frame,
                          self.cfg.memory_mode == "frozen_summary", self.summary_cfg)
        self.episode_success = False
        self.episode_discovered = False
        self.episode_start = {"task_id": spec["task_id"],
                              "start": list(spec["pair"][0]),
                              "goal": list(spec["pair"][1]),
                              "heading": float(spec["heading"]),
                              "seed": int(spec["seed"])}
        self.episode_heading = float(spec["heading"])
        self.map_renderer = None
        if self.cfg.memory_mode == 'egocentric_map':
            if (self.env_cfg.action_mode != 'junction' or self.env_cfg.rows != self.env_cfg.cols
                    or frame.shape[0] != frame.shape[1]):
                raise ValueError('egocentric_map requires a square junction maze and RGB frames')
            from langgraph_agent.egocentric_summary import EgocentricSummary
            self.map_renderer = EgocentricSummary(self.env, self.cfg.map_max_pixels)
            self._observe_map()

    def _observe_map(self):
        from .map_memory import snapshot_packet
        if self.map_renderer is not None:
            snapshot = snapshot_packet(self.map_renderer.observe())
            if snapshot['through_step'] != self.memory.t:
                raise ValueError('rendered map step differs from the episode history')
            self.memory.map_snapshot = snapshot

    def feedback(self, action: str, moved: float) -> dict:
        """The evaluation's public outcome; nothing about pose or map leaks."""
        if action == "FORWARD":
            return {"result": "moved" if moved >= 0.5 * self.env_cfg.forward_step
                    else "blocked"}
        return {"result": "turned", "degrees": int(self.env_cfg.turn_step_deg)}

    def context(self):
        return self.memory.context(self.cfg.core_frames)

    def act(self, action: str):
        outcome = self.base.act(action)
        frame = self.base.frames[-1]
        self.memory.append(frame, action, self.feedback(action, outcome["moved"]))
        self._observe_map()
        self.episode_success = bool(outcome["success"])
        self.episode_discovered = self.episode_discovered or bool(
            outcome.get("discovered", outcome.get("target_visible", False)))
        return outcome


class FrozenSummaryWriter:
    """Fixed-format rewrites served by the frozen vLLM summariser engine.

    A successful write commits text and cursor together. After one failed
    repair, preserve the previous snapshot/cursor, record the error and abort.
    ``fail_policy="retain"`` keeps the same preservation but counts the failure
    and continues, which is what a sampled (trainable) writer needs.
    """
    def __init__(self, sampler: VllmSummarySampler, memory_mode: str = "frozen_summary",
                 core_frames: int = 4, writer_transitions: int = 8,
                 target: str = DEFAULT_TARGET, step_budget: int = 1024,
                 semantics: str | None = None, fail_policy: str = "abort"):
        if fail_policy not in ("abort", "retain"):
            raise ValueError("fail_policy must be abort or retain")
        self.sampler = sampler
        self.memory_mode = memory_mode
        self.core_frames = int(core_frames)
        self.writer_transitions = int(writer_transitions)
        self.target = target
        self.step_budget = step_budget
        self.semantics = semantics
        self.fail_policy = fail_policy

    def _record_commit(self, request: dict, record: dict) -> None:
        """Hook for a trainable writer to keep the scored sequence it just committed."""

    def _record_failure(self, request: dict, record: dict) -> None:
        """Hook for a trainable writer to count a write that produced no credit."""

    def _request(self, runner: MemoryRunner, start: int, end: int, repair=None):
        state = runner.memory
        history = state.history
        messages, images = build_summary_messages(
            state.summary.text,
            history.frames_between(start, end),
            history.transition_actions(start, end), start, end,
            state.summary.cfg, target=self.target, step_budget=self.step_budget,
            feedbacks=history.transition_feedbacks(start, end),
            semantics=self.semantics, repair=repair)
        return {"runner": runner, "start": start, "end": end,
                "messages": messages, "images": images, "repair": repair}

    def _generate(self, requests: list[dict]) -> list[str]:
        return self.sampler.generate([(item["messages"], item["images"])
                                      for item in requests])

    def update_due(self, runners: list[MemoryRunner], summary_log=None):
        """Returns ``(requests, commits)`` for this decision round."""
        if self.memory_mode == "nomem":
            for runner in runners:
                runner.memory.advance_nomem(self.core_frames, self.writer_transitions)
            return 0, 0
        if self.memory_mode == 'egocentric_map':
            # Renderer updates after reset/action, before the next decision.
            # Validate without ever querying the writer or advancing its cursor.
            for runner in runners:
                snap = runner.memory.map_snapshot
                if snap is None or snap['through_step'] != runner.memory.t:
                    raise ValueError('missing or stale egocentric map memory')
            return 0, 0
        requests = []
        for runner in runners:
            due = runner.memory.due_range(self.core_frames, self.writer_transitions)
            if due is not None:
                requests.append(self._request(runner, *due))
        if not requests:
            return 0, 0
        for request in requests:
            request["runner"].memory.writer_calls += 1
        outputs = self._generate(requests)
        failed = []
        for request, raw in zip(requests, outputs):
            request["raw"] = raw
            try:
                _candidate_summary(request, raw)
            except Exception as exc:  # repaired in a single batched pass below
                request["problem"] = f"{type(exc).__name__}: {exc}"
                failed.append(request)
        if failed:
            repairs = [self._request(
                item["runner"], item["start"], item["end"],
                repair={"raw": item["raw"], "problems": [item["problem"]]})
                for item in failed]
            repaired = self._generate(repairs)
            for item, request, raw in zip(failed, repairs, repaired):
                item["repair_request"] = request
                item["repair_raw"] = raw
                try:
                    _candidate_summary(item, raw)
                    item["raw"] = raw
                    item["repaired"] = True
                except Exception as exc:
                    item["problem"] = f"repair {type(exc).__name__}: {exc}"
        commits = 0
        for request in requests:
            state = request["runner"].memory
            previous = state.summary.text
            try:
                candidate, changed = _candidate_summary(request, request["raw"])
                # Commit summary text and the exclusive cursor together.
                version = state.summary.version + int(changed)
                state.summary.text = candidate
                state.summary.version = version
                state.writer_commits += 1
                commits += 1
                record = {"rank": _rank(), "task_id": state.task_id,
                          "step": state.t, "start_transition": request["start"],
                          "end_transition_exclusive": request["end"],
                          "input_frames": request["end"] - request["start"] + 1,
                          "frame_sha256": [_frame_hash(frame.image) for frame in
                                           state.history.frames_between(
                                               request["start"], request["end"])],
                          "feedback": list(state.history.transition_feedbacks(
                              request["start"], request["end"])),
                          "raw": request["raw"], "summary": candidate,
                          "summary_version": version, "changed": changed,
                          "repaired": bool(request.get("repaired", False)),
                          "summary_sha256": _text_hash(candidate)}
            except Exception as exc:
                state.writer_failures += 1
                record = {"rank": _rank(), "task_id": state.task_id,
                          "step": state.t, "start_transition": request["start"],
                          "end_transition_exclusive": request["end"],
                          "previous_summary": previous, "ok": False,
                          "error": str(exc), "raw": request.get("raw", ""),
                          "repair_raw": request.get("repair_raw"),
                          "frame_sha256": [_frame_hash(frame.image) for frame in
                                           state.history.frames_between(
                                               request["start"], request["end"])]}
            failed_write = record.get("ok") is False
            if not failed_write:
                state.cursor = request["end"]
                self._record_commit(request, record)
            else:
                self._record_failure(request, record)
            if summary_log is not None:
                summary_log.write(json.dumps(record, ensure_ascii=False) + "\n")
                summary_log.flush()
            if failed_write and self.fail_policy == "abort":
                raise RuntimeError("summary writer failed after one repair; "
                                   "previous memory and cursor preserved")
        return len(requests), commits


def _candidate_summary(request: dict, raw: str):
    state = request["runner"].memory
    proposal = SummaryStore(state.summary.cfg, text=state.summary.text,
                            version=state.summary.version)
    text, changed = proposal.apply(raw)
    return text, changed


@dataclass
class WriterSample:
    """One committed summary rewrite as an RL action over its sampled tokens.

    ``cursor`` is the exclusive end transition of the write, which is exactly the
    ``cursor`` every consuming decision carries until the next commit, so credit
    is matched on ``(episode, task_id, cursor)`` without any text hashing.
    """
    episode: int
    task_id: int
    start: int
    end: int
    cursor: int
    messages: list
    images: list
    token_ids: list[int]
    served_logprobs: list[float]
    served_prompt_tokens: int
    summary_sha256: str
    summary_version: int
    changed: bool
    repaired: bool
    writer_policy_version: int
    finish_reason: str | None = None
    torch_prompt_tokens: int | None = None
    old_logprobs: list[float] | None = None
    credit: float = 0.0
    consuming_steps: int = 0

    @property
    def key(self) -> tuple:
        return (self.episode, self.task_id, self.cursor)


class TrainableSummaryWriter(FrozenSummaryWriter):
    """T=1.0 sampled rewrites whose token sequences are kept for writer PPO.

    A failed write (both the sample and its single repair) preserves the previous
    summary and cursor and is counted, never raised: at T=1.0 a malformed rewrite
    is an expected outcome of the policy being trained, not a protocol violation.
    Such a write produces no sample, because no transition consumed its text.
    """

    def __init__(self, sampler, temperature: float = 1.0, **kwargs):
        super().__init__(sampler, fail_policy="retain", **kwargs)
        self.temperature = float(temperature)
        self.seed = 0
        self._generate_calls = 0
        self.samples: list[WriterSample] = []
        self.format_failures = 0
        self.repair_commits = 0

    @property
    def policy_version(self) -> int:
        return int(getattr(self.sampler, "policy_version", 0))

    def begin_rollout(self, seed: int) -> None:
        self.samples = []
        self.seed = int(seed)
        self._generate_calls = 0
        self.format_failures = 0
        self.repair_commits = 0

    def take_samples(self) -> list[WriterSample]:
        samples, self.samples = self.samples, []
        return samples

    def _generate(self, requests: list[dict]) -> list[str]:
        self._generate_calls += 1
        outputs = self.sampler.generate_scored(
            [(item["messages"], item["images"]) for item in requests],
            temperature=self.temperature,
            seed=self.seed + self._generate_calls * 104729)
        for item, row in zip(requests, outputs):
            item["token_ids"] = row["token_ids"]
            item["served_logprobs"] = row["logprobs"]
            item["served_prompt_tokens"] = row["prompt_tokens"]
            item["finish_reason"] = row["finish_reason"]
        return [row["text"] for row in outputs]

    def _record_commit(self, request: dict, record: dict) -> None:
        # The credited sequence is the one that produced the committed text: the
        # repair when the first sample failed the format gate.
        source = request.get("repair_request") if request.get("repaired") else request
        if source is None or "token_ids" not in source:
            raise RuntimeError("committed writer request has no scored continuation")
        state = request["runner"].memory
        self.samples.append(WriterSample(
            episode=int(request["runner"].episode), task_id=int(state.task_id),
            start=int(request["start"]), end=int(request["end"]),
            cursor=int(record["end_transition_exclusive"]),
            messages=source["messages"], images=source["images"],
            token_ids=list(source["token_ids"]),
            served_logprobs=list(source["served_logprobs"]),
            served_prompt_tokens=int(source["served_prompt_tokens"]),
            summary_sha256=record["summary_sha256"],
            summary_version=int(record["summary_version"]),
            changed=bool(record["changed"]),
            repaired=bool(request.get("repaired", False)),
            writer_policy_version=self.policy_version,
            finish_reason=source.get("finish_reason")))
        self.repair_commits += int(bool(request.get("repaired", False)))

    def _record_failure(self, request: dict, record: dict) -> None:
        self.format_failures += 1


@dataclass
class PPOTransition:
    history: tuple
    action: int
    episode: int
    task_id: int
    step: int
    summary_snapshot: str
    summary_version: int
    cursor: int
    old_logprob: float
    behavior_probs: list[float]
    old_value: float | None
    behavior_logprobs: list[float] | None = None
    # The vLLM log-prob of the taken action, kept verbatim as evidence. ``old_logprob``
    # starts as this value and is replaced by the torch score before GAE/PPO.
    served_logprob: float | None = None
    reward: float = 0.0
    reward_explore: float = 0.0
    reward_goal: float = 0.0
    reward_step: float = 0.0
    reward_penalty: float = 0.0
    terminated: bool = False
    truncated: bool = False
    next_value: float = 0.0
    advantage: float = 0.0
    returns: float = 0.0
    terminal_type: str | None = None
    map_metadata: dict | None = None
    map_sha256: str | None = None


@dataclass
class RolloutChain:
    transitions: list[PPOTransition]
    end_history: tuple | None
    terminal: bool
    end_value: float | None = 0.0


def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _world() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


_LEARNER_GROUP = None


def _learner_group_kwargs() -> dict:
    # Preserve the single-process/reference path. In distributed training this
    # group is created before vLLM and must never be replaced by its default PG.
    return {"group": _LEARNER_GROUP} if _LEARNER_GROUP is not None else {}


def _allreduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    if _world() > 1:
        dist.all_reduce(tensor, op=op, **_learner_group_kwargs())
    return tensor


def freeze_actor_policy(policy) -> None:
    """Variant B: the actor policy is frozen, its critic stays trainable.

    With B=0 the merged LoRA delta is exactly zero, so disabling the adapter also
    removes the per-layer matmul without changing a single served logit.
    """
    for param in policy.lora_parameters():
        param.requires_grad_(False)
    for module in policy.model.modules():
        if isinstance(module, LoRALinear):
            module.lora_enabled = False


def _sync_trainable(policy) -> None:
    if _world() == 1:
        return
    for parameter in policy.trainable_parameters():
        dist.broadcast(parameter.data, src=0, **_learner_group_kwargs())


def _sync_gradients(policy) -> None:
    world = _world()
    if world == 1:
        return
    for parameter in policy.trainable_parameters():
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM,
                        **_learner_group_kwargs())
        parameter.grad.div_(world)


def global_advantage_stats(values: list[float], device, world_size: int | None = None):
    """Return global mean/std/count, including ranks with unequal sample counts."""
    x = torch.tensor(values, dtype=torch.float64, device=device)
    stats = torch.tensor([x.sum().item(), (x * x).sum().item(), len(values)],
                         dtype=torch.float64, device=device)
    if world_size is None:
        world_size = _world()
    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, **_learner_group_kwargs())
    count = max(1.0, float(stats[2]))
    mean = float(stats[0] / count)
    var = max(0.0, float(stats[1] / count) - mean * mean)
    return mean, math.sqrt(var), int(stats[2])


def _served_parity(cfg: SummaryPPOConfig, served: list[dict], out) -> dict:
    """Catastrophic-only guard that torch scores the distribution vLLM sampled.

    Importance ratios are torch/torch, so the residual cross-backend gap is a
    diagnostic, not a correctness term. The guard therefore only has to catch a
    different prompt, image set or weight version. p99 is reported next to the
    max so a failure can be read as one outlier row or a systematic backend gap.
    The gate fires on probability mass, not raw log-prob: a far-tail token can
    move several nats while its probability stays negligible (B-r5: 4.15 nats,
    0.194 prob), and only the mass changes what the engine samples.
    """
    served_lp = torch.tensor([row["logprobs"] for row in served], dtype=torch.float32)
    torch_lp = out.log_probs().detach().cpu().float()
    if served_lp.shape != torch_lp.shape or not (
            torch.isfinite(served_lp).all() and torch.isfinite(torch_lp).all()):
        raise RuntimeError("invalid or non-finite serving/HF policy scores")
    delta = (served_lp - torch_lp).abs()
    logp_dev = float(delta.max())
    prob_dev = float((served_lp.exp() - torch_lp.exp()).abs().max())
    p99 = float(torch.quantile(delta.flatten().float(), 0.99))
    if prob_dev > cfg.ratio_prob_tol:
        raise RuntimeError(
            "vLLM served distribution differs from the torch copy: max |delta "
            f"prob| = {prob_dev:.4f} (limit {cfg.ratio_prob_tol}), max |delta "
            f"log-prob| = {logp_dev:.4f} (diagnostic only); p99={p99:.4f}")
    return {"served_torch_logp_dev": logp_dev, "served_torch_prob_dev": prob_dev,
            "served_torch_logp_p99": p99,
            "served_torch_logp_mean": float(delta.mean())}


def collect_rollout(policy, actor: VllmActorSampler, writer: FrozenSummaryWriter,
                    runners: list[MemoryRunner], cfg: SummaryPPOConfig,
                    ppo_cfg: PpoConfig, pairs, seed: int, global_task_stride: int,
                    summary_log, episode_log, rank_dir: Path,
                    rollout_log=None, frame_archive: FrameArchive | None = None,
                    prompt_root: Path | None = None, policy_version: int = 0,
                    writer_hash: str | None = None):
    if getattr(actor, "candidates", None) is None:
        raise RuntimeError("actor sampler has no resolved action candidates")
    if isinstance(actor, VllmActorSampler) and actor.policy_version != policy_version:
        raise RuntimeError("rollout policy version does not match the committed actor")
    if hasattr(writer, "begin_rollout"):
        writer.begin_rollout(seed + 999983)
    open_chains: list[list[PPOTransition]] = [[] for _ in runners]
    chains: list[RolloutChain] = []
    metrics = {"success": 0, "episodes": 0, "blocked": 0, "steps": 0,
               "reward_sum": 0.0, "coverage_sum": 0.0, "writer_calls": 0,
               "writer_commits": 0, "served_torch_logp_dev": None,
               "served_torch_prob_dev": None, "served_torch_logp_p99": None,
               "served_torch_logp_mean": None, "served_prompt_tokens": 0,
               "actor_calls": 0, "actor_requests": 0, "actor_seconds": 0.0,
               "actor_seconds_max": 0.0, "writer_seconds": 0.0,
               "torch_seconds": 0.0}
    if frame_archive is not None:
        for runner in runners:
            frame_archive.add(runner.memory.history.frames[0].image)
    from langgraph_agent.ppo_rollout import PPORolloutGraph

    def memory_node(state):
        started = time.time()
        calls, commits = writer.update_due(runners, summary_log)
        metrics["writer_seconds"] += time.time() - started
        metrics["writer_calls"] += calls
        metrics["writer_commits"] += commits
        return {"histories": [runner.context() for runner in runners]}

    def actor_node(state):
        started = time.time()
        served = actor.decide(state["histories"], actor.candidates, cfg.temperature,
                              seed=seed + _rank() * 1000003 + state["iteration"])
        elapsed = time.time() - started
        metrics["actor_calls"] += 1
        metrics["actor_requests"] += len(served)
        metrics["actor_seconds"] += elapsed
        metrics["actor_seconds_max"] = max(metrics["actor_seconds_max"], elapsed)
        return {"served": served}

    def score_node(state):
        # Environment interaction is vLLM-only. HF values/parity are evaluated
        # on these immutable snapshots at the start of the learner phase.
        if len(state["served"]) != len(runners):
            raise RuntimeError("served batch size differs from the environment batch")
        for row in state["served"]:
            probs = np.asarray(row["probs"], dtype=np.float64)
            lp = np.asarray(row["logprobs"], dtype=np.float64)
            if (probs.shape != (3,) or lp.shape != (3,) or
                    not np.isfinite(lp).all() or not np.isfinite(probs).all() or
                    not 0 <= int(row["action"]) < 3 or
                    not np.allclose(np.exp(lp), probs, atol=1e-7) or
                    not np.isclose(probs.sum(), 1., atol=1e-7)):
                raise RuntimeError("invalid vLLM categorical behavior scores")
        return {"values": [None] * len(runners)}

    def execute_node(state):
        histories, served, values = state["histories"], state["served"], state["values"]
        for i, runner in enumerate(runners):
            action = int(served[i]["action"])
            metrics["served_prompt_tokens"] += int(served[i]["prompt_tokens"])
            snapshot = runner.memory.snapshot()
            prompt_text = actor.builder.template(histories[i])
            prompt_ids = (actor.last_prompt_tokens[i]
                          if i < len(actor.last_prompt_tokens) else [])
            frame_hashes = [_frame_hash(frame) for frame in histories[i][0]]
            map_hash = snapshot.get('map_sha256')
            map_frame_hash = None
            if map_hash is not None:
                from .map_memory import pixels
                map_image = pixels(histories[i][3])
                map_frame_hash = _frame_hash(map_image)
                if frame_archive is not None:
                    frame_archive.add(map_image)
            prompt_hash = hashlib.sha256(json.dumps({
                "rendered_prompt": prompt_text,
                "frame_sha256": frame_hashes,
                "map_sha256": map_hash,
                "processor_class": type(policy.processor).__name__},
                sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if prompt_root is not None:
                prompt_path = prompt_root / prompt_hash[:2] / f"{prompt_hash}.json"
                if not prompt_path.exists():
                    prompt_path.parent.mkdir(parents=True, exist_ok=True)
                    prompt_path.write_text(json.dumps({
                        "prompt_hash": prompt_hash,
                        "rendered_prompt": prompt_text,
                        "vllm_prompt_token_ids": [int(x) for x in prompt_ids],
                        "frame_sha256": frame_hashes,
                        "map_sha256": map_hash,
                        "map_frame_sha256": map_frame_hash,
                        "map_metadata": snapshot.get('map_metadata'),
                        "summary_sha256": snapshot["summary_sha256"],
                        "summary_version": snapshot["summary_version"],
                        "processor_class": type(policy.processor).__name__,
                        "tokenizer_class": type(actor.builder.tokenizer).__name__,
                        "note": "actor_mode=json_line with ACTOR_JSON_PREFILL; "
                                "vLLM samples one action token after the prefix"
                    }, ensure_ascii=False))
            transition = PPOTransition(
                history=tuple(histories[i]), action=action,
                episode=int(runner.episode), task_id=int(runner.memory.task_id),
                step=int(runner.step_index),
                summary_snapshot=(snapshot["summary"] or "none"),
                summary_version=int(snapshot["summary_version"]),
                cursor=int(snapshot["cursor"]),
                old_logprob=float(served[i]["logprobs"][action]),
                served_logprob=float(served[i]["logprobs"][action]),
                behavior_probs=[float(x) for x in served[i]["probs"]],
                behavior_logprobs=[float(x) for x in served[i]["logprobs"]],
                map_metadata=snapshot.get('map_metadata'), map_sha256=map_hash,
                old_value=None)
            outcome = runner.act(ACTION_WORDS[action])
            if frame_archive is not None:
                frame_archive.add(runner.memory.history.frames[-1].image)
            transition.reward = (float(outcome["reward_explore"])
                                 + float(outcome["reward_goal"])
                                 + float(outcome["penalty"])
                                 + float(outcome.get("reward_step", 0.0)))
            transition.terminated = bool(outcome["terminated"])
            transition.truncated = bool(outcome["truncated"])
            transition.reward_explore = float(outcome["reward_explore"])
            transition.reward_goal = float(outcome["reward_goal"])
            transition.reward_step = float(outcome.get("reward_step", 0.0))
            transition.reward_penalty = float(outcome["penalty"])
            if transition.terminated:
                transition.terminal_type = "success" if outcome["success"] else "terminated"
            elif transition.truncated or runner.step_index >= cfg.episode_cap:
                transition.truncated = True
                transition.terminal_type = "time_limit"
            open_chains[i].append(transition)
            if rollout_log is not None:
                rollout_log.write(json.dumps({
                    "rank": _rank(), "actor_policy_version": policy_version,
                    "episode": runner.episode, "task_id": snapshot["task_id"],
                    "step": transition.step,
                    "frame_sha256": frame_hashes,
                    "map_sha256": map_hash,
                    "map_frame_sha256": map_frame_hash,
                    "map_metadata": transition.map_metadata,
                    "memory_mode": cfg.memory_mode,
                    "rendered_prompt_sha256": prompt_hash,
                    "prompt_ids_ref": prompt_hash,
                    "actions_before": histories[i][1],
                    "feedbacks_before": histories[i][2],
                    "window_first_index": histories[i][4],
                    "summary_snapshot": transition.summary_snapshot,
                    "summary_version": transition.summary_version,
                    "summary_sha256": snapshot["summary_sha256"],
                    "cursor": transition.cursor,
                    "action_id": action, "action": ACTION_WORDS[action],
                    "behavior_probs": transition.behavior_probs,
                    "behavior_logprobs": transition.behavior_logprobs,
                    "served_logprob": transition.served_logprob,
                    "old_value": transition.old_value,
                    "value_scoring": "deferred_to_learner",
                    "reward": transition.reward,
                    "reward_explore": transition.reward_explore,
                    "reward_goal": transition.reward_goal,
                    "reward_step": transition.reward_step,
                    "reward_repeat_penalty": transition.reward_penalty,
                    "terminated": transition.terminated,
                    "truncated": transition.truncated,
                    "terminal_type": transition.terminal_type,
                    "writer_checkpoint_sha256": writer_hash
                }, ensure_ascii=False) + "\n")
                rollout_log.flush()
            metrics["steps"] += 1
            metrics["reward_sum"] += transition.reward
            metrics["blocked"] += int(outcome["state"] == "blocked")
            metrics["coverage_sum"] += float(outcome["coverage"])
            if transition.terminated or transition.truncated:
                success = bool(outcome["success"])
                metrics["episodes"] += 1
                metrics["success"] += int(success)
                record = {**(runner.episode_start or {}), "rank": _rank(),
                          "episode": runner.episode, "steps": runner.step_index,
                          "success": success, "discovered": runner.episode_discovered,
                          "termination": transition.terminal_type,
                          "coverage": float(outcome["coverage"]),
                          "writer_calls": runner.memory.writer_calls,
                          "writer_commits": runner.memory.writer_commits,
                          "summary_final": runner.memory.summary.text
                          if runner.memory.summary else None,
                          "memory_mode": cfg.memory_mode,
                          "map_final": runner.memory.snapshot().get('map_metadata'),
                          "map_sha256_final": runner.memory.snapshot().get('map_sha256')}
                episode_log.write(json.dumps(record, ensure_ascii=False) + "\n")
                episode_log.flush()
                chains.append(RolloutChain(open_chains[i], None, terminal=True))
                open_chains[i] = []
                next_id = runner.next_task_id + global_task_stride
                runner.next_task_id = next_id
                spec = episode_spec(next_id, pairs, cfg.seed, runner.base.cfg)
                try:
                    runner.start(spec)
                    if frame_archive is not None:
                        frame_archive.add(runner.memory.history.frames[0].image)
                except ValueError as exc:
                    if "placement rejected" not in str(exc):
                        raise
                    # Deterministic next valid placement; skipped task ids are
                    # explicitly logged rather than silently re-used.
                    rank_dir.joinpath("rejected_tasks.jsonl").open("a").write(
                        json.dumps({"rank": _rank(), "task_id": next_id,
                                    "reason": str(exc)}) + "\n")
                    for offset in range(1, len(pairs) + 1):
                        candidate_id = next_id + offset * global_task_stride
                        spec = episode_spec(candidate_id, pairs, cfg.seed, runner.base.cfg)
                        try:
                            runner.start(spec)
                            runner.next_task_id = candidate_id
                            if frame_archive is not None:
                                frame_archive.add(
                                    runner.memory.history.frames[0].image)
                            break
                        except ValueError as nested:
                            if "placement rejected" not in str(nested):
                                raise
                    else:
                        raise RuntimeError("no valid training placement in pair pool")
        return {"decision_count": len(runners)}

    graph = PPORolloutGraph(memory_node, actor_node, score_node, execute_node)
    for iteration in range(cfg.rollout_steps):
        graph.step(iteration, policy_version)
    # Bootstrap the actual next decision state. A due summary is committed once
    # here and its exact text is then used in the immutable tail value input.
    calls, commits = writer.update_due(runners, summary_log)
    metrics["writer_calls"] += calls
    metrics["writer_commits"] += commits
    for i, runner in enumerate(runners):
        if open_chains[i]:
            history = runner.context()
            if cfg.memory_mode == 'egocentric_map' and frame_archive is not None:
                from .map_memory import pixels
                frame_archive.add(pixels(history[3]))
            chains.append(RolloutChain(open_chains[i], history, terminal=False,
                                       end_value=None))
    if hasattr(writer, "samples"):
        metrics["writer_samples"] = len(writer.samples)
        metrics["writer_format_failures"] = int(writer.format_failures)
        metrics["writer_repair_commits"] = int(writer.repair_commits)
    return chains, metrics


def score_rollout_values(policy, chains, cfg, value_log=None, policy_version=0):
    """Learner-side HF scoring before any optimizer changes the old policy.

    No summary regeneration and no resampling. ``old_logprob`` is replaced by the
    torch score of the sampled action, so the PPO importance ratio is torch/torch:
    vLLM and HF round the same BF16 weights differently by up to ~0.35 nat, and
    that bias does not cancel in a ratio whose numerator alone is torch. The
    served value stays on ``served_logprob`` as evidence. The sampling phase never
    invokes this function or HF forward.
    """
    started = time.time()
    transitions = [t for chain in chains for t in chain.transitions]
    if not transitions:
        raise RuntimeError("cannot score an empty rollout")
    estimated_values, hf_logprobs, action_logprobs = [], [], []
    stats = {"served_torch_logp_dev": 0., "served_torch_prob_dev": 0.,
             "served_torch_logp_p99": 0., "served_torch_logp_mean": 0.}
    for start in range(0, len(transitions), cfg.rollout_scoring_microbatch):
        chunk = transitions[start:start + cfg.rollout_scoring_microbatch]
        with torch.no_grad():
            out = policy.forward_histories([item.history for item in chunk],
                                           group_chunk=cfg.rollout_scoring_microbatch)
        if not torch.isfinite(out.value).all():
            raise RuntimeError("non-finite learner value estimates")
        estimated_values.extend(out.value.detach().cpu().tolist())
        log_probs = out.log_probs().detach().cpu()
        hf_logprobs.append(log_probs)
        for row, item in enumerate(chunk):
            action_logprobs.append(float(log_probs[row, item.action]))
    served = [{"logprobs": item.behavior_logprobs if item.behavior_logprobs is not None
               else np.log(item.behavior_probs).tolist()} for item in transitions]
    # p99 is over the whole rollout, not each three-token microbatch.
    stats.update(_served_parity(cfg, served, SimpleNamespace(
        log_probs=lambda: torch.cat(hf_logprobs))))
    for item, value, logprob in zip(transitions, estimated_values, action_logprobs):
        item.old_value = float(value)
        if item.served_logprob is None:
            item.served_logprob = item.old_logprob
        item.old_logprob = logprob
        if value_log is not None:
            value_log.write(json.dumps({"episode": item.episode, "step": item.step,
                "policy_version": policy_version, "old_value": item.old_value,
                "old_logprob": item.old_logprob, "served_logprob": item.served_logprob,
                "ratio_convention": "torch/torch",
                "map_sha256": item.map_sha256,
                "source": "HF learner before optimizer update"}) + "\n")
    for chain in chains:
        if not chain.terminal:
            if chain.end_history is None:
                raise RuntimeError("continuing rollout is missing its bootstrap state")
            with torch.no_grad():
                out = policy.forward_histories([chain.end_history])
            if not torch.isfinite(out.value).all():
                raise RuntimeError("non-finite bootstrap value")
            chain.end_value = float(out.value[0])
            if value_log is not None and cfg.memory_mode == 'egocentric_map':
                from .map_memory import digest, metadata
                value_log.write(json.dumps({'source': 'HF bootstrap',
                    'policy_version': policy_version, 'map_sha256': digest(chain.end_history[3]),
                    'map_metadata': metadata(chain.end_history[3]),
                    'end_value': chain.end_value}) + '\n')
    if value_log is not None:
        value_log.flush()
    stats["learner_value_seconds"] = time.time() - started
    return stats


def compute_gae(chains: list[RolloutChain], cfg: SummaryPPOConfig) -> int:
    count = 0
    for chain in chains:
        if chain.end_value is None or any(t.old_value is None for t in chain.transitions):
            raise RuntimeError("GAE requires learner-side value scoring first")
        next_value = chain.end_value
        advantage = 0.0
        for transition in reversed(chain.transitions):
            boundary = transition.terminated or transition.truncated
            if boundary:
                next_value = 0.0
            transition.next_value = next_value
            delta = transition.reward + cfg.gamma * next_value - transition.old_value
            advantage = delta + (0.0 if boundary else cfg.gamma * cfg.lam * advantage)
            transition.advantage = advantage
            transition.returns = advantage + transition.old_value
            next_value = transition.old_value
            count += 1
    return count


def _ppo_update(policy, transitions, cfg: SummaryPPOConfig,
                optimizer, rng: np.random.Generator, train_actor: bool = True):
    """Actor PPO, or critic-only when the actor policy is frozen (variant B).

    Advantage normalisation is global in both modes: the writer's credit is the
    mean normalised advantage of the transitions that consumed its summary, so
    it must be computed on the same scale the actor update uses.
    """
    if not transitions:
        return {"transitions": 0, "optimizer_steps": 0}
    device = policy.device
    mean, std, global_count = global_advantage_stats(
        [t.advantage for t in transitions], device)
    for item in transitions:
        item.advantage = (item.advantage - mean) / (std + 1e-8)
    stats = {"transitions_local": len(transitions), "transitions_global": global_count,
             "optimizer_steps": 0, "approx_kl": [], "clip_fraction": [],
             "entropy": [], "policy_loss": [], "value_loss": [], "stop": "epochs",
             "actor_policy_trainable": bool(train_actor)}
    world = _world()
    total_examples = len(transitions)
    for epoch in range(cfg.ppo_epochs):
        order = rng.permutation(total_examples)
        for begin in range(0, total_examples, cfg.local_minibatch):
            group = [transitions[int(i)] for i in order[begin:begin + cfg.local_minibatch]]
            local_n = len(group)
            global_n_tensor = torch.tensor([local_n], device=device, dtype=torch.float64)
            _allreduce(global_n_tensor)
            global_n = max(1.0, float(global_n_tensor.item()))
            optimizer.zero_grad(set_to_none=True)
            sums = torch.zeros(6, device=device, dtype=torch.float64)
            for start in range(0, local_n, cfg.microbatch):
                chunk = group[start:start + cfg.microbatch]
                out = policy.forward_histories([item.history for item in chunk],
                                               group_chunk=cfg.microbatch)
                actions = torch.tensor([item.action for item in chunk], device=device)
                old_lp = torch.tensor([item.old_logprob for item in chunk], device=device)
                old_val = torch.tensor([item.old_value for item in chunk], device=device)
                adv = torch.tensor([item.advantage for item in chunk], device=device)
                returns = torch.tensor([item.returns for item in chunk], device=device)
                lp = out.log_probs().gather(-1, actions[:, None]).squeeze(-1)
                ratio = torch.exp(lp - old_lp)
                p_loss = -torch.minimum(ratio * adv,
                    torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv)
                v_loss = F.mse_loss(out.value, returns, reduction="none")
                entropy = out.entropy()
                if train_actor:
                    loss_sum = (p_loss + cfg.value_coef * v_loss -
                                cfg.entropy_coef * entropy).sum()
                else:
                    loss_sum = (cfg.value_coef * v_loss).sum()
                # Manual gradient averaging below yields an exact global mean,
                # even when rank-local minibatches differ in size.
                (loss_sum * (world / global_n)).backward()
                with torch.no_grad():
                    approx_kl = (ratio - 1.0) - torch.log(ratio.clamp_min(1e-12))
                    clipped = (ratio - 1.0).abs() > cfg.clip
                    sums += torch.tensor([
                        approx_kl.sum().item(), clipped.sum().item(),
                        entropy.sum().item(), p_loss.sum().item(),
                        v_loss.sum().item(), len(chunk)], device=device,
                        dtype=torch.float64)
            _sync_gradients(policy)
            torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), cfg.max_grad_norm)
            optimizer.step()
            _allreduce(sums)
            n = max(1.0, float(sums[5]))
            global_kl = float(sums[0] / n)
            stats["optimizer_steps"] += 1
            stats["approx_kl"].append(global_kl)
            stats["clip_fraction"].append(float(sums[1] / n))
            stats["entropy"].append(float(sums[2] / n))
            stats["policy_loss"].append(float(sums[3] / n))
            stats["value_loss"].append(float(sums[4] / n))
            if train_actor and global_kl > 1.5 * cfg.target_kl:
                stats["stop"] = f"global_kl_gate(epoch={epoch})"
                break
        if stats["stop"] != "epochs":
            break
    for key in ("approx_kl", "clip_fraction", "entropy", "policy_loss", "value_loss"):
        values = stats[key]
        stats[key] = float(np.mean(values)) if values else 0.0
    return stats


def _writer_file_hash(model_dir: Path) -> str:
    """Content digest for local checkpoint files, streaming one shard at a time."""
    paths = sorted(p for p in model_dir.rglob("*") if p.is_file() and
                   p.suffix in (".safetensors", ".bin", ".pt", ".json", ".model"))
    overall = hashlib.sha256()
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        overall.update(str(path.relative_to(model_dir)).encode())
        overall.update(digest.digest())
    return overall.hexdigest()


def _local_merged_dir(out: Path, tag: str) -> Path:
    """Node-local merged-checkpoint dir: OSS mounts reject safetensors rewrites."""
    root = Path(os.environ.get("MWM_LOCAL_SCRATCH") or tempfile.gettempdir())
    return root / "mwm_summary_ppo" / f"{out.parent.name}__{out.name}" / tag


def _upload_artifacts(artifact_dir: Path, rank_dir: Path, env_steps: int,
                      logger=print) -> dict:
    """Publish node-local rollout evidence to the persistent mount.

    Per-step PNG/JSON writes and per-row flushes on the object-store mount cost
    ~0.125 s per environment step (r6: 320.8 s of a 478.6 s rollout), so they run
    against node-local disk and are published here in bulk. Media is tarred and
    then pruned to bound local disk; the append-only logs are copied whole, so
    the newest snapshot always holds every row written so far.
    """
    import tarfile

    target = rank_dir / "artifacts"
    target.mkdir(parents=True, exist_ok=True)
    record = {"env_steps": int(env_steps), "media_tar": None, "logs": [],
              "media_files": 0, "media_bytes": 0}
    media = [name for name in ("frames", "prompts") if (artifact_dir / name).is_dir()]
    if media:
        tar_path = target / f"media-{int(env_steps):09d}.tar"
        count = size = 0
        with tarfile.open(tar_path, "w") as archive:
            for name in media:
                for path in sorted((artifact_dir / name).rglob("*")):
                    if path.is_file():
                        archive.add(path, arcname=str(path.relative_to(artifact_dir)))
                        count += 1
                        size += path.stat().st_size
        for name in media:
            shutil.rmtree(artifact_dir / name, ignore_errors=True)
        record.update(media_tar=tar_path.name, media_files=count, media_bytes=size)
    for name in ("rollouts.jsonl", "summaries.jsonl", "rollout_values.jsonl"):
        source = artifact_dir / name
        if source.is_file():
            shutil.copyfile(source, target / name)
            record["logs"].append({"name": name, "bytes": source.stat().st_size})
    logger(f"[summary-ppo] published rollout evidence at step {env_steps}: "
           f"{record['media_files']} media files, {len(record['logs'])} logs")
    return record


def _checkpoint(policy, optimizer, out_dir: Path, step: int, rng, torch_gen,
                writer_hash: str, cfg: SummaryPPOConfig,
                writer_policy=None, writer_optimizer=None, writer_version: int = 0):
    if _rank() != 0:
        return
    def cpu_tree(obj):
        if torch.is_tensor(obj): return obj.detach().cpu()
        if isinstance(obj, dict): return {k: cpu_tree(v) for k, v in obj.items()}
        if isinstance(obj, list): return [cpu_tree(v) for v in obj]
        if isinstance(obj, tuple): return tuple(cpu_tree(v) for v in obj)
        return obj
    state = {name: p.detach().cpu() for name, p in policy.model.named_parameters()
             if p.requires_grad}
    from .map_memory import memory_contract
    payload = {"step": step, "lora": state,
               "value_head": cpu_tree(policy.value_head.state_dict()),
               "optimizer": cpu_tree(optimizer.state_dict()),
               "numpy_rng": rng.bit_generator.state,
               "torch_rng": torch_gen.get_state().cpu(),
               "writer_checkpoint_sha256": writer_hash,
               "summary_ppo_config": asdict(cfg), "memory_contract": memory_contract(cfg),
               "actor_policy_trainable": bool(cfg.train_actor)}
    if writer_policy is not None:
        payload["writer_lora"] = {name: p.detach().cpu()
                                  for name, p in writer_policy.model.named_parameters()
                                  if p.requires_grad}
        payload["writer_optimizer"] = cpu_tree(writer_optimizer.state_dict())
        payload["writer_policy_version"] = int(writer_version)
    target = out_dir / "checkpoints" / f"step-{step:09d}.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(target)


def _visible_gpu_ids() -> list[str]:
    ids = [v.strip() for v in
           os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    if ids:
        return ids
    try:
        listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                 text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [str(index) for index, line in
            enumerate(line for line in listing.splitlines() if line.startswith("GPU "))]


_PINNED_DEVICE_INDEX: int | None = None


def _pin_local_gpu(local_rank: int, local_world_size: int) -> int:
    """Restrict this rank to its own GPU before CUDA is touched.

    torchrun hands every rank the whole visible list, and vLLM's in-process
    worker then forces ``cuda:0``, so overlapping indices surface as ranks
    fighting over one card. Narrowing the visibility makes the mapping exact.
    The count must be the *node's* rank count: comparing against the global
    world size skips pinning on every multi-node job. The decision is memoized
    because the narrowed list no longer describes the node, so recomputing it
    from the environment would pick an ordinal that no longer exists.
    """
    global _PINNED_DEVICE_INDEX
    if _PINNED_DEVICE_INDEX is not None:
        return _PINNED_DEVICE_INDEX
    ids = _visible_gpu_ids()
    if local_world_size <= 1 or len(ids) < local_world_size:
        _PINNED_DEVICE_INDEX = local_rank
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ids[local_rank]
        _PINNED_DEVICE_INDEX = 0
    return _PINNED_DEVICE_INDEX


def pin_local_gpu_from_env() -> int:
    """Narrow GPU visibility at process entry, before anything calls into CUDA.

    The driver reads CUDA_VISIBLE_DEVICES once, at cuInit. Any earlier CUDA query
    freezes the full list and makes the later narrowing inert: every rank then
    shares physical GPU 0 and NCCL aborts with "Duplicate GPU detected".
    """
    return _pin_local_gpu(
        int(os.environ.get("LOCAL_RANK", "0")),
        int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1"))))


def _distributed_setup():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    index = _pin_local_gpu(local_rank, local_world_size)
    if torch.cuda.is_available():
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
        if world_size > 1:
            # Ranks roll out their own envs with no collectives in between, so
            # they reach the first update collective minutes apart; the default
            # 10-minute NCCL watchdog aborts that legitimate wait.
            dist.init_process_group("nccl", init_method="env://",
                                    timeout=timedelta(hours=2))
    else:
        if world_size > 1:
            raise RuntimeError("multi-rank PPO requires CUDA/NCCL")
        device = torch.device("cpu")
    print(f"[summary_ppo] rank={os.environ.get('RANK', local_rank)} "
          f"local_rank={local_rank}/{local_world_size} device={device} "
          f"visible={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    return world_size, local_rank, device


def _cuda_free_gib() -> str:
    """Driver-free plus allocator state, so a leak is attributable in the log."""
    if not torch.cuda.is_available():
        return "cpu"
    free, total = torch.cuda.mem_get_info()
    gib = 2**30
    return (f"cuda:{torch.cuda.current_device()} free={free / gib:.2f} "
            f"allocated={torch.cuda.memory_allocated() / gib:.2f} "
            f"reserved={torch.cuda.memory_reserved() / gib:.2f} "
            f"total={total / gib:.2f} GiB")


class StageLog:
    """Append-only per-rank stage timeline.

    A rank blocked inside a CUDA or NCCL call cannot report its own progress, so
    the stage boundaries are the evidence that says which rank stalled and where.
    """

    def __init__(self, path, rank: int, deadline_seconds: float = 3600.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rank = int(rank)
        self.deadline = float(deadline_seconds)
        self.current: str | None = None
        self.current_started = 0.0
        self._lock = threading.Lock()
        self._stream = self.path.open("a", encoding="utf-8")

    def mark(self, stage: str, **fields) -> dict:
        record = {"ts": round(time.time(), 3), "rank": self.rank, "stage": stage,
                  **fields}
        line = json.dumps(record, default=str)
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()
            if stage.endswith("_start"):
                self.current, self.current_started = stage, record["ts"]
            elif (stage.endswith("_end")
                  and self.current == stage[: -len("_end")] + "_start"):
                self.current = None
        return record

    @contextmanager
    def stage(self, name: str, deadline_seconds: float | None = None, **fields):
        previous_deadline = self.deadline
        if deadline_seconds is not None:
            self.deadline = float(deadline_seconds)
        self.mark(f"{name}_start", **fields)
        started = time.time()
        try:
            yield
        finally:
            self.mark(f"{name}_end", seconds=round(time.time() - started, 3), **fields)
            self.deadline = previous_deadline

    def overdue_seconds(self) -> float:
        if self.current is None:
            return 0.0
        return time.time() - self.current_started

    def close(self) -> None:
        with self._lock:
            self._stream.close()


class StageWatchdog(threading.Thread):
    """CPU-side stack dumps for a stage that stopped advancing.

    A two-hour NCCL timeout accommodates a real straggler but also turns a dead
    lock into two hours of silence. This thread keeps the wait diagnosable by
    dumping every thread's stack once the current stage passes its deadline.
    """

    def __init__(self, stage_log: StageLog, dump_path, poll_seconds: float = 20.0,
                 repeat_seconds: float = 600.0):
        super().__init__(daemon=True, name="stage-watchdog")
        self.stage_log = stage_log
        self.dump_path = Path(dump_path)
        self.poll_seconds = float(poll_seconds)
        self.repeat_seconds = float(repeat_seconds)
        self.dumps = 0
        self._last_dump = 0.0
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.wait(self.poll_seconds):
            overdue = self.stage_log.overdue_seconds()
            if overdue < self.stage_log.deadline:
                continue
            if time.time() - self._last_dump < self.repeat_seconds:
                continue
            self._last_dump = time.time()
            self.dumps += 1
            stuck = self.stage_log.current
            with self.dump_path.open("a", encoding="utf-8") as stream:
                stream.write(f"\n=== rank={self.stage_log.rank} stage={stuck} "
                             f"overdue={overdue:.0f}s at {time.strftime('%FT%T')}\n")
                faulthandler.dump_traceback(file=stream, all_threads=True)
            self.stage_log.mark("watchdog_dump", stuck_stage=stuck,
                                overdue_seconds=round(overdue, 1), dumps=self.dumps)

    def stop(self) -> None:
        self._halt.set()


def _diagnostic_group(world_size: int, timeout_seconds: float = 1800.0):
    """CPU rendezvous, independent of learner NCCL and the vLLM default group."""
    if world_size <= 1:
        return None
    # Distributed training needs a CPU rendezvous to distinguish a straggler
    # from a GPU/transport stall. Never silently call a 16-rank run single_rank.
    return dist.new_group(backend="gloo", timeout=timedelta(seconds=timeout_seconds))


def _init_learner_group(device, cfg: SummaryPPOConfig, stage_log: StageLog):
    """Own all training collectives; resident vLLM keeps the default group."""
    global _LEARNER_GROUP
    if _world() <= 1:
        return
    if _LEARNER_GROUP is not None:
        raise RuntimeError("learner process group already exists")
    with stage_log.stage("learner_group_init"):
        _LEARNER_GROUP = dist.new_group(
            backend="nccl" if device.type == "cuda" else "gloo",
            timeout=timedelta(seconds=cfg.learner_collective_seconds))
    stage_log.mark("learner_group_ready", isolated_from_default=True,
                   collective_timeout_seconds=cfg.learner_collective_seconds)


def _learner_communication_probe(device, diag_group, cfg: SummaryPPOConfig,
                                 stage_log: StageLog, boundary: str,
                                 update: int = 0) -> dict:
    """Check CPU arrival, local CUDA completion and actual learner reductions.

    Run before rollouts and after learner scoring. The second probe exercises
    the same three-float64 reduction that map-r1 hung on, plus a gradient-sized
    tensor. Boundary logs survive on OSS even when a CUDA call cannot return.
    This diagnoses transport/device stalls; it does not certify node health.
    """
    if _world() <= 1:
        return {"method": "single_rank"}
    if _LEARNER_GROUP is None or diag_group is None:
        raise RuntimeError("distributed learner probe requires isolated and diagnostic groups")
    fields = {"boundary": boundary, "update": update}
    with stage_log.stage("learner_cpu_arrival", **fields):
        _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
    with stage_log.stage("learner_cuda_quiesce",
                         deadline_seconds=cfg.learner_collective_seconds, **fields):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    # Fast ranks must not start the short NCCL timer while a peer is still
    # draining CUDA work; CPU arrival here distinguishes that case explicitly.
    with stage_log.stage("learner_cuda_arrival", **fields):
        _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
    world, rank = _world(), _rank()
    value = rank + 1
    expected_sum = world * (world + 1) // 2
    expected_square_sum = world * (world + 1) * (2 * world + 1) // 6
    with stage_log.stage("learner_collective_probe",
                         deadline_seconds=cfg.learner_collective_seconds, **fields):
        stats = torch.tensor([value, value * value, 1], dtype=torch.float64, device=device)
        _allreduce(stats)
        expected = torch.tensor([expected_sum, expected_square_sum, world],
                                dtype=torch.float64, device=device)
        if not torch.equal(stats, expected):
            raise RuntimeError(f"learner scalar allreduce mismatch: {stats.tolist()}")
        gradient = torch.full((16384,), float(value), dtype=torch.float32, device=device)
        _allreduce(gradient)
        if not bool(torch.all(gradient == expected_sum)):
            raise RuntimeError("learner gradient-sized allreduce mismatch")
    result = {"method": "isolated_learner_group", "world_size": world,
              "scalar_sum": expected_sum, "gradient_bytes": gradient.numel() * 4}
    stage_log.mark("learner_communication_pass", **fields, **result)
    return result


def _diag_barrier(group, stage_log: StageLog, timeout_seconds: float) -> dict:
    """Name the ranks that never arrived instead of waiting out the NCCL timeout."""
    if group is None:
        return {"method": "single_rank"}
    try:
        dist.monitored_barrier(group=group, timeout=timedelta(seconds=timeout_seconds))
        return {"method": "monitored_barrier"}
    except NotImplementedError as exc:
        stage_log.mark("diag_barrier_fallback", reason=str(exc))
        dist.barrier(group=group)
        return {"method": "barrier"}


def fixed_parity_batch(env_cfg: EnvConfig, cfg: SummaryPPOConfig, seed: int) -> list[tuple]:
    """A deterministic actor batch for the post-reload gate.

    Identical on every rank and across updates, so the served distribution is a
    function of the served weights alone: a no-op reload leaves it untouched, a
    stale prefix cache answers with the previous policy, and a real update moves
    it. Frame counts and summary lengths vary to cover the window the actor
    engine was actually built for.
    """
    rng = np.random.default_rng(seed)
    side = int(env_cfg.obs_size)
    frames = [np.ascontiguousarray(
        rng.integers(0, 256, (side, side, 3), dtype=np.uint8))
        for _ in range(cfg.core_frames)]
    turned = {"result": "turned", "degrees": int(env_cfg.turn_step_deg)}
    moved = {"result": "moved"}
    blocked = {"result": "blocked"}
    actions = ["LEFT", "RIGHT", "FORWARD"]
    short = "goal: reach the red box"
    long_summary = "; ".join(
        f"{section}: " + ", ".join(f"room {i} corridor {i} door {i}" for i in range(10))
        for section in ("goal", "map", "state", "next"))[: cfg.max_summary_chars]
    batch = [
        ([frames[0]], [], [], None, 0),
        (frames, actions, [turned, moved, blocked], None, 0),
        (frames, actions, [turned, moved, blocked], short, 5),
        (frames, list(reversed(actions)), [moved, blocked, turned], long_summary, 37),
        (frames[:2], ["FORWARD"], [moved], short, 11),
    ]
    from .map_memory import protocol_history
    return [protocol_history(row, cfg) for row in batch]


def _fixed_batch_served(actor, batch) -> torch.Tensor:
    """Greedy served log-probs of the three actions on the fixed batch."""
    kwargs = {"validation_request": True} if isinstance(actor, VllmActorSampler) else {}
    served = actor.decide(batch, actor.candidates, temperature=0.0, **kwargs)
    if len(served) != len(batch):
        raise RuntimeError(f"fixed parity batch: {len(served)} served rows for "
                           f"{len(batch)} requests")
    return torch.tensor([row["logprobs"] for row in served], dtype=torch.float32)


def rendered_parity_batch(env_cfg: EnvConfig, cfg: SummaryPPOConfig, seed: int):
    """Fixed diagnostic inputs from the actual renderer, with real actions."""
    from .env import make_env
    env = make_env(env_cfg)
    try:
        frame, info = env.reset(seed=seed)
        frames, feedbacks = [frame.copy()], []
        maps = []
        if cfg.memory_mode == 'egocentric_map':
            from langgraph_agent.egocentric_summary import EgocentricSummary
            from .map_memory import snapshot_packet
            renderer = EgocentricSummary(env, cfg.map_max_pixels)
            maps.append(snapshot_packet(renderer.observe()))
        for action in (0, 1, 2):
            before = np.asarray(info["agent_xy"]).copy()
            frame, _, _, _, info = env.step(action)
            frames.append(frame.copy())
            if cfg.memory_mode == 'egocentric_map':
                maps.append(snapshot_packet(renderer.observe()))
            moved = np.linalg.norm(np.asarray(info["agent_xy"]) - before)
            feedbacks.append({"result": "turned", "degrees": env_cfg.turn_step_deg}
                             if action != 2 else {"result": "moved" if moved > 1e-6 else "blocked"})
        batch = fixed_parity_batch(env_cfg, cfg, seed)
        if cfg.memory_mode == 'egocentric_map':
            return [(frames[:len(row[0])], ['LEFT', 'RIGHT', 'FORWARD'][:len(row[0])-1],
                     feedbacks[:len(row[0])-1], maps[len(row[0])-1], 0) for row in batch]
        return [(frames[:len(row[0])], ["LEFT", "RIGHT", "FORWARD"][:len(row[0])-1],
                 feedbacks[:len(row[0])-1], row[3], row[4]) for row in batch]
    finally:
        env.close()


def _publish_weights(policy, model_path: Path, stage_root: Path, version: int,
                     stage_log: StageLog, keep: int, stage_name: str = "export") -> dict:
    """Node-local, verified, versioned merged export for this rank's engine.

    Superseded versions are pruned before the new one is written so scratch holds
    at most one published directory plus the partial being filled.
    """
    tag = f"v{version:05d}"
    retained = [f"v{v:05d}" for v in range(version, max(-1, version - keep), -1)]
    pruned = prune_merged_staging(stage_root, prefix="v", keep=retained)
    with stage_log.stage(stage_name, update=version, tag=tag):
        report = export_merged_weights_staged(policy, model_path, stage_root, tag)
    report["pruned"] = pruned
    return report


def _change_consistency(served_lp, torch_lp, previous_served, previous_torch,
                        cfg: SummaryPPOConfig) -> dict:
    """Compare the served and torch *changes* across one swap.

    Absolute served/torch log-probs differ by up to ~0.35 nat of pure BF16 kernel
    noise, and that offset itself drifts between updates, so it cannot gate a
    reload. The direction and magnitude of the change can: a stale or partially
    written merge either fails to move or moves the wrong way.
    """
    if previous_served is None or previous_torch is None:
        return {"checked": False}
    d_served = (served_lp - previous_served).flatten().double()
    d_torch = (torch_lp - previous_torch).flatten().double()
    n_served = float(d_served.norm())
    n_torch = float(d_torch.norm())
    ratio = n_served / n_torch if n_torch > 0 else None
    cosine = (float(torch.dot(d_served, d_torch) / (n_served * n_torch))
              if n_served > 0 and n_torch > 0 else None)
    ok = (ratio is not None and cosine is not None
          and cfg.reload_change_ratio_min <= ratio <= cfg.reload_change_ratio_max
          and cosine >= cfg.reload_change_cosine_min)
    return {"checked": True, "served_delta_norm": n_served, "torch_delta_norm": n_torch,
            "norm_ratio": ratio, "cosine": cosine, "pass": bool(ok)}


def sync_actor_weights(policy, actor, model_path: Path, stage_root: Path, version: int,
                       cfg: SummaryPPOConfig, device, fixed_batch, previous_served,
                       stage_log: StageLog, reload_log, logger=print,
                       require_change: bool = False, previous_torch=None,
                       diag_group=None) -> dict:
    """One all-rank weight hand-off: export, hot-swap in place, verify, commit.

    The engine survives and every LoRA target must match its exported tensor
    exactly before publication. Catastrophic probability gaps still fail.
    Cross-backend change cosine is diagnostic; kernel-gap drift can dominate a
    small update even when all served weights are correct.
    """
    local: dict = {"ok": True, "reason": None, "reload": None, "parity": None,
                   "export": None}
    try:
        export_started = time.time()
        export = _publish_weights(policy, model_path, stage_root, version, stage_log,
                                  cfg.keep_merged_versions)
        local["export"] = {"dir": export["dir"], "tag": export["tag"],
                           "shards": export["verification"]["shards"],
                           "tensors": export["verification"]["tensors"],
                           "bytes_on_disk": export["verification"]["bytes_on_disk"],
                           "pruned": export["pruned"],
                           "seconds": round(time.time() - export_started, 3)}
        targets = policy.lora_audit["targets"]
        with stage_log.stage("actor_weights_before", update=version):
            weights_before = verify_served_lora_weights(actor.llm, export["dir"], targets)
        with stage_log.stage("reload", update=version, weights_dir=export["dir"]):
            local["reload"] = actor.reload(export["dir"], version)
        with stage_log.stage("actor_weights_after", update=version):
            weights_after = verify_served_lora_weights(actor.llm, export["dir"], targets)
        local["weights"] = {**weights_after,
                            "served_sha256_before": weights_before["served_sha256"],
                            "content_changed": weights_before["served_sha256"] !=
                                               weights_after["served_sha256"]}
        if not weights_after["pass"]:
            raise RuntimeError("actor served weights differ from export: "
                               f"matched {weights_after['matched']}/{weights_after['targets']}")
        if require_change and not local["weights"]["content_changed"]:
            raise RuntimeError("actor reload was a no-op: exported BF16 target weights "
                               "already equal the previous served weights")
        with stage_log.stage("reload_parity", update=version):
            served_lp = _fixed_batch_served(actor, fixed_batch)
            with torch.no_grad():
                torch_lp = policy.forward_histories(fixed_batch).log_probs().cpu().float()
            if served_lp.shape != torch_lp.shape or not (
                    torch.isfinite(served_lp).all() and torch.isfinite(torch_lp).all()):
                raise RuntimeError("non-finite or malformed serving/HF parity scores")
            delta = (served_lp - torch_lp).abs()
            p99 = float(torch.quantile(delta.flatten(), 0.99))
            peak = float(delta.max())
            prob_dev = float((served_lp.exp() - torch_lp.exp()).abs().max())
            shift = (float((served_lp - previous_served).abs().max())
                     if previous_served is not None else None)
            change = _change_consistency(served_lp, torch_lp, previous_served,
                                         previous_torch, cfg)
            local["parity"] = {
                "logp_p99": p99, "logp_max": peak, "prob_max": prob_dev,
                "served_logp_shift": shift,
                "change": change,
                "change_gate": "diagnostic_only_exact_weights_required",
                # Calibration only: the tight spec is below the cross-backend
                # BF16 floor, so it is reported here and never gates a reload.
                "spec_pass": bool(p99 <= cfg.reload_logp_p99
                                  and peak <= cfg.reload_logp_max),
                "served_logprobs": served_lp.tolist(),
                "torch_logprobs": torch_lp.tolist()}
        parity = local["parity"]
        if prob_dev > cfg.ratio_prob_tol:
            local["ok"] = False
            local["reason"] = (f"served/torch parity after reload: p99={parity['logp_p99']:.4f} "
                               f"prob_max={prob_dev:.4f} (limit {cfg.ratio_prob_tol}) "
                               f"max={peak:.4f} (diagnostic only)")
    except Exception as exc:  # noqa: BLE001 - one verdict per rank, then all ranks decide
        local["ok"] = False
        local["reason"] = f"{type(exc).__name__}: {exc}"
    verdict = torch.tensor([1.0 if local["ok"] else 0.0], dtype=torch.float64,
                           device=device)
    if diag_group is not None:
        with stage_log.stage("actor_reload_verdict_arrival", update=version):
            _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
    _allreduce(verdict)
    passed = int(verdict.item()) == _world()
    stage_log.mark("reload_parity_pass" if passed else "reload_parity_fail",
                   update=version, rank_ok=local["ok"], reason=local["reason"],
                   parity=local["parity"], memory=cuda_memory_state())
    reload_log.write(json.dumps({"update": version, "rank": _rank(),
                                 "passed": passed, **local}, default=str) + "\n")
    reload_log.flush()
    if not passed:
        if hasattr(actor, "reject_reload"):
            actor.reject_reload(local["reason"] or "another rank failed verification")
        raise RuntimeError(f"weight sync to policy v{version} failed: {local['reason']}")
    if hasattr(actor, "commit_reload"):
        actor.commit_reload(version)
    logger(f"[summary_ppo] policy v{version} live on all {_world()} rank(s); "
           f"exact_weights={local['weights']['matched']}/{local['weights']['targets']} "
           f"content_changed={local['weights']['content_changed']} "
           f"parity p99={local['parity']['logp_p99']:.4f} "
           f"max={local['parity']['logp_max']:.4f} "
           f"shift={local['parity']['served_logp_shift']} "
           f"spec_pass={local['parity']['spec_pass']}")
    return local


def _reload_memory_summary(reloads: list[dict]) -> dict:
    """Drift and slope of allocated memory across hot swaps: the leak verdict.

    ``allocated`` counts live tensors, so a growing series is a real leak; a
    prefill peak is not, which is why the slope is fitted rather than differenced.
    """
    points = [(int(r["policy_version"]), r["memory_after"]["allocated_gib"])
              for r in reloads
              if (r.get("memory_after") or {}).get("allocated_gib") is not None]
    if len(points) < 2:
        return {"reload_rows": len(points)}
    x = np.array([p[0] for p in points], dtype=np.float64)
    y = np.array([p[1] for p in points], dtype=np.float64)
    slope = float(np.polyfit(x, y, 1)[0]) if float(x.max() - x.min()) > 0 else 0.0
    return {"reload_rows": len(points),
            "allocated_first_gib": float(y[0]), "allocated_last_gib": float(y[-1]),
            "allocated_drift_gib": round(float(y[-1] - y[0]), 4),
            "allocated_slope_gib_per_reload": round(slope, 5),
            "allocated_min_gib": float(y.min()), "allocated_max_gib": float(y.max()),
            "max_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)
            if torch.cuda.is_available() else None}


def _reload_spec_pass_all(path, logger=print) -> bool | None:
    """Whether every logged reload met the tight spec gate; ``None`` when untested.

    These rows are diagnostics, so an unparseable line is reported and skipped:
    a truncated row must not discard a training run that already finished.
    """
    checked = []
    malformed = []
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            malformed.append((number, str(exc), line[:160]))
            continue
        if row.get("parity"):
            checked.append(row["parity"])
    for number, error, head in malformed:
        logger(f"[summary_ppo] reloads.jsonl line {number} unparseable ({error}); "
               f"head={head!r}")
    if not checked:
        return None
    return all(bool(parity["spec_pass"]) for parity in checked)


def _build_actor_sampler(policy, builder: JsonLinePromptBuilder, model_path: Path,
                         merged_dir: Path, cfg: SummaryPPOConfig, dtype: str,
                         logger=print, require_reload: bool = False) -> VllmActorSampler:
    export_merged_weights(policy, model_path, merged_dir)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger(f"[summary_ppo] actor engine init: {_cuda_free_gib()}")
    sampler = VllmActorSampler(
        merged_dir, builder, gpu_memory_utilization=cfg.actor_gpu_mem,
        max_model_len=cfg.max_model_len,
        max_images=cfg.core_frames + int(cfg.memory_mode == 'egocentric_map'),
        max_num_seqs=cfg.vllm_max_num_seqs, dtype=dtype, logger=logger,
        kv_cache_memory_bytes=int(cfg.actor_kv_gib * 2**30),
        enable_prefix_caching=cfg.enable_actor_prefix_caching)
    if require_reload:
        # The whole lifecycle fix rests on this entry point: if the deployed build
        # cannot hot-swap weights, fail here instead of leaking an engine per update.
        sampler.require_reload_support()
    sampler.candidates = sampler.action_candidates()
    ids = [sampler.candidates[name]["token_id"] for name in ACTION_WORDS]
    if ids != policy.action_ids.tolist():
        raise RuntimeError("vLLM action candidates differ from the torch action tokens")
    return sampler


def _writer_processor(path: Path, memory_mode: str = 'frozen_summary'):
    """Processor of the frozen summariser checkpoint (its own tokenizer)."""
    if memory_mode != 'frozen_summary':
        return None
    import transformers
    try:
        return transformers.AutoProcessor.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False)
    except Exception:  # noqa: BLE001 - text-only checkpoints have no processor
        return transformers.AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False)


def _build_writer(model_path: Path, processor, env_cfg: EnvConfig,
                  cfg: SummaryPPOConfig, dtype: str,
                  logger=print, trainable: bool | None = None) -> FrozenSummaryWriter:
    """Writer engine + protocol wrapper.

    ``trainable=None`` follows ``cfg.train_writer``; evaluation and the lifecycle
    probe pass ``False`` explicitly so they keep the deterministic greedy writer
    even when the checkpoint they load carries a trained writer LoRA.
    """
    trainable = cfg.train_writer if trainable is None else bool(trainable)
    sampler = None
    if cfg.memory_mode == "frozen_summary":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger(f"[summary_ppo] writer engine init: {_cuda_free_gib()}")
        if trainable:
            from .serving import TrainableVllmSummarySampler
            sampler = TrainableVllmSummarySampler(
                model_path, processor, max_new_tokens=cfg.writer_max_new_tokens,
                gpu_memory_utilization=cfg.writer_gpu_mem,
                max_model_len=cfg.max_model_len,
                max_images=cfg.writer_transitions + 1,
                max_num_seqs=cfg.vllm_max_num_seqs, dtype=dtype, logger=logger,
                kv_cache_memory_bytes=int(cfg.writer_kv_gib * 2**30),
                enable_prefix_caching=cfg.enable_writer_prefix_caching)
            sampler.require_reload_support()
        else:
            sampler = VllmSummarySampler(
                model_path, processor, max_new_tokens=cfg.writer_max_new_tokens,
                gpu_memory_utilization=cfg.writer_gpu_mem,
                max_model_len=cfg.max_model_len,
                max_images=cfg.writer_transitions + 1,
                max_num_seqs=cfg.vllm_max_num_seqs, dtype=dtype,
                kv_cache_memory_bytes=int(cfg.writer_kv_gib * 2**30))
    if trainable:
        return TrainableSummaryWriter(
            sampler, temperature=cfg.writer_temperature,
            memory_mode=cfg.memory_mode, core_frames=cfg.core_frames,
            writer_transitions=cfg.writer_transitions, step_budget=cfg.episode_cap,
            semantics=env_semantics(env_cfg))
    return FrozenSummaryWriter(
        sampler, memory_mode=cfg.memory_mode, core_frames=cfg.core_frames,
        writer_transitions=cfg.writer_transitions, step_budget=cfg.episode_cap,
        semantics=env_semantics(env_cfg))


def _perturb_trainable(policy, seed: int, scale: float) -> float:
    """A known non-zero LoRA/value update, for the A/B/A weight-swap check.

    Deterministic given ``seed``, so a served change is attributable to the swap
    and not to sampling; the L2 norm is returned so the applied step is recorded.
    """
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    with torch.no_grad():
        for param in policy.trainable_parameters():
            noise = torch.randn(tuple(param.shape), generator=generator)
            param.add_(noise.to(device=param.device, dtype=param.dtype) * scale)
            total += float(noise.pow(2).sum())
    return abs(scale) * math.sqrt(total)


def _fixed_writer_request(env_cfg: EnvConfig, cfg: SummaryPPOConfig):
    """One deterministic writer request, to be replayed across actor reloads."""
    rng = np.random.default_rng(cfg.seed * 31 + 7)
    side = int(env_cfg.obs_size)
    frames = [Frame(index=i, image=np.ascontiguousarray(
        rng.integers(0, 256, (side, side, 3), dtype=np.uint8)), sha1="")
        for i in range(cfg.writer_transitions + 1)]
    feedback = {"result": "turned", "degrees": int(env_cfg.turn_step_deg)}
    writer_cfg = SummaryConfig(max_chars=cfg.max_summary_chars,
                               section_chars=cfg.section_chars,
                               max_new_tokens=cfg.writer_max_new_tokens)
    return build_summary_messages(
        "", frames, ["LEFT"] * cfg.writer_transitions, 0, cfg.writer_transitions,
        writer_cfg, DEFAULT_TARGET, cfg.episode_cap,
        feedbacks=[feedback] * cfg.writer_transitions,
        semantics=env_semantics(env_cfg))


def _peak_gib(device) -> float:
    """Peak allocated since the last call, then start a fresh peak window."""
    peak = float(torch.cuda.max_memory_allocated(device) / 2**30)
    torch.cuda.reset_peak_memory_stats(device)
    return round(peak, 3)


def run_engine_lifecycle(model_path: str, writer_model_path: str | None, out_dir: str,
                         cfg: SummaryPPOConfig, env_cfg: EnvConfig,
                         cycles: int = 24, perturbation: float = 0.005,
                         writer_check: bool = True, logger=print) -> dict:
    """Single-card acceptance test for the resident-engine weight lifecycle.

    A/B/A on one fixed batch: score the deployed weights (A), push a known
    non-zero perturbation through the production export + hot-swap path (B),
    then restore A and require the served distribution to come back. Repeating B
    ``cycles`` times under an unchanged workload yields the allocated-memory
    curve that decides whether the leak is gone. The writer engine is built here
    too, because the previous failure mode was an actor-side cleanup perturbing
    the frozen summariser next to it.
    """
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("run the lifecycle check as one plain process, not torchrun")
    if cycles < 2:
        raise ValueError("the leak curve needs at least 2 reload cycles")
    cfg.validate(1)
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    if device.type != "cuda":
        raise RuntimeError("the lifecycle check requires a CUDA device")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    stage_log = StageLog(out / "stages.jsonl", 0, cfg.stage_deadline_seconds)
    stage_log.mark("lifecycle_init", cycles=cycles, perturbation=perturbation,
                   model_path=model_path, writer_model_path=writer_model_path,
                   memory=cuda_memory_state())
    env_cfg = replace(env_cfg, episode_cap=cfg.episode_cap)
    dtype = "bfloat16"
    model = Path(model_path)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    # No gradient checkpointing: nothing here takes a backward pass, and the
    # checkpointed forward would slow every parity check down.
    policy, model_info = build_ppo_policy(ModelConfig(
        model_path=model_path, device=str(device), dtype=dtype,
        gradient_checkpointing=False), env_cfg)
    builder = JsonLinePromptBuilder(policy.processor, semantics=env_semantics(env_cfg))
    policy.builder = builder
    for module in policy.model.modules():
        if isinstance(module, LoRALinear):
            module.forward_mode = cfg.actor_lora_forward
    pristine = [param.detach().clone() for param in policy.trainable_parameters()]
    merged_dir = _local_merged_dir(out, "lifecycle_actor")
    stage_root = _local_merged_dir(out, "lifecycle_versions")
    with stage_log.stage("actor_engine_init"):
        actor = _build_actor_sampler(policy, builder, model, merged_dir, cfg, dtype,
                                     logger=logger, require_reload=True)
    fingerprint = actor.fingerprint()
    (out / "engine_fingerprint.json").write_text(
        json.dumps(fingerprint, indent=2, default=str))
    stage_log.mark("actor_engine_ready", fingerprint=fingerprint,
                   memory=cuda_memory_state(), init_peak_gib=_peak_gib(device))

    writer = None
    writer_hash_before = writer_hash_after = None
    writer_baseline = None
    writer_checks: list[dict] = []
    if writer_check and cfg.memory_mode == "frozen_summary" and writer_model_path:
        writer_hash_before = _writer_file_hash(Path(writer_model_path))
        with stage_log.stage("writer_engine_init"):
            writer = _build_writer(Path(writer_model_path),
                                   _writer_processor(writer_model_path, cfg.memory_mode),
                                   env_cfg, cfg, dtype, logger=logger, trainable=False)
        request = _fixed_writer_request(env_cfg, cfg)
        with stage_log.stage("writer_baseline"):
            writer_baseline = writer.sampler.generate([request])[0]
        stage_log.mark("writer_engine_ready", writer_sha256=writer_hash_before,
                       writer_engine_identity=id(writer.sampler.llm),
                       memory=cuda_memory_state())

    batch = rendered_parity_batch(env_cfg, cfg, cfg.seed * 7919 + 13)

    def torch_score() -> torch.Tensor:
        with torch.no_grad():
            return policy.forward_histories(batch).log_probs().cpu().float()

    served_a = _fixed_batch_served(actor, batch)
    torch_a = torch_score()
    baseline_dev = float((served_a - torch_a).abs().max())
    stage_log.mark("baseline_A", served_logprobs=served_a.tolist(),
                   torch_logprobs=torch_a.tolist(), dev_max=baseline_dev,
                   memory=cuda_memory_state())
    baseline_p99 = float(torch.quantile((served_a - torch_a).abs().flatten(), .99))
    if baseline_dev > cfg.ratio_logp_tol:
        raise RuntimeError(f"initial policy parity failed: max={baseline_dev:.4f}, "
                           f"p99={baseline_p99:.4f}; run diagnose before training")

    reload_stream = (out / "reload_log.jsonl").open("a", encoding="utf-8")
    served_prev = served_a
    rows: list[dict] = []
    shifts: list[float] = []
    try:
        perturbation_policy = SimpleNamespace(trainable_parameters=lambda: [
            module.lora_B for module in policy.model.modules()
            if isinstance(module, LoRALinear)])
        norm = _perturb_trainable(perturbation_policy, cfg.seed + 1, perturbation)
        perturbed = [param.detach().clone() for param in policy.trainable_parameters()]
        probe_at = {1, max(1, cycles // 2), cycles}
        for cycle in range(1, cycles + 1):
            with torch.no_grad():
                for param, saved in zip(policy.trainable_parameters(),
                                        perturbed if cycle % 2 else pristine):
                    param.copy_(saved)
            started = time.time()
            with stage_log.stage("lifecycle_cycle", cycle=cycle):
                report = sync_actor_weights(policy, actor, model, stage_root, cycle,
                                            cfg, device, batch, served_prev,
                                            stage_log, reload_stream, logger=logger,
                                            require_change=True)
            parity = report["parity"]
            served_prev = torch.tensor(parity["served_logprobs"], dtype=torch.float32)
            shifts.append(float(parity["served_logp_shift"]))
            row = {"cycle": cycle, "perturbation_l2": round(norm, 6),
                   "seconds": round(time.time() - started, 3),
                   "logp_p99": parity["logp_p99"], "logp_max": parity["logp_max"],
                   "prob_max": parity["prob_max"],
                   "served_logp_shift": parity["served_logp_shift"],
                   "spec_pass": parity["spec_pass"],
                   "reload_allocated_delta_gib": report["reload"]["allocated_delta_gib"],
                   "memory_after": report["reload"]["memory_after"]}
            if writer is not None and cycle in probe_at:
                request = _fixed_writer_request(env_cfg, cfg)
                with stage_log.stage("writer_probe", cycle=cycle):
                    text = writer.sampler.generate([request])[0]
                writer_checks.append({"cycle": cycle,
                                      "identical_to_baseline": text == writer_baseline,
                                      "writer_engine_identity": id(writer.sampler.llm),
                                      "text_sha256": _text_hash(text)})
                row["writer_identical"] = text == writer_baseline
            rows.append(row)
            logger(f"[lifecycle] cycle {cycle}/{cycles} "
                   f"parity_max={parity['logp_max']:.4f} "
                   f"shift={parity['served_logp_shift']:.4f} "
                   f"reload_delta={row['reload_allocated_delta_gib']} GiB "
                   f"{row['seconds']}s")

        with torch.no_grad():
            for param, saved in zip(policy.trainable_parameters(), pristine):
                param.copy_(saved)
        restore = sync_actor_weights(policy, actor, model, stage_root, 0, cfg, device,
                                     batch, served_prev, stage_log, reload_stream,
                                     logger=logger)
        served_a2 = torch.tensor(restore["parity"]["served_logprobs"],
                                 dtype=torch.float32)
        restoration_dev = float((served_a2 - served_a).abs().max())
        if writer is not None:
            writer_hash_after = (_writer_file_hash(Path(writer_model_path))
                                 if cfg.memory_mode == 'frozen_summary' else None)
            request = _fixed_writer_request(env_cfg, cfg)
            with stage_log.stage("writer_probe", cycle="restored"):
                final_text = writer.sampler.generate([request])[0]
            writer_checks.append({"cycle": "restored",
                                  "identical_to_baseline": final_text == writer_baseline,
                                  "writer_engine_identity": id(writer.sampler.llm),
                                  "text_sha256": _text_hash(final_text)})
        memory = _reload_memory_summary(actor.reloads)
        drift = memory.get("allocated_drift_gib")
        slope = memory.get("allocated_slope_gib_per_reload")
        leak_gate = (drift is not None and slope is not None
                     and abs(drift) <= RELOAD_DRIFT_LIMIT_GIB
                     and abs(slope) <= RELOAD_SLOPE_LIMIT_GIB)
        failures = []
        if restoration_dev > 1e-3:
            failures.append(f"A/B/A restoration moved the served distribution by "
                            f"{restoration_dev:.5f} (limit 1e-3)")
        if shifts and min(shifts) < 1e-4:
            failures.append(f"served shift too small to prove a real swap: "
                            f"min={min(shifts):.3e}")
        if writer is not None and not all(check["identical_to_baseline"]
                                          for check in writer_checks):
            failures.append("the frozen writer's greedy output changed across actor reloads")
        if writer_hash_before is not None and writer_hash_after != writer_hash_before:
            failures.append("writer source files changed during the lifecycle check")
        if not leak_gate:
            failures.append(f"memory gate not met: drift={drift} GiB slope={slope} GiB/reload")
        # The tight p99/max spec is what this run calibrates, so it is reported
        # rather than raised: the hard gate above is served-vs-torch parity.
        spec_p99 = [row["logp_p99"] for row in rows]
        spec_max = [row["logp_max"] for row in rows]
        report = {
            "status": "lifecycle_pass" if not failures else "lifecycle_fail",
            "train_ready": not failures,
            "failures": failures,
            "cycles": cycles, "perturbation_scale": perturbation,
            "model_path": str(model.resolve()), "model_info": model_info,
            "writer_model_path": (str(Path(writer_model_path).resolve())
                                  if writer_model_path else None),
            "fingerprint": fingerprint,
            "fixed_batch_rows": len(batch),
            "absent_action_probes": actor.absent_action_probes,
            "baseline": {"served_logprobs": served_a.tolist(),
                         "torch_logprobs": torch_a.tolist(),
                         "dev_max": round(baseline_dev, 6),
                         "limit": cfg.ratio_logp_tol},
            "cycles_log": rows,
            "served_logp_shift_min": min(shifts) if shifts else None,
            "spec_calibration": {"spec_pass_all": all(row["spec_pass"] for row in rows),
                                 "logp_p99_worst": max(spec_p99) if spec_p99 else None,
                                 "logp_max_worst": max(spec_max) if spec_max else None,
                                 "limits": {"p99": cfg.reload_logp_p99,
                                            "max": cfg.reload_logp_max}},
            "restoration": {"served_logprobs": served_a2.tolist(),
                            "dev_max": round(restoration_dev, 6), "limit": 1e-3,
                            "parity": restore["parity"]},
            "writer": {"checked": writer is not None,
                       "sha256_before": writer_hash_before,
                       "sha256_after": writer_hash_after,
                       "baseline_text_sha256": (_text_hash(writer_baseline)
                                                if writer_baseline is not None else None),
                       "checks": writer_checks},
            "memory": {**memory,
                       "drift_limit_gib": RELOAD_DRIFT_LIMIT_GIB,
                       "slope_limit_gib": RELOAD_SLOPE_LIMIT_GIB,
                       "leak_gate_pass": bool(leak_gate),
                       "peak_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
                       "final": cuda_memory_state()},
        }
        stage_log.mark("lifecycle_done", status=report["status"], failures=failures,
                       memory=report["memory"]["final"])
        (out / "lifecycle.json").write_text(json.dumps(report, indent=2, default=str))
        logger(f"[lifecycle] {report['status']}: {len(rows)} reload cycles, "
               f"drift={drift} GiB, slope={slope} GiB/reload, "
               f"restoration_dev={restoration_dev:.5f}, "
               f"spec={report['spec_calibration']}, failures={failures}")
        return report
    finally:
        reload_stream.close()
        stage_log.mark("lifecycle_exit", memory=cuda_memory_state())
        if writer is not None and writer.sampler is not None:
            writer.sampler.close()
        actor.close()
        del policy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        stage_log.close()


def train_summary_ppo(model_path: str, writer_model_path: str, out_dir: str,
                      cfg: SummaryPPOConfig,
                      env_cfg: EnvConfig | None = None, data_cfg: DataConfig | None = None,
                      exclude_manifest: str | None = None, total_episodes: int | None = None,
                      logger=print):
    global _LEARNER_GROUP
    world_size, local_rank, device = _distributed_setup()
    if device.type != "cuda":
        raise RuntimeError("the vLLM rollout requires a CUDA device")
    cfg = replace(cfg, total_global_episodes=(cfg.total_global_episodes
                                             if total_episodes is None else total_episodes))
    cfg.validate(world_size)
    if world_size < 1 or world_size & (world_size - 1):
        raise ValueError("run a power-of-two number of synchronized ranks")
    rank = _rank()
    out = Path(out_dir).expanduser().resolve()
    rank_dir = out / f"rank-{rank:02d}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    stage_log = StageLog(rank_dir / "stages.jsonl", rank, cfg.stage_deadline_seconds)
    watchdog = StageWatchdog(stage_log, rank_dir / "watchdog.log")
    watchdog.start()
    try:
        with stage_log.stage("diagnostic_group_init"):
            diag_group = _diagnostic_group(world_size, cfg.diag_barrier_seconds)
        _init_learner_group(device, cfg, stage_log)
        _learner_communication_probe(device, diag_group, cfg, stage_log, "before_models")
    except Exception as exc:
        (rank_dir / "failure.json").write_text(json.dumps({
            "rank": rank, "stage": "learner_initialization",
            "error": f"{type(exc).__name__}: {exc}", "train_ready": False}, indent=2))
        watchdog.stop()
        stage_log.close()
        if dist.is_initialized():
            if _LEARNER_GROUP is not None:
                dist.destroy_process_group(_LEARNER_GROUP)
                _LEARNER_GROUP = None
            dist.destroy_process_group()
        raise
    stage_log.mark("train_init", world_size=world_size, rank=rank,
                   total_global_steps=cfg.total_global_steps,
                   total_global_episodes=cfg.total_global_episodes,
                   n_envs_per_rank=cfg.n_envs_per_rank,
                   rollout_steps=cfg.rollout_steps, memory=cuda_memory_state())
    env_cfg = replace(env_cfg or EnvConfig(), episode_cap=cfg.episode_cap)
    data_cfg = data_cfg or DataConfig()
    dtype = "bfloat16"
    pairs = make_pair_pool(env_cfg, data_cfg, load_exclusion_pairs(exclude_manifest))
    # Identical initialization on all ranks; rank-specific RNG begins only after
    # model construction and explicit synchronization.
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model_cfg = ModelConfig(model_path=model_path, device=str(device),
                            dtype=dtype, gradient_checkpointing=True)
    policy, model_info = build_ppo_policy(model_cfg, env_cfg)
    builder = JsonLinePromptBuilder(policy.processor,
                                    semantics=env_semantics(env_cfg))
    policy.builder = builder
    for module in policy.model.modules():
        if isinstance(module, LoRALinear):
            module.forward_mode = cfg.actor_lora_forward
    if not cfg.train_actor:
        freeze_actor_policy(policy)
    _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
    _sync_trainable(policy)
    if hasattr(policy.model, "gradient_checkpointing_enable"):
        try:
            policy.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            policy.model.gradient_checkpointing_enable()
    blank = np.zeros((env_cfg.obs_size, env_cfg.obs_size, 3), np.uint8)
    prompt = builder.template(([blank], [], [], None, 0), with_prefill=False)
    from .vlm_backend import resolve_action_candidates
    specs = resolve_action_candidates(builder.tokenizer, prompt, ACTION_WORDS,
                                      builder.prefill)
    candidate_ids = [specs[name]["token_id"] for name in ACTION_WORDS]
    if candidate_ids != policy.action_ids.tolist():
        policy.action_ids.copy_(torch.tensor(candidate_ids,
                                             device=policy.action_ids.device))
    if rank == 0:
        writer_hash = (_writer_file_hash(Path(writer_model_path))
                       if cfg.memory_mode == 'frozen_summary' else None)
    else:
        writer_hash = None
    if world_size > 1:
        payload = [writer_hash]
        _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
        dist.broadcast_object_list(payload, src=0, **_learner_group_kwargs())
        writer_hash = payload[0]
    base_ppo = PpoConfig(k=cfg.core_frames, lr_lora=cfg.lr_lora,
                         lr_value=cfg.lr_value, gamma=cfg.gamma, lam=cfg.lam,
                         clip=cfg.clip, epochs=cfg.ppo_epochs,
                         value_coef=cfg.value_coef, entropy_coef=cfg.entropy_coef,
                         target_kl=cfg.target_kl, n_envs=cfg.n_envs_per_rank,
                         rollout_steps=cfg.rollout_steps,
                         minibatch=cfg.local_minibatch,
                         microbatch=cfg.microbatch,
                         max_grad_norm=cfg.max_grad_norm, temperature=cfg.temperature,
                         episode_cap=cfg.episode_cap, total_steps=cfg.total_global_steps)
    from .env import make_env
    envs = [make_env(env_cfg) for _ in range(cfg.n_envs_per_rank)]
    global_slots = world_size * cfg.n_envs_per_rank
    runners = []
    for index, env in enumerate(envs):
        task_id = rank * cfg.n_envs_per_rank + index
        runner = MemoryRunner(env, env_cfg, base_ppo,
                              np.random.default_rng(cfg.seed + rank * 10007 + index),
                              pairs, seed=cfg.seed * 100000 + task_id,
                              worker=rank * cfg.n_envs_per_rank + index,
                              memory_cfg=cfg, task_id=task_id)
        spec = episode_spec(task_id, pairs, cfg.seed, env_cfg)
        valid = False
        for _ in range(len(pairs)):
            try:
                runner.start(spec)
                valid = True
                break
            except ValueError as exc:
                if "placement rejected" not in str(exc):
                    raise
                task_id += global_slots
                spec = episode_spec(task_id, pairs, cfg.seed, env_cfg)
        if not valid:
            raise RuntimeError("could not initialize a valid episode from the training pool")
        runner.next_task_id = task_id
        runners.append(runner)
    merged_dir = _local_merged_dir(rank_dir, "merged_actor")
    stage_root = _local_merged_dir(rank_dir, "merged_versions")
    with stage_log.stage("actor_engine_init"):
        actor = _build_actor_sampler(policy, builder, Path(model_path), merged_dir,
                                     cfg, dtype, logger=logger, require_reload=True)
    fingerprint = actor.fingerprint()
    (rank_dir / "engine_fingerprint.json").write_text(
        json.dumps(fingerprint, indent=2, default=str))
    stage_log.mark("actor_engine_ready", fingerprint=fingerprint,
                   memory=cuda_memory_state())
    with stage_log.stage("writer_engine_init"):
        writer = _build_writer(Path(writer_model_path),
                               _writer_processor(writer_model_path, cfg.memory_mode),
                               env_cfg, cfg, dtype, logger=logger,
                               trainable=cfg.train_writer)
    stage_log.mark("writer_engine_ready", writer_sha256=writer_hash,
                   writer_trainable=cfg.train_writer,
                   writer_engine_identity=(id(writer.sampler.llm)
                                           if writer.sampler is not None else None),
                   memory=cuda_memory_state())
    writer_policy = None
    writer_optimizer = None
    writer_info = None
    writer_fixed = None
    writer_previous = None
    writer_stage_root = _local_merged_dir(rank_dir, "merged_writer_versions")
    if cfg.train_writer:
        from .writer_ppo import build_writer_policy, writer_parity_baseline
        with stage_log.stage("writer_policy_init"):
            writer_policy, writer_info = build_writer_policy(ModelConfig(
                model_path=str(writer_model_path), device=str(device), dtype=dtype,
                gradient_checkpointing=cfg.writer_gradient_checkpointing,
                lora=LoraConfig(rank=cfg.writer_lora_rank, alpha=cfg.writer_lora_alpha,
                                dropout=cfg.writer_lora_dropout)), device)
        _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
        _sync_trainable(writer_policy)
        stage_log.mark("writer_policy_ready", **writer_info,
                       writer_trainable_parameters=sum(
                           p.numel() for p in writer_policy.trainable_parameters()),
                       memory=cuda_memory_state())
        with stage_log.stage("writer_parity_baseline"):
            writer_fixed = writer_parity_baseline(writer.sampler, writer_policy,
                                                  env_cfg, cfg)
        writer_previous = writer_fixed
        stage_log.mark("writer_parity_baseline", policy_version=0,
                       tokens=len(writer_fixed["token_ids"]),
                       prompt_tokens=writer_fixed["prompt_tokens"],
                       served_logprobs=writer_fixed["served_logprobs"].tolist(),
                       torch_logprobs=writer_fixed["torch_logprobs"].tolist())
    # One fixed batch, identical on every rank and across updates: the only thing
    # that may change its served distribution is the weight version.
    fixed_batch = rendered_parity_batch(env_cfg, cfg, cfg.seed * 7919 + 13)
    previous_served = _fixed_batch_served(actor, fixed_batch)
    with torch.no_grad():
        previous_torch = policy.forward_histories(fixed_batch).log_probs().cpu().float()
    stage_log.mark("fixed_parity_baseline", policy_version=0,
                   served_logprobs=previous_served.tolist(),
                   torch_logprobs=previous_torch.tolist())
    actor_groups = []
    if cfg.train_actor:
        actor_groups.append({"params": policy.lora_parameters(), "lr": cfg.lr_lora})
    actor_groups.append({"params": policy.value_parameters(), "lr": cfg.lr_value})
    optimizer = torch.optim.AdamW(actor_groups)
    if cfg.train_writer:
        writer_optimizer = torch.optim.AdamW(
            [{"params": writer_policy.lora_parameters(), "lr": cfg.writer_lr}])
    rng = np.random.default_rng(cfg.seed + 4001 + rank)
    torch_gen = torch.Generator(device=device).manual_seed(cfg.seed + rank * 12011)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        from .map_memory import memory_contract
        (out / "config.json").write_text(json.dumps({
            "summary_ppo": asdict(cfg), "env": asdict(env_cfg),
            "environment_contract": environment_contract(env_cfg),
            "memory_contract": memory_contract(cfg),
            "rollout_framework": "langgraph_agent.ppo_rollout.PPORolloutGraph",
            "data": asdict(data_cfg), "world_size": world_size,
            "model_path": str(Path(model_path).resolve()),
            "writer_model_path": str(Path(writer_model_path).resolve()),
            "model_info": model_info, "action_candidates": specs,
            "actor_action_candidates": actor.candidates,
            "writer_checkpoint_sha256": writer_hash,
            "pair_pool_sha256": hashlib.sha256(
                json.dumps(pairs, sort_keys=True).encode()).hexdigest(),
            "training_pairs": len(pairs), "exclude_manifest": exclude_manifest,
            "actor_backend": "vLLM json_line actor window; one action token after "
                             "ACTOR_JSON_PREFILL, logprobs over the three candidates",
            "actor_policy_trainable": cfg.train_actor,
            "writer_policy_trainable": cfg.train_writer,
            "actor_trainable_parameters": sum(
                p.numel() for p in policy.trainable_parameters()),
            "writer_trainable_parameters": (
                sum(p.numel() for p in writer_policy.trainable_parameters())
                if writer_policy is not None else 0),
            "writer_info": writer_info,
            "writer_backend": (
                ("vLLM four-line rewrite at T=%.1f on a LoRA-trained checkpoint"
                 % cfg.writer_temperature) if cfg.train_writer else
                ("vLLM greedy four-line rewrite on the frozen checkpoint"
                 if cfg.memory_mode == 'frozen_summary' else 'disabled')),
            "writer_weight_sync": (
                "one resident writer engine per rank; merged writer LoRA shards are "
                "hot-swapped after every writer update and gated on a fixed greedy "
                "continuation re-scored in torch" if cfg.train_writer else "none"),
            "writer_credit_rule": (
                "mean normalized actor advantage of the transitions that consumed the "
                "committed summary, matched by (episode, task_id, cursor)"
                if cfg.train_writer else "none"),
            "weight_sync": ("one resident actor engine per rank; merged LoRA shards are "
                            "exported to a verified node-local version dir and hot-swapped "
                            "through collective_rpc('reload_weights') after every update"
                            if cfg.train_actor else
                            "actor policy frozen (LoRA disabled, B=0); only its value head "
                            "trains, so the actor engine is never reloaded"),
            "weight_sync_gate": {
                "rule": "every rank must pass before policy_version is committed",
                "ratio_logp_tol": cfg.ratio_logp_tol,
                "ratio_prob_tol": cfg.ratio_prob_tol,
                "spec_logp_p99": cfg.reload_logp_p99,
                "spec_logp_max": cfg.reload_logp_max,
                "no_op_detector": "a fixed greedy batch whose served logprobs do not move",
                "fixed_batch_rows": len(fixed_batch)},
            "writer_weight_sync_gate": {
                "rule": "every rank must pass before writer policy_version is committed",
                "ratio_logp_tol": cfg.ratio_logp_tol,
                "ratio_prob_tol": cfg.ratio_prob_tol,
                "spec_logp_p99": cfg.reload_logp_p99,
                "spec_logp_max": cfg.reload_logp_max,
                "probe": "one fixed writer request re-generated greedily after each swap",
                "change_consistency": "only when the greedy token ids are unchanged",
            } if cfg.train_writer else None,
            "actor_engine_prefix_caching": cfg.enable_actor_prefix_caching,
            "actor_engine_fingerprint": fingerprint,
            "gradient_sync": "explicit NCCL all_reduce on an isolated learner group",
            "learner_collective_timeout_seconds": cfg.learner_collective_seconds,
        }, indent=2, default=str))
        (out / "manifest.json").write_text(json.dumps({
            "layout_sha256": MazeGeometry(env_cfg).layout_sha256,
            "pair_pool": [[list(a), list(b)] for a, b in pairs],
            "train_seed": cfg.seed, "world_size": world_size,
            "global_task_id_rule": "rank*n_envs + slot; next += world_size*n_envs",
            "writer_checkpoint_sha256": writer_hash,
            "actor_candidate_tokens": specs,
        }, indent=2))
    if world_size > 1:
        _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
    history_path = rank_dir / "ppo_history.jsonl"
    episode_path = rank_dir / "episodes.jsonl"
    # High-volume per-step evidence lives on node-local disk; see _upload_artifacts.
    artifact_dir = _local_merged_dir(rank_dir, "artifacts")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    summary_path = artifact_dir / "summaries.jsonl"
    rollout_path = artifact_dir / "rollouts.jsonl"
    prompt_root = artifact_dir / "prompts"
    frame_archive = FrameArchive(artifact_dir / "frames")
    history_fh = history_path.open("w", encoding="utf-8")
    summary_fh = summary_path.open("w", encoding="utf-8")
    episode_fh = episode_path.open("w", encoding="utf-8")
    rollout_fh = rollout_path.open("w", encoding="utf-8")
    reload_fh = (rank_dir / "reloads.jsonl").open("w", encoding="utf-8")
    writer_reload_fh = ((rank_dir / "writer_reloads.jsonl").open("w", encoding="utf-8")
                        if cfg.train_writer else None)
    writer_score_fh = ((artifact_dir / "writer_scores.jsonl").open("w", encoding="utf-8")
                       if cfg.train_writer else None)
    local_steps = 0
    global_episodes = 0
    update = 0
    last_checkpoint_bucket = 0
    started = time.time()
    try:
        _learner_communication_probe(device, diag_group, cfg, stage_log, "before_rollout")
        while ((cfg.total_global_episodes <= 0
                or global_episodes < cfg.total_global_episodes)
               and (cfg.total_global_steps <= 0
                    or local_steps * world_size < cfg.total_global_steps)):
            stage_log.mark("rollout_start", update=update,
                           env_step=local_steps * world_size,
                           policy_version=actor.policy_version,
                           memory=cuda_memory_state())
            rollout_started = time.time()
            chains, collected = collect_rollout(
                policy, actor, writer, runners, cfg, base_ppo, pairs,
                seed=cfg.seed + update * 100003, global_task_stride=global_slots,
                summary_log=summary_fh, episode_log=episode_fh, rank_dir=rank_dir,
                rollout_log=rollout_fh, frame_archive=frame_archive,
                prompt_root=prompt_root,
                policy_version=update if cfg.train_actor else actor.policy_version,
                writer_hash=writer_hash)
            rollout_seconds = time.time() - rollout_started
            stage_log.mark("rollout_end", update=update,
                           seconds=round(rollout_seconds, 2),
                           env_step=local_steps * world_size + collected["steps"],
                           actor_requests=collected["actor_requests"],
                           actor_calls=collected["actor_calls"],
                           actor_seconds=round(collected["actor_seconds"], 2),
                           actor_seconds_max=round(collected["actor_seconds_max"], 2),
                           torch_seconds=round(collected["torch_seconds"], 2),
                           writer_due=collected["writer_calls"],
                           writer_commits=collected["writer_commits"],
                           writer_seconds=round(collected["writer_seconds"], 2),
                           served_prompt_tokens=collected["served_prompt_tokens"],
                           served_torch_logp_dev=collected["served_torch_logp_dev"],
                           served_torch_logp_p99=collected["served_torch_logp_p99"],
                           memory=cuda_memory_state())
            print(f"[summary-ppo-timing] rank={rank} update={update + 1} "
                  f"rollout_seconds={rollout_seconds:.1f}", flush=True)
            barrier = _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
            stage_log.mark("diag_barrier_pass", update=update, **barrier)
            with stage_log.stage("learner_value_scoring", update=update):
                with (artifact_dir / "rollout_values.jsonl").open("a", encoding="utf-8") as value_log:
                    scored = score_rollout_values(policy, chains, cfg, value_log, update)
                collected.update(scored)
            count = compute_gae(chains, cfg)
            transitions = [t for chain in chains for t in chain.transitions]
            if not transitions:
                raise RuntimeError("empty PPO rollout")
            _learner_communication_probe(device, diag_group, cfg, stage_log,
                                         "after_value_scoring", update)
            with stage_log.stage("ppo", update=update, transitions=len(transitions)):
                update_stats = _ppo_update(policy, transitions, cfg, optimizer, rng,
                                           train_actor=cfg.train_actor)
            writer_stats: dict = {}
            writer_sync = None
            if cfg.train_writer:
                from .writer_ppo import (assign_writer_credit, score_writer_samples,
                                         sync_writer_weights, writer_ppo_update)
                samples = assign_writer_credit(writer.take_samples(), transitions)
                with stage_log.stage("writer_scoring", update=update,
                                     samples=len(samples)):
                    writer_stats.update(score_writer_samples(
                        writer_policy, samples, cfg, writer_score_fh, update))
                _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
                with stage_log.stage("writer_ppo", update=update, samples=len(samples)):
                    writer_stats.update(writer_ppo_update(
                        writer_policy, samples, cfg, writer_optimizer, rng))
            local_steps += count
            update += 1
            # Torch weights just changed; hand them to the resident engine in place.
            if cfg.train_actor:
                sync = sync_actor_weights(policy, actor, Path(model_path), stage_root,
                                          update, cfg, device, fixed_batch,
                                          previous_served, stage_log, reload_fh,
                                          logger=logger, require_change=True,
                                          previous_torch=previous_torch,
                                          diag_group=diag_group)
                previous_served = torch.tensor(sync["parity"]["served_logprobs"],
                                               dtype=torch.float32)
                previous_torch = torch.tensor(sync["parity"]["torch_logprobs"],
                                              dtype=torch.float32)
            else:
                sync = {"reload": None, "parity": None, "export": None}
            if cfg.train_writer:
                writer_sync = sync_writer_weights(
                    writer_policy, writer.sampler, Path(writer_model_path),
                    writer_stage_root, update, cfg, device, writer_fixed,
                    writer_previous, stage_log, writer_reload_fh, logger=logger,
                    require_change=True, diag_group=diag_group)
                writer_previous = writer_sync["parity"]
            global_metrics = torch.tensor([
                collected["steps"], collected["success"], collected["episodes"],
                collected["blocked"], collected["reward_sum"], collected["coverage_sum"],
                collected["writer_calls"], collected["writer_commits"],
                collected["served_prompt_tokens"]],
                dtype=torch.float64, device=device)
            _allreduce(global_metrics)
            (global_steps, successes, episodes, blocked, rewards, coverage, calls,
             commits, prompt_tokens) = global_metrics.tolist()
            global_episodes += int(episodes)
            done = ((cfg.total_global_episodes > 0
                     and global_episodes >= cfg.total_global_episodes)
                    or (cfg.total_global_steps > 0
                        and local_steps * world_size >= cfg.total_global_steps))
            reload_record = sync["reload"] or {}
            parity = sync["parity"] or {}
            export_record = sync["export"] or {}
            record = {"update": update, "global_env_steps": int(local_steps * world_size),
                      "steps_this_update": int(global_steps),
                      "episodes": int(episodes),
                      "global_episodes": int(global_episodes),
                      "total_global_episodes": cfg.total_global_episodes,
                      "success_rate": float(successes / episodes) if episodes else 0.0,
                      "blocked_fraction": float(blocked / max(1, global_steps)),
                      "mean_reward_per_step": float(rewards / max(1, global_steps)),
                      "mean_coverage_over_steps": float(coverage / max(1, global_steps)),
                      "summary_calls": int(calls), "summary_commits": int(commits),
                      "writer_commit_rate": float(commits / calls) if calls else None,
                      "served_prompt_tokens_mean":
                          float(prompt_tokens / max(1, global_steps)),
                      "served_torch_logp_dev": collected["served_torch_logp_dev"],
                      "served_torch_prob_dev": collected["served_torch_prob_dev"],
                      "served_torch_logp_p99": collected["served_torch_logp_p99"],
                      "rollout_seconds": round(rollout_seconds, 2),
                      "actor_seconds": round(collected["actor_seconds"], 2),
                      "writer_seconds": round(collected["writer_seconds"], 2),
                      "policy_version": actor.policy_version,
                      "export_seconds": export_record.get("seconds"),
                      "export_bytes": export_record.get("bytes_on_disk"),
                      "reload_seconds": reload_record.get("seconds"),
                      "reload_allocated_delta_gib": reload_record.get("allocated_delta_gib"),
                      "reload_free_delta_gib": reload_record.get("free_delta_gib"),
                      "reload_logp_p99": parity.get("logp_p99"),
                      "reload_logp_max": parity.get("logp_max"),
                      "reload_logp_shift": parity.get("served_logp_shift"),
                      "reload_spec_pass": parity.get("spec_pass"),
                      "memory_allocated_gib": cuda_memory_state().get("allocated_gib"),
                      "memory_free_gib": cuda_memory_state().get("free_gib"),
                      "rank": rank, "wall_seconds": round(time.time() - started, 1),
                      **update_stats}
            if cfg.train_writer:
                writer_counts = torch.tensor(
                    [collected.get("writer_samples", 0),
                     collected.get("writer_format_failures", 0),
                     collected.get("writer_repair_commits", 0)],
                    dtype=torch.float64, device=device)
                _allreduce(writer_counts)
                w_samples, w_failures, w_repairs = writer_counts.tolist()
                w_reload = (writer_sync or {}).get("reload") or {}
                w_parity = (writer_sync or {}).get("parity") or {}
                w_export = (writer_sync or {}).get("export") or {}
                record.update({
                    "actor_policy_trainable": cfg.train_actor,
                    "writer_policy_version": writer.policy_version,
                    "writer_samples": int(w_samples),
                    "writer_format_failures": int(w_failures),
                    "writer_repair_commits": int(w_repairs),
                    "writer_format_failure_rate":
                        float(w_failures / max(1, w_samples + w_failures)),
                    "writer_export_seconds": w_export.get("seconds"),
                    "writer_export_bytes": w_export.get("bytes_on_disk"),
                    "writer_reload_seconds": w_reload.get("seconds"),
                    "writer_reload_allocated_delta_gib": w_reload.get("allocated_delta_gib"),
                    "writer_reload_free_delta_gib": w_reload.get("free_delta_gib"),
                    "writer_reload_logp_p99": w_parity.get("logp_p99"),
                    "writer_reload_logp_max": w_parity.get("logp_max"),
                    "writer_reload_ids_unchanged": w_parity.get("ids_unchanged"),
                    "writer_reload_spec_pass": w_parity.get("spec_pass"),
                    **writer_stats})
            history_fh.write(json.dumps(record) + "\n")
            history_fh.flush()
            if rank == 0:
                with (out / "ppo_history.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                logger(f"[summary-ppo] {json.dumps(record)}")
            env_steps = local_steps * world_size
            bucket = (env_steps // cfg.checkpoint_every_global_steps
                      if cfg.checkpoint_every_global_steps > 0 else 0)
            if (bucket > last_checkpoint_bucket
                    or global_episodes % 4096 < int(episodes) or done):
                last_checkpoint_bucket = bucket
                with stage_log.stage("checkpoint", update=update, env_step=env_steps):
                    _checkpoint(policy, optimizer, out, env_steps,
                                rng, torch_gen, writer_hash, cfg,
                                writer_policy=writer_policy,
                                writer_optimizer=writer_optimizer,
                                writer_version=(writer.policy_version
                                                if cfg.train_writer else 0))
                with stage_log.stage("artifact_upload", update=update, env_step=env_steps):
                    for fh in (summary_fh, rollout_fh, writer_score_fh):
                        if fh is not None:
                            fh.flush()
                    uploaded = _upload_artifacts(artifact_dir, rank_dir, env_steps, logger)
                stage_log.mark("artifact_upload_done", update=update, **uploaded)
            stage_log.mark("update_end", update=update, env_step=env_steps,
                           policy_version=actor.policy_version,
                           memory=cuda_memory_state())
            if world_size > 1:
                _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
        if rank == 0:
            writer_hash_after = (_writer_file_hash(Path(writer_model_path))
                                 if cfg.memory_mode == 'frozen_summary' else None)
        else:
            writer_hash_after = None
        if world_size > 1:
            payload = [writer_hash_after]
            _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
            dist.broadcast_object_list(payload, src=0, **_learner_group_kwargs())
            writer_hash_after = payload[0]
        if writer_hash_after != writer_hash:
            raise RuntimeError("frozen writer checkpoint content changed during training")
        lifecycle = _reload_memory_summary(actor.reloads)
        lifecycle.update({
            "engine_rebuilds": 0,
            "engine_identity_stable": all(r["engine_unchanged"] for r in actor.reloads),
            "reload_seconds_total": round(sum(r["seconds"] for r in actor.reloads), 2),
            "policy_version": actor.policy_version,
            "watchdog_dumps": watchdog.dumps,
            "drift_limit_gib": RELOAD_DRIFT_LIMIT_GIB,
            "slope_limit_gib_per_reload": RELOAD_SLOPE_LIMIT_GIB,
            "leak_gate_pass": bool(
                lifecycle.get("allocated_drift_gib", 0.0) <= RELOAD_DRIFT_LIMIT_GIB
                and lifecycle.get("allocated_slope_gib_per_reload", 0.0)
                <= RELOAD_SLOPE_LIMIT_GIB),
            "reload_spec_pass_all": _reload_spec_pass_all(rank_dir / "reloads.jsonl"),
            "memory": cuda_memory_state()})
        report = {"status": "complete", "global_env_steps": local_steps * world_size,
                  "local_env_steps": local_steps, "updates": update,
                  "global_episodes": global_episodes,
                  "total_global_episodes": cfg.total_global_episodes,
                  "rank": rank, "writer_checkpoint_sha256": writer_hash,
                  "writer_checkpoint_sha256_after": writer_hash_after,
                  "writer_model_path": str(Path(writer_model_path).resolve()),
                  "actor_policy_trainable": cfg.train_actor,
                  "writer_policy_trainable": cfg.train_writer,
                  "writer_trainable_parameters": (
                      sum(p.numel() for p in writer_policy.trainable_parameters())
                      if writer_policy is not None else 0),
                  "actor_trainable_parameters": sum(p.numel() for p in
                                                     policy.trainable_parameters()),
                  "writer_mode": (
                      f"LoRA-trained checkpoint, vLLM T={cfg.writer_temperature}"
                      if cfg.train_writer else "frozen checkpoint, vLLM greedy"),
                  "actor_mode": ("vLLM json_line action token"
                                 if cfg.train_actor else
                                 "frozen LoRA policy (B=0), trainable value head only"),
                  "model_info": model_info,
                  "weight_sync": ("resident actor engine + collective_rpc reload_weights"
                                  if cfg.train_actor else "actor engine never reloaded"),
                  "engine_lifecycle": lifecycle}
        if cfg.train_writer:
            writer_lifecycle = _reload_memory_summary(writer.sampler.reloads)
            writer_lifecycle.update({
                "engine_rebuilds": 0,
                "engine_identity_stable": all(r["engine_unchanged"]
                                              for r in writer.sampler.reloads),
                "reload_seconds_total": round(
                    sum(r["seconds"] for r in writer.sampler.reloads), 2),
                "policy_version": writer.sampler.policy_version,
                "reload_spec_pass_all": _reload_spec_pass_all(
                    rank_dir / "writer_reloads.jsonl"),
                "memory": cuda_memory_state()})
            report["writer_engine_lifecycle"] = writer_lifecycle
            report["writer_info"] = writer_info
        (rank_dir / "final.json").write_text(json.dumps(report, indent=2, default=str))
        if rank == 0:
            (out / "final.json").write_text(json.dumps(report, indent=2, default=str))
        stage_log.mark("train_complete", updates=update,
                       env_step=local_steps * world_size, lifecycle=lifecycle)
        if world_size > 1:
            _diag_barrier(diag_group, stage_log, cfg.diag_barrier_seconds)
        return report
    except Exception as exc:
        (rank_dir / "failure.json").write_text(json.dumps({
            "rank": rank, "update": update, "global_env_steps": local_steps * world_size,
            "error": f"{type(exc).__name__}: {exc}", "train_ready": False}, indent=2))
        # Node-local evidence dies with the node; publish whatever was collected.
        try:
            for fh in (summary_fh, rollout_fh, writer_score_fh):
                if fh is not None:
                    fh.flush()
            _upload_artifacts(artifact_dir, rank_dir, local_steps * world_size, logger)
        except Exception as upload_exc:  # noqa: BLE001 - never mask the training error
            logger(f"[summary-ppo] evidence upload after failure failed: {upload_exc}")
        raise
    finally:
        stage_log.mark("train_exit", updates=update, memory=cuda_memory_state())
        watchdog.stop()
        history_fh.close()
        summary_fh.close()
        episode_fh.close()
        rollout_fh.close()
        reload_fh.close()
        for fh in (writer_reload_fh, writer_score_fh):
            if fh is not None:
                fh.close()
        stage_log.close()
        for runner in runners:
            runner.env.close()
        # Terminal cleanup only, after every training collective has finished.
        if writer.sampler is not None:
            writer.sampler.close()
        actor.close()
        if world_size > 1 and dist.is_initialized():
            if _LEARNER_GROUP is not None:
                dist.destroy_process_group(_LEARNER_GROUP)
                _LEARNER_GROUP = None
            dist.destroy_process_group()


def evaluate_summary_ppo(model_path: str, checkpoint_path: str,
                         manifest_path: str, out_dir: str,
                         cfg: SummaryPPOConfig, env_cfg: EnvConfig | None = None,
                         greedy: bool = False, memory_mode: str | None = None,
                         writer_model_path: str | None = None) -> dict:
    """Evaluate one immutable task manifest with the same vLLM actor/writer protocol."""
    writer_model_path = str(writer_model_path or model_path)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("evaluation currently runs as one process; do not launch with torchrun")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("the vLLM evaluation requires a CUDA device")
    env_cfg = replace(env_cfg or EnvConfig(), episode_cap=cfg.episode_cap)
    mode = memory_mode or cfg.memory_mode
    eval_cfg = replace(cfg, memory_mode=mode)
    eval_cfg.validate(1)
    manifest = json.loads(Path(manifest_path).read_text())
    expected_contract = manifest.get("environment_contract")
    if env_cfg.action_mode == "junction" and not expected_contract:
        raise ValueError("marked-maze evaluation needs a manifest generated for this environment")
    if expected_contract and expected_contract != environment_contract(env_cfg):
        raise ValueError("evaluation environment/marker contract differs from the manifest")
    if manifest.get("layout_sha256") and manifest["layout_sha256"] != MazeGeometry(env_cfg).layout_sha256:
        raise ValueError("evaluation manifest maze layout hash does not match EnvConfig")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("evaluation manifest must contain a non-empty episodes list")
    task_ids = [int(item["task_id"]) for item in episodes]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("evaluation task_id values must be unique")
    model_cfg = ModelConfig(model_path=model_path, device=str(device),
                            dtype="bfloat16", gradient_checkpointing=False)
    policy, model_info = build_ppo_policy(model_cfg, env_cfg)
    builder = JsonLinePromptBuilder(policy.processor, semantics=env_semantics(env_cfg))
    policy.builder = builder
    for module in policy.model.modules():
        if isinstance(module, LoRALinear):
            module.forward_mode = cfg.actor_lora_forward
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actor_trainable = bool(payload.get("actor_policy_trainable", True))
    if not actor_trainable and payload["lora"]:
        raise ValueError("checkpoint claims a frozen actor policy but carries LoRA weights")
    named = dict(policy.model.named_parameters())
    with torch.no_grad():
        for name, value in payload["lora"].items():
            if name not in named or not named[name].requires_grad:
                raise ValueError(f"checkpoint LoRA parameter is missing from model: {name}")
            named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))
        policy.value_head.load_state_dict(payload["value_head"])
    if not actor_trainable:
        for module in policy.model.modules():
            if isinstance(module, LoRALinear):
                module.lora_enabled = False
    policy.model.eval()
    expected_writer_hash = payload.get("writer_checkpoint_sha256")
    actual_writer_hash = (_writer_file_hash(Path(writer_model_path))
                          if mode == 'frozen_summary' else None)
    if mode == 'frozen_summary' and expected_writer_hash and actual_writer_hash != expected_writer_hash:
        raise RuntimeError("evaluation base model differs from the frozen writer checkpoint")
    base_ppo = PpoConfig(k=eval_cfg.core_frames, gamma=eval_cfg.gamma,
                         lam=eval_cfg.lam, episode_cap=eval_cfg.episode_cap,
                         temperature=eval_cfg.temperature, penalty_window=8,
                         penalty_same=6, penalty_value=0.005, penalty_cooldown=16)
    root = Path(out_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    record_path = root / "episodes.jsonl"
    step_path = root / "steps.jsonl"
    summary_path = root / "summaries.jsonl"
    merged_dir = _local_merged_dir(root, "merged_actor")
    actor = _build_actor_sampler(policy, builder, Path(model_path), merged_dir,
                                 eval_cfg, "bfloat16")
    writer_lora = payload.get("writer_lora") or {}
    writer_source = Path(writer_model_path)
    writer_info = None
    writer_merged_dir = None
    if writer_lora:
        # A trained writer is deployed as a plain merged checkpoint, so the eval
        # engine is the same greedy frozen-writer path the other arms use.
        from .writer_ppo import build_writer_policy
        train_cfg = payload.get("summary_ppo_config") or {}
        writer_policy, writer_info = build_writer_policy(ModelConfig(
            model_path=str(writer_source), device=str(device), dtype="bfloat16",
            gradient_checkpointing=False,
            lora=LoraConfig(rank=int(train_cfg.get("writer_lora_rank", cfg.writer_lora_rank)),
                            alpha=float(train_cfg.get("writer_lora_alpha", cfg.writer_lora_alpha)),
                            dropout=float(train_cfg.get("writer_lora_dropout",
                                                        cfg.writer_lora_dropout)))), device)
        writer_named = dict(writer_policy.model.named_parameters())
        with torch.no_grad():
            for name, value in writer_lora.items():
                if name not in writer_named or not writer_named[name].requires_grad:
                    raise ValueError(f"checkpoint writer LoRA parameter is missing: {name}")
                target = writer_named[name]
                target.copy_(value.to(device=target.device, dtype=target.dtype))
        writer_policy.model.eval()
        writer_merged_dir = _local_merged_dir(root, "merged_writer")
        export_merged_weights(writer_policy, writer_source, writer_merged_dir)
        del writer_policy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        writer_source = writer_merged_dir
    writer = _build_writer(writer_source,
                           _writer_processor(Path(writer_model_path), eval_cfg.memory_mode),
                           env_cfg, eval_cfg, "bfloat16", trainable=False)
    env = None
    records = []
    total_steps = successes = discoveries = writer_calls = 0
    temperature = 0.0 if greedy else eval_cfg.temperature
    started = time.time()
    try:
        from .env import make_env
        env = make_env(env_cfg)
        pair_pool = [((0, 0), (7, 7))]
        with record_path.open("w", encoding="utf-8") as episode_fh, \
             step_path.open("w", encoding="utf-8") as step_fh, \
             summary_path.open("w", encoding="utf-8") as summary_fh:
            for spec in episodes:
                pair = (tuple(spec["start"]), tuple(spec["goal"]))
                runner = MemoryRunner(env, env_cfg, base_ppo,
                                      np.random.default_rng(int(spec["seed"])),
                                      pair_pool, seed=int(spec["seed"]), worker=0,
                                      memory_cfg=eval_cfg, task_id=int(spec["task_id"]))
                reset_spec = {"task_id": int(spec["task_id"]), "pair": pair,
                              "heading": float(spec["heading"]), "seed": int(spec["seed"])}
                try:
                    runner.start(reset_spec)
                except ValueError as exc:
                    if "placement rejected" not in str(exc):
                        raise
                    rejected = {"task_id": spec["task_id"], "status": "rejected",
                                "reason": str(exc), "start": list(pair[0]),
                                "goal": list(pair[1]), "heading": spec["heading"]}
                    episode_fh.write(json.dumps(rejected) + "\n")
                    continue
                done = False
                while not done:
                    calls, _commits = writer.update_due([runner], summary_fh)
                    writer_calls += calls
                    history = runner.context()
                    decision = actor.decide([history], actor.candidates,
                                            temperature)[0]
                    action = int(decision["action"])
                    snapshot = runner.memory.snapshot()
                    before_step = runner.step_index
                    outcome = runner.act(ACTION_WORDS[action])
                    is_timeout = (runner.step_index >= eval_cfg.episode_cap
                                  and not outcome["terminated"])
                    step_record = {"task_id": spec["task_id"], "step": before_step,
                                   "memory_mode": mode,
                                   "map_metadata": snapshot.get('map_metadata'),
                                   "map_sha256": snapshot.get('map_sha256'),
                                   "cursor": snapshot["cursor"],
                                   "window_first_index": history[4],
                                   "summary_version": snapshot["summary_version"],
                                   "summary_sha256": snapshot["summary_sha256"],
                                   "frame_hashes": [hashlib.sha256(
                                       np.ascontiguousarray(f).tobytes()).hexdigest()
                                       for f in history[0]],
                                   "actions": history[1], "feedbacks": history[2],
                                   "action": ACTION_WORDS[action],
                                   "behavior_probs": decision["probs"],
                                   "behavior_logprob": decision["logprobs"][action],
                                   "prompt_tokens": decision["prompt_tokens"],
                                   "reward": float(outcome["reward_explore"]
                                                    + outcome["reward_goal"]
                                                    + outcome["penalty"]
                                                    + outcome.get("reward_step", 0.0)),
                                   "blocked": outcome["state"] == "blocked"}
                    step_fh.write(json.dumps(step_record) + "\n")
                    done = bool(outcome["terminated"] or outcome["truncated"] or is_timeout)
                    if done:
                        success = bool(outcome["success"])
                        record = {**reset_spec, "status": "complete",
                                  "steps": runner.step_index, "success": success,
                                  "discovered": runner.episode_discovered,
                                  "coverage": float(outcome["coverage"]),
                                  "termination": "success" if success else "time_limit",
                                  "summary_calls": runner.memory.writer_calls,
                                  "summary_commits": runner.memory.writer_commits,
                                  "summary_failures": runner.memory.writer_failures,
                                  "summary_final": runner.memory.summary.text
                                  if runner.memory.summary else None,
                                  "memory_mode": mode,
                                  "map_final": runner.memory.snapshot().get('map_metadata'),
                                  "map_sha256_final": runner.memory.snapshot().get('map_sha256')}
                        records.append(record)
                        episode_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                        total_steps += runner.step_index
                        successes += int(success)
                        discoveries += int(runner.episode_discovered)
                        break
        completed = len(records)
        report = {"status": "complete", "checkpoint": str(Path(checkpoint_path).resolve()),
                  "manifest": str(Path(manifest_path).resolve()),
                  "memory_mode": mode, "greedy": bool(greedy),
                  "actor_backend": "vLLM json_line action token",
                  "episodes_completed": completed, "episodes_rejected": len(episodes) - completed,
                  "success_rate": successes / completed if completed else 0.0,
                  "discovery_rate": discoveries / completed if completed else 0.0,
                  "mean_steps": total_steps / completed if completed else 0.0,
                  "summary_calls": writer_calls, "model_info": model_info,
                  "writer_checkpoint_sha256": actual_writer_hash,
                  "actor_policy_trainable": actor_trainable,
                  "writer_lora_tensors": len(writer_lora),
                  "writer_policy_version": payload.get("writer_policy_version"),
                  "writer_merged_dir": (str(writer_merged_dir)
                                        if writer_merged_dir is not None else None),
                  "writer_info": writer_info,
                  "writer_decode": "greedy (temperature 0) on the deployed checkpoint",
                  "wall_seconds": round(time.time() - started, 2),
                  "episodes_file": str(record_path), "steps_file": str(step_path)}
        (root / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return report
    finally:
        if env is not None:
            env.close()
        if writer.sampler is not None:
            writer.sampler.close()
        actor.close()


def save_scripted_preflight(out_dir: str, cfg: SummaryPPOConfig | None = None) -> dict:
    """No-checkpoint structural preflight shared with the pytest suite."""
    results = []
    state = EpisodeMemory(task_id=0)
    state.reset(0, np.zeros((2, 2, 3), np.uint8),
                cfg is None or cfg.memory_mode == 'frozen_summary', SummaryConfig())
    for t in (0, 3, 10, 11, 18, 19):
        while state.t < t:
            state.append(np.zeros((2, 2, 3), np.uint8), "LEFT",
                         {"result": "turned", "degrees": 15})
        row = timeline_context(state, t)
        if cfg is not None and cfg.memory_mode == 'egocentric_map':
            row.update(cursor=0, due=None)  # no text-writer cursor in map mode
        frames, actions, feedbacks, _summary, first = state.context()
        if not 1 <= len(frames) <= 4 or len(frames) != len(actions) + 1:
            raise AssertionError("actor window does not match the evaluation contract")
        if first != row["actor_start"]:
            raise AssertionError((first, row))
        results.append(row)
        if row["due"]:
            state.cursor = row["due"][1]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {"status": "scripted_pass", "timeline": results,
              "actor_window": "last 4 frames (json_summary evaluation contract)",
              "real_model_loaded": False, "distributed_cuda_test": "not run"}
    if cfg is not None and cfg.memory_mode == 'egocentric_map':
        from .map_memory import protocol_history, metadata, digest, pixels
        from langgraph_agent.egocentric_summary import attach_map
        from .nav_prompts import build_actor_messages
        window = state.history.window(4)
        messages, frames = build_actor_messages(window, None, actor_mode='json_line')
        history = protocol_history(state.context(), cfg)
        snap = history[3]
        messages, images = attach_map(messages, frames, metadata(snap), pixels(snap))
        if len(images) != 5 or snap['through_step'] != state.t:
            raise AssertionError('map memory protocol failed')
        report.update(memory_mode='egocentric_map', actor_image_count=5,
                      map_sha256=digest(snap), writer_loaded=False)
        # Save text + metadata without putting PNG bytes into JSON.
        (out/'map_actor_messages.json').write_text(json.dumps(messages, indent=2))
    (out / "scripted_preflight.json").write_text(json.dumps(report, indent=2))
    return report
