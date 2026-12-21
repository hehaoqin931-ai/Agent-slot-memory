"""Single-card throughput probe: find the settings that actually fill the GPU.

r6 spent 2053 s on 2560 environment steps, of which only ~158 s were GPU work:
``ppo`` 861.9 s, per-step artifact bookkeeping 320.8 s, ``reload_parity`` 379.1 s
and learner value scoring 277.8 s. Enlarging ``n_envs`` alone cannot fix that, so
this probe measures the levers separately and reports a recommended config:

* rollout concurrency — one resident engine built at the largest ``max_num_seqs``,
  then ``n_envs_per_rank`` swept underneath it (the cap only bounds concurrency,
  and rebuilding the engine per setting is the leak the lifecycle fix removed);
* learner batching — one collected rollout re-scored and re-optimized at several
  ``microbatch`` / ``rollout_scoring_microbatch`` values, with weights and
  transition state restored between settings so every point sees the same input;
* the served/torch gap at each setting, which is a diagnostic now that PPO
  importance ratios are torch/torch.

GPU utilization is sampled from a background thread, so "fills the GPU" is a
measurement rather than an inference from batch size.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .config import DataConfig, EnvConfig, ModelConfig, PpoConfig
from .nav_prompts import ACTION_WORDS
from .policy import LoRALinear
from .serving import JsonLinePromptBuilder, env_semantics
from .summary_ppo import (SummaryPPOConfig, FrameArchive, _build_actor_sampler,
                          _build_writer, _local_merged_dir, _ppo_update,
                          _writer_processor, collect_rollout, compute_gae,
                          episode_spec, load_exclusion_pairs, make_pair_pool,
                          score_rollout_values)
from .vlm_backend import cuda_memory_state, resolve_action_candidates


class GpuUtilizationSampler:
    """Background ``torch.cuda.utilization`` polling for one measured phase."""

    def __init__(self, device, interval: float = 0.05):
        self.device = device
        self.interval = interval
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        def poll():
            while not self._stop.is_set():
                try:
                    self.samples.append(float(torch.cuda.utilization(self.device)))
                except Exception:  # noqa: BLE001 - utilization is best-effort evidence
                    pass
                self._stop.wait(self.interval)

        self._thread = threading.Thread(target=poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return False

    def summary(self) -> dict:
        if not self.samples:
            return {"samples": 0}
        values = np.asarray(self.samples)
        return {"samples": len(values), "mean": round(float(values.mean()), 2),
                "p50": round(float(np.median(values)), 2),
                "p90": round(float(np.quantile(values, 0.9)), 2),
                "busy_fraction": round(float((values > 5).mean()), 3)}


def learner_grid(microbatches=(1, 4, 16), scoring=(1, 8, 32)) -> list[dict]:
    """Cross product of the two learner batching knobs, cheapest first."""
    return [{"microbatch": int(m), "rollout_scoring_microbatch": int(s)}
            for s in scoring for m in microbatches]


def pick_rollout_setting(rows: list[dict]) -> dict | None:
    """Fastest measured rollout point, in environment steps per second."""
    usable = [row for row in rows if row.get("env_steps", 0) > 0
              and row.get("seconds", 0) > 0]
    if not usable:
        return None
    best = max(usable, key=lambda row: row["env_steps"] / row["seconds"])
    return {"n_envs_per_rank": best["n_envs_per_rank"],
            "env_steps_per_second": best["env_steps_per_second"]}


def pick_learner_setting(rows: list[dict]) -> dict | None:
    """Fastest learner point whose served/torch guard stayed non-catastrophic."""
    usable = [row for row in rows if row.get("transitions", 0) > 0
              and row.get("seconds", 0) > 0 and row.get("parity_ok", False)]
    if not usable:
        return None
    best = min(usable, key=lambda row: row["seconds"] / row["transitions"])
    return {"microbatch": best["microbatch"],
            "rollout_scoring_microbatch": best["rollout_scoring_microbatch"],
            "seconds_per_transition": best["seconds_per_transition"]}


def _snapshot_trainable(policy):
    return [p.detach().clone() for p in policy.trainable_parameters()]


def _restore_trainable(policy, snapshot):
    with torch.no_grad():
        for parameter, saved in zip(policy.trainable_parameters(), snapshot):
            parameter.copy_(saved)


def _snapshot_learner_state(chains):
    """Every field the scoring/GAE/PPO stages overwrite, so trials stay comparable."""
    return ([chain.end_value for chain in chains],
            [(t.old_logprob, t.old_value, t.advantage, t.returns, t.next_value)
             for chain in chains for t in chain.transitions])


def _restore_learner_state(chains, snapshot):
    end_values, fields = snapshot
    for chain, value in zip(chains, end_values):
        chain.end_value = value
    for item, saved in zip((t for chain in chains for t in chain.transitions), fields):
        (item.old_logprob, item.old_value, item.advantage,
         item.returns, item.next_value) = saved


def served_parameter_layout(actor, merged_dir: Path) -> dict:
    """Whether served tensors can be compared name-by-name with the export.

    An exact weight-identity gate would beat any log-prob gate, but vLLM may fuse
    projections, so the name sets are reported before such a gate is promised.
    """
    from .vlm_backend import resolve_model_runner
    runner = resolve_model_runner(actor.llm)
    model = getattr(runner, "model", None) if runner is not None else None
    if model is None or not hasattr(model, "named_parameters"):
        return {"available": False}
    served = {name: list(p.shape) for name, p in model.named_parameters()}
    exported = {}
    index = merged_dir / "model.safetensors.index.json"
    if index.is_file():
        exported = {name: None for name in
                    json.loads(index.read_text()).get("weight_map", {})}
    shared = set(served) & set(exported)
    return {"available": True, "served_tensors": len(served),
            "exported_tensors": len(exported), "shared_names": len(shared),
            "served_only_sample": sorted(set(served) - set(exported))[:8],
            "exported_only_sample": sorted(set(exported) - set(served))[:8],
            "exact_identity_gate_possible": bool(exported) and len(shared) == len(exported)}


def batch_shape_report(policy, transitions, caps=(1, 8, 32)) -> dict:
    """How batchable the learner input is, and what larger groups cost in numerics.

    ``grouped_forward`` only batches histories of *identical* token length, so the
    length histogram — not ``microbatch`` — sets the real GPU batch ceiling. The
    bias rows re-score the same transitions at each cap with no optimizer step, so
    any deviation is pure batch-shape numerics: that is the error a torch/torch
    importance ratio would absorb if scoring and PPO used different caps.
    """
    lengths = policy.builder.lengths([item.history for item in transitions])
    keys = [tuple(key) if isinstance(key, (list, tuple)) else key for key in lengths]
    counts: dict = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    reference, rows = None, []
    for cap in caps:
        scored = []
        with torch.no_grad():
            for start in range(0, len(transitions), cap):
                chunk = transitions[start:start + cap]
                out = policy.forward_histories([item.history for item in chunk],
                                               group_chunk=cap)
                log_probs = out.log_probs()
                scored.extend(float(log_probs[row, item.action])
                              for row, item in enumerate(chunk))
        values = np.asarray(scored)
        if reference is None:
            reference = values
            rows.append({"group_chunk": int(cap), "max_abs_dev": 0.0,
                         "p99_abs_dev": 0.0})
        else:
            dev = np.abs(values - reference)
            rows.append({"group_chunk": int(cap),
                         "max_abs_dev": round(float(dev.max()), 4),
                         "p99_abs_dev": round(float(np.quantile(dev, 0.99)), 4)})
    return {"transitions": len(transitions), "distinct_lengths": len(counts),
            "largest_equal_length_group": max(counts.values()) if counts else 0,
            "shape_bias_vs_chunk_1": rows}


def project_full_run(rollout_row: dict, learner_row: dict, sync_seconds: float,
                     rollout_steps: int = 64, local_minibatch: int = 32,
                     ppo_epochs: int = 2, world_sizes=(8, 16),
                     total_global_steps: int = 1048576) -> list[dict]:
    """Wall-clock projection of the full run from the measured single-card costs.

    Excludes NCCL gradient/advantage all-reduce and rank skew, which only appear in
    the multi-card validation, so these are lower bounds rather than predictions.
    """
    n_envs = int(rollout_row["n_envs_per_rank"])
    per_step = 1.0 / float(rollout_row["env_steps_per_second"])
    per_transition = float(learner_row["seconds_per_transition"])
    transitions = n_envs * int(rollout_steps)
    update_seconds = transitions * (per_step + per_transition) + float(sync_seconds)
    rows = []
    for world in world_sizes:
        global_per_update = transitions * int(world)
        updates = -(-int(total_global_steps) // global_per_update)
        rows.append({"world_size": int(world), "n_envs_per_rank": n_envs,
                     "rollout_steps": int(rollout_steps),
                     "transitions_per_rank_update": transitions,
                     "global_steps_per_update": global_per_update,
                     "updates": updates,
                     "optimizer_steps_per_update": (
                         -(-transitions // int(local_minibatch))) * int(ppo_epochs),
                     "seconds_per_update": round(update_seconds, 1),
                     "wall_hours_lower_bound": round(updates * update_seconds / 3600, 2)})
    return rows


def _measure_weight_sync(policy, actor, model_path, out, cfg, env_cfg, device, logger):
    """One real export/hot-swap/verify cycle: r6 spent 18% of its wall clock here.

    The perturbation guarantees a non-zero change, so this also exercises the
    change-consistency gate and the no-op detector on hardware before the full run.
    """
    from .summary_ppo import (StageLog, _fixed_batch_served, _perturb_trainable,
                              rendered_parity_batch, sync_actor_weights)
    fixed_batch = rendered_parity_batch(env_cfg, cfg, cfg.seed * 7919 + 13)
    previous_served = _fixed_batch_served(actor, fixed_batch)
    with torch.no_grad():
        previous_torch = policy.forward_histories(fixed_batch).log_probs().cpu().float()
    _perturb_trainable(policy, cfg.seed + 91, 0.001)
    stage_log = StageLog(out / "stages.jsonl", 0, cfg.stage_deadline_seconds)
    started = time.time()
    try:
        with open(out / "reloads.jsonl", "w") as reload_log:
            sync = sync_actor_weights(policy, actor, model_path,
                                      _local_merged_dir(out, "merged_versions"), 1, cfg,
                                      device, fixed_batch, previous_served, stage_log,
                                      reload_log, logger=logger, require_change=True,
                                      previous_torch=previous_torch)
    except Exception as exc:  # noqa: BLE001 - a failed gate is a probe result
        return {"ok": False, "seconds": round(time.time() - started, 3),
                "error": f"{type(exc).__name__}: {exc}"}
    finally:
        stage_log.close()
    parity = sync["parity"]
    return {"ok": True, "seconds": round(time.time() - started, 3),
            "export_seconds": sync["export"]["seconds"],
            "logp_p99": parity["logp_p99"], "logp_max": parity["logp_max"],
            "served_logp_shift": parity["served_logp_shift"],
            "change": parity["change"]}


def _start_runner(runner, task_id, pairs, cfg, env_cfg, stride):
    spec = episode_spec(task_id, pairs, cfg.seed, env_cfg)
    for _ in range(len(pairs)):
        try:
            runner.start(spec)
            runner.next_task_id = task_id
            return
        except ValueError as exc:
            if "placement rejected" not in str(exc):
                raise
            task_id += stride
            spec = episode_spec(task_id, pairs, cfg.seed, env_cfg)
    raise RuntimeError("no valid training placement in the pair pool")


def run_throughput_probe(model_path: str, writer_model_path: str, out_dir: str,
                         cfg: SummaryPPOConfig, env_cfg: EnvConfig | None = None,
                         data_cfg: DataConfig | None = None,
                         exclude_manifest: str | None = None,
                         env_counts=(8, 16, 32, 64), rollout_steps: int = 16,
                         learner_envs: int = 32, learner_rollout_steps: int = 16,
                         microbatches=(1, 4, 16), scoring=(1, 8, 32),
                         logger=print) -> dict:
    """Measure the throughput levers on one card and write ``throughput.json``."""
    if not torch.cuda.is_available():
        raise RuntimeError("the throughput probe needs a CUDA device")
    device = torch.device("cuda:0")
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    env_cfg = env_cfg or EnvConfig()
    data_cfg = data_cfg or DataConfig()
    dtype = "bfloat16"
    env_counts = sorted({int(n) for n in env_counts if int(n) >= 1})
    if not env_counts:
        raise ValueError("env_counts must contain at least one positive count")
    learner_envs = min(int(learner_envs), max(env_counts))
    # The engine is built once at the largest concurrency it will ever see; the
    # per-setting sweep only changes how many requests are submitted to it.
    cfg = replace(cfg, n_envs_per_rank=max(env_counts),
                  vllm_max_num_seqs=max(env_counts), total_global_episodes=0)
    cfg.validate(1)
    pairs = make_pair_pool(env_cfg, data_cfg, load_exclusion_pairs(exclude_manifest))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    from .ppo_vllm import build_ppo_policy
    policy, model_info = build_ppo_policy(ModelConfig(
        model_path=model_path, device=str(device), dtype=dtype,
        gradient_checkpointing=True), env_cfg)
    builder = JsonLinePromptBuilder(policy.processor, semantics=env_semantics(env_cfg))
    policy.builder = builder
    for module in policy.model.modules():
        if isinstance(module, LoRALinear):
            module.forward_mode = cfg.actor_lora_forward
    if hasattr(policy.model, "gradient_checkpointing_enable"):
        try:
            policy.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            policy.model.gradient_checkpointing_enable()
    blank = np.zeros((env_cfg.obs_size, env_cfg.obs_size, 3), np.uint8)
    prompt = builder.template(([blank], [], [], None, 0), with_prefill=False)
    specs = resolve_action_candidates(builder.tokenizer, prompt, ACTION_WORDS,
                                      builder.prefill)
    ids = [specs[name]["token_id"] for name in ACTION_WORDS]
    if ids != policy.action_ids.tolist():
        raise RuntimeError("action token boundary differs from the existing PPO policy")
    merged_dir = _local_merged_dir(out, "merged_actor")
    actor = _build_actor_sampler(policy, builder, Path(model_path), merged_dir,
                                 cfg, dtype, logger=logger, require_reload=True)
    writer = _build_writer(Path(writer_model_path),
                           _writer_processor(Path(writer_model_path), cfg.memory_mode), env_cfg, cfg,
                           dtype, logger=logger)
    layout = served_parameter_layout(actor, merged_dir)
    (out / "served_parameter_layout.json").write_text(json.dumps(layout, indent=2))
    logger(f"[probe] served/export tensor-name overlap: {json.dumps(layout)}")

    from .env import make_env
    from .summary_ppo import MemoryRunner
    base_ppo = PpoConfig(k=cfg.core_frames, lr_lora=cfg.lr_lora, lr_value=cfg.lr_value,
                         gamma=cfg.gamma, lam=cfg.lam, clip=cfg.clip,
                         epochs=cfg.ppo_epochs, value_coef=cfg.value_coef,
                         entropy_coef=cfg.entropy_coef, target_kl=cfg.target_kl,
                         n_envs=max(env_counts), rollout_steps=rollout_steps,
                         minibatch=cfg.local_minibatch, microbatch=cfg.microbatch,
                         max_grad_norm=cfg.max_grad_norm, temperature=cfg.temperature,
                         episode_cap=cfg.episode_cap,
                         total_steps=cfg.total_global_steps)
    runners = []
    for index in range(max(env_counts)):
        runner = MemoryRunner(make_env(env_cfg), env_cfg, base_ppo,
                              np.random.default_rng(cfg.seed + index), pairs,
                              seed=cfg.seed * 100000 + index, worker=index,
                              memory_cfg=cfg, task_id=index)
        _start_runner(runner, index, pairs, cfg, env_cfg, max(env_counts))
        runners.append(runner)

    report = {"status": "complete", "model_info": model_info,
              "model_path": str(Path(model_path).resolve()),
              "writer_model_path": str(Path(writer_model_path).resolve()),
              "engine_max_num_seqs": cfg.vllm_max_num_seqs,
              "served_parameter_layout": layout,
              "rollout_steps_per_point": int(rollout_steps),
              "learner_envs": learner_envs,
              "learner_rollout_steps": int(learner_rollout_steps),
              "rollout": [], "learner": [], "memory": cuda_memory_state()}

    def gather(subset, steps, seed):
        trial_cfg = replace(cfg, n_envs_per_rank=len(subset), rollout_steps=steps)
        started = time.time()
        with GpuUtilizationSampler(device) as gpu:
            chains, metrics = collect_rollout(
                policy, actor, writer, subset, trial_cfg, base_ppo, pairs,
                seed=seed, global_task_stride=max(env_counts),
                summary_log=summary_fh, episode_log=episode_fh, rank_dir=out,
                rollout_log=rollout_fh, frame_archive=frames, prompt_root=prompts,
                policy_version=0, writer_hash="probe")
        return chains, metrics, time.time() - started, gpu.summary()

    # The production path after the staging change: per-step evidence on node-local
    # disk, so ``bookkeeping_seconds`` below is the cost training will actually pay.
    artifact_dir = _local_merged_dir(out, "artifacts")
    prompts = artifact_dir / "prompts"
    frames = FrameArchive(artifact_dir / "frames")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    summary_fh = open(artifact_dir / "summaries.jsonl", "w")
    episode_fh = open(artifact_dir / "episodes.jsonl", "w")
    rollout_fh = open(artifact_dir / "rollouts.jsonl", "w")
    try:
        # The first collect_rollout pays vLLM graph capture and torch.compile for
        # shapes it has never seen; without this the smallest grid point looks 8x
        # slower than it is (measured on r1: 8 envs 3.4 steps/s vs 16 envs 26.1).
        started = time.time()
        gather(runners[:min(env_counts)], 2, cfg.seed + 99)
        report["warmup_seconds"] = round(time.time() - started, 3)
        logger(f"[probe] warmup {report['warmup_seconds']} s (excluded from the grid)")
        for count in env_counts:
            _, metrics, seconds, gpu = gather(runners[:count], rollout_steps, cfg.seed)
            row = {"n_envs_per_rank": count, "env_steps": metrics["steps"],
                   "seconds": round(seconds, 3),
                   "env_steps_per_second": round(metrics["steps"] / seconds, 3),
                   "actor_seconds": round(metrics["actor_seconds"], 3),
                   "writer_seconds": round(metrics["writer_seconds"], 3),
                   "bookkeeping_seconds": round(
                       seconds - metrics["actor_seconds"] - metrics["writer_seconds"], 3),
                   "actor_requests": metrics["actor_requests"],
                   "served_prompt_tokens_mean": round(
                       metrics["served_prompt_tokens"] / max(1, metrics["steps"]), 1),
                   "gpu": gpu, "episodes": metrics["episodes"],
                   "success": metrics["success"]}
            report["rollout"].append(row)
            logger(f"[probe] rollout {json.dumps(row)}")
            (out / "throughput.json").write_text(json.dumps(report, indent=2, default=str))

        chains, metrics, seconds, gpu = gather(runners[:learner_envs],
                                               learner_rollout_steps, cfg.seed + 7)
        report["learner_rollout"] = {"env_steps": metrics["steps"],
                                     "seconds": round(seconds, 3), "gpu": gpu}
        transitions = [t for chain in chains for t in chain.transitions]
        report["batch_shape"] = batch_shape_report(policy, transitions,
                                                   caps=sorted({1, *scoring}))
        logger(f"[probe] batch shape {json.dumps(report['batch_shape'])}")
        weights = _snapshot_trainable(policy)
        learner_state = _snapshot_learner_state(chains)
        for setting in learner_grid(microbatches, scoring):
            trial_cfg = replace(cfg, n_envs_per_rank=learner_envs,
                                rollout_steps=learner_rollout_steps, **setting)
            _restore_trainable(policy, weights)
            _restore_learner_state(chains, learner_state)
            optimizer = torch.optim.AdamW([
                {"params": policy.lora_parameters(), "lr": cfg.lr_lora},
                {"params": policy.value_parameters(), "lr": cfg.lr_value}])
            parity, stats, reason = {}, {}, None
            scoring_seconds = update_seconds = 0.0
            score_gpu = update_gpu = {"samples": 0}
            try:
                with GpuUtilizationSampler(device) as sampler:
                    started = time.time()
                    parity = score_rollout_values(policy, chains, trial_cfg)
                    scoring_seconds = time.time() - started
                    score_gpu = sampler.summary()
                compute_gae(chains, trial_cfg)
                with GpuUtilizationSampler(device) as sampler:
                    started = time.time()
                    stats = _ppo_update(policy, transitions, trial_cfg, optimizer,
                                        np.random.default_rng(cfg.seed))
                    update_seconds = time.time() - started
                    update_gpu = sampler.summary()
                ok = True
            except Exception as exc:  # noqa: BLE001 - a rejected setting is a result
                ok, reason = False, f"{type(exc).__name__}: {exc}"
            total = scoring_seconds + update_seconds
            row = {**setting, "transitions": len(transitions),
                   "scoring_seconds": round(scoring_seconds, 3),
                   "ppo_seconds": round(update_seconds, 3),
                   "seconds": round(total, 3),
                   "seconds_per_transition": round(total / max(1, len(transitions)), 4),
                   "served_torch_logp_dev": parity.get("served_torch_logp_dev"),
                   "served_torch_logp_p99": parity.get("served_torch_logp_p99"),
                   "optimizer_steps": stats.get("optimizer_steps"),
                   "approx_kl": stats.get("approx_kl"), "stop": stats.get("stop"),
                   "scoring_gpu": score_gpu, "ppo_gpu": update_gpu,
                   "parity_ok": ok, "error": reason}
            report["learner"].append(row)
            logger(f"[probe] learner {json.dumps(row)}")
            (out / "throughput.json").write_text(json.dumps(report, indent=2, default=str))
        _restore_trainable(policy, weights)
        report["weight_sync"] = _measure_weight_sync(
            policy, actor, Path(model_path), out, cfg, env_cfg, device, logger)
        report["recommended"] = {"rollout": pick_rollout_setting(report["rollout"]),
                                 "learner": pick_learner_setting(report["learner"])}
        if report["recommended"]["rollout"] and report["recommended"]["learner"]:
            report["full_run_projection"] = project_full_run(
                report["recommended"]["rollout"], report["recommended"]["learner"],
                report["weight_sync"].get("seconds", 0.0),
                rollout_steps=64, local_minibatch=cfg.local_minibatch,
                ppo_epochs=cfg.ppo_epochs, world_sizes=(8, 16),
                total_global_steps=cfg.total_global_steps)
            logger("[probe] full-run projection "
                   f"{json.dumps(report['full_run_projection'])}")
        report["memory"] = cuda_memory_state()
        for handle in (summary_fh, episode_fh, rollout_fh):
            handle.flush()
        report["artifact_bytes"] = {
            path.name: path.stat().st_size for path in sorted(artifact_dir.glob("*.jsonl"))}
        report["artifact_frame_files"] = sum(
            1 for _ in (artifact_dir / "frames").rglob("*.png"))
        (out / "throughput.json").write_text(json.dumps(report, indent=2, default=str))
        logger(f"[probe] recommended {json.dumps(report['recommended'])}")
        return report
    finally:
        for handle in (summary_fh, episode_fh, rollout_fh):
            handle.close()
        for runner in runners:
            runner.env.close()
        if writer.sampler is not None:
            writer.sampler.close()
        actor.close()