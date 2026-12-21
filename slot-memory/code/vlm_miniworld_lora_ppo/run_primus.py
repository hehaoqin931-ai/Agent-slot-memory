"""Staged entry point: preflight -> teacher pilot -> data -> SFT -> PPO -> eval.

Every stage writes a JSON report under the run directory and fails loudly.
One process owns one GPU; ``--nproc-per-node N`` forks N single-GPU children
with per-rank seeds and output dirs, then stops the siblings once rank 0 ends.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import EnvConfig, RunConfig, load_config
from .data import (collect_parallel, episode_stats, load_episodes, sample_task,
                   task_split)
from .env import make_env
from .evaluate import evaluate_policy
from .maze import MazeGeometry
from .policy import (build_policy, check_action_boundary, forward_grouped)
from .sft import (FrameStore, evaluate_samples, load_adapter, make_samples,
                  save_adapter, train_sft)

STAGES = ("preflight", "pilot", "data", "sft-overfit", "sft", "eval",
          "ppo-smoke", "ppo", "ppo-vllm-smoke", "ppo-vllm", "ppo-vllm-eval", "all")
VLLM_STAGES = ("ppo-vllm-smoke", "ppo-vllm", "ppo-vllm-eval")


def log(stage: str, payload) -> None:
    print(f"[{stage}] {json.dumps(payload, default=str)}", flush=True)


def resolve_model_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    mount = os.environ.get("PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR")
    if mount:
        root = Path(mount)
        iteration = os.environ.get("PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME")
        if iteration and (root / iteration).exists():
            return (root / iteration).resolve()
        candidates = sorted(p for p in root.iterdir() if (p / "config.json").exists())
        if len(candidates) == 1:
            return candidates[0].resolve()
        if len(candidates) > 1:
            raise RuntimeError(f"multiple models under {root}: {candidates}; "
                               "set PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME")
    source = os.environ.get("PRIMUS_SOURCE_CHECKPOINT_DIR")
    if source and (Path(source) / "config.json").exists():
        return Path(source).resolve()
    raise RuntimeError("no model path: pass --model or mount the actor checkpoint")


def resolve_output(explicit: str | None, run_name: str) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    root = os.environ.get("PRIMUS_SAVE_CHECKPOINT_DIR") or os.environ.get(
        "PRIMUS_OSS_WORKSPACE_DIR") or "runs"
    return Path(root) / run_name


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def _state_dict(policy) -> dict:
    lora = {n: p.detach().clone() for n, p in policy.model.named_parameters()
            if p.requires_grad and ("lora_A" in n or "lora_B" in n)}
    value = {k: v.detach().clone() for k, v in policy.value_head.state_dict().items()}
    return {"lora": lora, "value_head": value}


def _restore(policy, snapshot: dict) -> None:
    named = dict(policy.model.named_parameters())
    with torch.no_grad():
        for name, tensor in snapshot["lora"].items():
            named[name].copy_(tensor.to(named[name].dtype))
        policy.value_head.load_state_dict(snapshot["value_head"])


def _delta(policy, snapshot: dict) -> dict:
    named = dict(policy.model.named_parameters())
    lora_delta = max(float((named[n] - t.to(named[n].dtype)).abs().max())
                     for n, t in snapshot["lora"].items())
    value_delta = max(float((v - snapshot["value_head"][k]).abs().max())
                      for k, v in policy.value_head.state_dict().items())
    return {"lora_max_abs_delta": lora_delta, "value_max_abs_delta": value_delta}


def _env_smoke(cfg: EnvConfig, env) -> dict:
    obs, info = env.reset(seed=0, options={"start": (0, 0), "goal": (cfg.cols - 1,
                                                                   cfg.rows - 1),
                                           "heading": 0.0})
    assert obs.shape == (cfg.obs_size, cfg.obs_size, 3), obs.shape
    heading0 = float(env.agent.dir)
    pos0 = env.agent_xy.copy()
    _, _, _, _, info_turn = env.step(0)
    turned = float(env.agent.dir) - heading0
    _, _, _, _, info_move = env.step(2)
    moved = float(np.linalg.norm(env.agent_xy - pos0))
    return {
        "obs_shape": list(obs.shape), "obs_dtype": str(obs.dtype),
        "turn_delta_deg": round(np.degrees(turned), 4),
        "move_distance": round(moved, 4),
        "target_visible_at_start": bool(info["target_visible"]),
        "delta_area_after_move": float(info_move["delta_area"]),
        "coverage_after": float(info_turn["coverage"]),
        "wall_segments": int(len(env.wall_segs)),
    }


def stage_preflight(policy, cfg: RunConfig, out: Path, envs: list) -> dict:
    env = envs[0]
    geometry = env.geometry
    report = {
        "stage": "preflight",
        "config_hash": cfg.config_hash(),
        "layout_sha256": geometry.layout_sha256,
        "layout_edges": len(geometry.edges),
        "walkable_area": geometry.walkable_area,
        "area_grid_reference": float(env.area_grid.a_ref),
        "lora_audit": policy.audit(),
        "env": _env_smoke(cfg.env, env),
    }
    tokenizer = policy.builder.tokenizer
    ids = policy.action_ids.tolist()
    report["action_token_ids"] = ids
    blank = np.zeros((cfg.env.obs_size, cfg.env.obs_size, 3), np.uint8)
    prompt = policy.builder.template([blank], [])
    report["action_boundary"] = check_action_boundary(tokenizer, prompt, ids)
    if not report["action_boundary"]["ok"]:
        raise RuntimeError(f"action-token boundary broken: {report['action_boundary']}")

    obs, _ = env.reset(seed=1, options={"start": (0, 0),
                                        "goal": (cfg.env.cols - 1, cfg.env.rows - 1),
                                        "heading": 0.0})
    frames = [obs]
    for action in (2, 0, 2, 1, 2):
        obs, _, terminated, truncated, _ = env.step(action)
        frames.append(obs)
        if terminated or truncated:
            break
    history = (frames[-cfg.sft.k:], [2, 0, 2][: max(0, len(frames[-cfg.sft.k:]) - 1)])
    policy.model.eval()
    with torch.no_grad():
        single = policy.forward_histories([history])
        twice = forward_grouped(policy, [history, history])
        repeated = policy.forward_histories([history])
    report["logits_shape"] = list(single.logits.shape)
    report["padding_logit_gap"] = float((twice.logits[0] - single.logits[0]).abs().max())
    report["repeat_logit_gap"] = float((repeated.logits - single.logits).abs().max())
    report["finite"] = bool(torch.isfinite(single.logits).all()
                            and torch.isfinite(single.value).all())

    policy.model.train()
    policy.value_head.train()
    labels = torch.tensor([1, 2], dtype=torch.long, device=single.logits.device)
    batch = policy.forward_histories([history, (frames[-3:], [2, 0][:2])])
    loss = F.cross_entropy(batch.logits, labels)
    loss.backward()
    grads = [p.grad for p in policy.lora_parameters()]
    report["grad_lora_tensors"] = len(grads)
    report["grad_nonzero"] = int(sum(1 for g in grads if g is not None and float(g.abs().sum()) > 0))
    frozen = [(n, p.grad) for n, p in policy.model.named_parameters()
              if not p.requires_grad and ("visual" in n or "vision" in n)]
    report["vision_frozen_params"] = len(frozen)
    report["vision_grads_none"] = all(g is None for _, g in frozen)
    report["loss"] = float(loss.detach())
    report["unexpected_trainable"] = policy.audit()["unexpected_trainable"]
    policy.zero_grad(set_to_none=True)
    policy.model.eval()
    model_cfg = Path(cfg.model.model_path) / "config.json"
    if model_cfg.exists():
        report["model_type"] = json.loads(model_cfg.read_text()).get("model_type")
    assert report["grad_nonzero"] > 0, "no LoRA gradient: backward through frozen blocks is broken"
    assert report["finite"], "non-finite logits/value"
    assert not report["unexpected_trainable"], report["unexpected_trainable"]
    _write(out / "preflight.json", report)
    log("preflight", {k: report[k] for k in
                      ("model_type", "action_token_ids", "grad_nonzero",
                       "padding_logit_gap", "repeat_logit_gap", "env")})
    return report


def stage_pilot(cfg: RunConfig, out: Path, env, episodes: int) -> dict:
    from .data import run_teacher_episode

    geometry = env.geometry
    rng = np.random.default_rng(cfg.data.seed)
    records = []
    started = time.time()
    for index in range(episodes):
        task = sample_task(geometry, cfg.env, rng)
        seed = int(rng.integers(1 << 31))
        while True:
            try:
                episode = run_teacher_episode(env, geometry, cfg.env, task, seed)
                break
            except ValueError as exc:
                if "placement rejected" not in str(exc):
                    raise
                task = sample_task(geometry, cfg.env, rng)
        records.append({key: episode[key] for key in
                        ("success", "discovered", "teacher_steps", "coverage_final",
                         "rooms_visited", "truncated", "teacher_failed",
                         "discovery_step", "start", "goal")})
        log("pilot", {"episode": index, "steps": episode["teacher_steps"],
                      "success": episode["success"],
                      "discovered": episode["discovered"],
                      "coverage": round(episode["coverage_final"], 4)})
    stats = episode_stats(records)
    stats["seconds"] = round(time.time() - started, 1)
    stats["png_bytes_per_frame"] = cfg.env.obs_size * cfg.env.obs_size * 3
    _write(out / "pilot" / "pilot.json", {"stats": stats, "episodes": records})
    log("pilot", stats)
    return stats


def stage_data(cfg: RunConfig, out: Path, episodes: int, workers: int,
               data_dir: str | None = None) -> dict:
    root = Path(data_dir) if data_dir else out / "data"
    result = collect_parallel(root, cfg.env, cfg.data, episodes, workers=workers,
                              seed=cfg.data.seed)
    records = load_episodes(root)
    stats = episode_stats(records)
    shards = sorted(root.glob("part-*/shard-*.tar"))
    stats["shards"] = len(shards)
    stats["shard_bytes"] = int(sum(p.stat().st_size for p in shards))
    stats["frames"] = int(sum(r["num_frames"] for r in records))
    pairs = {(tuple(r["start"]), tuple(r["goal"])) for r in records}
    splits = task_split(MazeGeometry(cfg.env), cfg.data)
    stats["split_counts"] = {
        name: sum(1 for pair in pairs if pair in set(splits[name]))
        for name in ("train", "val", "test")}
    stats["workers"] = workers
    _write(root / "stats.json", stats)
    log("data", stats)
    return stats


def _training_data(cfg: RunConfig, out: Path, data_dir: str | None = None):
    root = Path(data_dir) if data_dir else out / "data"
    records = load_episodes(root)
    if not records:
        raise RuntimeError(f"no episodes under {root}; run the data stage first")
    splits = task_split(MazeGeometry(cfg.env), cfg.data)
    store = FrameStore(root)
    return records, splits, store


def stage_sft(policy, cfg: RunConfig, out: Path, overfit: bool,
              max_updates: int, data_dir: str | None = None) -> dict:
    records, splits, store = _training_data(cfg, out, data_dir)
    train = make_samples(records, cfg.sft.k, splits, "train")
    val = make_samples(records, cfg.sft.k, splits, "val")
    if overfit:
        train = train[: cfg.sft.overfit_samples]
        budget = max_updates or 200
        per_epoch = max(1, len(train) // (cfg.sft.microbatch * cfg.sft.grad_accum))
        epochs = max(cfg.sft.epochs, -(-budget // per_epoch))
        cfg_sft = replace(cfg.sft, epochs=epochs, max_updates=budget)
        name = "overfit"
    else:
        cfg_sft = replace(cfg.sft, max_updates=max_updates)
        name = "sft"
    if not train:
        raise RuntimeError("no training samples; check the collected split")
    before = evaluate_samples(policy, train, store, str(policy.device), limit=128)
    result = train_sft(policy, train, cfg_sft, store, val or None,
                       max_updates=cfg_sft.max_updates)
    after = evaluate_samples(policy, train, store, str(policy.device), limit=128)
    path = out / "sft" / f"{name}.pt"
    save_adapter(policy, path, {"stage": name, "updates": result["updates"],
                                "config_hash": cfg.config_hash(),
                                "train_samples": len(train), "val_samples": len(val)})
    report = {"stage": name, "train_samples": len(train), "val_samples": len(val),
              "before": before, "after": after, "updates": result["updates"],
              "stopped": result.get("stopped"), "adapter": str(path)}
    _write(out / "sft" / f"{name}.json", report)
    log(name, {"updates": result["updates"], "before_acc": before.get("accuracy"),
               "after_acc": after.get("accuracy"), "after_ce": after.get("ce")})
    store.close()
    return report


def stage_eval(policy, cfg: RunConfig, out: Path, envs: list, split: str,
               episodes: int, mode: str, k: int, tag: str,
               max_steps: int | None = None) -> dict:
    geometry = envs[0].geometry
    splits = task_split(geometry, cfg.data)
    tasks = splits[split][:episodes]
    result = evaluate_policy(policy, envs, tasks, cfg.env, k, mode, seed=cfg.ppo.seed,
                             max_steps=max_steps)
    result["tag"] = tag
    _write(out / "eval" / f"{tag}.json", result)
    return result


def stage_ppo(policy, cfg: RunConfig, out: Path, n_envs: int, steps: int,
              rollout: int, envs: list, smoke: bool) -> dict:
    from .ppo import train_ppo

    splits = task_split(MazeGeometry(cfg.env), cfg.data)
    ppo_cfg = replace(cfg.ppo, n_envs=n_envs, total_steps=steps,
                      rollout_steps=rollout, save_every=0)
    before = _state_dict(policy)
    pool = envs[:n_envs]
    if len(pool) < n_envs:
        pool = pool + [make_env(cfg.env) for _ in range(n_envs - len(pool))]
    started = time.time()
    result = train_ppo(policy, pool, cfg.env, ppo_cfg, splits["train"], out / "ppo",
                       seed=cfg.ppo.seed,
                       save_adapter=lambda path, meta: save_adapter(policy, path, meta))
    delta = _delta(policy, before)
    report = {"stage": "ppo-smoke" if smoke else "ppo", "env_steps": result["env_steps"],
              "seconds": round(time.time() - started, 1), **delta,
              "history": result["history"][-5:]}
    path = out / "ppo" / ("smoke.pt" if smoke else "ppo.pt")
    save_adapter(policy, path, {"stage": report["stage"],
                                "env_steps": result["env_steps"],
                                "config_hash": cfg.config_hash()})
    report["adapter"] = str(path)
    _write(out / "ppo" / f"{report['stage']}.json", report)
    log(report["stage"], {k: report[k] for k in
                          ("env_steps", "lora_max_abs_delta", "value_max_abs_delta",
                           "seconds")})
    if delta["lora_max_abs_delta"] <= 0.0:
        raise RuntimeError("PPO did not move any LoRA tensor")
    return report


def _vllm_ppo_config(cfg: RunConfig, args, n_envs: int, steps: int,
                     rollout: int) -> object:
    return replace(cfg.ppo, n_envs=n_envs, total_steps=steps,
                   rollout_steps=rollout, save_every=cfg.ppo.save_every,
                   episode_cap=args.rl_episode_cap or cfg.ppo.episode_cap,
                   epochs=args.ppo_epochs or cfg.ppo.epochs,
                   trainer_offload=(getattr(args, "trainer_offload", False)
                                    or cfg.ppo.trainer_offload),
                   vllm_gpu_memory_utilization=(args.vllm_gpu_util
                                                or cfg.ppo.vllm_gpu_memory_utilization),
                   vllm_max_num_seqs=(getattr(args, "vllm_max_num_seqs", 0)
                                      or cfg.ppo.vllm_max_num_seqs))


def _local_merged(out: Path, name: str) -> Path:
    """Node-local merged-checkpoint dir: OSS mounts reject safetensors rewrites."""
    root = Path(os.environ.get("MWM_LOCAL_SCRATCH") or "/tmp")
    return root / "mwm_json_ppo" / f"{out.parent.name}__{out.name}" / name


def stage_ppo_vllm(policy, cfg: RunConfig, out: Path, n_envs: int, steps: int,
                   rollout: int, args) -> dict:
    """Online PPO whose rollouts are sampled by vLLM and trained on a torch copy."""
    from .ppo_vllm import train_ppo_vllm

    smoke = args.stage == "ppo-vllm-smoke"
    ppo_cfg = _vllm_ppo_config(cfg, args, n_envs, steps, rollout)
    splits = task_split(MazeGeometry(cfg.env), cfg.data)
    before = _state_dict(policy)
    started = time.time()
    result = train_ppo_vllm(policy, cfg.env, ppo_cfg, splits["train"],
                            out / "ppo_vllm", cfg.model.model_path,
                            seed=cfg.ppo.seed,
                            save_adapter=lambda path, meta: save_adapter(policy, path, meta),
                            merged_dir=_local_merged(out, "merged"))
    delta = _delta(policy, before)
    report = {"stage": "ppo-vllm-smoke" if smoke else "ppo-vllm",
              "env_steps": result["env_steps"], "updates": result["updates"],
              "seconds": round(time.time() - started, 1), **delta,
              "token_report": result["token_report"],
              "action_fraction": result["action_fraction"],
              "merged_dir": result["merged_dir"],
              "history": result["history"]}
    path = out / "ppo_vllm" / ("smoke.pt" if smoke else "ppo_vllm.pt")
    save_adapter(policy, path, {"stage": report["stage"],
                                "env_steps": result["env_steps"],
                                "config_hash": cfg.config_hash()})
    report["adapter"] = str(path)
    _write(out / "ppo_vllm" / f"{report['stage']}.json", report)
    log(report["stage"], {k: report[k] for k in
                          ("env_steps", "updates", "lora_max_abs_delta",
                           "value_max_abs_delta", "seconds", "token_report")})
    if delta["lora_max_abs_delta"] <= 0.0:
        raise RuntimeError("vLLM PPO did not move any LoRA tensor")
    return report


def stage_eval_vllm(policy, cfg: RunConfig, out: Path, episodes: int, tag: str,
                    args) -> dict:
    """Episodes on held-out pairs, every decision served by vLLM; temp 0 = greedy."""
    from .ppo_vllm import (VllmSampler, evaluate_vllm, export_merged_weights,
                          move_trainer)

    ppo_cfg = _vllm_ppo_config(cfg, args, cfg.ppo.n_envs, cfg.ppo.total_steps,
                               cfg.ppo.rollout_steps)
    merged = _local_merged(out, f"merged_{tag}")
    export = export_merged_weights(policy, cfg.model.model_path, merged)
    if ppo_cfg.trainer_offload:
        move_trainer(policy, torch.device("cpu"), log_payload)
    sampler = VllmSampler(merged, ppo_cfg)
    try:
        splits = task_split(MazeGeometry(cfg.env), cfg.data)
        offset = int(getattr(args, "eval_offset", 0) or 0)
        max_workers = int(getattr(args, "eval_workers", 0) or 0) or None
        result = evaluate_vllm(policy, sampler, cfg.env, ppo_cfg, splits["test"],
                               episodes, seed=cfg.ppo.seed,
                               temperature=float(getattr(args, "eval_temperature", 0.0)),
                               offset=offset, max_workers=max_workers,
                               logger=log_payload)
    finally:
        sampler.close()
    payload = {"tag": tag, "export": export,
               "eval_offset": offset, "eval_workers": max_workers, **result}
    _write(out / "eval" / f"ppo_vllm_{tag}.json", payload)
    log("ppo-vllm-eval", result["summary"])
    return payload


def log_payload(payload) -> None:
    if isinstance(payload, str):
        print(payload, flush=True)
    else:
        log("ppo-vllm", payload)


def _strip_arg(argv: list[str], flag: str) -> list[str]:
    kept: list[str] = []
    index = 0
    while index < len(argv):
        if argv[index] == flag:
            index += 2
            continue
        if argv[index].startswith(flag + "="):
            index += 1
            continue
        kept.append(argv[index])
        index += 1
    return kept


def _rank_gpu(rank: int, world: int) -> str:
    visible = [part.strip() for part in
               os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if part.strip()]
    return visible[rank] if len(visible) >= world else str(rank)


def launch_ranks(cfg: RunConfig, out_root: Path, args, argv: list[str]) -> dict:
    """Fork one single-GPU trainer per rank; rank 0's exit code decides the job."""
    world = int(args.nproc_per_node)
    out_root.mkdir(parents=True, exist_ok=True)
    base = _strip_arg(_strip_arg(list(argv), "--out"), "--nproc-per-node")
    repo = Path(__file__).resolve().parents[1]
    procs: dict[int, tuple[subprocess.Popen, object]] = {}
    for rank in range(world):
        out_rank = out_root / f"rank{rank}"
        eval_shard = args.stage == "ppo-vllm-eval"
        # eval shards must share the seed: arms pair up per (start, goal) only
        # when every rank selects the same permutation slice semantics
        seed = cfg.ppo.seed if eval_shard else cfg.ppo.seed + rank
        cmd = [sys.executable, "-m", "vlm_miniworld_lora_ppo.run_primus", *base,
               "--out", str(out_rank), "--ppo-seed", str(seed)]
        if eval_shard:
            start = args.eval_offset if args.eval_offset >= 0 else 0
            cmd += ["--eval-offset", str(start + rank * args.eval_episodes)]
        # per-rank paths (e.g. --adapter .../rank{rank}/ppo_vllm/ppo_vllm.pt)
        cmd = [part.replace("{rank}", str(rank)) for part in cmd]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = _rank_gpu(rank, world)
        env["VLM_PPO_RANK"] = str(rank)
        env["VLM_PPO_WORLD_SIZE"] = str(world)
        handle = (out_root / f"rank{rank}.log").open("ab", buffering=0)
        proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=handle,
                                stderr=subprocess.STDOUT)
        procs[rank] = (proc, handle)
        print(f"[launcher] rank{rank} pid={proc.pid} "
              f"gpu={env['CUDA_VISIBLE_DEVICES']} out={out_rank}", flush=True)
    _write(out_root / "launch.json",
           {"world_size": world, "argv": argv, "cwd": os.getcwd(),
            "time": time.time(),
            "ranks": {str(rank): {"pid": proc.pid, "gpu": _rank_gpu(rank, world)}
                      for rank, (proc, _) in procs.items()}})
    try:
        code0 = procs[0][0].wait()
    finally:
        for rank, (proc, _) in procs.items():
            if rank != 0 and proc.poll() is None:
                proc.terminate()
        for rank, (proc, handle) in procs.items():
            if rank != 0:
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.close()
    results = {str(rank): proc.returncode for rank, (proc, _) in procs.items()}
    _write(out_root / "summary.json",
           {"stage": args.stage, "launcher": results, "output": str(out_root)})
    print(f"[launcher] exits {results}", flush=True)
    if code0 != 0:
        raise SystemExit(code0)
    return {"stage": args.stage, "launcher": results, "output": str(out_root)}


def run(cfg: RunConfig, out: Path, stage: str, args) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.json")
    (out / "run.json").write_text(json.dumps({"argv": sys.argv, "cwd": os.getcwd(),
                                              "time": time.time()}, indent=2))
    needs_env = stage in ("preflight", "pilot", "eval", "ppo-smoke", "ppo", "all")
    env = make_env(cfg.env) if needs_env else None
    envs = ([env] + [make_env(cfg.env) for _ in range(max(0, args.n_envs - 1))]
            if needs_env else [])
    summary: dict = {"stage": stage, "output": str(out),
                     "model": cfg.model.model_path}
    policy = None
    if stage in ("preflight", "sft-overfit", "sft", "eval", "ppo-smoke", "ppo",
                 "all") + VLLM_STAGES:
        if stage in VLLM_STAGES:
            from .ppo_vllm import build_ppo_policy
            policy, info = build_ppo_policy(cfg.model, cfg.env)
        else:
            policy, info = build_policy(cfg.model)
        summary["model_class"] = info
        log("model", info)
        if args.adapter and stage != "eval":
            load_adapter(policy, args.adapter)
            summary["init_adapter"] = args.adapter
    if stage in VLLM_STAGES:
        if stage == "ppo-vllm-eval":
            tag = Path(args.adapter).stem if args.adapter else "base"
            summary["eval_ppo_vllm"] = stage_eval_vllm(
                policy, cfg, out, args.eval_episodes, tag, args)["summary"]
        else:
            smoke = stage == "ppo-vllm-smoke"
            n_envs = args.rl_n_envs or cfg.ppo.n_envs
            if smoke:
                n_envs = min(4, n_envs)
            steps = args.smoke_steps if smoke else args.ppo_steps
            rollout = args.smoke_rollout if smoke else args.rollout_steps
            summary["ppo_vllm"] = stage_ppo_vllm(policy, cfg, out, n_envs,
                                                 steps, rollout, args)
            if smoke:
                summary["eval_ppo_vllm_smoke"] = stage_eval_vllm(
                    policy, cfg, out, min(4, args.eval_episodes), "smoke", args)["summary"]
        _write(out / "summary.json", summary)
        return summary
    if stage == "eval":
        if args.adapter:
            load_adapter(policy, args.adapter)
        tag = Path(args.adapter).stem if args.adapter else "base"
        summary["eval"] = stage_eval(policy, cfg, out, envs, args.split,
                                     args.eval_episodes, args.mode, args.k, tag,
                                     args.eval_max_steps)["summary"]
        _write(out / "summary.json", summary)
        for item in envs:
            item.close()
        return summary
    if stage in ("preflight", "all"):
        summary["preflight"] = stage_preflight(policy, cfg, out, envs)
    if stage in ("pilot", "all"):
        summary["pilot"] = stage_pilot(cfg, out, env, args.pilot_episodes)
    if stage in ("data", "all"):
        summary["data"] = stage_data(cfg, out, args.data_episodes, args.workers,
                                     args.data_dir)
        summary["data"]["root"] = args.data_dir or str(out / "data")
    if stage in ("eval", "all"):
        summary["eval_base"] = stage_eval(policy, cfg, out, envs, "test",
                                          args.eval_episodes, args.mode, args.k,
                                          "base", args.eval_max_steps)["summary"]
    if stage in ("sft-overfit", "all"):
        base = _state_dict(policy)
        summary["overfit"] = stage_sft(policy, cfg, out, True, args.overfit_updates,
                                       args.data_dir)
        _restore(policy, base)
    if stage in ("sft", "all"):
        summary["sft"] = stage_sft(policy, cfg, out, False, args.sft_updates,
                                   args.data_dir)
    if stage in ("eval", "all"):
        summary["eval_sft"] = stage_eval(policy, cfg, out, envs, "test",
                                         args.eval_episodes, args.mode, args.k,
                                         "sft", args.eval_max_steps)["summary"]
    if stage in ("ppo-smoke", "all"):
        sft_state = _state_dict(policy)
        summary["ppo_smoke"] = stage_ppo(policy, cfg, out, min(2, args.n_envs),
                                         args.smoke_steps, args.smoke_rollout,
                                         envs, True)
        _restore(policy, sft_state)
    if stage in ("ppo", "all"):
        summary["ppo"] = stage_ppo(policy, cfg, out, args.n_envs, args.ppo_steps,
                                   args.rollout_steps, envs, False)
    if stage in ("eval", "all"):
        summary["eval_ppo"] = stage_eval(policy, cfg, out, envs, "test",
                                         args.eval_episodes, args.mode, args.k,
                                         "ppo", args.eval_max_steps)["summary"]
    _write(out / "summary.json", summary)
    for item in envs:
        item.close()
    return summary


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="MiniWorld Qwen3.5 LoRA SFT->PPO")
    parser.add_argument("--stage", default="all", choices=STAGES)
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--run-name", default="miniworld_qwen35_lora_ppo_r1")
    parser.add_argument("--pilot-episodes", type=int, default=16)
    parser.add_argument("--data-episodes", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overfit-updates", type=int, default=200)
    parser.add_argument("--sft-updates", type=int, default=0)
    parser.add_argument("--sft-epochs", type=int, default=None)
    parser.add_argument("--ppo-steps", type=int, default=16384)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--smoke-steps", type=int, default=32)
    parser.add_argument("--smoke-rollout", type=int, default=16)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--rl-n-envs", type=int, default=0,
                        help="parallel RL envs for ppo-vllm; 0 uses ppo.n_envs (32)")
    parser.add_argument("--rl-episode-cap", type=int, default=0,
                        help="RL episode step cap; 0 uses ppo.episode_cap (4096)")
    parser.add_argument("--forward-step", type=float, default=0.0,
                        help="forward step in metres; 0 uses env.forward_step (0.5)")
    parser.add_argument("--turn-step", type=float, default=0.0,
                        help="turn step in degrees; 0 uses env.turn_step_deg (45)")
    parser.add_argument("--step-penalty", type=float, default=None,
                        help="time-cost coefficient (total = coef * steps / cap); "
                             "default env.step_penalty (0.2)")
    parser.add_argument("--ppo-epochs", type=int, default=0,
                        help="PPO epochs per update; 0 uses ppo.epochs")
    parser.add_argument("--vllm-gpu-util", type=float, default=0.0,
                        help="vLLM memory fraction; 0 uses ppo.vllm_gpu_memory_utilization")
    parser.add_argument("--vllm-max-num-seqs", type=int, default=0,
                        help="vLLM max concurrent sequences; 0 keeps the engine "
                             "default (1024). GDN checkpoints need this lowered "
                             "when the card's KV budget yields fewer Mamba blocks")
    parser.add_argument("--trainer-offload", action="store_true",
                        help="park the torch trainer on the host while vLLM runs; "
                             "needed when one checkpoint nearly fills the card")
    parser.add_argument("--eval-episodes", type=int, default=12)
    parser.add_argument("--eval-temperature", type=float, default=0.0,
                        help="vLLM sampling temperature for eval; 0 = greedy argmax")
    parser.add_argument("--eval-offset", type=int, default=-1,
                        help="start index into the seeded held-out permutation "
                             "for ppo-vllm-eval; -1 auto-shards across ranks "
                             "(rank r starts at r * eval-episodes); with an "
                             "explicit offset and N ranks, rank r starts at "
                             "offset + r * eval-episodes")
    parser.add_argument("--eval-workers", type=int, default=0,
                        help="parallel eval envs per rank; 0 uses ppo.n_envs")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--eval-max-steps", type=int, default=None)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--mode", default="argmax", choices=["argmax", "sample"])
    parser.add_argument("--sft-k", type=int, default=None)
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--data-dir", default=None,
                        help="episode/frame root; defaults to <out>/data, point it "
                             "at local scratch to keep PNG tars off shared storage")
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--ppo-seed", type=int, default=None,
                        help="PPO/env seed; default ppo.seed. The launcher offsets "
                             "it per rank so ranks do not replay identical rollouts")
    parser.add_argument("--nproc-per-node", type=int, default=1,
                        help="fork N single-GPU processes; rank r trains in "
                             "<out>/rank<r> with seed ppo.seed + r")
    args = parser.parse_args(argv)
    if args.nproc_per_node == 1 and args.eval_offset < 0:
        args.eval_offset = 0  # single-process runs start at the permutation head

    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    overrides: dict = {}
    if args.stage not in ("pilot", "data") or args.model:
        overrides["model.model_path"] = str(resolve_model_path(args.model))
    if args.sft_k:
        overrides["sft.k"] = args.sft_k
    if args.sft_epochs is not None:
        overrides["sft.epochs"] = args.sft_epochs
    if args.data_seed is not None:
        overrides["data.seed"] = args.data_seed
    if args.forward_step:
        overrides["env.forward_step"] = args.forward_step
    if args.turn_step:
        overrides["env.turn_step_deg"] = args.turn_step
    if args.step_penalty is not None:
        overrides["env.step_penalty"] = args.step_penalty
    if args.ppo_seed is not None:
        overrides["ppo.seed"] = args.ppo_seed
    cfg = load_config(args.config, overrides)
    cfg.validate()
    out = resolve_output(args.out, args.run_name)
    if args.nproc_per_node > 1:
        raw = list(argv) if argv is not None else sys.argv[1:]
        return launch_ranks(cfg, out, args, raw)
    try:
        return run(cfg, out, args.stage, args)
    except Exception:
        traceback.print_exc()
        _write(out / "failure.json", {"stage": args.stage, "argv": sys.argv,
                                      "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
