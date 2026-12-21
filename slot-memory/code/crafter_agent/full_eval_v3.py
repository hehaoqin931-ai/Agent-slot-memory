"""Full within-seed learning/evaluation protocol for unified Crafter v3.

Each ``(memory backend, seed)`` task first spends ``pretrain_episodes`` episodes
updating its memory on the seed's layout, then runs ``eval_episodes`` episodes
on the same layout with the learned memory frozen by default. Tasks are
independent streams and can be sharded across GPUs or jobs.
"""
import argparse
import asyncio
import csv
from collections import defaultdict
from dataclasses import fields
import json
import os
from pathlib import Path
import traceback
from statistics import mean, pstdev

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator
import torch

from crafter_vlm_memory.vlm.client import MockVLMClient, OpenAICompatibleClient

from .unified import BACKENDS, WRITERS, MeasuredWriter, _resolved, _validate_agent
from .unified_v3 import MockActorTransport
from .src.agent.config import load_yaml
from .src.agent.continual_and_probe_runner import ContinualAndProbeRunner
from .src.agent.within_seed_runner import _dump
from .src.core.state_card_and_memory_api import CanonicalFactEmbedder
from .src.env.unified_crafter import UnifiedCrafterEnv
from .src.eval.stats import paired_difference
from .src.memory.embedder import build_embedder
from .src.memory.fact_card_baselines import FactCardTextMemory
from .src.memory.selective_rollout_readout import ReadoutConfig, SphericalSlotMemory
from .src.memory.spherical_slot_map import SphericalSlotConfig
from .src.memory.unified_baselines import NoMemory
from .src.vlm.client import VLMClient
from .src.vlm.decoupled_summary_and_actor import DecoupledActor, MockSummaryTransport, SummaryVLM
from .src.vlm.unified_cognitive_loop import OutputBudgetPolicy

BASE = Path(__file__).parent / "configs" / "unified_v3_full_eval.yaml"

CURVE_METRICS = [
    "unlocked_count", "crafter_score", "total_reward", "mean_reward", "survival_steps",
    "dead", "invalid_action_rate", "parse_error_rate", "avg_memory_tokens",
]
CURVE_COLUMNS = [
    "arm", "seed", "phase", "episode_id", "episode_in_phase", "memory_updated",
    "unlocked_count", "crafter_score", "total_reward", "mean_reward", "survival_steps",
    "dead", "invalid_action_rate", "parse_error_rate", "decision_parse_error_rate",
    "perception_parse_error_rate", "avg_memory_tokens", "tool_call_rate", "wall_seconds",
    "memory_optimizer_steps", "memory_observed_edges", "memory_episode_replay_updates",
    "memory_loss_before", "memory_loss_after", "memory_top1", "memory_active_slot_ratio",
    "memory_util_mean_norm", "memory_changed_top1",
    "memory_active_records", "writer_requests", "writer_failures", "writer_prompt_tokens",
    "writer_completion_tokens",
]


class FullEvalSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seeds: list[int] = Field(min_length=1)
    arms: list[str] = Field(min_length=1)
    pretrain_episodes: int = Field(ge=1)
    eval_episodes: int = Field(ge=1)
    max_steps_per_episode: int = Field(ge=1)
    update_memory_during_eval: bool = False

    @field_validator("seeds")
    @classmethod
    def validate_seeds(cls, value):
        if len(set(value)) != len(value) or min(value) < 0:
            raise ValueError("Seeds must be distinct nonnegative integers")
        return value

    @field_validator("arms")
    @classmethod
    def validate_arms(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("Arms must be distinct")
        unknown = [arm for arm in value if arm not in BACKENDS]
        if unknown:
            raise ValueError(f"Unknown memory arm(s): {unknown}")
        return value


def _metric(episode, key):
    if key == "dead":
        return float(bool(episode.get("dead", False)))
    value = episode.get(key)
    return float(value) if value is not None else 0.0


def _curve_row(report, arm, seed):
    row = {
        "arm": arm, "seed": seed, "phase": report.get("phase"),
        "episode_id": report.get("episode_id"),
        "episode_in_phase": report.get("episode_in_phase"),
        "memory_updated": report.get("memory_updated"),
    }
    for key in (
        "unlocked_count", "crafter_score", "total_reward", "mean_reward", "survival_steps",
        "dead", "invalid_action_rate", "parse_error_rate", "decision_parse_error_rate",
        "perception_parse_error_rate", "avg_memory_tokens", "tool_call_rate", "wall_seconds",
    ):
        row[key] = report.get(key)
    memory = report.get("memory") or {}
    writer = report.get("writer") or {}
    row["memory_optimizer_steps"] = memory.get("optimizer_steps")
    row["memory_observed_edges"] = memory.get("observed_edges")
    row["memory_episode_replay_updates"] = memory.get("episode_replay_updates")
    row["memory_loss_before"] = memory.get("loss_before")
    row["memory_loss_after"] = memory.get("loss_after")
    row["memory_top1"] = memory.get("top1")
    row["memory_active_slot_ratio"] = memory.get("active_slot_ratio")
    row["memory_util_mean_norm"] = memory.get("util_mean_norm")
    row["memory_changed_top1"] = memory.get("changed_top1")
    row["memory_active_records"] = memory.get("active_records")
    row["writer_requests"] = writer.get("requests")
    row["writer_failures"] = writer.get("failures")
    row["writer_prompt_tokens"] = writer.get("prompt_tokens")
    row["writer_completion_tokens"] = writer.get("completion_tokens")
    return row


def select_tasks(arms, seeds, task_shard_index=0, task_shard_count=1,
                 local_shard_index=0, local_shard_count=1):
    if not 0 <= task_shard_index < task_shard_count:
        raise ValueError("Invalid task shard index/count")
    if not 0 <= local_shard_index < local_shard_count:
        raise ValueError("Invalid local shard index/count")
    tasks = [(arm, seed) for arm in arms for seed in seeds]
    sharded = [task for index, task in enumerate(tasks) if index % task_shard_count == task_shard_index]
    return [task for index, task in enumerate(sharded) if index % local_shard_count == local_shard_index]


async def run_worker(args):
    config = load_yaml([BASE, *args.config])
    spec_data = FullEvalSpec.model_validate(config["full_eval"]).model_dump()
    for value, key in (
        (args.seeds, "seeds"), (args.arms, "arms"),
        (args.pretrain_episodes, "pretrain_episodes"),
        (args.eval_episodes, "eval_episodes"),
        (args.steps, "max_steps_per_episode"),
    ):
        if value is not None:
            spec_data[key] = value
    if args.update_memory_during_eval is not None:
        spec_data["update_memory_during_eval"] = args.update_memory_during_eval
    spec = FullEvalSpec.model_validate(spec_data)
    if args.embedder is not None:
        config["memory"]["embedder"] = args.embedder
    if args.mode is not None:
        config["vlm"]["invocation_mode"] = args.mode
    if args.thinking is not None:
        config["vlm"]["enable_thinking"] = args.thinking
    if args.base_url is not None:
        config["vlm"]["base_url"] = args.base_url
    if args.summary_base_url is not None:
        config["summary"]["base_url"] = args.summary_base_url

    output = Path(args.output)
    persistent = os.getenv("PRIMUS_SAVE_CHECKPOINT_DIR")
    if persistent and not output.resolve().is_relative_to(Path(persistent).resolve()):
        raise ValueError("Primus output must be a fresh directory under PRIMUS_SAVE_CHECKPOINT_DIR")
    output.mkdir(parents=True, exist_ok=True)

    vlm, mem = config["vlm"], config["memory"]
    obs, summary_options = config["observation"], config["summary"]
    if obs["visual_anchor_mode"] != "none":
        raise ValueError("v3 full evaluation uses the pure-text state representation")
    for arm in spec.arms:
        _validate_agent({**mem, "backend": arm}, vlm)
    if not 0 <= mem["exact_cos_threshold"] <= 1 or not 0 <= mem["exact_jaccard_threshold"] <= 1:
        raise ValueError("State matching thresholds must be in [0, 1]")
    if int(summary_options["tokens"]) < 1 or obs["summary_recent_action_window"] < 1 or obs["summary_known_entities_cap"] < 1:
        raise ValueError("Summary context and output budgets must be positive")

    if args.smoke or args.mock:
        torch.set_num_threads(min(2, torch.get_num_threads()))
        config["slot_memory"].update(memory_batch=2, online_replay_steps=1,
                                     episode_replay_steps=3, replay_batch_size=8, warmup_steps=1)
    slot_cfg = SphericalSlotConfig.model_validate(config["slot_memory"])
    readout_cfg = ReadoutConfig.model_validate(config["readout"])
    budget_fields = {item.name: vlm[item.name] for item in fields(OutputBudgetPolicy) if item.name in vlm}
    budget = OutputBudgetPolicy(**{**budget_fields, "enforce_thinking_budget": vlm["backend"] == "vllm"})
    has_memory_arm = any(arm != "none" for arm in spec.arms)
    effective_embedder = ("lexical-hash-v1" if args.mock else mem["embedder"]) if has_memory_arm else None
    shared_embed = build_embedder(effective_embedder) if effective_embedder is not None else None

    writer_model = model = summary_model = "scripted-mock"
    if args.mock:
        actor_transport = MockActorTransport()
        summary_transport = MockSummaryTransport()
        url = "mock://vllm"
        def token_count(text):
            return len(text.encode("utf-8"))
    else:
        from transformers import AutoTokenizer

        model, url = _resolved(vlm["model"]), _resolved(vlm["base_url"])
        summary_model = _resolved(summary_options.get("model", os.getenv("SUMMARY_VLM_MODEL") or model))
        summary_url = _resolved(summary_options.get("base_url", os.getenv("SUMMARY_VLM_BASE_URL") or url))
        tokenizer = AutoTokenizer.from_pretrained(_resolved(vlm["tokenizer"]), local_files_only=True)
        writer_model = _resolved(vlm.get("writer_model", model))
        actor_transport = VLMClient(
            model, url, backend=vlm["backend"], timeout=300, max_attempts=6)
        summary_transport = VLMClient(
            summary_model, summary_url, backend=vlm["backend"], timeout=300, max_attempts=6)
        def token_count(text):
            return len(tokenizer.encode(text, add_special_tokens=False))

    def make_stack(arm, seed):
        writer = None
        if arm == "none":
            memory = NoMemory()
        else:
            embed = CanonicalFactEmbedder(shared_embed)
            if arm == "slot_memory":
                memory = SphericalSlotMemory(
                    slot_cfg.model_copy(update={"seed": seed}), readout_cfg, embed,
                    exact_cos=mem["exact_cos_threshold"],
                    exact_jaccard=mem["exact_jaccard_threshold"],
                )
            else:
                if arm in WRITERS:
                    writer = MeasuredWriter(
                        MockVLMClient() if args.mock else OpenAICompatibleClient(
                            writer_model, url, api_key=actor_transport.key,
                            timeout_s=300, enable_thinking=False, max_transport_attempts=6,
                        )
                    )
                memory = FactCardTextMemory(arm, embed, writer, {**mem, "backend": arm})
        summary = SummaryVLM(
            summary_transport, domain=obs["domain"], goal=obs["goal"],
            recent_window=obs["summary_recent_action_window"],
            entity_cap=obs["summary_known_entities_cap"],
            tokens=int(summary_options["tokens"]),
            thinking=summary_options["enable_thinking"],
            enforce_thinking_budget=vlm["backend"] == "vllm",
            max_retries=int(summary_options.get("max_retries", 1)),
        )
        actor = DecoupledActor(
            actor_transport, memory, summary=summary,
            actor_image_frames=int(vlm.get("actor_image_frames", 4)),
            invocation_mode=vlm["invocation_mode"], budget_policy=budget,
            count_tokens=token_count, memory_budget=mem["total_memory_budget_tokens"],
            max_react_turns=vlm["max_react_turns"],
            max_retries_per_turn=vlm["max_retries_per_turn"],
            enable_recall=mem["enable_recall"],
        )
        return memory, actor, writer

    runner = ContinualAndProbeRunner(
        UnifiedCrafterEnv, lambda _: None, seed_workers=1,
        max_steps=spec.max_steps_per_episode, output=output,
    )

    async def run_task(arm, seed):
        task_dir = output / "streams" / arm / f"seed-{seed}"
        task_dir.mkdir(parents=True, exist_ok=False)
        memory, actor, writer = make_stack(arm, seed)
        env = UnifiedCrafterEnv(spec.max_steps_per_episode)
        episodes = []
        curve_path = task_dir / "learning_curve.jsonl"
        _dump(task_dir / "run.json", {
            "framework": "v3_full_eval", "arm": arm, "seed": seed,
            "spec": spec.model_dump(), "memory": {**mem, "backend": arm},
            "effective_embedder": effective_embedder, "slot_memory": slot_cfg.model_dump(),
            "readout": readout_cfg.model_dump(), "observation": obs, "model": model,
            "summary_model": summary_model, "writer_model": writer_model if arm in WRITERS else None,
            "thinking_param_supported": actor_transport.thinking_param_supported,
            "summary_thinking_param_supported": summary_transport.thinking_param_supported,
            "vlm": {key: vlm[key] for key in ("invocation_mode", "enable_thinking",
                                               "temperature", "thinking_budget")},
            "mock": args.mock,
        })
        try:
            total = spec.pretrain_episodes + spec.eval_episodes
            for episode_id in range(total):
                phase = "pretrain" if episode_id < spec.pretrain_episodes else "eval"
                episode_in_phase = (episode_id if phase == "pretrain"
                                    else episode_id - spec.pretrain_episodes)
                learn = phase == "pretrain" or spec.update_memory_during_eval
                memory.reset(clear_all=episode_id == 0)
                report = await runner._episode(
                    env, actor, memory, writer, seed, episode_id, task_dir,
                    stream_seed=seed, learn=learn, phase=phase, episode_in_phase=episode_in_phase,
                )
                episodes.append(report)
                row = _curve_row(report, arm, seed)
                with curve_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(json.dumps({
                    "event": "full_eval_episode", "arm": arm, "seed": seed,
                    "phase": phase, "episode_in_phase": episode_in_phase,
                    "unlocked_count": report["unlocked_count"],
                    "crafter_score": report["crafter_score"],
                    "total_reward": report["total_reward"],
                    "survival_steps": report["survival_steps"],
                    "wall_seconds": round(report["wall_seconds"], 2),
                }), flush=True)
                if phase == "pretrain" and episode_id == spec.pretrain_episodes - 1 and hasattr(memory, "save") and not args.mock:
                    memory.save(task_dir / "slot_memory_pretrain.pt")
            _dump(task_dir / "summary.json", {
                "arm": arm, "seed": seed,
                "pretrain_episodes": spec.pretrain_episodes,
                "eval_episodes": spec.eval_episodes,
                "update_memory_during_eval": spec.update_memory_during_eval,
                "episodes": episodes,
            })
        finally:
            env.close()

    tasks = select_tasks(
        spec.arms, spec.seeds, args.task_shard_index, args.task_shard_count,
        args.local_shard_index, args.local_shard_count,
    )
    print(json.dumps({
        "event": "full_eval_worker_start", "tasks": len(tasks),
        "task_shard_index": args.task_shard_index, "task_shard_count": args.task_shard_count,
        "local_shard_index": args.local_shard_index, "local_shard_count": args.local_shard_count,
        "workers": args.workers, "mock": args.mock,
    }), flush=True)

    semaphore = asyncio.Semaphore(args.workers)

    async def guarded(arm, seed):
        async with semaphore:
            print(json.dumps({"event": "full_eval_task_start", "arm": arm, "seed": seed}), flush=True)
            try:
                if args.task_timeout_s > 0:
                    await asyncio.wait_for(run_task(arm, seed), timeout=args.task_timeout_s)
                else:
                    await run_task(arm, seed)
            except Exception as error:
                errors = output / "errors"
                errors.mkdir(exist_ok=True)
                _dump(errors / f"{arm}_seed-{seed}.json", {
                    "arm": arm, "seed": seed,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                })
                print(f"FULL_EVAL_TASK_ERROR {arm} seed={seed} {type(error).__name__}: {error}",
                      flush=True)
                print(traceback.format_exc(), flush=True)
                return False
            print(json.dumps({"event": "full_eval_task_done", "arm": arm, "seed": seed}), flush=True)
            return True

    try:
        outcomes = await asyncio.gather(*(guarded(arm, seed) for arm, seed in tasks))
    finally:
        await actor_transport.close()
        if summary_transport is not actor_transport:
            await summary_transport.close()
    return all(outcomes)


def _discover_summaries(roots):
    summaries = {}
    for root in roots:
        for path in sorted(Path(root).glob("streams/*/seed-*/summary.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            arm, seed = data["arm"], int(data["seed"])
            key = (arm, seed)
            if key in summaries:
                raise ValueError(f"Duplicate result for {arm} seed={seed}: {path} and {summaries[key][0]}")
            summaries[key] = (path, data)
    return summaries


def _distribution(values):
    array = np.asarray(values, dtype=float)
    n = len(array)
    if n == 0:
        return {"n": 0}
    if n == 1:
        ci_low = ci_high = float(array[0])
    else:
        rng = np.random.default_rng(0)
        boot = rng.choice(array, size=(4000, n), replace=True).mean(axis=1)
        ci_low, ci_high = np.quantile(boot, [0.025, 0.975]).tolist()
    return {
        "n": n, "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(array)), "min": float(array.min()), "max": float(array.max()),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
    }


def aggregate(inputs, output, *, expected_seeds=None, expected_arms=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summaries = _discover_summaries(inputs)
    if expected_seeds is None or expected_arms is None:
        present_arms = sorted({arm for arm, _ in summaries})
        present_seeds = sorted({seed for _, seed in summaries})
        expected_arms = expected_arms or present_arms
        expected_seeds = expected_seeds or present_seeds
    missing = [{"arm": arm, "seed": seed} for arm in expected_arms for seed in expected_seeds
               if (arm, seed) not in summaries]

    curve_rows = []
    for (arm, seed), (_, data) in sorted(summaries.items()):
        for episode in data["episodes"]:
            row = {key: None for key in CURVE_COLUMNS}
            row.update({
                "arm": arm, "seed": seed, "phase": episode.get("phase"),
                "episode_id": episode.get("episode_id"),
                "episode_in_phase": episode.get("episode_in_phase"),
                "memory_updated": episode.get("memory_updated"),
            })
            for key in CURVE_COLUMNS:
                if key in row and row[key] is not None:
                    continue
                if key in episode and key not in {"arm", "seed"}:
                    row[key] = episode[key]
            memory = episode.get("memory") or {}
            writer = episode.get("writer") or {}
            for key, source in (
                ("memory_optimizer_steps", "optimizer_steps"),
                ("memory_observed_edges", "observed_edges"),
                ("memory_episode_replay_updates", "episode_replay_updates"),
                ("memory_loss_before", "loss_before"),
                ("memory_loss_after", "loss_after"),
                ("memory_top1", "top1"),
                ("memory_active_slot_ratio", "active_slot_ratio"),
                ("memory_util_mean_norm", "util_mean_norm"),
                ("memory_changed_top1", "changed_top1"),
                ("memory_active_records", "active_records"),
            ):
                row[key] = memory.get(source)
            for key in ("writer_requests", "writer_failures", "writer_prompt_tokens", "writer_completion_tokens"):
                row[key] = writer.get(key.split("_", 1)[1]) if writer else None
            curve_rows.append(row)

    with (output / "learning_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        writer.writerows(curve_rows)

    grouped = defaultdict(lambda: defaultdict(list))
    for row in curve_rows:
        grouped[(row["arm"], row["phase"])][row["episode_in_phase"]].append(row)
    aggregate_columns = ["arm", "phase", "episode_in_phase", "n_seeds"]
    for metric in CURVE_METRICS:
        aggregate_columns += [f"{metric}_mean", f"{metric}_std"]
    with (output / "learning_curve_aggregate.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate_columns)
        writer.writeheader()
        for (arm, phase), episodes in sorted(grouped.items()):
            for episode_in_phase in sorted(episodes, key=lambda value: (value is None, value)):
                rows = episodes[episode_in_phase]
                row = {"arm": arm, "phase": phase, "episode_in_phase": episode_in_phase,
                       "n_seeds": len({item["seed"] for item in rows})}
                for metric in CURVE_METRICS:
                    values = [float(item[metric]) for item in rows if item.get(metric) is not None]
                    row[f"{metric}_mean"] = mean(values) if values else None
                    row[f"{metric}_std"] = pstdev(values) if len(values) > 1 else 0.0 if values else None
                writer.writerow(row)

    by_arm = {}
    for arm in sorted({arm for arm, _ in summaries}):
        task_rows = sorted(
            ((seed, data) for (item_arm, seed), (_, data) in summaries.items() if item_arm == arm),
            key=lambda item: item[0],
        )
        curve = {}
        for metric in CURVE_METRICS:
            per_episode = defaultdict(list)
            for _, data in task_rows:
                for episode in data["episodes"]:
                    if episode.get("phase") == "pretrain":
                        per_episode[episode.get("episode_in_phase", episode.get("episode_id"))].append(
                            _metric(episode, metric))
            episode_ids = sorted(per_episode)
            curve[metric] = {
                "episode": episode_ids,
                "mean": [mean(per_episode[i]) for i in episode_ids],
                "std": [pstdev(per_episode[i]) if len(per_episode[i]) > 1 else 0.0 for i in episode_ids],
            }
        per_seed, pretrain_last_values = {}, defaultdict(list)
        for seed, data in task_rows:
            pretrain = [ep for ep in data["episodes"] if ep.get("phase") == "pretrain"]
            eval_episodes = [ep for ep in data["episodes"] if ep.get("phase") == "eval"]
            if pretrain:
                for metric in CURVE_METRICS:
                    pretrain_last_values[metric].append(_metric(pretrain[-1], metric))
            per_seed[str(seed)] = {
                "n_eval_episodes": len(eval_episodes),
                "episode_mean": ({metric: mean(_metric(ep, metric) for ep in eval_episodes)
                                  for metric in CURVE_METRICS} if eval_episodes else
                                 {metric: 0.0 for metric in CURVE_METRICS}),
                "last_episode": ({metric: _metric(eval_episodes[-1], metric) for metric in CURVE_METRICS}
                                 if eval_episodes else {}),
            }
        distributions = {
            metric: _distribution([per_seed[str(seed)]["episode_mean"][metric] for seed, _ in task_rows])
            for metric in CURVE_METRICS
        }
        by_arm[arm] = {
            "seeds": [seed for seed, _ in task_rows],
            "pretrain_learning_curve": curve,
            "pretrain_last_episode": {metric: _distribution(pretrain_last_values[metric])
                                      for metric in CURVE_METRICS},
            "eval": {"per_seed": per_seed, "distribution": distributions},
        }

    if "none" in by_arm:
        none_seeds = by_arm["none"]["seeds"]
        for arm, entry in by_arm.items():
            if arm == "none":
                continue
            common = sorted(set(none_seeds) & set(entry["seeds"]))
            if not common:
                continue
            paired = {}
            for metric in CURVE_METRICS:
                left = [by_arm[arm]["eval"]["per_seed"][str(seed)]["episode_mean"][metric] for seed in common]
                right = [by_arm["none"]["eval"]["per_seed"][str(seed)]["episode_mean"][metric] for seed in common]
                paired[metric] = paired_difference(left, right)
            entry["paired_vs_none"] = paired

    eval_rows = []
    distribution_rows = []
    for arm, entry in sorted(by_arm.items()):
        for seed_text, values in sorted(entry["eval"]["per_seed"].items(), key=lambda item: int(item[0])):
            row = {"arm": arm, "seed": int(seed_text),
                   "n_eval_episodes": values["n_eval_episodes"]}
            row.update(values["episode_mean"])
            eval_rows.append(row)
        for metric, values in entry["eval"]["distribution"].items():
            distribution_rows.append({"arm": arm, "metric": metric, **values})
    with (output / "eval_by_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        fields_ = ["arm", "seed", "n_eval_episodes", *CURVE_METRICS]
        writer = csv.DictWriter(handle, fieldnames=fields_)
        writer.writeheader()
        writer.writerows(eval_rows)
    with (output / "eval_arm_distribution.csv").open("w", newline="", encoding="utf-8") as handle:
        fields_ = ["arm", "metric", "n", "mean", "std", "median", "min", "max", "ci_low", "ci_high"]
        writer = csv.DictWriter(handle, fieldnames=fields_)
        writer.writeheader()
        writer.writerows(distribution_rows)

    result = {
        "inputs": [str(Path(path)) for path in inputs],
        "expected": {"seeds": expected_seeds, "arms": expected_arms},
        "available_tasks": [{"arm": arm, "seed": seed} for arm, seed in sorted(summaries)],
        "missing_tasks": missing,
        "by_arm": by_arm,
        "columns": {"learning_curve": CURVE_COLUMNS, "metrics": CURVE_METRICS},
    }
    _dump(output / "full_eval_summary.json", result)
    print(json.dumps({
        "event": "full_eval_aggregate", "tasks": len(summaries),
        "missing_tasks": len(missing), "output": str(output),
    }), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    worker = sub.add_parser("worker", help="Run a shard of full-evaluation tasks.")
    worker.add_argument("--config", action="append", type=Path, default=[])
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--seeds", type=int, nargs="+")
    worker.add_argument("--arms", nargs="+", choices=BACKENDS)
    worker.add_argument("--pretrain-episodes", type=int)
    worker.add_argument("--eval-episodes", type=int)
    worker.add_argument("--steps", type=int)
    worker.add_argument("--workers", type=int, default=4)
    worker.add_argument("--base-url")
    worker.add_argument("--summary-base-url")
    worker.add_argument("--embedder", choices=("all-MiniLM-L6-v2", "lexical-hash-v1"))
    worker.add_argument("--mode", choices=("auto_inject", "react"))
    worker.add_argument("--thinking", action=argparse.BooleanOptionalAction)
    worker.add_argument("--update-memory-during-eval", action=argparse.BooleanOptionalAction)
    worker.add_argument("--mock", action="store_true")
    worker.add_argument("--smoke", action="store_true")
    worker.add_argument("--task-shard-index", type=int, default=0)
    worker.add_argument("--task-shard-count", type=int, default=1)
    worker.add_argument("--local-shard-index", type=int, default=0)
    worker.add_argument("--local-shard-count", type=int, default=1)
    worker.add_argument("--task-timeout-s", type=float, default=0.0)

    aggregate_parser = sub.add_parser("aggregate", help="Aggregate full-evaluation task outputs.")
    aggregate_parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    aggregate_parser.add_argument("--output", type=Path, required=True)
    aggregate_parser.add_argument("--seeds", type=int, nargs="+")
    aggregate_parser.add_argument("--arms", nargs="+", choices=BACKENDS)

    args = parser.parse_args()
    if args.command == "aggregate":
        aggregate(args.inputs, args.output, expected_seeds=args.seeds, expected_arms=args.arms)
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    ok = asyncio.run(run_worker(args))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
