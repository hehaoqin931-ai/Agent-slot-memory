"""Command line entry points."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .agent.policy import ModelPolicy, ScriptedPolicy
from .agent.runner import EpisodeConfig, run_episode, run_suite
from .envs.fake import FakeEnv
from .envs.scienceworld_env import ScienceWorldAdapter
from .eval.manifests import build_scienceworld_manifest, load_manifest, manifest_specs, save_manifest
from .eval.metrics import aggregate, format_markdown, write_summary
from .inference.client import OpenAICompatClient
from .inference.profiles import BackendProfile, summarizer_profile


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="text_agent")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-manifest", help="build a ScienceWorld episode manifest")
    build.add_argument("--out", required=True)
    build.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    build.add_argument("--variations-per-task", type=int, default=2)
    build.add_argument("--tasks", default="", help="comma separated subset")
    build.add_argument("--step-limit", type=int, default=100)
    build.add_argument("--asset-dir", default="")
    build.add_argument("--jar", default="")

    run = sub.add_parser("run", help="run a frozen-model sweep")
    run.add_argument("--manifest", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--profile", default="", help="backend profile JSON")
    run.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run.add_argument("--model", default="qwen3p5")
    run.add_argument("--temperature", type=float, default=0.6)
    run.add_argument("--top-p", type=float, default=0.95)
    run.add_argument("--max-tokens", type=int, default=4096)
    run.add_argument("--conditions", default="off", help="comma separated thinking modes: off,on")
    run.add_argument(
        "--action-mode",
        default="free_form",
        choices=["free_form", "admissible_exact", "admissible_menu"],
    )
    run.add_argument("--memory-mode", default="short_window", choices=["short_window", "text_memory"])
    run.add_argument("--window", type=int, default=8)
    run.add_argument("--concurrency", type=int, default=8)
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--asset-dir", default="")
    run.add_argument("--jar", default="")
    run.add_argument("--record-reasoning", action="store_true")
    run.add_argument("--record-prompts", action="store_true")
    run.add_argument("--no-recovery", action="store_true")
    run.add_argument("--prompt-version", default="v1", choices=["v1", "v2"])
    run.add_argument("--recovery-retries", type=int, default=1)
    run.add_argument("--fallback-action", default="")

    smoke = sub.add_parser("smoke", help="local contract smoke without a model server")
    smoke.add_argument("--asset-dir", default="")
    smoke.add_argument("--jar", default="")
    return parser


def cmd_build_manifest(args: argparse.Namespace) -> int:
    adapter = ScienceWorldAdapter(asset_dir=args.asset_dir or None, jar=args.jar or None)
    try:
        tasks = [item for item in args.tasks.split(",") if item] or None
        manifest = build_scienceworld_manifest(
            adapter,
            split=args.split,
            tasks=tasks,
            variations_per_task=args.variations_per_task,
            step_limit=args.step_limit,
        )
    finally:
        adapter.close()
    save_manifest(manifest, args.out)
    print(json.dumps({"out": args.out, "episodes": len(manifest["episodes"]), "sha": manifest["episode_sha256"]}))
    return 0


def _load_profile(args: argparse.Namespace) -> BackendProfile:
    if args.profile:
        profile = BackendProfile.load(args.profile)
        if args.model:
            profile.model = args.model
        return profile
    return BackendProfile(
        name="actor",
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )


def cmd_run(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    specs = manifest_specs(manifest, args.limit or None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.manifest, out / "manifest.json")
    base = _load_profile(args)
    client = OpenAICompatClient(
        base.base_url,
        base.model,
        timeout_s=base.request_timeout_s,
        retries=base.retries,
    )
    client.wait_until_ready(timeout_s=120.0)
    cfg = EpisodeConfig(
        window=args.window,
        memory_mode=args.memory_mode,
        action_mode=args.action_mode,
        recovery=not args.no_recovery,
        recovery_retries=args.recovery_retries,
        prompt_version=args.prompt_version,
        fallback_action=args.fallback_action,
        record_reasoning=args.record_reasoning,
        record_prompts=args.record_prompts,
    )
    all_records: list[dict] = []
    for thinking in [item.strip() for item in args.conditions.split(",") if item.strip()]:
        profile = BackendProfile.from_dict(base.to_dict())
        profile.thinking = thinking
        profile.reasoning_split = "think_tag" if thinking == "on" else "none"
        summarizer = None
        memory_factory = None
        if cfg.memory_mode == "text_memory":
            summarizer = summarizer_profile(profile)

            def memory_factory() -> object:  # type: ignore[misc]
                from .agent.memory import MemoryWriter

                return MemoryWriter(ModelPolicy(client, summarizer), max_tokens=1024)

        condition = cfg.condition_name(thinking)
        print(f"== condition {condition} ({len(specs)} episodes) ==", flush=True)
        records = run_suite(
            specs,
            env_factory=lambda: ScienceWorldAdapter(asset_dir=args.asset_dir or None, jar=args.jar or None),
            actor_factory=lambda: ModelPolicy(client, profile),
            cfg=cfg,
            condition=condition,
            thinking=thinking,
            out_dir=out,
            concurrency=args.concurrency,
            memory_writer_factory=memory_factory,
        )
        all_records.extend(records)
    summary = write_summary(all_records, out)
    (out / "run_meta.json").write_text(
        json.dumps(
            {
                "manifest": args.manifest,
                "manifest_sha": manifest.get("episode_sha256"),
                "episodes_per_condition": len(specs),
                "config": cfg.__dict__,
                "profile": base.to_dict(),
                "conditions": args.conditions,
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    print(format_markdown(summary))
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    from .contracts import EpisodeSpec

    fake_spec = EpisodeSpec("smoke-fake-0", "fake", "fake", 0, "dev", step_limit=3)
    fake = FakeEnv()
    fake_policy = ScriptedPolicy(['{"action":"look"}', '{"action":"win"}'])
    fake_record = run_episode(fake_spec, fake, fake_policy, EpisodeConfig(), "smoke", "off")
    fake.close()

    sw_spec = EpisodeSpec("smoke-sw-boil", "scienceworld", "boil", 0, "dev", step_limit=3)
    sw = ScienceWorldAdapter(asset_dir=args.asset_dir or None, jar=args.jar or None)
    sw_policy = ScriptedPolicy(
        ['{"action":"look around"}', '{"action":"inventory"}', '{"action":"look at orange"}']
    )
    sw_record = run_episode(sw_spec, sw, sw_policy, EpisodeConfig(), "smoke", "off")
    sw.close()
    payload = {
        "fake": {
            "success": fake_record["success"],
            "steps": fake_record["steps"],
            "end_reason": fake_record["end_reason"],
        },
        "scienceworld": {
            "success": sw_record["success"],
            "steps": sw_record["steps"],
            "score": sw_record["score"],
            "end_reason": sw_record["end_reason"],
            "infra_error": sw_record["infra_error"],
            "second_observation": sw_record["transitions"][-1]["observation"][:160]
            if sw_record["transitions"]
            else None,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=1))
    ok = fake_record["success"] and sw_record["infra_error"] is None and sw_record["steps"] == 3
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "build-manifest":
        return cmd_build_manifest(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "smoke":
        return cmd_smoke(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
