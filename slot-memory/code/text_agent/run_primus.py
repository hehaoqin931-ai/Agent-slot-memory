"""Primus entry point: serve the frozen model with vLLM, then run the manifest."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .agent.policy import ModelPolicy
from .agent.runner import EpisodeConfig, run_suite
from .envs.scienceworld_env import ScienceWorldAdapter
from .eval.manifests import build_scienceworld_manifest, load_manifest, manifest_specs, save_manifest
from .eval.metrics import write_summary
from .inference.client import InferenceError, OpenAICompatClient
from .inference.profiles import BackendProfile, summarizer_profile

DEFAULT_MODEL = os.path.join(
    os.environ.get("PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR", "/primus_actor_source_checkpoint"),
    os.environ.get("PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME", "Qwen3.5-0.8B"),
)
DEFAULT_ASSET = (
    "/primus_datasets/external_data/edu/mllm/hippocampus_hehao/data/scienceworld_t5_assets"
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _serve_command(args: argparse.Namespace, port: int) -> list[str]:
    flags = [
        "--served-model-name",
        args.served_model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--enable-prefix-caching",
        "--trust-remote-code",
    ]
    if args.gdn_prefill_backend:
        # vllm 0.24 ships no prebuilt SM90 GDN prefill kernels; the default
        # flashinfer path triggers an unbounded ninja JIT that OOMs the pod.
        flags += ["--gdn-prefill-backend", args.gdn_prefill_backend]
    if args.reasoning_parser:
        flags += ["--reasoning-parser", args.reasoning_parser]
    executable = shutil.which("vllm")
    if executable:
        return [executable, "serve", args.model_path, *flags]
    return [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", args.model_path, *flags]


def _tail(path: Path, lines: int = 40) -> str:
    try:
        content = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def _probe(client: OpenAICompatClient, model: str, thinking: str, reasoning_split: str, max_tokens: int = 64) -> tuple[bool, str]:
    from .agent.parsing import ActionParseError, parse_action

    messages = [
        {"role": "system", "content": "Return exactly one JSON object on one line: {\"action\":\"look\"}"},
        {"role": "user", "content": "Choose the next command."},
    ]
    try:
        result = client.chat(
            messages,
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
            chat_template_kwargs={"enable_thinking": thinking == "on"},
            reasoning_split=reasoning_split,
        )
    except InferenceError as exc:
        return False, str(exc)[:300]
    try:
        parse_action(result.final_text)
        parsed = "ok"
    except ActionParseError as exc:
        parsed = exc.kind
    detail = (
        f"finish={result.finish_reason} parsed={parsed} "
        f"reasoning_chars={len(result.reasoning_text)} final={result.final_text[:60]!r}"
    )
    # A request that completes is enough to run the condition even when this
    # checkpoint never exposes a separate reasoning channel; report it instead.
    return result.finish_reason in {"stop", "length"}, detail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="text_agent.run_primus")
    parser.add_argument("--model-path", default=os.environ.get("SCIENCEWORLD_MODEL_PATH", DEFAULT_MODEL))
    parser.add_argument("--served-model-name", default="qwen3p5")
    parser.add_argument("--asset-dir", default=os.environ.get("SCIENCEWORLD_ASSET_DIR", DEFAULT_ASSET))
    parser.add_argument("--jar", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--variations-per-task", type=int, default=2)
    parser.add_argument("--tasks", default="")
    parser.add_argument("--step-limit", type=int, default=100)
    parser.add_argument("--conditions", default="off,on", help="thinking modes to run")
    parser.add_argument(
        "--action-mode",
        default="free_form",
        choices=["free_form", "admissible_exact", "admissible_menu"],
    )
    parser.add_argument("--memory-mode", default="short_window", choices=["short_window", "text_memory"])
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--reasoning-parser", default="qwen3", help="vLLM reasoning parser; '' disables")
    parser.add_argument("--gdn-prefill-backend", default="triton", help="vLLM GDN prefill backend; '' uses the image default")
    parser.add_argument("--no-serve", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--record-reasoning", action="store_true")
    parser.add_argument("--record-prompts", action="store_true")
    parser.add_argument("--no-recovery", action="store_true")
    parser.add_argument("--prompt-version", default="v1", choices=["v1", "v2"])
    parser.add_argument("--recovery-retries", type=int, default=1)
    parser.add_argument("--fallback-action", default="")
    args = parser.parse_args(argv)

    run_name = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    base_out = args.out or os.environ.get("PRIMUS_SAVE_CHECKPOINT_DIR") or "."
    out = Path(base_out) / "text_agent" / run_name
    out.mkdir(parents=True, exist_ok=True)
    print(f"[run] out={out}", flush=True)

    manifest_path = Path(args.manifest) if args.manifest else out / f"manifest_{args.split}.json"
    if not manifest_path.is_file():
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
        save_manifest(manifest, manifest_path)
    manifest = load_manifest(manifest_path)
    specs = manifest_specs(manifest, args.limit or None)
    shutil.copy2(manifest_path, out / "manifest.json")
    print(f"[run] manifest={manifest_path} episodes={len(specs)}", flush=True)

    port = args.port or _free_port()
    base_url = f"http://127.0.0.1:{port}/v1"
    server_log = out / "vllm.log"
    server: subprocess.Popen | None = None
    server_cmd: list[str] = []

    def stop_server() -> None:
        if server is None:
            return
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()

    try:
        if not args.no_serve:
            server_cmd = _serve_command(args, port)
            print(f"[serve] {' '.join(server_cmd)}", flush=True)
            handle = open(server_log, "w")
            server = subprocess.Popen(server_cmd, stdout=handle, stderr=subprocess.STDOUT)
        client = OpenAICompatClient(base_url, args.served_model_name, timeout_s=900.0, retries=2)
        models = client.wait_until_ready(timeout_s=1800.0)
        print(f"[serve] ready, models={models}", flush=True)

        thinkings = [item.strip() for item in args.conditions.split(",") if item.strip()]
        if not args.no_serve:
            supported = []
            for thinking in thinkings:
                split = "think_tag" if thinking == "on" else "none"
                ok, detail = _probe(client, args.served_model_name, thinking, split)
                print(f"[probe] thinking={thinking} ok={ok} {detail}", flush=True)
                if ok:
                    supported.append(thinking)
            thinkings = supported
            ok, detail = _probe(client, args.served_model_name, "on", "think_tag", max_tokens=8)
            print(f"[probe] truncation thinking=on ok={ok} {detail}", flush=True)
        if not thinkings:
            print("[fatal] no thinking condition passed the probe", flush=True)
            return 2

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
        started = time.monotonic()
        for thinking in thinkings:
            profile = BackendProfile(
                name=f"actor-{thinking}",
                base_url=base_url,
                model=args.served_model_name,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                thinking=thinking,
                reasoning_split="think_tag" if thinking == "on" else "none",
            )
            summarizer = summarizer_profile(profile) if cfg.memory_mode == "text_memory" else None
            memory_factory = None
            if summarizer is not None:
                from .agent.memory import MemoryWriter

                memory_factory = lambda: MemoryWriter(ModelPolicy(client, summarizer), max_tokens=1024)
            condition = cfg.condition_name(thinking)
            print(f"[run] condition={condition} episodes={len(specs)}", flush=True)
            records = run_suite(
                specs,
                env_factory=lambda: ScienceWorldAdapter(asset_dir=args.asset_dir or None, jar=args.jar or None),
                actor_factory=lambda p=profile: ModelPolicy(client, p),
                cfg=cfg,
                condition=condition,
                thinking=thinking,
                out_dir=out,
                concurrency=args.concurrency,
                memory_writer_factory=memory_factory,
            )
            all_records.extend(records)

        summary = write_summary(all_records, out)
        job_summary = {
            "status": "completed",
            "run_name": run_name,
            "model_path": args.model_path,
            "served_model_name": args.served_model_name,
            "manifest": str(manifest_path),
            "manifest_sha": manifest.get("episode_sha256"),
            "episodes": len(specs),
            "conditions": thinkings,
            "config": cfg.__dict__,
            "summary": summary["conditions"],
            "wall_sec": time.monotonic() - started,
            "server_cmd": " ".join(server_cmd),
        }
        (out / "job_summary.json").write_text(json.dumps(job_summary, ensure_ascii=False, indent=1))
        print(json.dumps(summary["conditions"], ensure_ascii=False, indent=1), flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001 - job-level failure must be visible
        print(f"[fatal] {type(exc).__name__}: {exc}", flush=True)
        if server_log.is_file():
            print("[vllm tail]\n" + _tail(server_log), flush=True)
        (out / "job_failure.json").write_text(
            json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False, indent=1)
        )
        return 1
    finally:
        stop_server()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
