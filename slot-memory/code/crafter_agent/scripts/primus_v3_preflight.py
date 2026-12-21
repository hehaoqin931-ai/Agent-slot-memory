"""Check real vLLM request shapes before rollout and validate persistent arm receipts."""
import argparse
import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path

import httpx

from ..src.agent.within_seed_runner import _dump
from ..src.core.schemas import CRAFTER_ACTIONS
from ..src.env.unified_crafter import UnifiedCrafterEnv
from ..src.memory.unified_baselines import NoMemory
from ..src.vlm.client import VLMClient
from ..src.vlm.decoupled_summary_and_actor import DecoupledActor, SummaryVLM
from ..src.vlm.unified_cognitive_loop import OutputBudgetPolicy, StageMetrics, react_schema
from ..unified import Experiment


async def request_check(output):
    from transformers import AutoTokenizer

    local_tokenizer = AutoTokenizer.from_pretrained(os.environ["VLM_TOKENIZER"], local_files_only=True)
    wire = []
    actor = VLMClient(os.environ["VLM_MODEL"], os.environ["VLM_BASE_URL"],
                      backend="vllm", reply_observer=wire.append)
    summary = VLMClient(os.environ.get("SUMMARY_VLM_MODEL") or os.environ["VLM_MODEL"],
                        os.environ.get("SUMMARY_VLM_BASE_URL") or os.environ["VLM_BASE_URL"],
                        backend="vllm", reply_observer=wire.append)
    env = UnifiedCrafterEnv(horizon=2)
    checks, errors = {}, []

    def emit(label, metrics=None, error=None):
        entry = {"wire": list(wire)}
        if metrics is not None:
            entry.update(asdict(metrics))
            if metrics.parse_failures and not error:
                error = "parse_failure"
        if error:
            entry["error"] = error
            errors.append(label)
        checks[label] = entry
        wire.clear()
        print("CA_V3_REQUEST " + json.dumps({"stage": label, **entry}), flush=True)
        _dump(output, checks)

    def error_code(error):
        if isinstance(error, httpx.HTTPStatusError):
            return f"HTTP_{error.response.status_code}"
        return type(error).__name__

    try:
        obs, _ = env.reset(0, 100)
        summarizer = SummaryVLM(summary, domain="crafter", goal="Survive and unlock achievements",
                                recent_window=8, entity_cap=40, tokens=256)
        first = DecoupledActor(
            actor, NoMemory(), summary=summarizer, invocation_mode="auto_inject",
            budget_policy=OutputBudgetPolicy(),
            count_tokens=lambda text: len(local_tokenizer.encode(text, add_special_tokens=False)))
        try:
            card, prefix, metrics = await first.perceive(obs)
        except (httpx.HTTPError, ValueError) as error:
            emit("summary", error=error_code(error))
            raise RuntimeError("Summary request preflight failed") from error
        emit("summary", metrics)
        if not card.valid:
            raise RuntimeError("vLLM did not return a valid state card")

        for mode in ("auto_inject", "react"):
            for thinking in (False, True):
                label = f"{mode}_thinking_{thinking}"
                policy = DecoupledActor(
                    actor, NoMemory(), summary=summarizer, invocation_mode=mode,
                    budget_policy=OutputBudgetPolicy(enable_thinking=thinking, enforce_thinking_budget=True),
                    count_tokens=first.count_tokens)
                try:
                    trace = await policy.step_decide(obs, card, prefix)
                except (httpx.HTTPError, ValueError) as error:
                    emit(label, error=error_code(error))
                else:
                    emit(label, trace.metrics)
        # An unforced ReAct turn can immediately choose act. Exercise both tool
        # grammars explicitly before relying on the trajectory arms.
        full_schema = react_schema(obs.legal_actions, force_act=False)
        for branch in full_schema["oneOf"]:
            call = branch["properties"]["call"]["const"]
            if call == "act":
                continue
            label = "react_tool_" + call
            messages = [*prefix, {"role": "user", "content": (
                'Return a memory_search call for query "water".' if call == "memory_search"
                else 'Return a memory_rollout call for the single action sequence ["noop"].'
            )}]
            metrics = StageMetrics()
            try:
                reply = await first._ask(messages, {"oneOf": [branch]}, "react", metrics)
            except (httpx.HTTPError, ValueError) as error:
                emit(label, error=error_code(error))
            else:
                emit(label, metrics, error="missing_tool_call" if reply is None else None)
        if actor.thinking_param_supported is not True or summary.thinking_param_supported is not True:
            emit("thinking_controls", error="unsupported_chat_template_kwargs")
        if errors:
            raise RuntimeError("Request preflight failed for " + ", ".join(errors))
    finally:
        env.close()
        await actor.close()
        await summary.close()


ARM_CONTRACT = {
    "none_auto": ("none", "auto_inject", False),
    "slot_auto": ("slot_memory", "auto_inject", False),
    "slot_auto_think": ("slot_memory", "auto_inject", True),
    "slot_react": ("slot_memory", "react", False),
    "slot_react_think": ("slot_memory", "react", True),
    **{f"{backend}_auto": (backend, "auto_inject", False) for backend in
       ("mem0", "incontext_rag", "memorybank", "hipporag", "reflexion")},
}


def _read_episode(root, episode, experiment):
    stream_seed, episode_id, seed = (episode[key] for key in ("stream_seed", "episode_id", "seed"))
    path = root / f"seed-{stream_seed}" / f"episode-{episode_id:02d}"
    if json.loads((path / "metrics.json").read_text()) != episode:
        raise ValueError(f"{path.name}: metrics differ from the run summary")
    trajectory = (path / "trajectory.jsonl").read_text()
    rows = [json.loads(line) for line in trajectory.rstrip("\n").split("\n")]
    audit = json.loads((path / "audit.json").read_text())
    steps = len(rows)
    if "player_pos" in trajectory or not all("player_pos" in row for row in audit):
        raise ValueError(f"{path.name}: audit boundary was violated")
    if steps != episode["survival_steps"] or len(audit) != steps + 1:
        raise ValueError(f"{path.name}: audit and environment step counts disagree")
    if not 0 < steps <= experiment.max_steps_per_episode:
        raise ValueError(f"{path.name}: inconsistent episode length")
    for i, item in enumerate(audit):
        if (item["episode_id"], item["step_id"], item["seed"]) != (episode_id, i, seed):
            raise ValueError(f"{path.name}: audit address mismatch")
    summary_failures = episode["summary_terminal"]["parse_failures"]
    decision_failures = 0
    joint_failures = summary_failures
    if episode["summary_terminal"]["requests"] != 1:
        raise ValueError(f"{path.name}: terminal observation must be summarized exactly once")
    for i, row in enumerate(rows):
        if (row["episode_id"], row["step_id"], row["done"]) != (episode_id, i, i + 1 == steps):
            raise ValueError(f"{path.name}: trajectory address or termination mismatch")
        if (row["action"] not in CRAFTER_ACTIONS or row["action"] != row["decision"]["action_name"]
                or row["effective"] != audit[i + 1]["action_effective"]):
            raise ValueError(f"{path.name}: action receipt mismatch")
        reader = row["perception_metrics"]
        if reader["requests"] != 1:
            raise ValueError(f"{path.name}: observation must be summarized exactly once")
        actor_failure = row["decision"]["metrics"]["parse_failures"]
        summary_failures += reader["parse_failures"]
        decision_failures += actor_failure
        joint_failures += int(bool(reader["parse_failures"] or actor_failure))
    return steps, summary_failures, decision_failures, joint_failures


def _read_arm(root, arm, *, real):
    output = root / "arms" / arm
    status = int((output.parent / f"{arm}.exit").read_text())
    if status:
        raise ValueError(f"arm command exited {status}")
    run = json.loads((output / "run.json").read_text())
    episodes = json.loads((output / "summary.json").read_text())["episodes"]
    experiment = Experiment.model_validate(run["experiment"])
    streams = experiment.streams()
    expected = {(anchor, index, seed) for anchor, seeds in streams.items() for index, seed in enumerate(seeds)}
    actual = {(row["stream_seed"], row["episode_id"], row["seed"]) for row in episodes}
    if actual != expected or len(episodes) != len(expected) or run["framework"] != "v3" or run["mock"] != (not real):
        raise ValueError("Missing, duplicate, or unexpected episodes or serving mode")
    backend, mode, thinking = ARM_CONTRACT[arm]
    if (run["memory"]["backend"], run["vlm"]["invocation_mode"], run["vlm"]["enable_thinking"]) != (
            backend, mode, thinking):
        raise ValueError("Run metadata does not match the requested backend or actor arm")
    expected_embedder = None if backend == "none" else "lexical-hash-v1"
    if run["effective_embedder"] != expected_embedder:
        raise ValueError("Smoke run did not use the expected offline embedding")
    rows = [_read_episode(output, episode, experiment) for episode in episodes]
    steps = sum(row[0] for row in rows)
    summary_errors = sum(row[1] for row in rows)
    actor_errors = sum(row[2] for row in rows)
    writer = [episode.get("writer", {}) for episode in episodes]
    writer_requests = sum(row.get("requests", 0) for row in writer)
    writer_failures = sum(row.get("failures", 0) for row in writer)
    checks = {"episodes": len(expected), "steps": steps, "effective_embedder": expected_embedder,
              "summary_parse_error_rate": summary_errors / (steps + len(expected)),
              "actor_parse_error_rate": actor_errors / steps,
              "parse_error_rate": sum(row[3] for row in rows) / (steps + len(expected)),
              "writer_requests": writer_requests, "writer_transport_failures": writer_failures}
    violations = [f"{stage} parse error rate {checks[stage + '_parse_error_rate']:.3f} exceeds the 2% smoke threshold"
                for stage in ("summary", "actor") if checks[stage + "_parse_error_rate"] >= .02]
    if run.get("writer_model") and (not writer_requests or writer_failures):
        violations.append("Writer was not exercised or reported request failures")
    if real and not (run["thinking_param_supported"] and run["summary_thinking_param_supported"]):
        violations.append("Thinking controls were not accepted by the serving stack")
    return checks, violations


def validate_arms(root, arms, *, real):
    checks, errors = {}, []
    for arm in arms:
        try:
            checks[arm], findings = _read_arm(root, arm, real=real)
            errors.extend(f"{arm}: {item}" for item in findings)
        except (ValueError, KeyError, OSError, TypeError) as error:
            errors.append(f"{arm}: {error}")
    result = {"arms": checks, "errors": errors}
    _dump(root / "validation_summary.json", result)
    print("CA_V3_VALIDATION " + json.dumps(result), flush=True)
    if errors:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    requests = commands.add_parser("requests")
    requests.add_argument("--output", type=Path, required=True)
    validate = commands.add_parser("artifacts")
    validate.add_argument("--root", type=Path, required=True)
    validate.add_argument("--arms", nargs="+", required=True)
    validate.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    if args.command == "requests":
        asyncio.run(request_check(args.output))
    else:
        validate_arms(args.root, args.arms, real=not args.mock)


if __name__ == "__main__":
    main()
