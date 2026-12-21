"""Run the v3 spherical Slot Memory framework using the existing Crafter infrastructure."""
import argparse
import asyncio
from dataclasses import fields
import json
import os
from pathlib import Path

import torch

from crafter_vlm_memory.vlm.client import MockVLMClient, OpenAICompatibleClient

from .unified import BACKENDS, WRITERS, Experiment, MeasuredWriter, _resolved, _validate_agent, paired_report
from .src.agent.config import load_yaml, overlay
from .src.agent.continual_and_probe_runner import ContinualAndProbeRunner
from .src.agent.within_seed_runner import _dump
from .src.core.state_card_and_memory_api import CanonicalFactEmbedder
from .src.env.unified_crafter import UnifiedCrafterEnv
from .src.memory.embedder import build_embedder
from .src.memory.fact_card_baselines import FactCardTextMemory
from .src.memory.selective_rollout_readout import ReadoutConfig, SphericalSlotMemory
from .src.memory.spherical_slot_map import SphericalSlotConfig
from .src.memory.unified_baselines import NoMemory
from .src.vlm.client import Reply, VLMClient
from .src.vlm.decoupled_summary_and_actor import DecoupledActor, MockSummaryTransport, SummaryVLM
from .src.vlm.unified_cognitive_loop import OutputBudgetPolicy, react_calls

BASE = Path(__file__).parent / "configs" / "unified_cognitive_slot_v3.yaml"


class MockActorTransport(MockSummaryTransport):
    async def generate(self, messages, *, schema, **kwargs):
        hud = next(part["text"] for part in messages[1]["content"]
                   if part["type"] == "text" and part["text"].startswith("Visible HUD: "))
        step = json.loads(hud.removeprefix("Visible HUD: "))["step"]
        action = ("move_left", "move_up", "do", "move_right")[step % 4]
        decision = {"rationale": "Scripted decision.", "action_name": action}
        if not react_calls(schema):
            return Reply(final_text=json.dumps(decision))
        names = react_calls(schema)
        queried = any(message["role"] == "assistant" for message in messages)
        if not queried and "memory_rollout" in names:
            choice = {"thought": "", "call": "memory_rollout", "args": {"sequences": [[action]], "depth": 1}}
        else:
            choice = {"thought": "", "call": "act", "args": decision}
        return Reply(final_text=json.dumps(choice))


async def run_config(config, output, *, mock=False, actor_transport=None, summary_transport=None):
    experiment = Experiment.model_validate(config["experiment"])
    vlm, mem = config["vlm"], config["memory"]
    obs, summary_options = config["observation"], config["summary"]
    if obs["visual_anchor_mode"] != "none":
        raise ValueError("v3 Phase 1 uses the pure-text state representation")
    _validate_agent(mem, vlm)
    persistent = os.getenv("PRIMUS_SAVE_CHECKPOINT_DIR")
    if persistent and not Path(output).resolve().is_relative_to(Path(persistent).resolve()):
        raise ValueError("Primus output must be a fresh directory under PRIMUS_SAVE_CHECKPOINT_DIR")
    if not 0 <= mem["exact_cos_threshold"] <= 1 or not 0 <= mem["exact_jaccard_threshold"] <= 1:
        raise ValueError("State matching thresholds must be in [0, 1]")
    summary_tokens = int(summary_options["tokens"])
    if summary_tokens < 1 or obs["summary_recent_action_window"] < 1 or obs["summary_known_entities_cap"] < 1:
        raise ValueError("Summary context and output budgets must be positive")
    slot = SphericalSlotConfig.model_validate(config["slot_memory"])
    readout = ReadoutConfig.model_validate(config["readout"])
    budget_fields = {item.name: vlm[item.name] for item in fields(OutputBudgetPolicy) if item.name in vlm}
    budget = OutputBudgetPolicy(**{**budget_fields, "enforce_thinking_budget": vlm["backend"] == "vllm"})
    backend = mem["backend"]
    effective_embedder = ("lexical-hash-v1" if mock else mem["embedder"]) if backend != "none" else None
    shared_embed = build_embedder(effective_embedder) if effective_embedder is not None else None
    writer_model = model = summary_model = "scripted-mock"
    if mock:
        actor_transport = actor_transport or MockActorTransport()
        summary_transport = summary_transport or MockSummaryTransport()

        def token_count(text):
            return len(text.encode("utf-8"))
    else:
        from transformers import AutoTokenizer

        model, url = _resolved(vlm["model"]), _resolved(vlm["base_url"])
        summary_model = _resolved(summary_options.get("model", os.getenv("SUMMARY_VLM_MODEL") or model))
        summary_url = _resolved(summary_options.get("base_url", os.getenv("SUMMARY_VLM_BASE_URL") or url))
        tokenizer = AutoTokenizer.from_pretrained(_resolved(vlm["tokenizer"]), local_files_only=True)
        writer_model = _resolved(vlm.get("writer_model", model))
        actor_transport = actor_transport or VLMClient(model, url, backend=vlm["backend"])
        summary_transport = summary_transport or VLMClient(summary_model, summary_url, backend=vlm["backend"])

        def token_count(text):
            return len(tokenizer.encode(text, add_special_tokens=False))

    def stack(seed):
        writer = None
        if backend == "none":
            memory = NoMemory()
        else:
            embed = CanonicalFactEmbedder(shared_embed)
            if backend == "slot_memory":
                memory = SphericalSlotMemory(slot.model_copy(update={"seed": seed}), readout, embed,
                                             exact_cos=mem["exact_cos_threshold"],
                                             exact_jaccard=mem["exact_jaccard_threshold"])
            else:
                if backend in WRITERS:
                    writer = MeasuredWriter(MockVLMClient() if mock else OpenAICompatibleClient(
                        writer_model, url, api_key=actor_transport.key, enable_thinking=False,
                        max_transport_attempts=1))
                memory = FactCardTextMemory(backend, embed, writer, mem)
        summary = SummaryVLM(summary_transport, domain=obs["domain"], goal=obs["goal"],
                             recent_window=obs["summary_recent_action_window"],
                             entity_cap=obs["summary_known_entities_cap"], tokens=summary_tokens,
                             thinking=summary_options["enable_thinking"],
                             enforce_thinking_budget=vlm["backend"] == "vllm",
                             max_retries=int(summary_options.get("max_retries", 1)))
        actor = DecoupledActor(actor_transport, memory, summary=summary,
                               actor_image_frames=int(vlm.get("actor_image_frames", 4)),
                               invocation_mode=vlm["invocation_mode"], budget_policy=budget,
                               count_tokens=token_count, memory_budget=mem["total_memory_budget_tokens"],
                               max_react_turns=vlm["max_react_turns"],
                               max_retries_per_turn=vlm["max_retries_per_turn"],
                               enable_recall=mem["enable_recall"])
        return memory, actor, writer

    try:
        runner = ContinualAndProbeRunner(UnifiedCrafterEnv, stack, output=output,
                                         seed_workers=experiment.seed_workers,
                                         max_steps=experiment.max_steps_per_episode)
        result = await runner.run(experiment.streams(), continual=(
            experiment.protocol == "cross_seed_continual" or experiment.continual_within_seed))
        _dump(Path(output) / "run.json", {"framework": "v3", "experiment": experiment.model_dump(),
                                         "memory": mem, "effective_embedder": effective_embedder,
                                         "slot_memory": slot.model_dump(), "readout": readout.model_dump(),
                                         "observation": obs, "model": model, "summary_model": summary_model,
                                         "summary_tokens": summary_tokens, "summary_thinking": summary_options["enable_thinking"],
                                         "writer_model": writer_model if backend in WRITERS else None,
                                         "thinking_param_supported": actor_transport.thinking_param_supported,
                                         "summary_thinking_param_supported": summary_transport.thinking_param_supported,
                                         "vlm": {key: vlm[key] for key in ("invocation_mode", "enable_thinking",
                                                                          "temperature", "thinking_budget")},
                                         "mock": mock})
        return result
    finally:
        await actor_transport.close()
        if summary_transport is not actor_transport:
            await summary_transport.close()


def matrix(name):
    arms, contrasts = {}, []

    def arm(label, backend="slot_memory", *, mode="auto_inject", thinking=False, recall=True,
            depth=2, continual=True, **slot):
        arms[label] = {"memory": {"backend": backend, "enable_recall": recall},
                       "vlm": {"invocation_mode": mode, "enable_thinking": thinking},
                       "readout": {"rollout_depth": depth}, "slot_memory": slot,
                       "experiment": {"continual_within_seed": continual}}

    if name in {"B1", "all"}:
        for backend in BACKENDS:
            arm(backend, backend)
            if backend != "none":
                contrasts.append(("B1", backend, "none"))
        arm("write_only", recall=False)
        arm("slot_reset", continual=False)
        contrasts.extend(("B1", "slot_memory", control) for control in ("write_only", "slot_reset"))

    if name in {"B2", "all"}:
        for backend in ("none", "mem0", "slot_memory"):
            arm(backend, backend)
            arm(f"{backend}_think", backend, thinking=True)
            arm(f"{backend}_react", backend, mode="react")
            arm(f"{backend}_react_think", backend, mode="react", thinking=True)
            contrasts.extend(("B2", left, right) for left, right in (
                (backend + "_react", backend), (backend + "_think", backend),
                (backend + "_react_think", backend + "_think"), (backend + "_react_think", backend + "_react")))

    if name in {"B3", "all"}:
        arm("slot_memory")
        arm("uniform256", replay_sampler="uniform")
        arm("per32", episode_replay_steps=32)
        arm("per512", episode_replay_steps=512)
        arm("depth1", depth=1)
        arm("depth3", depth=3)
        arm("slot32d", slots=8, slot_dim=4)
        arm("slot128d", slots=16, slot_dim=8)
        contrasts.extend(("B3", left, "slot_memory") for left in (
            "uniform256", "per32", "per512", "depth1", "depth3", "slot32d", "slot128d"))
    return arms, contrasts


async def run_cli(args):
    config = load_yaml([BASE, *args.config])
    experiment = config["experiment"]
    for value, key in ((args.seeds, "seeds"), (args.steps, "max_steps_per_episode"),
                       (args.episodes, "episodes_per_seed"), (args.workers, "seed_workers")):
        if value is not None:
            experiment[key] = value
    if args.arm:
        config["memory"]["backend"] = args.arm
    if args.mode:
        config["vlm"]["invocation_mode"] = args.mode
    if args.thinking is not None:
        config["vlm"]["enable_thinking"] = args.thinking
    if args.embedder is not None:
        config["memory"]["embedder"] = args.embedder
    if args.smoke or args.mock:
        torch.set_num_threads(min(2, torch.get_num_threads()))
        config["slot_memory"].update(memory_batch=2, online_replay_steps=1,
                                     episode_replay_steps=3, replay_batch_size=8, warmup_steps=1)
    if not args.matrix:
        result = await run_config(config, args.output, mock=args.mock)
        print(json.dumps({"episodes": len(result["episodes"]), "output": str(args.output)}))
        return
    if experiment["protocol"] != "within_seed_continual":
        raise ValueError("B1–B3 matrices require the same-seed protocol. Run cross-seed transfer separately.")
    args.output.mkdir(parents=True, exist_ok=False)
    arms, contrasts = matrix(args.matrix)
    results = {}
    for label, changes in arms.items():
        if args.mock or args.smoke:
            changes["slot_memory"].pop("episode_replay_steps", None)
        results[label] = await run_config(overlay(config, changes), args.output / label, mock=args.mock)
    _dump(args.output / "contrasts.json", paired_report(results, contrasts))
    print(json.dumps({"arms": len(results), "output": str(args.output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Use reduced replay for infrastructure validation.")
    parser.add_argument("--embedder", choices=("all-MiniLM-L6-v2", "lexical-hash-v1"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--arm", choices=BACKENDS)
    parser.add_argument("--mode", choices=("auto_inject", "react"))
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction)
    parser.add_argument("--matrix", choices=("B1", "B2", "B3", "all"))
    args = parser.parse_args()
    if args.matrix and (args.arm or args.mode or args.thinking is not None):
        parser.error("A matrix sets its own arm, mode and thinking settings")
    asyncio.run(run_cli(args))


if __name__ == "__main__":
    main()
