"""Run the v2 unified Crafter framework and its paired experiment matrices."""
import argparse
import asyncio
from collections import Counter
from dataclasses import fields
import json
import os
from pathlib import Path
import re

from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch

from crafter_vlm_memory.vlm.client import MockVLMClient, OpenAICompatibleClient

from .src.agent.config import load_yaml, overlay
from .src.agent.within_seed_runner import WithinSeedContinualRunner, _dump
from .src.env.unified_crafter import UnifiedCrafterEnv
from .src.eval.stats import holm, paired_difference
from .src.memory.embedder import build_embedder
from .src.memory.slot_per_rollout import UnifiedSlotConfig, UnifiedSlotMemory
from .src.memory.unified_baselines import NoMemory, TextMemoryAdapter
from .src.vlm.client import VLMClient
from .src.vlm.unified_cognitive_loop import OutputBudgetPolicy, UnifiedCognitiveActor, react_calls

BASE = Path(__file__).parent / "configs" / "unified_within_seed.yaml"
BACKENDS = ("none", "incontext_rag", "mem0", "memorybank", "hipporag", "reflexion", "slot_memory")
WRITERS = {"mem0", "memorybank", "hipporag", "reflexion"}


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    protocol: str = Field(pattern="^(within_seed_continual|cross_seed_continual)$")
    seeds: list[int] = Field(min_length=1)
    episodes_per_seed: int = Field(ge=1)
    max_steps_per_episode: int = Field(ge=1)
    seed_workers: int = Field(ge=1)
    continual_within_seed: bool = True

    @model_validator(mode="after")
    def validate_streams(self):
        if len(set(self.seeds)) != len(self.seeds) or min(self.seeds) < 0:
            raise ValueError("Seeds must be distinct nonnegative integers")
        if self.protocol == "cross_seed_continual" and len(self.seeds) < self.episodes_per_seed:
            raise ValueError("Cross-seed streams require at least one distinct layout per episode")
        return self

    def streams(self):
        if self.protocol == "within_seed_continual":
            return {seed: (seed,) * self.episodes_per_seed for seed in self.seeds}
        # Each position contains each seed once across streams. The final layout
        # equals the stream's anchor, enabling paired final-episode transfer analyses.
        return {seed: tuple(self.seeds[(index + offset) % len(self.seeds)]
                            for offset in range(1 - self.episodes_per_seed, 1))
                for index, seed in enumerate(self.seeds)}


class OfflineTransport:
    thinking_param_supported = True

    async def generate(self, messages, *, schema, **kwargs):
        from .src.vlm.client import Reply

        visible = messages[1]["content"][-1]["text"]
        step = int(re.search(r'"step": (\d+)', visible)[1])
        action = ("move_left", "move_up", "move_right", "do", "move_down")[step % 5]
        if "facing_dir" in schema.get("properties", {}):
            content = {"facing_dir": "north", "facing_tile": "unknown", "nearby_visible": [],
                       "adjacent": dict.fromkeys(("north", "south", "east", "west"), "unknown"),
                       "analysis": "Scripted local observation."}
        elif not react_calls(schema):
            content = {"rationale": "Scripted action.", "action_name": action}
        else:
            names = react_calls(schema)
            queried = sum(message["role"] == "assistant" for message in messages) > 1
            if "memory_rollout" in names and not queried:
                content = {"thought": "Check a historical receipt.", "call": "memory_rollout",
                           "args": {"sequences": [[action, "do"]], "depth": 2}}
            else:
                content = {"thought": "Execute.", "call": "act",
                           "args": {"rationale": "Scripted action.", "action_name": action}}
        return Reply(final_text=json.dumps(content))

    async def close(self):
        pass


class MeasuredWriter:
    """Track auxiliary writer calls independently of the actor's thinking and usage."""
    def __init__(self, client):
        self.client = client
        self.usage = Counter()

    def chat_text(self, prompt, system=None, **kwargs):
        instruction = ((system or "") + " Base the output on the supplied verified receipts. "
                       "Describe past events or observed associations. Omit world coordinates and action instructions.")
        self.usage["requests"] += 1
        try:
            reply = self.client.chat([{"role": "system", "content": instruction},
                                      {"role": "user", "content": prompt}], **kwargs)
        except Exception:
            self.usage["failures"] += 1
            raise
        self.usage.update({key: reply[key] for key in ("prompt_tokens", "completion_tokens")})
        self.usage["latency_ms"] += reply["latency_ms"]
        return reply["content"]

    def drain_metrics(self):
        result = dict(self.usage)
        self.usage.clear()
        return result


def _resolved(value):
    value = os.path.expandvars(value)
    if "${" in value:
        raise ValueError(f"Configure {value} before using a real frozen model")
    return value


def _validate_agent(memory, vlm):
    if memory["backend"] not in BACKENDS:
        raise ValueError(f"Unknown memory backend {memory['backend']!r}")
    if vlm["invocation_mode"] not in {"auto_inject", "react"}:
        raise ValueError("Use auto_inject or react")
    if not 0 <= int(vlm["max_retries_per_turn"]) <= 1 or not 0 <= int(vlm["max_react_turns"]) <= 3:
        raise ValueError("The unified protocol allows up to three tool turns and one repair per turn")
    if not 0 <= int(memory["total_memory_budget_tokens"]) <= 600:
        raise ValueError("The shared evidence budget must be between 0 and 600 tokens")


async def run_config(config, output, *, mock=False, env_factory=UnifiedCrafterEnv,
                     transport=None, writer_factory=None):
    experiment = Experiment.model_validate(config["experiment"])
    vlm, memory = config["vlm"], config["memory"]
    _validate_agent(memory, vlm)
    name = memory["backend"]
    slot = UnifiedSlotConfig.model_validate(config.get("slot_memory", {}))
    embedder = build_embedder("lexical-hash-v1" if mock else memory["embedder"]) if name != "none" else None
    budget = OutputBudgetPolicy(**{item.name: vlm[item.name] for item in fields(OutputBudgetPolicy)
                                   if item.name in vlm})
    if mock:
        model = "scripted-mock"
        # One UTF-8 byte per mock unit is conservative and requires no downloaded tokenizer.
        def count(text):
            return len(text.encode("utf-8"))
        transport = transport or OfflineTransport()
    else:
        from transformers import AutoTokenizer

        model, url = _resolved(vlm["model"]), _resolved(vlm["base_url"])
        tokenizer = AutoTokenizer.from_pretrained(_resolved(vlm["tokenizer"]), local_files_only=True)

        def count(text):
            return len(tokenizer.encode(text, add_special_tokens=False))
        transport = transport or VLMClient(model, url, backend=vlm["backend"])
    owned_writer = writer_factory

    def stack(seed):
        writer = None
        if name == "none":
            memory_backend = NoMemory()
        elif name == "slot_memory":
            memory_backend = UnifiedSlotMemory(slot.model_copy(update={"seed": seed}), embedder)
        else:
            if name in WRITERS:
                if owned_writer is not None:
                    writer = owned_writer()
                elif mock:
                    writer = MeasuredWriter(MockVLMClient())
                else:
                    client = OpenAICompatibleClient(
                        _resolved(vlm.get("writer_model", model)), url, api_key=transport.key,
                        enable_thinking=False, max_transport_attempts=1,
                    )
                    writer = MeasuredWriter(client)
            memory_backend = TextMemoryAdapter(name, embedder, writer, memory)
        actor = UnifiedCognitiveActor(
            transport, memory_backend, invocation_mode=vlm["invocation_mode"], budget_policy=budget,
            count_tokens=count, memory_budget=memory["total_memory_budget_tokens"],
            max_react_turns=vlm["max_react_turns"], max_retries_per_turn=vlm["max_retries_per_turn"],
            enable_recall=memory["enable_recall"],
        )
        return memory_backend, actor, writer

    try:
        runner = WithinSeedContinualRunner(env_factory, stack, seed_workers=experiment.seed_workers,
                                           max_steps=experiment.max_steps_per_episode, output=output)
        result = await runner.run(experiment.streams(), continual=(
            experiment.protocol == "cross_seed_continual" or experiment.continual_within_seed))
        metadata = {
            "experiment": experiment.model_dump(), "memory": memory, "slot_memory": slot.model_dump(),
            "vlm": {key: value for key, value in vlm.items() if key not in {"base_url", "tokenizer"}},
            "model": model, "mock": mock, "thinking_param_supported": transport.thinking_param_supported,
        }
        _dump(Path(output) / "run.json", metadata)
        return result
    finally:
        await transport.close()


def matrix_spec(name):
    arms, contrasts = {}, []

    def arm(label, backend="slot_memory", *, mode="auto_inject", thinking=False, recall=True,
            continuous=True, **slot_options):
        arms[label] = {"memory": {"backend": backend, "enable_recall": recall},
                       "vlm": {"invocation_mode": mode, "enable_thinking": thinking},
                       "experiment": {"continual_within_seed": continuous}, "slot_memory": slot_options}

    if name in {"A", "all"}:
        for backend in BACKENDS:
            arm(backend, backend, replay_sampler="per", episode_replay_steps=256, rollout_depth=2)
            if backend != "none":
                contrasts.append(("A", backend, "none"))
        arm("slot_write_only", recall=False, replay_sampler="per", episode_replay_steps=256, rollout_depth=2)
        arm("slot_reset", continuous=False, replay_sampler="per", episode_replay_steps=256, rollout_depth=2)
        contrasts.extend(("A", "slot_memory", control) for control in ("slot_write_only", "slot_reset"))

    if name in {"B", "all"}:
        for backend in ("none", "mem0", "slot_memory"):
            auto = backend if backend in arms else f"{backend}_auto"
            if auto not in arms:
                arm(auto, backend)
            arm(f"{backend}_auto_think", backend, thinking=True)
            arm(f"{backend}_react", backend, mode="react")
            arm(f"{backend}_react_think", backend, mode="react", thinking=True)
            contrasts += [("B", left, right) for left, right in (
                (f"{backend}_react", auto), (f"{backend}_auto_think", auto),
                (f"{backend}_react_think", f"{backend}_auto_think"),
                (f"{backend}_react_think", f"{backend}_react"))]

    if name in {"C", "all"}:
        base = "slot_memory"
        arm(base, replay_sampler="per", episode_replay_steps=256, rollout_depth=2)
        for label, options in {
            "uniform32": {"replay_sampler": "uniform", "episode_replay_steps": 32},
            "uniform256": {"replay_sampler": "uniform", "episode_replay_steps": 256},
            "per512": {"episode_replay_steps": 512},
            "observed_only": {"observed_only": True, "rollout_depth": 1},
            "depth1": {"rollout_depth": 1},
            "depth3": {"rollout_depth": 3},
            "no_consistency": {"check_consistency": False},
        }.items():
            arm(label, **({"replay_sampler": "per", "episode_replay_steps": 256,
                           "rollout_depth": 2, **options}))
        contrasts += [("C", left, right) for left, right in (
            ("uniform256", "uniform32"), (base, "uniform256"), ("per512", base),
            ("depth1", "observed_only"), (base, "depth1"), ("depth3", base), (base, "no_consistency"))]
    return arms, contrasts


def paired_report(results, contrasts):
    all_rows = []
    for family, left, right in contrasts:
        a, b = results[left]["seeds"], results[right]["seeds"]
        if a.keys() != b.keys():
            raise ValueError("Mismatched seed manifest for paired analysis")
        for metric in sorted(next(iter(a.values()))):
            x = [a[seed][metric] for seed in sorted(a)]
            y = [b[seed][metric] for seed in sorted(a)]
            all_rows.append({"family": family, "left": left, "right": right, "metric": metric,
                             **paired_difference(x, y, binary=metric.startswith("suffix_any_"))})
    for family in {row["family"] for row in all_rows}:
        holm([row for row in all_rows if row["family"] == family])
    return all_rows


async def _main(args):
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
    if args.mock:
        # Smoke exercises the optimizer without taking the preregistered GPU budget.
        config["slot_memory"].update(memory_batch=2, online_replay_steps=1, episode_replay_steps=2,
                                     replay_batch_size=8, warmup_steps=1)
    if not args.matrix:
        result = await run_config(config, args.output, mock=args.mock)
        print(json.dumps({"episodes": len(result["episodes"]), "output": str(args.output)}))
        return
    if experiment["protocol"] != "within_seed_continual":
        raise ValueError("Matrices A–C use within-seed streams. Run cross-seed transfer as a separate protocol.")
    args.output.mkdir(parents=True, exist_ok=False)
    arms, contrasts = matrix_spec(args.matrix)
    results = {}
    for label, changes in arms.items():
        if args.mock:
            changes["slot_memory"].pop("episode_replay_steps", None)
        results[label] = await run_config(overlay(config, changes), args.output / label, mock=args.mock)
    _dump(args.output / "contrasts.json", paired_report(results, contrasts))
    print(json.dumps({"arms": len(results), "output": str(args.output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--arm", choices=BACKENDS)
    parser.add_argument("--mode", choices=("auto_inject", "react"))
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction)
    parser.add_argument("--matrix", choices=("A", "B", "C", "all"))
    args = parser.parse_args()
    if args.matrix and (args.arm or args.mode or args.thinking is not None):
        parser.error("--matrix supplies its own --arm, --mode and --thinking values")
    if args.mock:
        torch.set_num_threads(min(2, torch.get_num_threads()))
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
