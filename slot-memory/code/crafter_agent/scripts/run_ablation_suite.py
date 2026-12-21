"""Run matched Crafter ablations and produce paired summaries."""
import argparse
import asyncio
from copy import deepcopy
from pathlib import Path

from crafter_agent.__main__ import BASE, run_config
from crafter_agent.src.agent.config import load_yaml, overlay
from crafter_agent.src.eval.report import write_report
from crafter_agent.src.eval.stats import holm, paired_difference

ARMS = {
    "B0": {"memory": {"backend": "none"}},
    "M1": {"memory": {"backend": "incontext_rag"}},
    "M2": {"memory": {"backend": "mem0"}},
    "M3": {"memory": {"backend": "memorybank"}},
    "M4": {"memory": {"backend": "hipporag"}},
    "M5": {"memory": {"backend": "reflexion"}},
    "S0": {},
    "S1": {"slot_memory": {"enable_phase": False}},
    "S2": {"slot_memory": {"enable_inferred": False}},
    "S3": {"slot_memory": {"online_updates": 1, "episode_replay_passes": 0,
                           "allow_zero_replay_ablation": True}},
    "S4": {"slot_memory": {"transition_model": "residual"}},
    "S5": {"experiment": {"cross_episode_memory": False}},
    "S6": {"memory": {"unverified_semantic_ablation": True}},
    "I0": {"invocation": {"mode": "legacy_action_hint"}},
    "I1": {},
    "I2a": {"invocation": {"mode": "nonthinking_inject", "memory_budget_tokens": 350},
            "vlm": {"temperature": 0.0, "enable_thinking": False}},
    "I2b": {"invocation": {"mode": "nonthinking_inject", "memory_budget_tokens": 350,
                          "nonthinking_output_style": "action_only"},
            "vlm": {"temperature": 0.0, "enable_thinking": False}},
    "I3a": {"invocation": {"mode": "react_tool_call"}, "vlm": {"enable_thinking": False}},
    "I3b": {"invocation": {"mode": "react_tool_call"}, "vlm": {"enable_thinking": True}},
    "I3c": {"invocation": {"mode": "react_tool_call", "token_budget_mode": "unconstrained",
                          "max_react_turns": 4}},
}


def contrast_specs():
    for arm in ARMS:
        if arm.startswith("M") or arm == "S0":
            yield "backend", arm, "B0"
        elif arm.startswith("S"):
            yield "mechanism", arm, "S0"
        elif arm.startswith("I") and arm != "I1":
            yield "invocation", arm, "I1"


def observation(result, metric, smoke):
    if smoke:
        if metric == "survived":
            return [not episode["dead"] for episode in result["episodes"]]
        return [episode[metric] for episode in result["episodes"]]
    if metric == "crafter_score":
        return [item["crafter_score"] for item in result]
    if metric == "survived":
        return [not item["episodes"][-1]["dead"] for item in result]
    return [sum(ep[metric] for ep in item["episodes"]) / len(item["episodes"]) for item in result]


async def suite(args):
    config = load_yaml([BASE, *args.config])
    if args.smoke:
        config["experiment"].update(seeds=[42, 43, 44], max_steps_per_episode=30)
    seeds = config["experiment"]["seeds"]
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm in args.arms:
        cfg = overlay(deepcopy(config), ARMS[arm])
        if args.smoke:
            cfg["experiment"]["output_dir"] = args.output / arm
            results[arm] = await run_config(cfg, mock=True)
        else:
            results[arm] = []
            # Independently initialize one continual stream per matched seed order.
            # Cyclic orderings ensure each random map occupies each position once.
            for i, seed in enumerate(seeds):
                cfg["experiment"].update(output_dir=args.output / arm / f"stream-{i:02d}-{seed}",
                                         seeds=seeds[i:] + seeds[:i])
                results[arm].append(await run_config(cfg))
    families = {}
    for family, arm, reference in contrast_specs():
        if arm not in results or reference not in results:
            continue
        for metric in ["crafter_score", "survival_steps", "invalid_action_rate", "survived"]:
            pair = paired_difference(observation(results[arm], metric, args.smoke),
                                     observation(results[reference], metric, args.smoke),
                                     binary=metric == "survived")
            row = dict(family=family, arm=arm, reference=reference, metric=metric,
                       analysis_unit="smoke_episode" if args.smoke else "matched_stream", **pair)
            families.setdefault(family, []).append(row)
    if families:
        write_report([row for rows in families.values() for row in holm(rows)], args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    asyncio.run(suite(args))


if __name__ == "__main__":
    main()
