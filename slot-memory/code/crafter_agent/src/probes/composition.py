"""CPU-only A1–A3 probes with state-combination and transition holdouts."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import product
import math
from pathlib import Path
import random

import torch

from ..agent.continual_and_probe_runner import SelectiveMetrics
from ..agent.within_seed_runner import _dump
from ..core.state_card_and_memory_api import CanonicalFactEmbedder, UniversalStateCard
from ..memory.embedder import build_embedder
from ..memory.selective_rollout_readout import DeltaReadout, ReadoutConfig, SphericalSlotMemory, delta
from ..memory.spherical_slot_map import SphericalSlotConfig

COLORS = ("blue", "red", "yellow", "green", "orange", "purple", "pink", "white")
ANIMALS = ("bear", "cat", "deer", "duck", "horse", "lion", "mouse", "wolf")
FRONT = ("tree", "water", "stone", "empty")
DISTRACTOR = "background: overcast"
ACTIONS = ("left", "right", "up", "down")
GRID_ACTIONS = ("advance", "turn_left", "turn_right", "interact", "equip")
FAMILIES = {
    "A1": ("slot64", "single_slot64", "without_regularizers", "observed_bfs", "text_rag"),
    "A2": ("slot64", "gate_only", "static", "single_slot64"),
    "A3": ("slot64", "whole_json_no_lift"),
}


@dataclass(frozen=True)
class Case:
    source: tuple[int, ...]
    actions: tuple[str, ...]
    target: tuple[int, ...]
    group: str


class World:
    def __init__(self, family, seed):
        self.family, self.seed = family, seed
        if family == "A1":
            self.states = list(product(range(8), range(8)))
            self.actions = ACTIONS
        else:
            self.states = list(product(range(4), range(4), range(4), range(4), range(2)))
            self.actions = GRID_ACTIONS

    def step(self, state, action):
        if self.family == "A1":
            color, animal = state
            dc, da = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}[action]
            return ((color + dc) % 8, (animal + da) % 8)
        x, y, front, inventory, equipped = state
        if action == "advance" and x < 3 and (x, y) not in {(1, 1), (2, 2)} and front != 2:
            return x + 1, y, (front + 1) % 4, inventory, equipped
        if action in {"turn_left", "turn_right"}:
            offset = -1 if action == "turn_left" else 1
            return x, (y + offset) % 4, (front + offset) % 4, inventory, equipped
        if action == "interact" and (front == 0 or (front == 2 and equipped)):
            return x, y, front, min(3, inventory + 1), equipped
        if action == "interact" and front == 1:
            return x, y, front, max(0, inventory - 1), equipped
        if action == "equip" and inventory >= 2:
            return x, y, front, inventory - 2, 1
        return state

    def card(self, state, *, noisy=False):
        if self.family == "A1":
            color, animal = state
            return UniversalStateCard("animal color grid", (f"color: {COLORS[color]}",),
                                      (f"animal: {ANIMALS[animal]}",))
        x, y, front, inventory, tool = state
        local_facts = [f"lane: {x}", f"heading: {y}", f"front: {FRONT[front]}"]
        agent_facts = [f"inventory: {inventory}", f"tool: {('none', 'wood pick')[tool]}"]
        if self.family == "A3":
            if random.Random(repr((self.seed, state))).random() < .85:
                local_facts.append(DISTRACTOR)
            if noisy:
                rng = random.Random(repr(("language", self.seed, state)))
                if rng.random() < .5:
                    synonym = ("woodland tree", "pond water", "rock stone", "open ground")[front]
                    local_facts[2] = f"front: {synonym}"
                rng.shuffle(local_facts)
                rng.shuffle(agent_facts)
        return UniversalStateCard("survival grid", tuple(agent_facts), tuple(local_facts))

    def truth(self, state):
        return set(self.card(state).normalized_facts()) - {DISTRACTOR}

    def manifest(self):
        rng = random.Random(self.seed)
        if self.family == "A1":
            pairs = list(range(8))
            rng.shuffle(pairs)
            held = {(color, pairs[(color + offset) % 8]) for color in range(8) for offset in (0, 3)}
        else:
            held = {state for state in self.states if (state[0] + state[1] + state[2] + state[3] + state[4]) % 5 == self.seed % 5}
        available = [(source, action, self.step(source, action))
                     for source in self.states for action in self.actions
                     if source not in held and self.step(source, action) not in held]
        rng.shuffle(available)
        cutoff = 64 if self.family == "A1" else min(96, len(available) // 4)
        withheld_edges, training = available[:cutoff], available[cutoff:]
        cases = [Case(source, (action,), target, "held_edge") for source, action, target in withheld_edges]
        for source in sorted(held):
            fixed_action = self.actions[(sum(source) + self.seed) % len(self.actions)]
            for length in (1, 2, 3):
                actions = (fixed_action, *(rng.choice(self.actions) for _ in range(length - 1)))
                target = source
                for action in actions:
                    target = self.step(target, action)
                cases.append(Case(source, actions, target, "held_state"))
        assert all(src not in held and tgt not in held for src, _, tgt in training)
        assert not (set(withheld_edges) & set(training))
        return held, training, cases


def _slot_model(world, train_rows, arm, updates, embed):
    variants = {"single_slot64": {"slots": 1, "slot_dim": 64},
                "without_regularizers": {"lambda_sparse": 0., "lambda_util": 0.,
                                         "lambda_decorr": 0., "lambda_residual": 0.,
                                         "lambda_uniform": 0., "lambda_balance": 0.},
                "gate_only": {"operator": "gate_only"}, "static": {"operator": "static"}}
    # These fixed offline probe arms share the same uniform budget and holdout.
    cfg = SphericalSlotConfig(seed=world.seed, replay_sampler="uniform", online_replay_steps=0,
                              episode_replay_steps=updates, replay_batch_size=64, warmup_steps=0,
                              **variants.get(arm, {}))
    readout = ReadoutConfig(method="no_lift" if arm == "whole_json_no_lift" else "selective")
    memory = SphericalSlotMemory(cfg, readout, CanonicalFactEmbedder(
        embed, mode="whole" if arm == "whole_json_no_lift" else "atomic"))
    for i, (state, action, target) in enumerate(train_rows):
        # Separate independent transitions so the probe cannot accidentally
        # stitch them into observed multi-step episodes.
        memory.record(world.card(state), action, world.card(target), (i, 0))
    training = memory.on_episode_end(0, (), {})
    return memory, training


def _observed_baselines(world, training, embed, arm):
    observed = defaultdict(list)
    for source, action, target in training:
        observed[action].append((source, target))
    cache = CanonicalFactEmbedder(embed)
    matrices = {action: torch.stack([cache.encode(world.card(source)) for source, _ in rows])
                for action, rows in observed.items()}

    def predict(case, noisy):
        current = case.source
        if arm == "observed_bfs":
            frontier = {current}
            for action in case.actions:
                frontier = {tgt for src, tgt in observed.get(action, ()) if src in frontier}
                if not frontier:
                    return DeltaReadout("uncertain")
            if len(frontier) != 1:
                return DeltaReadout("uncertain")
            current = next(iter(frontier))
            return delta(world.truth(case.source), world.truth(current), "observed", 1.)
        added, removed = set(), set()
        facts = world.truth(current)
        query = world.card(current, noisy=noisy)
        for action in case.actions:
            if action not in matrices:
                return DeltaReadout("uncertain")
            index = int((matrices[action] @ cache.encode(query)).argmax())
            source, target = observed[action][index]
            before, after = world.truth(source), world.truth(target)
            added.update(after - before)
            removed.update(before - after)
            current = target
            query = world.card(current)
        prediction = (facts - removed) | added
        return delta(facts, prediction, "historical_rag", 1.)

    return predict


def _dci(memory, world, training, held):
    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier

    train = sorted({state for src, _, tgt in training for state in (src, tgt)})
    test = sorted(held)

    def coords(states):
        with torch.no_grad():
            vectors = torch.stack([memory.embed.encode(world.card(state)) for state in states])
            return memory.replay.model.encode(vectors).flatten(1).numpy()

    train_x, test_x = coords(train), coords(test)
    importance, accuracy = [], []
    train_y, test_y = np.asarray(train), np.asarray(test)
    for axis in range(train_y.shape[1]):
        classifier = ExtraTreesClassifier(n_estimators=32, random_state=world.seed)
        classifier.fit(train_x, train_y[:, axis])
        importance.append(classifier.feature_importances_.reshape(
            memory.cfg.slots, memory.cfg.slot_dim).sum(1))
        accuracy.append(float(classifier.score(test_x, test_y[:, axis])))
    values = np.stack(importance, axis=1)

    def weighted_entropy(table):
        weights = table.sum(axis=1)
        probs = table / np.maximum(weights[:, None], 1e-12)
        entropy = -(probs * np.log(np.maximum(probs, 1e-12))).sum(axis=1)
        if table.shape[1] == 1:
            return 0.
        return float(1 - (weights * entropy).sum() / max(weights.sum(), 1e-12) / math.log(table.shape[1]))

    return {"disentanglement": weighted_entropy(values), "completeness": weighted_entropy(values.T),
            "heldout_informativeness": float(np.mean(accuracy))}


def evaluate(world, cases, predict, *, noisy):
    groups = defaultdict(SelectiveMetrics)
    records = []
    for case in cases:
        before, after = world.truth(case.source), world.truth(case.target)
        prediction = predict(case, noisy)
        for group in ("all", case.group, f"{case.group}_depth{len(case.actions)}"):
            groups[group].add(before, after, prediction.added, prediction.removed, prediction.preserved,
                              responded=prediction.mode != "uncertain")
        records.append({"case": asdict(case), "truth_before": sorted(before), "truth_after": sorted(after),
                        "prediction": asdict(prediction)})
    counts = sum(DISTRACTOR in row["prediction"]["added"] or DISTRACTOR in row["prediction"]["removed"]
                 for row in records)
    for group, metrics in list(groups.items()):
        groups[group] = metrics.report()
    return dict(groups), records, 1 - counts / len(records)


def run_probes(output, *, level, seeds, updates, compute_dci=True):
    output.mkdir(parents=True, exist_ok=False)
    embed = build_embedder("lexical-hash-v1", 256)
    families = tuple(FAMILIES) if level == "all" else (level,)
    summary = {}
    for family in families:
        summary[family] = {}
        for seed in seeds:
            world = World(family, seed)
            held, training, cases = world.manifest()
            out = output / family / f"seed-{seed}"
            out.mkdir(parents=True)
            training_set = {(src, act, dst) for src, act, dst in training}
            _dump(out / "manifest.json", {"held_combinations": sorted(held), "train_edges": sorted(training_set),
                                         "cases": [asdict(case) for case in cases]})
            seed_summary = {}
            for arm in FAMILIES[family]:
                metrics, dci = None, None
                if arm in {"observed_bfs", "text_rag"}:
                    predict = _observed_baselines(world, training, embed, arm)
                else:
                    memory, metrics = _slot_model(world, training, arm, updates, embed)

                    def predict(case, noisy):
                        return memory.predict(world.card(case.source, noisy=noisy), case.actions)

                    if compute_dci and family == "A1":
                        dci = _dci(memory, world, training, held)
                scores, rows, rejection = evaluate(world, cases, predict, noisy=family == "A3")
                entry = {"metrics": scores, "optimizer": metrics, "dci": dci}
                if family == "A3":
                    clean_scores, _, _ = evaluate(world, cases, predict, noisy=False)
                    clean = clean_scores["all"]["readout_fact_f1"]
                    noisy = scores["all"]["readout_fact_f1"]
                    shuffled = world.card(cases[0].source)
                    shuffled = replace(shuffled, agent_state=tuple(reversed(shuffled.agent_state)),
                                       world_facts=tuple(reversed(shuffled.world_facts)))
                    query = world.card(cases[0].source)
                    entry.update(clean_f1=clean, f1_retention=noisy / clean if clean and noisy is not None else None,
                                 background_rejection=rejection,
                                 shuffle_cosine=float(memory.embed.encode(query) @ memory.embed.encode(shuffled)))
                _dump(out / f"{arm}.json", {"summary": entry, "cases": rows})
                seed_summary[arm] = entry
            summary[family][seed] = seed_summary
    _dump(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=("all", *FAMILIES), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--updates", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-dci", action="store_true")
    args = parser.parse_args()
    if args.updates < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide a positive update budget and distinct seeds")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    run_probes(args.output, level=args.level, seeds=args.seeds, updates=args.updates, compute_dci=not args.skip_dci)


if __name__ == "__main__":
    main()
