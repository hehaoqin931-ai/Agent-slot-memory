"""Small-sample online slot map and matched-budget PPO on MiniGrid DoorKey."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import random

import gymnasium as gym
import torch

from .doorkey_text import describe
from .minigrid_doorkey import ACTION_NAMES, ENV_ACTIONS, STAGES, scene
from .ppo_core import (GAMMA, MODES, ActorCritic as CoreActorCritic, OnlineMap as CoreMap,
                       Step, fields, imagine as _imagine, ppo_batch, ppo_update)
from .run import write_json


ENVIRONMENT = 'MiniGrid-DoorKey-6x6-v0'


@lru_cache(maxsize=32768)
def task_geometry(text):
    state = fields(text)
    stage = STAGES.index(state['progress'])
    target = ('key', 'door', 'goal', 'goal')[stage]
    dx = int(state[f'{target}_x']) - int(state['x'])
    dy = int(state[f'{target}_y']) - int(state['y'])
    cosine, sine = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(state['facing'])]
    return stage, dx * cosine + dy * sine, -dx * sine + dy * cosine


@lru_cache(maxsize=32768)
def actor_input(text):
    stage, forward, right = task_geometry(text)
    state = fields(text)
    return torch.tensor([float(stage == i) for i in range(4)]
                        + [forward / 4, right / 4, float(state['blocked']),
                           float(forward == 1 and right == 0)])


def potential(text):
    stage, forward, right = task_geometry(text)
    return 0.32 * stage - 0.10 * (abs(forward) + abs(right))


def reward_for(source, target, terminated):
    return float(terminated) + GAMMA * (0 if terminated else potential(target)) - potential(source) - 0.01


class ActorCritic(CoreActorCritic):
    def __init__(self, input_size=8, action_count=len(ACTION_NAMES)):
        super().__init__(input_size, action_count, actor_input)


class OnlineMap(CoreMap):
    def __init__(self, action_names=ACTION_NAMES):
        super().__init__(action_names)

    def inferred_step(self, layout, source, action):
        if action >= 3:
            return None
        candidates = self.predict(layout, source, action)
        if len(candidates) != 2:
            return None
        (destination, distance), (_, alternative) = candidates
        same_stage = fields(self.text(destination))['progress'] == fields(self.text(source))['progress']
        if same_stage and distance <= 0.65 and distance <= 0.7 * alternative:
            return destination
        return None


def layout_split(env, train_count=8, held_count=12):
    """Choose the topology split once and reuse it in every paired run."""
    held_topologies = set()
    candidate = 25000
    while len(held_topologies) < 3:
        _, topology, _ = scene(env, candidate)
        held_topologies.add(topology)
        candidate += 1
    result = []
    for held, limit in ((False, train_count), (True, held_count)):
        seeds, seen_layouts, topologies = [], set(), set()
        offset = 25000 if held else 0
        for candidate in range(offset, offset + 20000):
            layout, topology, _ = scene(env, candidate)
            if layout not in seen_layouts and (topology in held_topologies) == held:
                seeds.append(candidate)
                seen_layouts.add(layout)
                topologies.add(topology)
                if len(seeds) == limit:
                    break
        if len(seeds) != limit:
            raise RuntimeError('Not enough distinct layouts for the requested split.')
        result.append((seeds, sorted(topologies)))
    assert not set(result[0][1]) & set(result[1][1])
    return result


def collect(env, layout, actor, count, generator, rng, memory=None, explore=False):
    remaining = count
    segments = []
    probed = set()
    while remaining:
        _, _, door = scene(env, layout)
        text = describe(env.unwrapped, door, False)
        prefix = memory.frontier(layout, memory.id_for(text), remaining // 2, rng) if explore else []
        steps = []
        while remaining:
            if explore:
                action = (prefix[len(steps)] if len(steps) < len(prefix)
                          else memory.explore(layout, text, rng, probed))
                probed.add((memory.id_for(text), action))
                log_prob, value = 0.0, 0.0
            else:
                action, log_prob, value = actor.sample(text, generator)
            _, task_reward, terminated, truncated, _ = env.step(ENV_ACTIONS[action])
            following = describe(env.unwrapped, door, terminated and task_reward > 0)
            steps.append(Step(text, action, following, reward_for(text, following, terminated),
                              terminated, log_prob, value))
            remaining -= 1
            text = following
            if terminated or truncated:
                break
        segments.append((layout, steps))
    return segments


def _door_reward(memory, layout, source, action, destination, terminal, inferred):
    return reward_for(memory.text(source), memory.text(destination), terminal)


def imagine(memory, actor, target_steps, horizon, rng, generator, infer, reward=None):
    return _imagine(memory, actor, target_steps, horizon, rng, generator, infer,
                    reward or (lambda *edge: _door_reward(memory, *edge)))


def evaluate(env, layouts, actor, horizon):
    generator = torch.Generator().manual_seed(82001)
    results = {}
    for greedy, repeats in ((False, 3), (True, 1)):
        totals = Counter(episodes=0, pickup=0, opened=0, solved=0)
        by_layout = {}
        for layout in layouts:
            solved = 0
            for _ in range(repeats):
                _, _, door = scene(env, layout)
                base = env.unwrapped
                pickup = opened = success = False
                totals['episodes'] += 1
                for _ in range(horizon):
                    action, _, _ = actor.sample(describe(base, door, False), generator, greedy=greedy)
                    _, reward, terminated, truncated, _ = env.step(ENV_ACTIONS[action])
                    pickup |= base.carrying is not None
                    opened |= door.is_open
                    success |= reward > 0
                    if terminated or truncated:
                        break
                totals.update(pickup=int(pickup), opened=int(opened), solved=int(success))
                solved += int(success)
            by_layout[layout] = solved
        results['greedy' if greedy else 'sampled'] = {**totals, 'solved_by_layout': by_layout}
    return results


def audit_inferred(env, memory, limit, rng):
    predictions = sorted(memory.inferred)
    selected = rng.sample(predictions, min(limit, len(predictions)))
    totals = Counter(unique_inferred=len(predictions), audited=0, exact=0, environment_steps=0)
    for layout, source, action, destination in selected:
        _, _, door = scene(env, layout)
        start = describe(env.unwrapped, door, False)
        root = memory.id_for(start)
        path = memory.prefixes(layout, root).get(source)
        if path is None:
            continue
        for step in path:
            env.step(ENV_ACTIONS[step])
        totals['environment_steps'] += len(path)
        if describe(env.unwrapped, door, False) != memory.text(source):
            continue
        _, reward, ended, _, _ = env.step(ENV_ACTIONS[action])
        totals['environment_steps'] += 1
        actual = describe(env.unwrapped, door, ended and reward > 0)
        totals.update(audited=1, exact=int(actual == memory.text(destination)))
    return dict(totals)


def run(args, env, training, held):
    torch.manual_seed(args.seed)
    actor = ActorCritic()
    optimizer = torch.optim.AdamW(actor.parameters(), lr=0.001)
    memory = OnlineMap() if args.mode != 'real' else None
    real_rng, replay_rng = random.Random(args.seed + 10), random.Random(args.seed + 20)
    real_gen = torch.Generator().manual_seed(args.seed + 30)
    imagined_gen = torch.Generator().manual_seed(args.seed + 40)
    binder_gen = torch.Generator().manual_seed(args.seed + 50)
    ppo_gen = torch.Generator().manual_seed(args.seed + 60)
    history = []
    for round_id in range(1, args.rounds + 1):
        real, exploratory = [], []
        for chunk in range(4):
            layout = training[((round_id - 1) * 4 + chunk) % len(training)]
            explore = args.mode == 'frontier' and round_id > 1 and chunk == 3
            segments = collect(env, layout, actor, args.chunk_steps, real_gen, real_rng, memory, explore)
            (exploratory if explore else real).extend(segments)
        real_count = sum(len(trace) for _, trace in real)
        exploration_count = sum(len(trace) for _, trace in exploratory)
        stats = {'round': round_id, 'real_steps': real_count + exploration_count,
                 'policy_steps': real_count, 'exploration_steps': exploration_count,
                 'real_trajectories': len(real) + len(exploratory)}
        simulated = []
        if memory is not None:
            binder_updates = args.binder_updates if args.mode in ('slot', 'frontier') else 0
            memory.update(real + exploratory, binder_updates, binder_gen)
            simulated, counts = imagine(memory, actor, args.chunk_steps * 4, args.imagined_horizon,
                                        replay_rng, imagined_gen, args.mode in ('slot', 'frontier'))
            stats.update(counts, binder_updates=binder_updates,
                         memory_nodes=sum(map(len, memory.nodes.values())),
                         memory_edges=sum(len(outcomes) for edges in memory.edges.values()
                                          for outcomes in edges.values()))
        stats.update(ppo_update(actor, optimizer, ppo_batch(actor, real), ppo_batch(actor, simulated),
                                args.ppo_updates, ppo_gen))
        if round_id == 1 or round_id % args.eval_every == 0 or round_id == args.rounds:
            stats['held'] = evaluate(env, held, actor, args.eval_horizon)
            print(round_id, stats['held']['sampled']['solved'], stats['held']['greedy']['solved'], flush=True)
        history.append(stats)
    audit = audit_inferred(env, memory, 80, replay_rng) if memory else {}
    return actor, memory, history, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=24)
    parser.add_argument('--chunk-steps', type=int, default=64)
    parser.add_argument('--ppo-updates', type=int, default=16)
    parser.add_argument('--binder-updates', type=int, default=48)
    parser.add_argument('--imagined-horizon', type=int, default=8)
    parser.add_argument('--eval-every', type=int, default=6)
    parser.add_argument('--eval-horizon', type=int, default=96)
    args = parser.parse_args()
    if min(args.rounds, args.chunk_steps, args.ppo_updates, args.binder_updates,
           args.imagined_horizon, args.eval_every, args.eval_horizon) < 1 or args.seed < 0:
        parser.error('Use positive budgets and a nonnegative seed.')
    torch.set_num_threads(1)
    env = gym.make(ENVIRONMENT)
    try:
        (training, train_topologies), (held, held_topologies) = layout_split(env)
        actor, memory, history, audit = run(args, env, training, held)
    finally:
        env.close()
    args.output.mkdir(parents=True, exist_ok=True)
    config = {key: value for key, value in vars(args).items() if key != 'output'}
    write_json(args.output / 'metrics.json', {'environment': ENVIRONMENT, 'config': config,
               'training_layouts': training, 'held_layouts': held, 'training_topologies': train_topologies,
               'held_topologies': held_topologies, 'rounds': history, 'inferred_audit': audit})
    torch.save(actor.state_dict(), args.output / 'actor.pt')
    if memory:
        torch.save(memory.memory.binder.checkpoint(memory.memory.content.embed.name), args.output / 'binder.pt')
        write_json(args.output / 'slot_graph.json', memory.memory.export_graph())
        write_json(args.output / 'layout_edges.json', [
            {'layout_seed': layout, 'source': source, 'action': ACTION_NAMES[action],
             'target': target, 'terminal': terminal, 'visits': count}
            for layout, edges in memory.edges.items()
            for (source, action), outcomes in edges.items()
            for (target, terminal), count in outcomes.items()
        ])
        write_json(args.output / 'content.json', {key: record.text
                   for key, record in memory.memory.content.records.items()})


if __name__ == '__main__':
    main()
