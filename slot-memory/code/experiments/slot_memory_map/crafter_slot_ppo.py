"""Crafter online slot-map PPO with data-parallel A800 training.

Launch with torchrun:
  torchrun --standalone --nproc_per_node=4 -m experiments.slot_memory_map.crafter_slot_ppo ...
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import os
from pathlib import Path
import random

import numpy as np
import torch

from .distributed import DistributedContext
from .ppo_core import (MODES, ActorCritic, OnlineMap, Step, fields, imagine, ppo_batch, ppo_update)
from .run import write_json
from .slot_memory import local_embedding


OBSERVATION_EMBEDDING = local_embedding()


@lru_cache(maxsize=16384)
def encode(text):
    return OBSERVATION_EMBEDDING([text])[0]


class CrafterTask:
    """Expose a local symbolic view and preserve native reward and death."""

    def __init__(self, seed, horizon):
        import crafter

        self.env = crafter.Env(seed=seed, reward=True, length=horizon)
        self.actions = tuple(self.env.action_names)
        self.steps = 0

    def reset(self):
        self.env.reset()
        self.steps = 0
        # Crafter's legacy reset returns RGB only. Read the same observer
        # fields used by step() to construct the initial symbolic view.
        player = self.env._player
        return self.describe(self.env._sem_view(), player.pos, player.inventory, player.achievements)

    def describe(self, semantic, position, inventory, achievements):
        x, y = map(int, position)
        padded = np.pad(semantic, 4, constant_values=-1)
        tiles = padded[x:x+9, y:y+9].reshape(-1)
        tokens = [('x', x), ('y', y), ('clock', self.steps // 10)]
        tokens.extend((f'item_{key}', value) for key, value in sorted(inventory.items()))
        tokens.extend((f'achievement_{key}', int(value > 0)) for key, value in sorted(achievements.items()))
        tokens.extend((f'tile_{i}', int(value)) for i, value in enumerate(tiles))
        return ' '.join(f'{name} {value}' for name, value in tokens)

    def step(self, action):
        _, reward, done, info = self.env.step(action)
        self.steps += 1
        observation = self.describe(info['semantic'], info['player_pos'], info['inventory'], info['achievements'])
        terminated = bool(done and info['discount'] == 0)
        return observation, float(reward), terminated, bool(done), info['achievements']

    def close(self):
        close = getattr(self.env, 'close', None)
        if close is not None:
            close()


class CrafterMap(OnlineMap):
    def __init__(self, action_names):
        super().__init__(action_names)
        self.observed_rewards = defaultdict(Counter)

    def update(self, traces, updates, generator):
        super().update(traces, updates, generator)
        for world, steps in traces:
            for step in steps:
                key = (world, self.id_for(step.source), step.action, self.id_for(step.target), step.terminal)
                self.observed_rewards[key][step.reward] += 1

    def imagined_step(self, layout, source, action, rng, infer):
        observed = super().imagined_step(layout, source, action, rng, infer=False)
        if observed is not None:
            return observed
        if not infer or not self.action_names[action].startswith('move_'):
            return None
        candidates = self.predict(layout, source, action)
        if len(candidates) < 2:
            return None
        (target, distance), (_, second) = candidates
        before, after = fields(self.text(source)), fields(self.text(target))
        stable = all(before[key] == after[key] for key in before if key.startswith(('item_', 'achievement_')))
        if (stable and (layout, target) not in self.terminal
                and distance <= 0.65 and distance <= 0.7 * second):
            self.inferred[layout, source, action, target] += 1
            return target, False, True
        return None

    def sample_reward(self, rng, world, source, action, target, terminal, inferred):
        if inferred:
            return 0.0
        rewards = self.observed_rewards[world, source, action, target, terminal]
        return rng.choices(list(rewards), weights=list(rewards.values()))[0]

    def stats(self):
        return {'memory_nodes': sum(map(len, self.nodes.values())),
                'memory_edges': sum(len(outcomes) for edges in self.edges.values()
                                    for outcomes in edges.values()),
                'observed_rewards': len(self.observed_rewards),
                'inferred_edges': len(self.inferred)}


def rollout(seed, count, horizon, actor, generator, rng, memory=None, explore=False, evaluation=False):
    task = CrafterTask(seed, horizon)
    try:
        text = task.reset()
        segments, reward_sum, unlocked = [], 0.0, 0
        steps, probed = [], set()
        for _ in range(count):
            if explore:
                action = memory.explore(seed, text, rng, probed)
                probed.add((memory.id_for(text), action))
                log_prob = value = 0.0
            else:
                action, log_prob, value = actor.sample(text, generator)
            following, reward, terminal, done, achievements = task.step(action)
            steps.append(Step(text, action, following, reward, terminal, log_prob, value))
            reward_sum += reward
            unlocked = max(unlocked, sum(value > 0 for value in achievements.values()))
            text = following
            if done:
                segments.append((seed, steps))
                steps = []
                if evaluation:
                    break
                # Recreate the first world for this seed. A reset on the same
                # Crafter object increments its internal world-generation seed.
                task.close()
                task = CrafterTask(seed, horizon)
                text = task.reset()
        if steps:
            segments.append((seed, steps))
        return segments, {'return': reward_sum, 'unlocked': unlocked}
    finally:
        task.close()


def resolve_device(request):
    if request == 'cuda' or (request == 'auto' and torch.cuda.is_available()):
        return f'cuda:{int(os.environ.get("LOCAL_RANK", "0"))}'
    return 'cpu'


def state_dict_cpu(module):
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def evaluate(actor, args, ctx, round_id):
    seeds = list(range(args.eval_start, args.eval_start + args.eval_count))
    local = seeds[ctx.rank::ctx.world_size]
    results = []
    for seed in local:
        generator = torch.Generator(device=ctx.device).manual_seed(args.seed + 100000 + seed)
        _, result = rollout(seed, args.eval_horizon, args.eval_horizon, actor, generator,
                            random.Random(seed), evaluation=True)
        results.append({'seed': seed, **result})
    merged = [item for bucket in ctx.gather(results) for item in bucket]
    return {'round': round_id, 'held': sorted(merged, key=lambda item: item['seed'])}


def run(args, actions, actor, memory, ctx):
    optimizer = torch.optim.AdamW(actor.parameters(), lr=args.learning_rate)
    real_rng = random.Random(args.seed + 10 + ctx.rank * 1000)
    replay_rng = random.Random(args.seed + 20 + ctx.rank * 1000)
    real_gen = torch.Generator(device=ctx.device).manual_seed(args.seed + 30 + ctx.rank * 1000)
    imagined_gen = torch.Generator(device=ctx.device).manual_seed(args.seed + 40 + ctx.rank * 1000)
    binder_gen = torch.Generator().manual_seed(args.seed + 50 + ctx.rank * 1000)
    ppo_gen = torch.Generator(device=ctx.device).manual_seed(args.seed + 60 + ctx.rank * 1000)
    history, evaluations = [], []
    for index in range(args.rounds):
        round_id = index + 1
        real, exploratory = [], []
        for chunk in range(4):
            world = (index * 4 + chunk + ctx.rank) % args.world_count
            explore = args.mode == 'frontier' and index > 0 and chunk == 3
            segments, _ = rollout(world, args.chunk_steps, args.episode_horizon,
                                  actor, real_gen, real_rng, memory, explore)
            (exploratory if explore else real).extend(segments)
        stats = {'round': round_id,
                 'real_steps': sum(len(steps) for _, steps in real + exploratory),
                 'exploration_steps': sum(len(steps) for _, steps in exploratory)}
        imagined = []
        if memory is not None:
            learn_slots = args.mode in ('slot', 'frontier')
            memory.update(real + exploratory, args.binder_updates if learn_slots else 0, binder_gen)
            if learn_slots and not args.no_sync_binder:
                ctx.average_params(memory.memory.binder)
                memory.refresh()
            imagined, counts = imagine(memory, actor, 4 * args.chunk_steps, args.imagined_horizon,
                                       replay_rng, imagined_gen, learn_slots,
                                       reward=lambda *edge: memory.sample_reward(replay_rng, *edge))
            stats.update(counts, **memory.stats())
        stats.update(ppo_update(actor, optimizer, ppo_batch(actor, real), ppo_batch(actor, imagined),
                                args.ppo_updates, ppo_gen, reducer=ctx.all_reduce_grads))
        if (args.eval_every and (round_id == 1 or round_id % args.eval_every == 0)) or round_id == args.rounds:
            result = evaluate(actor, args, ctx, round_id)
            evaluations.append(result)
            stats['held_return'] = sum(item['return'] for item in result['held']) / len(result['held'])
            stats['held_unlocked'] = sum(item['unlocked'] for item in result['held']) / len(result['held'])
        history.append(stats)
        if ctx.main:
            print(f"round {round_id}/{args.rounds} steps={stats['real_steps']} "
                  f"eval={stats.get('held_return', float('nan')):.2f}", flush=True)
        if args.checkpoint_every and round_id % args.checkpoint_every == 0:
            torch.save(state_dict_cpu(actor), args.output / f'actor_rank{ctx.rank}.pt')
    return history, evaluations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify interfaces without optimizer updates.')
    parser.add_argument('--mode', choices=MODES, default='frontier')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=24)
    parser.add_argument('--chunk-steps', type=int, default=64)
    parser.add_argument('--episode-horizon', type=int, default=512)
    parser.add_argument('--imagined-horizon', type=int, default=8)
    parser.add_argument('--world-count', type=int, default=8)
    parser.add_argument('--binder-updates', type=int, default=48)
    parser.add_argument('--ppo-updates', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--eval-every', type=int, default=6)
    parser.add_argument('--eval-start', type=int, default=100)
    parser.add_argument('--eval-count', type=int, default=8)
    parser.add_argument('--eval-horizon', type=int, default=512)
    parser.add_argument('--checkpoint-every', type=int, default=0)
    parser.add_argument('--no-sync-binder', action='store_true',
                        help='Keep per-rank binder parameters (debug only).')
    args = parser.parse_args()
    if min(args.rounds, args.chunk_steps, args.episode_horizon, args.imagined_horizon,
           args.binder_updates, args.ppo_updates, args.world_count, args.eval_count,
           args.eval_horizon) < 1 or args.seed < 0:
        parser.error('Use positive budgets and a nonnegative seed.')
    if not args.check and args.output is None:
        parser.error('--output is required for training.')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = resolve_device('cpu' if args.check else args.device)
    task = CrafterTask(0, args.episode_horizon)
    actions = task.actions
    task.close()
    actor = ActorCritic(OBSERVATION_EMBEDDING.width, len(actions), encode).to(device)
    if args.check:
        generator = torch.Generator().manual_seed(args.seed)
        rng = random.Random(args.seed)
        memory = CrafterMap(actions)
        traces, _ = rollout(0, 24, 32, actor, generator, rng)
        memory.update(traces, 0, generator)
        synthetic, stats = imagine(memory, actor, 12, 3, rng, generator, False,
                                   reward=lambda *edge: memory.sample_reward(rng, *edge))
        assert stats['imagined_steps'] > 0
        assert ppo_batch(actor, traces)[0].shape == (24, OBSERVATION_EMBEDDING.width)
        assert ppo_batch(actor, synthetic) is not None
        print(f'Crafter interface OK: {len(actions)} actions, 24 real steps, {stats["imagined_steps"]} graph steps.')
        return

    args.output.mkdir(parents=True, exist_ok=True)
    ctx = DistributedContext(device)
    memory = CrafterMap(actions) if args.mode != 'real' else None
    try:
        if ctx.main:
            print(f'device={ctx.device} world_size={ctx.world_size} mode={args.mode}', flush=True)
        history, evaluations = run(args, actions, actor, memory, ctx)
        torch.save(state_dict_cpu(actor), args.output / f'actor_rank{ctx.rank}.pt')
        if memory is not None:
            write_json(args.output / f'slot_graph_rank{ctx.rank}.json', memory.memory.export_graph())
            write_json(args.output / f'content_rank{ctx.rank}.json', {key: value.text
                       for key, value in memory.memory.content.records.items()})
            write_json(args.output / f'world_rewards_rank{ctx.rank}.json', [
                {'world_seed': world, 'source': source, 'action': actions[action],
                 'target': target, 'terminal': terminal, 'rewards': dict(rewards)}
                for (world, source, action, target, terminal), rewards in memory.observed_rewards.items()])
        histories = ctx.gather(history)
        ctx.barrier()
        if ctx.main:
            torch.save(state_dict_cpu(actor), args.output / 'actor.pt')
            if memory is not None:
                torch.save(memory.memory.binder.checkpoint(memory.memory.content.embed.name),
                           args.output / 'binder.pt')
                write_json(args.output / 'content.json', {key: value.text
                           for key, value in memory.memory.content.records.items()})
                write_json(args.output / 'world_rewards.json', [
                    {'world_seed': world, 'source': source, 'action': actions[action],
                     'target': target, 'terminal': terminal, 'rewards': dict(rewards)}
                    for (world, source, action, target, terminal), rewards in memory.observed_rewards.items()])
            write_json(args.output / 'metrics.json', {
                'mode': args.mode, 'seed': args.seed, 'world_size': ctx.world_size,
                'device': str(ctx.device),
                'config': {key: str(value) if isinstance(value, Path) else value
                           for key, value in vars(args).items() if key != 'output'},
                'rounds': history, 'rank_rounds': histories,
                'evaluations': evaluations, 'held': evaluations[-1]['held'] if evaluations else []})
    finally:
        ctx.close()


if __name__ == '__main__':
    main()
