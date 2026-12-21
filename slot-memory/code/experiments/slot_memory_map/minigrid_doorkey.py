"""Slot memory on real MiniGrid DoorKey RGB and task progress."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import random

import gymnasium as gym
import minigrid  # Registers environments.
from minigrid.core.world_object import Door, Goal, Key, Wall
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from doorkey_scaffold.environment import solve
from .run import phase_distance, wrap, write_json
from .transition_map import ObservedMap, PhaseTransition, axis_penalty, effect_summary, horizon_metrics, phase_features, rgb_keys


ENVIRONMENT = 'MiniGrid-DoorKey-8x8-v0'
ACTION_NAMES = ('left', 'right', 'forward', 'pickup', 'toggle')
ENV_ACTIONS = (0, 1, 2, 3, 5)
STAGES = ('seeking_key', 'has_key', 'door_open', 'complete')
IMAGE_SIZE = 32


@dataclass
class Episode:
    layout: str
    topology: str
    seed: int
    rgb: np.ndarray
    stages: np.ndarray
    actions: np.ndarray
    pose_audit: np.ndarray

    def node_ids(self):
        return rgb_keys(self.rgb, self.stages)


def scene(env, seed):
    env.reset(seed=seed)
    base = env.unwrapped
    layout = sha256(base.grid.encode().tobytes()).hexdigest()[:24]
    door = next(obj for obj in base.grid.grid if isinstance(obj, Door))
    static_tiles = [(index, obj.type) for index, obj in enumerate(base.grid.grid)
                    if isinstance(obj, (Wall, Door, Goal))]
    topology = sha256(repr(static_tiles).encode()).hexdigest()[:24]
    return layout, topology, door


def collect_episode(env, seed, variant):
    layout, topology, door = scene(env, seed)
    base = env.unwrapped
    rng = random.Random(seed * 1009 + variant * 9349 + 11)
    frames, stages, actions, poses = [], [], [], []

    def record(complete):
        rgb = base.get_frame(highlight=False, tile_size=4, agent_pov=False)
        frames.append(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        stage = 3 if complete else 2 if door.is_open else 1 if isinstance(base.carrying, Key) else 0
        stages.append(stage)
        poses.append((*map(int, base.agent_pos), int(base.agent_dir)))

    def step(action):
        _, reward, terminated, truncated, _ = env.step(ENV_ACTIONS[action])
        if truncated:
            raise RuntimeError('Collected route exceeded the environment step budget.')
        complete = bool(terminated and reward > 0)
        actions.append(action)
        record(complete)
        return complete

    record(False)
    for _ in range(rng.randrange(5, 11)):
        # Explore the initial room using real atomics. A key is acquired only
        # on the subsequent expert route.
        if step(rng.randrange(3)):
            raise RuntimeError('Reached the goal before following the expert route.')
    route = solve(env)
    complete = False
    for env_action in route:
        if rng.random() < 0.32:
            turn = rng.randrange(2)
            if step(turn) or step(1 - turn):
                raise RuntimeError('A rotation unexpectedly completed the task.')
        if rng.random() < 0.5:
            front = base.grid.get(*base.front_pos)
            noops = []
            if front is not None and not front.can_overlap():
                noops.append(2)
            if not isinstance(front, Key):
                noops.append(3)
            if not isinstance(front, Door):
                noops.append(4)
            if noops and step(rng.choice(noops)):
                raise RuntimeError('A no-op unexpectedly completed the task.')
        complete = step(ENV_ACTIONS.index(env_action))
    if not complete or set(stages) != set(range(4)):
        raise AssertionError('A successful demonstration must reach all four milestones.')
    return Episode(layout, topology, seed, np.stack(frames), np.asarray(stages),
                   np.asarray(actions), np.asarray(poses))


def collect_splits(train_layouts, test_layouts, seed):
    env = gym.make(ENVIRONMENT, render_mode='rgb_array')
    train, same_layout, new_layout = [], [], []
    used = set()
    try:
        held_topologies = set()
        candidate = 50000 * seed + 25000
        while len(held_topologies) < min(6, test_layouts):
            _, topology, _ = scene(env, candidate)
            held_topologies.add(topology)
            candidate += 1
        for is_train, count in ((True, train_layouts), (False, test_layouts)):
            accepted = 0
            candidate = 50000 * seed + (0 if is_train else 25000)
            while accepted < count:
                layout, topology, _ = scene(env, candidate)
                if layout not in used and (topology in held_topologies) != is_train:
                    used.add(layout)
                    accepted += 1
                    if is_train:
                        train.extend(collect_episode(env, candidate, variant) for variant in (0, 1))
                        same_layout.append(collect_episode(env, candidate, 2))
                    else:
                        new_layout.extend(collect_episode(env, candidate, variant) for variant in (0, 1))
                candidate += 1
                if candidate >= 50000 * seed + (25000 if is_train else 50000):
                    raise ValueError('Could not collect enough unique layouts for the topology split.')
    finally:
        env.close()
    assert {e.layout for e in train}.isdisjoint(e.layout for e in new_layout)
    assert {e.topology for e in train}.isdisjoint(e.topology for e in new_layout)
    train_keys = {node for episode in train for node in episode.node_ids()}
    assert train_keys.isdisjoint(node for episode in new_layout for node in episode.node_ids())
    return train, same_layout, new_layout


class VisualSlotModel(nn.Module):
    def __init__(self, slots=24):
        super().__init__()
        self.visual = nn.Sequential(nn.Conv2d(3, 16, 4, stride=4), nn.GELU(), nn.Flatten())
        self.router = nn.Sequential(nn.Linear(16 * 8 * 8 + 4, 192), nn.GELU(), nn.Linear(192, slots))
        self.transition = PhaseTransition(len(ACTION_NAMES), slots, conditional=True)
        self.readout = nn.Sequential(nn.Linear(2 * slots, 192), nn.GELU())
        self.rgb_head = nn.Linear(192, 3 * IMAGE_SIZE * IMAGE_SIZE)
        self.stage_head = nn.Linear(192, len(STAGES))

    def bind(self, rgb, progress):
        image = self.visual(rgb)
        state = F.one_hot(progress, len(STAGES)).to(image.dtype)
        return wrap(self.router(torch.cat((image, state), dim=-1)))

    def decode(self, address):
        hidden = self.readout(phase_features(address))
        return self.rgb_head(hidden).unflatten(-1, (3, IMAGE_SIZE, IMAGE_SIZE)), self.stage_head(hidden)


def rgb_tensor(images):
    return torch.as_tensor(images).float() / 255


def train_model(episodes, seed, updates, sparsity):
    torch.manual_seed(seed + 100)
    model = VisualSlotModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    frames = torch.from_numpy(np.concatenate([episode.rgb for episode in episodes]))
    stages = torch.from_numpy(np.concatenate([episode.stages for episode in episodes]))
    starts, successors, actions, masks, event_windows = [], [], [], [], defaultdict(list)
    offset = 0
    for episode in episodes:
        length = len(episode.actions)
        for index in range(length):
            end = min(index + 3, length)
            horizon = end - index
            starts.append(offset + index)
            successors.append([offset + min(index + step, length) for step in (1, 2, 3)])
            actions.append(np.pad(episode.actions[index:end], (0, 3 - horizon)))
            masks.append([step <= horizon for step in (1, 2, 3)])
            for event in set(episode.stages[index + 1:end + 1]) - {episode.stages[index]}:
                event_windows[event].append(len(starts) - 1)
        offset += len(episode.rgb)
    starts, successors, actions, masks = (
        torch.as_tensor(np.asarray(data)) for data in (starts, successors, actions, masks)
    )
    event_windows = [torch.tensor(event_windows[event]) for event in range(1, len(STAGES))]
    for _ in range(updates):
        batch = torch.cat([torch.randint(len(starts), (40,)),
                           *(events[torch.randint(len(events), (6,))] for events in event_windows)])
        initial, future = starts[batch], successors[batch]
        valid = masks[batch]
        initial_rgb, target_rgb = rgb_tensor(frames[initial]), rgb_tensor(frames[future])
        initial_stage, target_stage = stages[initial], stages[future]
        address = model.bind(initial_rgb, initial_stage)
        source_rgb, source_stage = model.decode(address)
        target_address = model.bind(target_rgb[valid], target_stage[valid])
        predicted, controls = [], []
        for action in actions[batch].T:
            address, delta = model.transition(address, action)
            predicted.append(address)
            controls.append(delta)
        predicted = torch.stack(predicted, dim=1)[valid]
        rgb, stage = model.decode(predicted)
        target_change = (target_rgb - initial_rgb[:, None]).abs().amax(dim=-3, keepdim=True)[valid] > 0.1
        rgb_loss = ((rgb - target_rgb[valid]).square() * (1 + 5 * target_change)).mean()
        stage_loss = F.cross_entropy(stage, target_stage[valid])
        loss = (5 * rgb_loss + 5 * F.mse_loss(source_rgb, initial_rgb) + stage_loss
                + 0.5 * F.cross_entropy(source_stage, initial_stage)
                + phase_distance(predicted - target_address).mean()
                + sparsity * axis_penalty(torch.stack(controls, 1)[valid]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def build_memory(model, episodes):
    store = {}
    edges = []
    for episode in episodes:
        keys = episode.node_ids()
        for node, rgb, stage in zip(keys, episode.rgb, episode.stages):
            store.setdefault(node, (rgb, stage))
        edges.extend(zip(keys[:-1], episode.actions.tolist(), keys[1:]))
    nodes = sorted(store)
    phases = []
    for offset in range(0, len(nodes), 256):
        rgb, stage = zip(*(store[node] for node in nodes[offset:offset + 256]))
        phases.append(model.bind(rgb_tensor(np.stack(rgb)), torch.tensor(stage)))
    return ObservedMap(nodes, torch.cat(phases), edges), store


@torch.inference_mode()
def evaluate(model, memory, episodes, sample_path=None):
    nodes = set(memory.node_ids)
    all_edges = set(memory.edges)
    scores, events = defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(int))
    factor_effects = defaultdict(list)
    probe_effects = []
    horizon = max(len(episode.actions) for episode in episodes)
    rollouts, rollout_counts = np.zeros(horizon, dtype=int), np.zeros(horizon, dtype=int)
    completion = defaultdict(int)
    sample_saved = False
    for episode in episodes:
        raw = rgb_tensor(episode.rgb)
        stages = torch.from_numpy(episode.stages)
        actions = torch.from_numpy(episode.actions)
        ids = episode.node_ids()
        bound = model.bind(raw, stages)
        next_address, _ = model.transition(bound[:-1], actions)
        next_rgb, next_stage = model.decode(next_address)
        next_rgb = next_rgb.clamp(0, 1)
        matched = memory.lookup(next_address)
        nearest = memory.lookup(next_address, require_support=False)
        swapped = model.bind(raw, (stages + 1) % len(STAGES))
        probe_effects.extend(wrap(swapped - bound).tolist())
        pose_change = (episode.pose_audit[1:] != episode.pose_audit[:-1]).any(-1)
        deltas = wrap(bound[1:] - bound[:-1]).tolist()
        for i, (source, action, target) in enumerate(zip(ids, episode.actions.tolist(), ids[1:])):
            if target not in nodes:
                group = 'unseen_node_target'
            elif source not in nodes:
                group = 'unseen_node_source'
            else:
                group = 'observed_edge' if (source, action, target) in all_edges else 'unseen_edge_seen_nodes'
            progress = int(stages[i+1])
            before = int(stages[i])
            guess = int(next_stage[i].argmax())
            event = STAGES[progress] if before != progress else 'unchanged'
            event_score = events[event]
            event_score['total'] += 1
            event_score['correct_stage'] += guess == progress
            event_score['predicted_change'] += guess != before
            if before != progress and not pose_change[i]:
                factor_effects['stage_only_pickup_or_open'].append(deltas[i])
            elif before == progress and pose_change[i]:
                factor_effects['pose_only'].append(deltas[i])
            row = scores[group]
            row['total'] += 1
            row['stage_correct'] += guess == progress
            row['stage_persistence_correct'] += before == progress
            row['region_correct'] += matched[i] == (target if target in nodes else None)
            remembered = memory.successors.get((source, action))
            row['seen_target_nearest_correct'] += target in nodes and nearest[i] == target
            row['observed_edge_read_correct'] += remembered == target
            pixel_change = (raw[i+1] - raw[i]).abs().amax(0) > 0.1
            model_error = (next_rgb[i] - raw[i+1]).square()
            baseline_error = (raw[i] - raw[i+1]).square()
            row['rgb_model_mse_sum'] += float(model_error.mean())
            row['rgb_persistence_mse_sum'] += float(baseline_error.mean())
            if pixel_change.any():
                row['dynamic_pixels'] += int(pixel_change.sum())
                row['dynamic_model_sse'] += float(model_error[:, pixel_change].mean(0).sum())
                row['dynamic_persistence_sse'] += float(baseline_error[:, pixel_change].mean(0).sum())
        address = bound[:1]
        rollout_rgb, predicted_stages = [], []
        for t, action in enumerate(actions):
            address, _ = model.transition(address, action[None])
            image, prediction = model.decode(address)
            rollout_rgb.append(image[0].clamp(0, 1))
            prediction = int(prediction.argmax())
            predicted_stages.append(prediction)
            rollouts[t] += prediction == int(stages[t+1])
            rollout_counts[t] += 1
        completion['total_episodes'] += 1
        completion['correct_final_stage'] += predicted_stages[-1] == 3
        completion['correct_all_stages'] += predicted_stages == stages[1:].tolist()
        if sample_path is not None and not sample_saved:
            np.savez_compressed(sample_path, actual_rgb=episode.rgb,
                                imagined_rgb=(torch.stack(rollout_rgb).numpy() * 255).astype(np.uint8),
                                stages=episode.stages, imagined_stages=predicted_stages, actions=episode.actions)
            sample_saved = True
    for score in scores.values():
        score['rgb_mse'] = score.pop('rgb_model_mse_sum') / score['total']
        score['rgb_persistence_mse'] = score.pop('rgb_persistence_mse_sum') / score['total']
        if score.get('dynamic_pixels'):
            score['dynamic_rgb_mse'] = score.pop('dynamic_model_sse') / score['dynamic_pixels']
            score['dynamic_rgb_persistence_mse'] = score.pop('dynamic_persistence_sse') / score['dynamic_pixels']
    factor_effects['progress_input_swap_with_fixed_rgb'] = probe_effects
    effects = {key: effect_summary(value) for key, value in factor_effects.items()}
    spatial = np.asarray(effects['pose_only']['mean_abs_rad_by_slot'])
    semantic = np.asarray(effects['stage_only_pickup_or_open']['mean_abs_rad_by_slot'])
    overlap = float(np.dot(spatial, semantic) / max(np.linalg.norm(spatial) * np.linalg.norm(semantic), 1e-8))
    return {'transitions': {k: dict(v) for k, v in scores.items()}, 'stage_events': {k: dict(v) for k, v in events.items()},
            'phase_effects': effects, 'pose_stage_effect_cosine': overlap,
            'open_loop_stage_by_horizon': horizon_metrics(rollouts, rollout_counts), 'open_loop': dict(completion)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--train-layouts', type=int, default=96)
    parser.add_argument('--test-layouts', type=int, default=24)
    parser.add_argument('--updates', type=int, default=1800)
    parser.add_argument('--sparsity', type=float, default=0.1)
    args = parser.parse_args()
    if min(args.train_layouts, args.test_layouts, args.updates) < 1 or not 0 <= args.sparsity < float('inf'):
        parser.error('Use positive counts and finite nonnegative sparsity.')
    torch.set_num_threads(2)
    train, seen_layouts, held_layouts = collect_splits(args.train_layouts, args.test_layouts, args.seed)
    model = train_model(train, args.seed, args.updates, args.sparsity)
    memory, observations = build_memory(model, train)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {
        'environment': ENVIRONMENT, 'seed': args.seed, 'updates': args.updates, 'sparsity': args.sparsity,
        'rgb': '32x32 full-map RGB', 'memory_nodes': len(memory.node_ids), 'memory_edges': len(memory.edges),
        'splits': {name: {'layout_ids': sorted({ep.layout for ep in episodes}),
                          'topology_ids': sorted({ep.topology for ep in episodes}),
                          'episodes': len(episodes), 'steps': sum(len(ep.actions) for ep in episodes),
                          'min_episode_steps': min(len(ep.actions) for ep in episodes),
                          'max_episode_steps': max(len(ep.actions) for ep in episodes)}
                   for name, episodes in (('train', train), ('seen_layout', seen_layouts), ('held_layout', held_layouts))},
        'seen_layout': evaluate(model, memory, seen_layouts),
        'held_layout': evaluate(model, memory, held_layouts, args.output / 'sample_rollout.npz'),
    }
    write_json(args.output / 'metrics.json', results)
    payload = memory.export()
    payload['action_names'] = ACTION_NAMES
    payload['stage_names'] = STAGES
    payload['base_action_phase_rad'] = wrap(model.transition.rotations.weight).tolist()
    for node in payload['nodes']:
        node['progress'] = STAGES[observations[node['id']][1]]
    write_json(args.output / 'memory_map.json', payload)
    np.savez_compressed(args.output / 'memory_observations.npz',
                        node_ids=np.asarray(memory.node_ids),
                        rgb=np.stack([observations[node][0] for node in memory.node_ids]),
                        stage=np.asarray([observations[node][1] for node in memory.node_ids]))
    torch.save(model.state_dict(), args.output / 'model.pt')
    print(results['held_layout']['stage_events'], results['held_layout']['open_loop'], flush=True)


if __name__ == '__main__':
    main()
