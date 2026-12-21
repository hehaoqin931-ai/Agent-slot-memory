"""DoorKey phase memory with complete structured text and no pixel objective."""

import argparse
from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .minigrid_doorkey import ENVIRONMENT, ENV_ACTIONS, STAGES, collect_splits, scene
from .run import phase_distance, wrap, write_json
from .transition_map import ObservedMap, PhaseTransition, axis_penalty, effect_summary, phase_features


def describe(base, door, complete):
    """Public simulator sensor. Coordinate and object knowledge are explicit."""
    key = next(((i % base.width, i // base.width) for i, obj in enumerate(base.grid.grid)
                if obj is not None and obj.type == 'key'), (-1, -1))
    door_pos = next((i % base.width, i // base.width) for i, obj in enumerate(base.grid.grid) if obj is door)
    goal = next((i % base.width, i // base.width) for i, obj in enumerate(base.grid.grid)
                if obj is not None and obj.type == 'goal')
    front = base.grid.get(*base.front_pos)
    blocked = front is not None and not front.can_overlap()
    carrying = base.carrying is not None
    stage = 3 if complete else 2 if door.is_open else 1 if carrying else 0
    # Names stay in the input. No field is wired to an individual slot.
    return (f'x {base.agent_pos[0]} y {base.agent_pos[1]} facing {base.agent_dir} '
            f'key_x {key[0]} key_y {key[1]} door_x {door_pos[0]} door_y {door_pos[1]} '
            f'goal_x {goal[0]} goal_y {goal[1]} carrying {int(carrying)} '
            f'open {int(door.is_open)} blocked {int(blocked)} progress {STAGES[stage]}')


def text_routes(episodes):
    env = gym.make(ENVIRONMENT, render_mode='rgb_array')
    result = []
    try:
        for episode in episodes:
            _, _, door = scene(env, episode.seed)
            base = env.unwrapped
            words = [describe(base, door, False)]
            for action in episode.actions:
                _, reward, done, truncated, _ = env.step(ENV_ACTIONS[action])
                if truncated:
                    raise RuntimeError('Replay was truncated.')
                words.append(describe(base, door, done and reward > 0))
            result.append((words, episode.actions))
    finally:
        env.close()
    return result


class TextMap(nn.Module):
    def __init__(self, vocabulary, length, slots=16):
        super().__init__()
        self.vocabulary = vocabulary
        self.ids = {token: i for i, token in enumerate(vocabulary)}
        self.embedding = nn.Embedding(len(vocabulary), 12)
        self.router = nn.Sequential(nn.Linear(length * 12, 128), nn.GELU(), nn.Linear(128, slots))
        self.transition = PhaseTransition(5, slots, conditional=True)
        self.decoder = nn.Sequential(nn.Linear(slots * 2, 192), nn.GELU(),
                                     nn.Linear(192, length * len(vocabulary)))
        self.length = length

    def tokenize(self, words):
        return torch.tensor([[self.ids.get(token, 0) for token in word.split()] for word in words])

    def bind(self, tokens):
        return wrap(self.router(self.embedding(tokens).flatten(-2)))

    def decode(self, address):
        return self.decoder(phase_features(address)).unflatten(-1, (self.length, len(self.vocabulary)))


def fit(routes, seed, updates):
    torch.manual_seed(seed + 123)
    nodes = sorted({word for words, _ in routes for word in words})
    vocab = ['<unk>'] + sorted({token for word in nodes for token in word.split()})
    model = TextMap(vocab, len(nodes[0].split()))
    ids = {node: i for i, node in enumerate(nodes)}
    raw = model.tokenize(nodes)
    starts, targets, moves, masks = [], [], [], []
    events = []
    edges = []
    for words, actions in routes:
        edges.extend(zip(words[:-1], actions.tolist(), words[1:]))
        for t in range(len(actions)):
            n = min(3, len(actions) - t)
            starts.append(ids[words[t]])
            targets.append([ids[words[min(t+k, len(actions))]] for k in (1, 2, 3)])
            moves.append(np.pad(actions[t:t+n], (0, 3-n)))
            masks.append([k <= n for k in (1, 2, 3)])
            if any(words[t].split()[-1] != words[t+k].split()[-1] for k in range(1, n+1)):
                events.append(len(starts)-1)
    starts, targets, moves, masks, events = [torch.as_tensor(np.asarray(x)) for x in
                                            (starts, targets, moves, masks, events)]
    optim = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(updates):
        batch = torch.cat((torch.randint(len(starts), (64,)), events[torch.randint(len(events), (32,))]))
        valid = masks[batch]
        current = model.bind(raw[starts[batch]])
        predictions, deltas = [], []
        for action in moves[batch].T:
            current, delta = model.transition(current, action)
            predictions.append(current)
            deltas.append(delta)
        predicted = torch.stack(predictions, 1)[valid]
        truth = raw[targets[batch][valid]]
        bound = model.bind(truth)
        # Every value token has equal weight, including all four progress values.
        logits = model.decode(predicted)
        recon = model.decode(bound)
        loss = (F.cross_entropy(logits[:, 1::2].flatten(0, 1), truth[:, 1::2].flatten())
                + F.cross_entropy(recon[:, 1::2].flatten(0, 1), truth[:, 1::2].flatten())
                + phase_distance(predicted - bound).mean()
                + 0.15 * axis_penalty(torch.stack(deltas, 1)[valid]))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    model.eval()
    with torch.no_grad():
        memory = ObservedMap(nodes, model.bind(raw), edges)
    return model, memory


@torch.inference_mode()
def evaluate(model, memory, routes):
    totals = defaultdict(int)
    fields = defaultdict(lambda: dict(correct=0, total=0))
    event_totals = defaultdict(lambda: dict(correct=0, total=0))
    effects = defaultdict(list)
    sample = None
    for words, actions in routes:
        raw = model.tokenize(words)
        bound = model.bind(raw)
        predicted, _ = model.transition(bound[:-1], torch.from_numpy(actions))
        guesses = model.decode(predicted).argmax(-1)
        truth = raw[1:, 1::2]
        hit = guesses[:, 1::2] == truth
        totals['transitions'] += len(actions)
        totals['exact_state'] += int(hit.all(-1).sum())
        totals['progress_correct'] += int(hit[:, -1].sum())
        totals['value_tokens_correct'] += int(hit.sum())
        totals['value_tokens_total'] += hit.numel()
        for index, name in enumerate(words[0].split()[::2]):
            fields[name]['correct'] += int(hit[:, index].sum())
            fields[name]['total'] += len(actions)
        totals['unknown_input_tokens'] += int((raw == 0).sum())
        near = memory.lookup(predicted, require_support=False)
        for t, target in enumerate(words[1:]):
            totals['target_in_memory'] += target in memory.node_ids
            totals['nearest_target_correct'] += near[t] == target
            event = target.split()[-1] if words[t].split()[-1] != target.split()[-1] else 'unchanged'
            event_totals[event]['total'] += 1
            event_totals[event]['correct'] += int(hit[t, -1])
            before, after = words[t].split()[1::2], target.split()[1::2]
            changed = [i for i, (a,b) in enumerate(zip(before, after)) if a != b]
            if changed and all(i < 3 or i == 11 for i in changed):
                effects['pose'].append(wrap(bound[t+1] - bound[t]).tolist())
            if before[:3] == after[:3] and before[-1] != after[-1]:
                effects['progress_fixed_pose'].append(wrap(bound[t+1] - bound[t]).tolist())
        address = bound[:1]
        all_stages, all_states = True, True
        imagined = []
        for t, action in enumerate(actions):
            address, _ = model.transition(address, torch.tensor([action]))
            values = model.decode(address).argmax(-1)[0, 1::2]
            correct = values == raw[t+1, 1::2]
            all_stages &= bool(correct[-1])
            all_states &= bool(correct.all())
            imagined.append([model.vocabulary[i] for i in values.tolist()])
        totals['episodes'] += 1
        totals['open_loop_all_stages'] += all_stages
        totals['open_loop_all_states'] += all_states
        totals['open_loop_final_progress'] += bool(correct[-1])
        if sample is None:
            sample = {'observations': words, 'actions': actions.tolist(), 'imagined_values': imagined}
    summaries = {key: effect_summary(value) for key,value in effects.items()}
    return {'counts': dict(totals), 'fields': dict(fields),
            'events': dict(event_totals), 'slot_effects': summaries}, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--updates', type=int, default=2200)
    parser.add_argument('--train-layouts', type=int, default=96)
    parser.add_argument('--test-layouts', type=int, default=24)
    args = parser.parse_args()
    if min(args.updates, args.train_layouts, args.test_layouts) < 1:
        parser.error('Counts must be positive.')
    torch.set_num_threads(2)
    episodes = collect_splits(args.train_layouts, args.test_layouts, args.seed)
    train, seen, held = [text_routes(group) for group in episodes]
    model, memory = fit(train, args.seed, args.updates)
    report = {'seed': args.seed, 'updates': args.updates,
              'observation': 'privileged full-state structured text, shared encoder, no per-slot field assignment',
              'topologies': [sorted({e.topology for e in group}) for group in episodes]}
    assert set(report['topologies'][0]).isdisjoint(report['topologies'][2])
    args.output.mkdir(parents=True, exist_ok=True)
    for name, routes in (('seen_layout', seen), ('held_layout', held)):
        report[name], sample = evaluate(model, memory, routes)
        write_json(args.output / f'{name}_sample.json', sample)
    write_json(args.output / 'metrics.json', report)
    write_json(args.output / 'memory_map.json', memory.export())
    torch.save({'state_dict': model.state_dict(), 'vocabulary': model.vocabulary, 'length': model.length},
               args.output / 'model.pt')
    print(report['held_layout'], flush=True)


if __name__ == '__main__':
    main()
