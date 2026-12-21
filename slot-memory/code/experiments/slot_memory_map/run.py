"""Learn a toroidal memory map from raw Chinese strings and grid actions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random

import torch
from torch import Tensor, nn
from torch.nn import functional as F


COLORS = '蓝绿红黄紫橙黑白'
ANIMALS = '猫狗兔鼠鹿熊狐狼'
ACTIONS = ('up', 'down', 'left', 'right')
OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))
WALK_STEPS = 10
Edge = tuple[str, int, str]


def grid_edges() -> list[Edge]:
    """Only the simulator translates wall-free moves into observations."""
    edges = []
    for row, color in enumerate(COLORS):
        for column, animal in enumerate(ANIMALS):
            for action, (dr, dc) in enumerate(OFFSETS):
                r, c = row + dr, column + dc
                if 0 <= r < len(COLORS) and 0 <= c < len(ANIMALS):
                    edges.append((color + animal, action, COLORS[r] + ANIMALS[c]))
    return edges


def outgoing(edges: list[Edge]) -> dict[str, list[Edge]]:
    moves = defaultdict(list)
    for edge in edges:
        moves[edge[0]].append(edge)
    return dict(moves)


def connected(moves: dict[str, list[Edge]], nodes: set[str]) -> bool:
    pending = [min(nodes)]
    visited = set(pending)
    while pending:
        for _, _, target in moves.get(pending.pop(), []):
            if target not in visited:
                visited.add(target)
                pending.append(target)
    return visited == nodes


@dataclass
class Split:
    legal: list[Edge]
    train: list[Edge]
    unseen_edges: list[Edge]
    unseen_nodes: set[str]


def make_split(seed: int) -> Split:
    rng = random.Random(seed)
    legal = grid_edges()
    all_nodes = set(outgoing(legal))
    for _ in range(1000):
        # Hold out one whole observation per row and column. All individual
        # characters can still occur in training, in other strings.
        held_animals = rng.sample(list(ANIMALS), len(ANIMALS))
        held_nodes = {color + animal for color, animal in zip(COLORS, held_animals)}
        seen = all_nodes - held_nodes
        eligible = [edge for edge in legal if edge[0] in seen and edge[2] in seen]
        pairs = sorted({tuple(sorted((source, target))) for source, _, target in eligible})
        held_pairs = set(rng.sample(pairs, round(len(pairs) * 0.17)))
        train, unseen = [], []
        for edge in eligible:
            pair = tuple(sorted((edge[0], edge[2])))
            (unseen if pair in held_pairs else train).append(edge)
        if connected(outgoing(train), seen):
            return Split(legal, train, unseen, held_nodes)
    raise RuntimeError('Could not construct a connected training graph.')


def sample_walks(edges: list[Edge], count: int, seed: int) -> list[list[Edge]]:
    rng = random.Random(seed)
    moves = outgoing(edges)
    starts = sorted(moves)
    episodes = []
    for _ in range(count):
        current = rng.choice(starts)
        walk = []
        for _ in range(WALK_STEPS):
            edge = rng.choice(moves[current])
            walk.append(edge)
            current = edge[2]
        episodes.append(walk)
    return episodes


def wrap(angles: Tensor) -> Tensor:
    return (angles + torch.pi).remainder(2 * torch.pi) - torch.pi


def phase_distance(delta: Tensor) -> Tensor:
    return 1 - delta.cos()


class SlotModel(nn.Module):
    def __init__(self, vocabulary: str, observation_length: int):
        super().__init__()
        self.vocabulary = vocabulary
        self.char_ids = {character: index for index, character in enumerate(vocabulary)}
        self.observation_length = observation_length
        # Shared character encoder and router. Neither character position nor
        # factor identity is provided to the encoder or to either slot.
        self.char_features = nn.Embedding(len(vocabulary), 16)
        self.router = nn.Linear(16, 2)
        self.action_phases = nn.Parameter(torch.randn(len(ACTIONS), 2) * 0.15)
        self.decoder = nn.Sequential(
            nn.Linear(4, 64), nn.GELU(), nn.Linear(64, observation_length * len(vocabulary))
        )

    def tokenize(self, observations: list[str]) -> Tensor:
        return torch.tensor([[self.char_ids[ch] for ch in raw] for raw in observations])

    def bind(self, tokens: Tensor) -> Tensor:
        return wrap(self.router(self.char_features(tokens).mean(dim=-2)))

    def step(self, address: Tensor, action: Tensor) -> Tensor:
        return wrap(address + self.action_phases[action])

    def logits(self, address: Tensor) -> Tensor:
        features = torch.stack((address.cos(), address.sin()), dim=-1).flatten(-2)
        return self.decoder(features).unflatten(-1, (self.observation_length, -1))

    def decode(self, address: Tensor) -> list[str]:
        ids = self.logits(address).argmax(-1).tolist()
        return [''.join(self.vocabulary[i] for i in row) for row in ids]


def train_model(walks: list[list[Edge]], seed: int, updates: int, sparsity_weight: float) -> SlotModel:
    torch.manual_seed(seed)
    nodes = sorted({observation for walk in walks for source, _, target in walk
                    for observation in (source, target)})
    vocab = ''.join(sorted(set(''.join(nodes))))
    model = SlotModel(vocab, len(nodes[0]))
    node_tokens = model.tokenize(nodes)
    node_ids = {node: i for i, node in enumerate(nodes)}
    start_ids = torch.tensor([node_ids[walk[0][0]] for walk in walks])
    actions = torch.tensor([[action for _, action, _ in walk] for walk in walks])
    end_ids = torch.tensor([[node_ids[target] for _, _, target in walk] for walk in walks])
    optim = torch.optim.AdamW(model.parameters(), lr=0.004)

    for _ in range(updates):
        batch = torch.randint(len(walks), (24,))
        addresses = model.bind(node_tokens)
        steps = model.action_phases[actions[batch]]
        predicted = wrap(addresses[start_ids[batch], None] + steps.cumsum(dim=1))
        target = end_ids[batch]
        target_dist = phase_distance(predicted - addresses[target]).mean()
        # Match against addresses of actually observed strings. Distinct node
        # identities keep the predictive loss from collapsing every address.
        distances = phase_distance(predicted.unsqueeze(-2) - addresses).sum(-1)
        retrieve = F.cross_entropy(-distances.flatten(0, 1) / 0.08, target.flatten())
        reconstruct = F.cross_entropy(model.logits(addresses).flatten(0, 1), node_tokens.flatten())
        predict_text = F.cross_entropy(model.logits(predicted).reshape(-1, len(vocab)),
                                       node_tokens[target].flatten())
        rotation = wrap(model.action_phases)
        sparse = rotation.abs().amin(dim=-1).mean()
        # Distance from each two-slot rotation to its nearest axis. The smaller
        # component is penalized without shrinking the primary displacement.
        # Neither slot is assigned to an action or factor.
        loss = reconstruct + predict_text + target_dist + 0.2 * retrieve + sparsity_weight * sparse
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    return model.eval()


def edge_record(edge: Edge) -> dict:
    source, action, target = edge
    return {'source': source, 'action': ACTIONS[action], 'target': target}


def chord_distance(delta: Tensor) -> Tensor:
    return (2 * phase_distance(delta).sum(-1)).sqrt()


@torch.no_grad()
def build_map(model: SlotModel, walks: list[list[Edge]]) -> dict:
    counts = Counter(edge for walk in walks for edge in walk)
    visits = Counter(observation for walk in walks for observation in
                     [walk[0][0], *(target for _, _, target in walk)])
    nodes = sorted(visits)
    addresses = model.bind(model.tokenize(nodes))
    # A conservative circular support radius, measured in joint chord distance.
    distances = chord_distance(addresses[:, None] - addresses)
    distances.fill_diagonal_(float('inf'))
    radii = distances.min(dim=-1).values * 0.45
    return {
        'nodes': [{'observation': raw, 'phase_rad': phase.tolist(), 'visits': visits[raw],
                   'support_radius_joint_chord': radius.item()}
                  for raw, phase, radius in zip(nodes, addresses, radii)],
        'observed_edges': [
            {**edge_record(edge), 'visits': count} for edge, count in sorted(counts.items())
        ],
        'action_codebook_rad': dict(zip(ACTIONS, wrap(model.action_phases).tolist())),
    }


@torch.no_grad()
def match_memory(addresses: Tensor, memory: dict) -> list[list[str]]:
    nodes = memory['nodes']
    centers = addresses.new_tensor([node['phase_rad'] for node in nodes])
    radii = addresses.new_tensor([node['support_radius_joint_chord'] for node in nodes])
    distances = chord_distance(addresses.unsqueeze(-2) - centers)
    return [[node['observation'] for node, matched in zip(nodes, row) if matched]
            for row in (distances <= radii).tolist()]


@torch.no_grad()
def forecast(model: SlotModel, memory: dict, observation: str, action: str) -> dict:
    if len(observation) != model.observation_length or any(ch not in model.char_ids for ch in observation):
        raise ValueError('Observation must have the trained string length and use known characters.')
    if action not in ACTIONS:
        raise ValueError(f'Unknown action {action!r}. Choose from {", ".join(ACTIONS)}.')
    source = model.bind(model.tokenize([observation]))
    predicted = model.step(source, torch.tensor([ACTIONS.index(action)]))
    return {
        'source': observation, 'action': action, 'prediction': model.decode(predicted)[0],
        'prediction_phase_rad': predicted[0].tolist(),
        'matched_memory_nodes': match_memory(predicted, memory)[0],
        'edge_observed': any(edge['source'] == observation and edge['action'] == action
                             for edge in memory['observed_edges']),
    }


@torch.no_grad()
def evaluate(model: SlotModel, memory: dict, split: Split, walks: list[list[Edge]],
             seed: int) -> tuple[dict, list[dict]]:
    observed = {edge for walk in walks for edge in walk}
    seen_nodes = {node for source, _, target in observed for node in (source, target)}
    if seen_nodes & split.unseen_nodes or observed & set(split.unseen_edges):
        raise AssertionError('Holdout leaked into training trajectories.')
    source, action, target = zip(*split.legal)
    address = model.bind(model.tokenize(list(source)))
    prediction = model.step(address, torch.tensor(action))
    decoded = model.decode(prediction)
    matches = match_memory(prediction, memory)
    records = []
    for edge, raw, phase, match in zip(split.legal, decoded, prediction, matches):
        start, _, end = edge
        if end in split.unseen_nodes:
            group = 'unseen_node_target'
        elif start in split.unseen_nodes:
            group = 'unseen_node_source'
        else:
            group = 'seen_edge' if edge in observed else 'unseen_edge_seen_nodes'
        records.append({**edge_record(edge), 'split': group, 'prediction': raw,
                        'correct': raw == end, 'prediction_phase_rad': phase.tolist(),
                        'matched_memory_nodes': match})

    summary = {}
    for group in sorted({row['split'] for row in records}):
        subset = [row for row in records if row['split'] == group]
        n_correct = sum(row['correct'] for row in subset)
        region_correct = sum(row['matched_memory_nodes'] == ([] if group == 'unseen_node_target'
                                                             else [row['target']]) for row in subset)
        summary[group] = {'correct': n_correct, 'total': len(subset), 'accuracy': n_correct / len(subset),
                          'region_correct': region_correct}

    eval_walks = sample_walks(split.legal, 256, seed)
    rollout = model.bind(model.tokenize([walk[0][0] for walk in eval_walks]))
    rollout_steps = []
    for horizon in range(WALK_STEPS):
        step_edges = [walk[horizon] for walk in eval_walks]
        rollout = model.step(rollout, torch.tensor([edge[1] for edge in step_edges]))
        rollout_steps.append([raw == edge[2] for raw, edge in zip(model.decode(rollout), step_edges)])

    # Evaluation-only factor tags. Estimate slot specialization from encoded
    # neighbor pairs, not from the action parameters or decoder's predictions.
    delta = wrap(model.bind(model.tokenize(list(target))) - address).abs()
    vertical = torch.tensor([move < 2 for move in action])
    effects = torch.stack((delta[vertical].mean(0), delta[~vertical].mean(0)))
    shares = effects / effects.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    held_nodes = sorted(split.unseen_nodes)
    rebound = model.decode(model.bind(model.tokenize(held_nodes)))
    summary.update(
        unseen_node_reconstruction=sum(raw == decoded for raw, decoded in zip(held_nodes, rebound)),
        rollout_episodes=len(eval_walks),
        rollout_accuracy_by_horizon=[sum(step) / len(eval_walks) for step in rollout_steps],
        rollout_exact_episodes=sum(all(walk) for walk in zip(*rollout_steps)),
        slot_change_rad={'color': effects[0].tolist(), 'animal': effects[1].tolist()},
        slot_change_share={'color': shares[0].tolist(), 'animal': shares[1].tolist()},
        distinct_dominant_slots=bool(shares[0].argmax() != shares[1].argmax()),
    )
    return summary, records


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def load_run(directory: Path) -> tuple[SlotModel, dict]:
    checkpoint = torch.load(directory / 'model.pt', map_location='cpu', weights_only=True)
    model = SlotModel(checkpoint['vocabulary'], checkpoint['observation_length'])
    model.load_state_dict(checkpoint['state_dict'])
    memory = json.loads((directory / 'memory_map.json').read_text(encoding='utf-8'))
    return model.eval(), memory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0, help='Split, trajectory and initialization seed.')
    parser.add_argument('--episodes', type=int, default=192)
    parser.add_argument('--updates', type=int, default=1600)
    parser.add_argument('--sparsity-weight', type=float, default=1.5)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--forecast', nargs=2, metavar=('OBSERVATION', 'ACTION'),
                        help='Forecast from the model saved in --output instead of training.')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.forecast:
        model, memory = load_run(args.output)
        try:
            result = forecast(model, memory, *args.forecast)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if min(args.episodes, args.updates) < 1:
        parser.error('--episodes and --updates must be positive.')
    if not 0 <= args.sparsity_weight < float('inf'):
        parser.error('--sparsity-weight must be finite and nonnegative.')
    split = make_split(args.seed)
    walks = sample_walks(split.train, args.episodes, args.seed + 1000)
    observed = {edge for walk in walks for edge in walk}
    if observed != set(split.train):
        parser.error(f'Walks cover {len(observed)}/{len(split.train)} training edges. Increase --episodes.')
    model = train_model(walks, args.seed + 2000, args.updates, args.sparsity_weight)
    memory = build_map(model, walks)
    metrics, predictions = evaluate(model, memory, split, walks, args.seed + 3000)
    report = {'seed': args.seed, 'episodes': args.episodes, 'steps_per_episode': WALK_STEPS,
              'updates': args.updates, 'sparsity_weight': args.sparsity_weight, 'train_edges': len(observed),
              'unseen_nodes': sorted(split.unseen_nodes), **metrics}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'metrics.json', report)
    write_json(args.output / 'memory_map.json', memory)
    write_json(args.output / 'predictions.json', predictions)
    raw_episodes = [
        [walk[0][0], *(value for _, action, target in walk for value in (ACTIONS[action], target))]
        for walk in walks
    ]
    write_json(args.output / 'trajectories.json', raw_episodes)
    torch.save({'state_dict': model.state_dict(), 'vocabulary': model.vocabulary,
                'observation_length': model.observation_length}, args.output / 'model.pt')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
