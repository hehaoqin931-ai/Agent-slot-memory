"""Learn an action-conditioned phase map for legal 3×3 boards."""

import argparse
from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .run import phase_distance, wrap, write_json
from .transition_map import ObservedMap, PhaseTransition, axis_penalty, effect_summary, horizon_metrics, phase_features


EMPTY = '_' * 9
SYMBOLS = '_XO'
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7),
         (2, 5, 8), (0, 4, 8), (2, 4, 6))


def outcome(board):
    for a, b, c in LINES:
        if board[a] != '_' and board[a] == board[b] == board[c]:
            return board[a]
    return 'ongoing' if '_' in board else 'draw'


def legal_moves(board):
    if outcome(board) != 'ongoing':
        return []
    mark = 'X' if board.count('X') == board.count('O') else 'O'
    offset = 0 if mark == 'X' else 9
    return [(board, offset + i, board[:i] + mark + board[i+1:])
            for i, value in enumerate(board) if value == '_']


def enumerate_graph():
    nodes = {EMPTY}
    edges = []
    frontier = [EMPTY]
    for board in frontier:
        for edge in legal_moves(board):
            edges.append(edge)
            child = edge[2]
            if child not in nodes:
                nodes.add(child)
                frontier.append(child)
    return nodes, edges


def split_graph(seed):
    rng = random.Random(seed)
    nodes, edges = enumerate_graph()
    strata = defaultdict(list)
    for board in sorted(nodes - {EMPTY}):
        strata[(board.count('_'), outcome(board))].append(board)
    held_nodes = {board for members in strata.values()
                  for board in rng.sample(members, round(len(members) * 0.15))}
    eligible = [edge for edge in edges if edge[0] not in held_nodes and edge[2] not in held_nodes]
    held_edges = set(rng.sample(eligible, round(len(eligible) * 0.15)))
    training = [edge for edge in eligible if edge not in held_edges]
    observed_nodes = {board for source, _, target in training for board in (source, target)}
    return edges, training, held_nodes, observed_nodes


def trajectories(edges, count, seed, from_empty=False):
    rng = random.Random(seed)
    moves = defaultdict(list)
    for edge in edges:
        moves[edge[0]].append(edge)
    starts = sorted(moves)
    result = []
    for _ in range(count):
        node = EMPTY if from_empty else rng.choice(starts)
        walk = []
        while node in moves:
            edge = rng.choice(moves[node])
            walk.append(edge)
            node = edge[2]
        result.append(walk)
    return result


def tokens(boards):
    return torch.tensor([[SYMBOLS.index(symbol) for symbol in board] for board in boards])


class BoardSlotModel(nn.Module):
    def __init__(self, slots=9):
        super().__init__()
        self.router = nn.Linear(27, slots)
        self.transition = PhaseTransition(18, slots)
        self.decoder = nn.Sequential(nn.Linear(2 * slots, 128), nn.GELU(), nn.Linear(128, 27))

    def bind(self, board):
        return wrap(self.router(F.one_hot(board, 3).float().flatten(-2)))

    def decode(self, address):
        return self.decoder(phase_features(address)).unflatten(-1, (9, 3))


def train(training, observed_nodes, seed, updates, sparsity):
    torch.manual_seed(seed + 100)
    model = BoardSlotModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    boards = sorted(observed_nodes)
    by_id = {board: i for i, board in enumerate(boards)}
    raw = tokens(boards)
    # Include every observed edge and sample longer compositions in the same graph.
    windows = [[edge] for edge in training] + trajectories(training, 10000, seed + 200)
    actions = torch.zeros((len(windows), 3), dtype=torch.long)
    targets = torch.zeros_like(actions)
    mask = torch.zeros_like(actions, dtype=torch.bool)
    start = torch.tensor([by_id[walk[0][0]] for walk in windows])
    for index, walk in enumerate(windows):
        for step, (_, action, target) in enumerate(walk[:3]):
            actions[index, step] = action
            targets[index, step] = by_id[target]
            mask[index, step] = True
    for _ in range(updates):
        batch = torch.randint(len(windows), (192,))
        address = model.bind(raw[start[batch]])
        valid = mask[batch]
        movement = []
        predictions = []
        for action in actions[batch].T:
            address, delta = model.transition(address, action)
            movement.append(delta)
            predictions.append(address)
        prediction = torch.stack(predictions, 1)[valid]
        target_board = raw[targets[batch][valid]]
        target_address = model.bind(target_board)
        matches = phase_distance(prediction - target_address).mean()
        pred_logits = model.decode(prediction)
        # Keep the affected cell from being hidden by high accuracy on copied cells.
        cell = F.cross_entropy(pred_logits.flatten(0, 1), target_board.flatten(), reduction='none')
        changes = target_board != raw[start[batch], None].expand(-1, 3, -1)[valid]
        loss = (cell.reshape_as(changes) * (1 + changes)).mean()
        recon = F.cross_entropy(model.decode(target_address).flatten(0, 1), target_board.flatten())
        objective = loss + recon + 3 * matches + sparsity * axis_penalty(torch.stack(movement, 1)[valid])
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    return model.eval()


def board_strings(tokens_):
    return [''.join(SYMBOLS[token] for token in board) for board in tokens_.tolist()]


@torch.inference_mode()
def evaluate(model, edges, training, held_nodes, observed_nodes, seed):
    memory_nodes = sorted(observed_nodes)
    memory = ObservedMap(memory_nodes, model.bind(tokens(memory_nodes)), training)
    observed_edges = set(training)
    totals = defaultdict(lambda: dict(total=0, exact_board=0, correct_outcome=0, memory_region_correct=0))
    changes = defaultdict(list)
    examples = {}
    for offset in range(0, len(edges), 512):
        batch = edges[offset:offset + 512]
        source, action, target = zip(*batch)
        current = model.bind(tokens(source))
        target_address = model.bind(tokens(target))
        prediction, _ = model.transition(current, torch.tensor(action))
        words = board_strings(model.decode(prediction).argmax(-1))
        match = memory.lookup(prediction)
        for edge, word, node, delta in zip(batch, words, match, wrap(target_address - current).tolist()):
            before, move, after = edge
            if after in held_nodes:
                group = 'unseen_board_target'
            elif before in held_nodes:
                group = 'unseen_board_source'
            elif before not in observed_nodes or after not in observed_nodes:
                group = 'unobserved_nonreserved_board'
            else:
                group = 'seen_edge' if edge in observed_edges else 'unseen_edge_seen_boards'
            entry = totals[group]
            entry['total'] += 1
            entry['exact_board'] += word == after
            entry['correct_outcome'] += outcome(word) == outcome(after)
            entry['memory_region_correct'] += node == (after if after in observed_nodes else None)
            changes[move % 9].append(delta)
            examples.setdefault(group, {'source': before, 'action': action_label(move), 'target': after,
                                        'prediction': word, 'matched_node': node})
    routes = trajectories(edges, 512, seed + 300, from_empty=True)
    hits, counts = np.zeros(9, dtype=int), np.zeros(9, dtype=int)
    all_correct = 0
    for route in routes:
        address = model.bind(tokens([EMPTY]))
        correct = []
        for step, (_, action, target) in enumerate(route):
            address, _ = model.transition(address, torch.tensor([action]))
            match = board_strings(model.decode(address).argmax(-1))[0] == target
            counts[step] += 1
            hits[step] += match
            correct.append(match)
        all_correct += all(correct)
    return {
        'transitions': dict(totals), 'examples': examples,
        'square_effects': {str(i + 1): effect_summary(changes[i]) for i in range(9)},
        'rollout': horizon_metrics(hits, counts),
        'full_game_exact': {'correct': all_correct, 'total': len(routes)},
    }, memory


def action_label(move):
    row, column = divmod(move % 9, 3)
    return f'{"X" if move < 9 else "O"}@({row + 1},{column + 1})'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=2400)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sparsity', type=float, default=0.35)
    args = parser.parse_args()
    if args.updates < 1 or not 0 <= args.sparsity < float('inf'):
        parser.error('Use positive updates and finite nonnegative sparsity.')
    torch.set_num_threads(1)
    edges, training, held_nodes, observed_nodes = split_graph(args.seed)
    assert held_nodes.isdisjoint(observed_nodes)
    model = train(training, observed_nodes, args.seed, args.updates, args.sparsity)
    metrics, memory = evaluate(model, edges, training, held_nodes, observed_nodes, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'metrics.json', {
        'seed': args.seed, 'updates': args.updates, 'sparsity': args.sparsity,
        'legal_boards': len({board for source, _, target in edges for board in (source, target)}),
        'explicitly_held_boards': len(held_nodes), 'memory_boards': len(observed_nodes), **metrics,
    })
    payload = memory.export()
    payload['action_codebook'] = {action_label(i): move for i, move in
                                  enumerate(wrap(model.transition.rotations.weight).tolist())}
    write_json(args.output / 'memory_map.json', payload)
    torch.save(model.state_dict(), args.output / 'model.pt')
    print(metrics['transitions'], metrics['full_game_exact'], flush=True)


if __name__ == '__main__':
    main()
