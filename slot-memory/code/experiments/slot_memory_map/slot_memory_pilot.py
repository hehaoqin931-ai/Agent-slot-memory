"""Evaluate content retrieval, held-out transitions and observed graph planning."""

import argparse
from pathlib import Path

import torch

from .run import ACTIONS, make_split, write_json, wrap
from .slot_memory import SlotBinder, SlotMemory, TextMemory, local_embedding, train_binder
from .transition_map import phase_features


def read_edges(routes, action_names):
    return [(source, action_names[int(action)], target) for words, actions in routes
            for source, action, target in zip(words, actions, words[1:])]


@torch.inference_mode()
def evaluate(memory, edges, catalog):
    """Catalog supplies candidate observations only. Test edges stay outside the graph."""
    if not edges:
        return {'total': 0, 'slot_top1': 0, 'slot_top5': 0, 'semantic_top1': 0}
    keys = memory.remember(catalog)
    ids = dict(zip(catalog, keys))
    rows = {key: i for i, key in enumerate(keys)}
    anchors = phase_features(torch.stack([memory.addresses[key] for key in keys]))
    vectors = torch.stack([memory.content.get(key).embedding for key in keys])
    counts = dict(total=len(edges), slot_top1=0, slot_top5=0, semantic_top1=0)
    for offset in range(0, len(edges), 128):
        sources, actions, targets = zip(*edges[offset:offset+128])
        starts = [ids[source] for source in sources]
        truth = torch.tensor([rows[ids[target]] for target in targets])
        steps = torch.tensor([memory.binder.action_ids[action] for action in actions])
        predicted, _ = memory.binder.transition(torch.stack([memory.addresses[key] for key in starts]), steps)
        closest = (phase_features(predicted) @ anchors.T).topk(min(5, len(keys))).indices
        semantic = (vectors[[rows[key] for key in starts]] @ vectors.T).argmax(-1)
        counts['slot_top1'] += int((closest[:, 0] == truth).sum())
        counts['slot_top5'] += int((closest == truth[:, None]).any(-1).sum())
        counts['semantic_top1'] += int((semantic == truth).sum())
    return counts


def build(training, actions, slots, conditional, updates, seed):
    torch.manual_seed(seed)
    content = TextMemory(local_embedding())
    words = sorted({word for source, _, target in training for word in (source, target)})
    ids = dict(zip(words, content.add(words)))
    binder = SlotBinder(content.embed.width, slots, actions, conditional)
    train_binder(binder, content, [(ids[s], a, ids[t]) for s, a, t in training],
                 updates=updates, sparsity=0.1 if conditional else 0.8)
    memory = SlotMemory(content, binder)
    for source, action, target in training:
        memory.observe(ids[source], action, ids[target])
    return memory


def grid(seed, updates):
    split = make_split(seed)
    named = lambda edges: [(source, ACTIONS[action], target) for source, action, target in edges]
    training = named(split.train)
    memory = build(training, ACTIONS, slots=2, conditional=False, updates=updates, seed=seed)
    evaluation = SlotMemory(TextMemory(memory.content.embed), memory.binder)
    catalog = sorted({node for s, _, t in split.legal for node in (s, t)})
    novel_nodes = [(s, a, t) for s, a, t in named(split.legal) if t in split.unseen_nodes]
    reports = {
        'held_edges': evaluate(evaluation, named(split.unseen_edges), catalog),
        'held_target_nodes': evaluate(evaluation, novel_nodes, catalog),
    }
    source, action, target = novel_nodes[0]
    source_id, goal_id = evaluation.remember([source, target])
    best = evaluation.transition_candidates(source_id, action, k=3)
    plan, _ = evaluation.plan(source_id, [goal_id], budget=8, inferred_max_distance=0.35,
                              inferred_actions=[action])
    reports['example'] = {'source': source, 'action': action, 'expected': target,
                          'catalog_only_plan': [edge.action for edge in plan] if plan is not None else None,
                          'proposals': [{'text': evaluation.content.get(edge.target).text,
                                         'evidence': edge.evidence, 'chord_distance': edge.phase_distance}
                                        for edge in best]}
    with torch.no_grad():
        rotation = wrap(memory.binder.transition.rotations.weight)
    reports['action_rotation'] = dict(zip(ACTIONS, rotation.tolist()))
    return memory, reports


def door_replay_plan(memory, episode, routes, env):
    from .doorkey_text import describe
    from .minigrid_doorkey import ACTION_NAMES, ENV_ACTIONS, scene

    words, moves = routes
    # Open the door using previously observed transitions in this layout.
    end = next(i for i, word in enumerate(words) if word.endswith(' door_open'))
    scene_memory = SlotMemory(TextMemory(memory.content.embed), memory.binder)
    keys = scene_memory.record_episode(words[:end+1], [ACTION_NAMES[move] for move in moves[:end]])
    path, expansions = scene_memory.plan(keys[0], [keys[-1]])
    plain, plain_expansions = scene_memory.plan(keys[0], [keys[-1]], slot_priority=False)
    _, _, door = scene(env, episode.seed)
    base = env.unwrapped
    for edge in path:
        if describe(base, door, False) != scene_memory.content.get(edge.source).text:
            raise AssertionError('The graph path diverged from the environment.')
        _, _, terminal, truncated, _ = env.step(ENV_ACTIONS[ACTION_NAMES.index(edge.action)])
        if terminal or truncated or describe(base, door, False) != scene_memory.content.get(edge.target).text:
            raise AssertionError('An observed edge failed during replay.')
    goal = scene_memory.addresses[keys[-1]]
    distances, path_lengths = [], []
    for edge in path:
        value = scene_memory.addresses[edge.source]
        distances.append(float((2 * (1 - (value - goal).cos()).sum()).sqrt()))
        path_lengths.append(len(path) - len(path_lengths))
    return {'opened': bool(door.is_open), 'actions': [edge.action for edge in path],
            'trace_actions': end, 'plan_actions': len(path), 'plain_plan_actions': len(plain),
            'expanded': expansions, 'plain_expanded': plain_expansions,
            'distance_to_door_goal': distances, 'remaining_observed_path_actions': path_lengths}


def doorkey(seed, updates, train_layouts, test_layouts):
    import gymnasium as gym

    from .doorkey_text import text_routes
    from .minigrid_doorkey import ACTION_NAMES, ENVIRONMENT, collect_splits

    training_episodes, seen_episodes, held_episodes = collect_splits(train_layouts, test_layouts, seed)
    training = read_edges(text_routes(training_episodes), ACTION_NAMES)
    observed = set(training)
    memory = build(training, ACTION_NAMES, slots=16, conditional=True, updates=updates, seed=seed)
    seen, held = text_routes(seen_episodes), text_routes(held_episodes)
    reports = {}
    for name, routes in [('seen_layout_unobserved_edges', seen), ('held_layout', held)]:
        edges = [edge for edge in read_edges(routes, ACTION_NAMES) if edge not in observed]
        # Each layout has an independent candidate pool. This avoids using
        # phase distance to match states from unrelated environments.
        results = []
        groups = {}
        episodes = seen_episodes if name.startswith('seen') else held_episodes
        for episode, route in zip(episodes, routes):
            groups.setdefault(episode.layout, []).append(route)
        for group in groups.values():
            catalog = sorted({word for words, _ in group for word in words})
            group_edges = [edge for edge in read_edges(group, ACTION_NAMES) if edge not in observed]
            index = SlotMemory(TextMemory(memory.content.embed), memory.binder)
            results.append(evaluate(index, group_edges, catalog))
        reports[name] = {key: sum(result[key] for result in results) for key in results[0]}
        assert reports[name]['total'] == len(edges)
    env = gym.make(ENVIRONMENT)
    try:
        plans = [door_replay_plan(memory, episode, route, env) for episode, route in zip(held_episodes, held)]
    finally:
        env.close()
    reports['observed_door_plans'] = plans
    return memory, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('grid', 'doorkey'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--updates', type=int, default=1800)
    parser.add_argument('--train-layouts', type=int, default=96)
    parser.add_argument('--test-layouts', type=int, default=24)
    args = parser.parse_args()
    if min(args.updates, args.train_layouts, args.test_layouts) < 1 or args.seed < 0:
        parser.error('Use positive counts and a nonnegative seed.')
    torch.set_num_threads(2)
    memory, reports = (grid(args.seed, args.updates) if args.task == 'grid'
                       else doorkey(args.seed, args.updates, args.train_layouts, args.test_layouts))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'metrics.json', {'seed': args.seed, 'updates': args.updates, **reports})
    write_json(args.output / 'slot_graph.json', memory.export_graph())
    write_json(args.output / 'content.json', {key: record.text for key, record in memory.content.records.items()})
    torch.save(memory.binder.checkpoint(memory.content.embed.name), args.output / 'binder.pt')


if __name__ == '__main__':
    main()
