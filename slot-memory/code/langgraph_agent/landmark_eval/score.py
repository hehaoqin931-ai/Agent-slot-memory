"""Private evaluation only. Labels never enter the learning objective or search."""
from collections import defaultdict

import torch

from .public import MOVES
from .world import advance, heading, pose_path, min_demos


def rollout(g, q, path, goal):
    (cell, h) = pose_path(q.prefix)[-1]
    for i, a in enumerate(path, 1):
        h = (h+MOVES.index(a))%4
        nxt = advance(cell, h)
        if nxt not in g.adjacency[cell]:
            return False, i, 'blocked'
        cell = nxt
        if cell == goal:
            return True, i, 'success'
    return False, len(path), 'wrong_destination' if path else 'no_plan'


def moves(path, h):
    seq = []
    for a, b in zip(path, path[1:]):
        new = heading(a, b)
        seq.append(MOVES[(new-h)%4])
        h = new
    return tuple(seq)


def annotations(demos):
    locations = [p for d in demos for p in pose_path(d)]
    tags = defaultdict(list)
    for i, (cell, _) in enumerate(locations):
        tags[cell].append(i)
    return locations, tags


def decisions(g, demos, pairs, search):
    locations, tags = annotations(demos)
    for i, q in enumerate(pairs):
        j, h = pose_path(q.prefix)[-1]
        order = search.retrieve(i)
        ranked = [(locations[x//4][0], (locations[x//4][1]+x%4)%4) for x in order]
        goals = (q.left, q.right)
        for version in (0, 1):
            side = q.label_order ^ version
            correct = ('LEFT', 'RIGHT')[side]
            ref = goals[side]
            evidence = tags[ref[-1]]
            route = search.route(i, set(evidence))
            success, steps, reason = rollout(g, q, route, ref[-1])
            action = route[0] if route else ''
            distance = len(ref)-1
            yield dict(pair=i, version=version, answer=correct, action=action,
                       correct=int(action == correct), goal_seen=bool(evidence),
                       supported=min_demos(demos, ref), distance=distance, path=route,
                       success=success, reason=reason, steps=steps,
                       spl=success*distance/max(distance, steps),
                       junction_seen=j in tags, candidates=len(order),
                       place1=bool(ranked and ranked[0][0] == j),
                       place5=any(cell == j for cell, _ in ranked[:5]),
                       pose1=bool(ranked and ranked[0] == (j, h)),
                       cross_heading1=next((locations[x//4][0] == j for x in order
                                            if locations[x//4][1] != h), None),
                       ambiguous_candidate=any(cell != j for cell, _ in ranked),
                       missing_true_candidate=j in tags and (j, h) not in ranked)


def probes(demos, pairs, data, model):
    """Independent pose forecasts. Never substitute a plan or a graph for a phase rollout."""
    locations, tags = annotations(demos)
    directed = {(a, b) for d in demos for a, b in zip(d, d[1:])}
    tasks = defaultdict(list)
    for i, q in enumerate(pairs):
        j, h = pose_path(q.prefix)[-1]
        for path in (q.left, q.right):
            for k in (1, 2, 4, 8):
                if len(path) <= k:
                    continue
                target = path[k]
                action = moves(path[:k+1], h)
                kind = ('seen' if (j, target) in directed else
                        'reverse' if (target, j) in directed else 'unseen') if k == 1 else 'multi'
                tasks[k].append((i, action, target, heading(path[k-1], target), kind,
                                 min_demos(demos, path[:k+1])))
    phases = model.bind(data.all_rows[:4*data.n])
    for k, batch in tasks.items():
        rows = data.all_rows[[4*(data.n+t[0]) for t in batch]]
        scores = model.scores(rows, [t[1] for t in batch], phases)/model.model.slots
        flipped = [('LEFT' if t[1][0] == 'RIGHT' else 'RIGHT', *t[1][1:]) for t in batch]
        alternative = model.scores(rows, flipped, phases).argmax(-1)
        logp = (scores/.08).log_softmax(-1)
        visited = set()
        for b, (i, seq, target, h, kind, support) in enumerate(batch):
            ids = [4*x+(h-locations[x][1])%4 for x in tags[target]]
            top = int(scores[b].argmax())
            key = (pairs[i].prefix, seq)
            unique = key not in visited
            visited.add(key)
            yield dict(pair=i, actions=seq, horizon=k, kind=kind, unique=unique,
                       predicts_self=locations[top//4][0] == pairs[i].prefix[-1],
                       flipped_pose1=int(alternative[b]) in ids,
                       supported=support, in_catalog=bool(ids),
                       pose1=top in ids, place1=locations[top//4][0] == target,
                       nll=-float(logp[b, ids].logsumexp(0)) if ids else None)
