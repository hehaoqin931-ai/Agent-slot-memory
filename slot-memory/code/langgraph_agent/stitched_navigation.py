"""Pinned two-demonstration navigation streams and native environment protocol."""

from collections import deque
import json
import math
import random

from .config import Episode
from .eval_diagnostics import _moves
from .navigation_slot_eval import DOMAINS, _geometry, _sha

PROTOCOL = 'stitched_v1'
BEACON = 'target_beacon'
TASK = 'Navigate to the location marked target_beacon in the demonstrations.'


def _path(start, goal, successors):
    parents = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if goal(node):
            route = []
            while parents[node] is not None:
                previous, action = parents[node]
                route.append((action, node))
                node = previous
            return route[::-1]
        for action, nxt in successors(node):
            if nxt not in parents:
                parents[nxt] = node, action
                queue.append(nxt)
    raise ValueError('no route between manifest landmarks')


def _cell_path(graph, start, goal):
    return [start, *(node for _, node in _path(
        start, lambda node: node == goal, lambda node: ((None, n) for n in sorted(graph[node]))
    ))]


def _actions(graph, domain, cells, heading, via, via_heading):
    pose = cells[0], heading
    actions = []
    for cell in cells:
        route = _path(pose, lambda p: p[0] == cell and (cell != via or p[1] == via_heading),
                      lambda p: ((a, n) for a, n in _moves(graph, domain, p).items()
                                 if a != 'FORWARD' or n[0] == cell))
        if route:
            pose = route[-1][1]
        actions.extend(action for action, _ in route)
    return actions


def _trial(graph, domain, cells, heading, incoming_heading):
    a, d, e, b, j = cells
    p, q, r, s = (_cell_path(graph, x, y) for x, y in ((a, j), (j, d), (e, j), (j, b)))
    demo1, demo2 = p + q[1:], r + s[1:]
    distance = len(_cell_path(graph, a, b)) - 1
    stitched_distance = len(p) + len(s) - 2
    if (b in demo1 or a in demo2 or min(len(demo1), len(demo2)) < 7 or
            len(set(demo1)) != len(demo1) or len(set(demo2)) != len(demo2) or
            distance <= 8 or 5 * stitched_distance > 6 * distance):
        return None
    # Face the query branch at the overlap in both demonstrations. Turns are
    # recorded by the environment like any other action.
    j_heading = next(h for h in range(4) if _moves(graph, domain, (j, h))['FORWARD'][0] == s[1])
    optimal = len(_path((a, heading), lambda p: p[0] == b,
                        lambda p: _moves(graph, domain, p).items()))
    first = _actions(graph, domain, demo1, heading, j, j_heading)
    second = _actions(graph, domain, demo2, incoming_heading, j, j_heading)
    budget = (13 * optimal + 9) // 10 + 2
    approach = _actions(graph, domain, p, heading, j, j_heading)
    departure = _actions(graph, domain, s, j_heading, j, j_heading)
    stitched_steps = len(approach) + len(departure)
    if stitched_steps > budget:
        return None
    return {'junction': list(j),
            'demo_1': {'start': list(a), 'goal': list(d), 'heading': heading, 'actions': first},
            'demo_2': {'start': list(e), 'goal': list(b), 'heading': incoming_heading, 'actions': second},
            'query': {'start': list(a), 'goal': list(b), 'heading': heading,
                      'optimal_cell_distance': distance, 'optimal_action_steps': optimal,
                      'decision_limit': budget, 'stitched_action_steps': stitched_steps}}


def build_stitched_manifest(layout_seed=20261119, order_seed=20261211, trials_per_domain=60):
    if trials_per_domain < 1:
        raise ValueError('trials_per_domain must be positive')
    manifest = dict(schema_version=1, protocol=PROTOCOL, layout_seed=layout_seed,
                    order_seed=order_seed, trials_per_domain=trials_per_domain, domains={})
    for domain in DOMAINS:
        graph, digest, config = _geometry(domain, layout_seed)
        junctions = sorted(node for node, adjacent in graph.items() if len(adjacent) >= 3)
        trials, seen = [], set()
        rng = random.Random(f'{order_seed}:{domain}')
        for _ in range(2000 * trials_per_domain):
            sample = (*rng.sample(sorted(graph), 4), rng.choice(junctions))
            if len(set(sample)) != 5 or (sample[0], sample[3]) in seen:
                continue
            trial = _trial(graph, domain, sample, rng.randrange(4), rng.randrange(4))
            if trial is None:
                continue
            trials.append(dict(trial, trial_id=f'{domain}-stitched-{len(trials) + 1:03d}'))
            seen.add((sample[0], sample[3]))
            if len(trials) == trials_per_domain:
                break
        if len(trials) != trials_per_domain:
            raise ValueError(f'{domain}: unable to sample the requested distinct trials')
        manifest['domains'][domain] = dict(layout_sha256=digest, env_config=config, trials=trials)
    return dict(manifest, manifest_sha256=_sha(manifest))


def load_stitched_manifest(path, domain):
    manifest = json.loads(path.read_text())
    digest = manifest.pop('manifest_sha256')
    if manifest['protocol'] != PROTOCOL or manifest['schema_version'] != 1 or _sha(manifest) != digest:
        raise ValueError('invalid stitched manifest version or digest')
    spec = manifest['domains'][domain]
    graph, layout, config = _geometry(domain, manifest['layout_seed'])
    if (layout != spec['layout_sha256'] or config != spec['env_config'] or
            len(spec['trials']) != manifest['trials_per_domain'] or
            len({row['trial_id'] for row in spec['trials']}) != len(spec['trials'])):
        raise ValueError(f'{domain}: invalid stitched layout or trial set')
    for row in spec['trials']:
        first, second, query = (row[k] for k in ('demo_1', 'demo_2', 'query'))
        cells = (first['start'], first['goal'], second['start'], second['goal'], row['junction'])
        sample = tuple(map(tuple, cells))
        if (len(set(sample)) != 5 or any(cell not in graph for cell in sample) or
                any(ep['heading'] not in range(4) for ep in (first, second, query))):
            raise ValueError(f'invalid stitched landmarks for {row["trial_id"]}')
        expected = _trial(graph, domain, sample, first['heading'], second['heading'])
        if expected != {k: v for k, v in row.items() if k != 'trial_id'}:
            raise ValueError(f'invalid stitched route or budget for {row["trial_id"]}')
    return dict(manifest, manifest_sha256=digest)


def stitched_episodes(manifest, domain, limit=None):
    spec = manifest['domains'][domain]
    episodes, groups = [], {}
    for i, trial in enumerate(spec['trials'][:limit]):
        stream = trial['trial_id']
        optimum = trial['query']['optimal_action_steps']
        group = 'short' if optimum <= 16 else 'medium' if optimum <= 24 else 'long'
        for role, key in [('demo1', 'demo_1'), ('demo2', 'demo_2'), ('query', 'query')]:
            row = trial[key]
            eid = f'{stream}__{role}'
            query = role == 'query'
            options = dict(row, layout_sha256=spec['layout_sha256'], env_config=spec['env_config'],
                           navigation_protocol='stitched_query' if query else 'stitched_demo',
                           stitched_role=role)
            if domain == 'miniworld':
                options['heading'] *= math.pi / 2
            episodes.append(Episode(eid, domain, task=TASK, memory_stream=stream,
                                    seed=manifest['order_seed'] + i,
                                    max_steps=row['decision_limit'] if query else len(row['actions']),
                                    options=options))
            groups[eid] = group
    return episodes, groups


class StitchedNavigation:
    def __init__(self, adapter):
        self.adapter = adapter

    def reset(self, spec):
        self.options = spec['options']
        self.index = 0
        self.actions = self.options.get('actions', [])
        packet = self.adapter.reset(spec)
        if self.options['navigation_protocol'] == 'stitched_demo':
            if not self.actions:
                raise ValueError('stitched demonstration requires an action trace')
            packet['public']['forced_action'] = self.actions[0]
        return packet

    def step(self, action):
        if self.actions and action != self.actions[self.index]:
            raise ValueError('stitched demonstration action mismatch')
        packet = self.adapter.step(action)
        self.index += 1
        if self.actions:
            final = self.index == len(self.actions)
            if final != bool(packet['audit'].get('success')) or (not final and
                    (packet['terminated'] or packet['truncated'])):
                raise RuntimeError('stitched demonstration ended outside its pinned endpoint')
            if not final:
                packet['public']['forced_action'] = self.actions[self.index]
            elif self.options['stitched_role'] == 'demo2':
                feedback = packet['public'].get('feedback')
                receipt = dict(feedback) if isinstance(feedback, dict) else {'result': feedback or 'moved'}
                packet['public']['feedback'] = dict(receipt, landmark=BEACON)
        elif self.index >= self.options['decision_limit'] and not packet['terminated']:
            packet['truncated'] = True
        return packet

    def close(self):
        self.adapter.close()
