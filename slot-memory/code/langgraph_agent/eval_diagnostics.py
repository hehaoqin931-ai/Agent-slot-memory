"""Read Phase 3 archives and report paired outcomes and mechanism diagnostics."""

from collections import Counter, defaultdict, deque
from itertools import combinations
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


def _read(path):
    return json.loads(path.read_text())


def _rate(num, den):
    return num / den if den else None


def _exact_p(a, b):
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / (1 << n))


def _rows(root):
    with (root / 'episodes.csv').open(newline='') as handle:
        return {row['episode_id']: row for row in csv.DictReader(handle)}


def _partitions(rows):
    groups = defaultdict(list)
    streams = defaultdict(list)
    for eid, row in rows.items():
        groups[row['group']].append(eid)
        streams[row['stream']].append(eid)
    partitions = {'overall': list(rows), **{f'group/{k}': v for k, v in groups.items()}}
    thirds = defaultdict(list)
    for stream, ids in streams.items():
        ids.sort(key=lambda eid: int(rows[eid]['prior_stream_episodes']))
        n = len(ids)
        for i, eid in enumerate(ids):
            third = ('prefix', 'middle', 'suffix')[min(2, 3 * i // n)]
            thirds[third].append(eid)
            partitions.setdefault(f'stream/{stream}/{third}', []).append(eid)
            if n == 100:
                partitions.setdefault(f'stream/{stream}/block_{i // 20 + 1}', []).append(eid)
    partitions.update(thirds)
    return partitions


def _pose(domain, audit):
    if domain == 'minigrid' and 'pos' in audit:
        return tuple(audit['pos']), int(audit['agent_dir'])
    cell = audit.get('room_cell', audit.get('cell'))
    if domain == 'miniworld' and cell is not None and 'heading' in audit:
        return tuple(cell), round(audit['heading'] / (math.pi / 2)) % 4
    return None


def _moves(graph, domain, pose):
    (x, y), h = pose
    turn = -1 if domain == 'minigrid' else 1
    deltas = ((1, 0), (0, -turn), (-1, 0), (0, turn))
    dx, dy = deltas[h]
    adj = (x + dx, y + dy)
    return {'LEFT': ((x, y), (h + turn) % 4), 'RIGHT': ((x, y), (h - turn) % 4),
            'FORWARD': (adj if adj in graph.get((x, y), ()) else (x, y), h)}


def _oracle_distances(graph, domain, goal):
    predecessors = defaultdict(set)
    for cell in graph:
        for heading in range(4):
            pose = (cell, heading)
            for target in _moves(graph, domain, pose).values():
                predecessors[target].add(pose)
    distance = {(goal, h): 0 for h in range(4)}
    queue = deque(distance)
    while queue:
        pose = queue.popleft()
        for previous in predecessors[pose]:
            if previous not in distance:
                distance[previous] = distance[pose] + 1
                queue.append(previous)
    return distance


def _visual_geometry(spec, layouts):
    domain = spec['environment']
    options = spec['options']
    if domain not in {'miniworld', 'minigrid'} or 'layout_sha256' not in options:
        return None
    key = (domain, options['layout_sha256'])
    if key not in layouts:
        from .navigation_slot_eval import _geometry
        graph, digest, _ = _geometry(domain, options['env_config']['layout_seed'])
        if digest != key[1]:
            raise ValueError('offline oracle layout differs from archive manifest')
        layouts[key] = graph
    return layouts[key]


def _scan(path, run, rows, spec_rows):
    visual = run['suite'] in {'minigrid', 'miniworld'}
    layouts, poses, snapshots, steps = {}, {}, {}, {}
    plan = Counter()
    metrics = defaultdict(list)
    for spec in spec_rows:
        eid = spec['episode_id']
        row = rows[eid]
        root = path / 'episodes' / eid
        outcome = root / 'slot_memory.json'
        memory = _read(outcome) if outcome.exists() else {}
        binding = memory.get('binding', {})
        for key in ('merged_states', 'macro_edges', 'multigraph_edges'):
            if key in binding:
                metrics[key].append(binding[key])
        if 'optimizer_steps' in binding:
            metrics['cumulative_optimizer_steps'].append(
                binding['optimizer_steps'] + binding.get('inherited_optimizer_steps', 0))
        observations = {}
        if visual:
            for file in sorted((root / 'observations').glob('*.json')):
                obs = _read(file)
                index = int(file.stem)
                observations[index] = obs
                pose = _pose(spec['environment'], obs.get('audit', {}))
                if pose is not None:
                    poses[eid, index] = pose
            members = memory.get('bank_state_members')
            if members is None:
                members = [(eid, node['step'], node['state_id']) for node in memory.get('nodes', [])]
            # State IDs may be reassigned during binding. Only compare members
            # from one contemporaneous bank snapshot, never IDs from different files.
            bank = row['stream'] if run.get('slot_scope') == 'continual' else eid
            if members:
                snapshots[bank] = members
        returning = spec.get('options', {}).get('navigation_protocol') == 'return'
        outbound = sum(bool(obs['public'].get('forced_action')) for obs in observations.values())
        steps[eid] = int(row['transitions']) - (outbound if returning else 0)
        graph = _visual_geometry(spec, layouts) if visual else None
        options = spec.get('options', {})
        distances = _oracle_distances(graph, spec['environment'],
                                      tuple(options['start' if returning else 'goal'])) if graph else {}
        events = root / 'events.jsonl'
        if not events.exists():
            continue
        observed_decisions = 0
        for line in events.read_text().splitlines():
            event = json.loads(line)
            if event['kind'] != 'memory_fetch':
                continue
            step = event['step']
            transition = root / 'transitions' / f'{step:06d}.json'
            if not transition.exists():
                continue
            observed_decisions += 1
            context = event.get('context', {})
            cached = event.get('budgeted_memory_message')
            if cached is not None and visual:
                payload = cached.removeprefix('\nmemory = ')
                try:
                    parsed = json.loads(payload)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    context = parsed
            ranking = event.get('ranking', {})
            plan['phase_reads'] += int(bool(ranking.get('phase_used') or ranking.get('transition_used')))
            plan['phase_gate_passed'] += int(bool(ranking.get('phase_gate_passed')))
            plan['phase_reranked'] += int(bool(ranking.get('phase_changed_ranking')))
            plan['stitched_multigraph'] += int(any(
                route.get('origin') == 'stitched_multigraph'
                for route in context.get('observed_routes', [])))
            suggestion = context.get('recommended_plan', {}).get('next_action')
            if not suggestion:
                continue
            plan['recommended'] += 1
            plan['adopted'] += int(_read(transition)['action'] == suggestion)
            pose = poses.get((eid, step))
            if pose in distances and suggestion in {'LEFT', 'RIGHT', 'FORWARD'}:
                nxt = _moves(graph, spec['environment'], pose)[suggestion]
                plan['oracle_checked'] += 1
                plan['oracle_correct'] += int(distances.get(nxt, math.inf) < distances[pose])
        plan['decisions'] += max(observed_decisions, steps[eid])
    pairs = Counter()
    for members in snapshots.values():
        joint = Counter((sid, poses[ep, step]) for ep, step, sid in members
                        if sid is not None and (ep, step) in poses)
        states, truth = Counter(), Counter()
        for (sid, pose), count in joint.items():
            states[sid] += count
            truth[pose] += count
        for key, counts in (('correct', joint), ('predicted', states), ('true', truth)):
            pairs[key] += sum(math.comb(n, 2) for n in counts.values())
    closure = {**dict(pairs), 'loop_merge_precision': _rate(pairs['correct'], pairs['predicted']),
               'loop_merge_recall': _rate(pairs['correct'], pairs['true'])}
    quality = {**dict(plan), 'plan_coverage_rate': _rate(plan['recommended'], plan['decisions']),
               'actor_adoption_rate': _rate(plan['adopted'], plan['recommended']),
               'oracle_plan_accuracy': _rate(plan['oracle_correct'], plan['oracle_checked']),
               'phase_gate_pass_rate': _rate(plan['phase_gate_passed'], plan['decisions']),
               'phase_reranked_rate': _rate(plan['phase_reranked'], plan['decisions']),
               'stitched_multigraph_rate': _rate(plan['stitched_multigraph'], plan['decisions']),
               **{f'mean_{key}': mean(values) for key, values in metrics.items()},
               'final_optimizer_steps': max(metrics['cumulative_optimizer_steps'], default=None)}
    return steps, closure, quality


def paired_diagnostics(paths, runs):
    if len(paths) < 2:
        raise ValueError('at least two arms are required')
    specs = _read(paths[0] / 'benchmark_manifest.json')
    if runs[0].get('protocol') == 'stitched_v1':
        specs = [spec for spec in specs if spec.get('options', {}).get('stitched_role') == 'query']
    rows_by_arm, steps_by_arm, loop, plans = {}, {}, [], []
    for path, run in zip(paths, runs, strict=True):
        arm = run['arm']
        rows = {key: row for key, row in _rows(path).items() if row.get('role') != 'demo'}
        if list(rows) != [spec['episode_id'] for spec in specs]:
            raise ValueError('episode IDs/order differ from the pinned manifest')
        rows_by_arm[arm] = rows
        steps_by_arm[arm], closure, quality = _scan(path, run, rows, specs)
        loop.append({'arm': arm, **closure})
        plans.append({'arm': arm, **quality})
    paired, efficiency = [], []
    for a, b in combinations(rows_by_arm, 2):
        left, right = rows_by_arm[a], rows_by_arm[b]
        if _partitions(left) != _partitions(right):
            raise ValueError('episode grouping or exposure differs across arms')
        for partition, ids in _partitions(left).items():
            counts = Counter((int(left[eid]['success']), int(right[eid]['success'])) for eid in ids)
            n11, n10, n01, n00 = (counts[key] for key in ((1, 1), (1, 0), (0, 1), (0, 0)))
            label = dict(arm_a=a, arm_b=b, partition=partition)
            paired.append(dict(label, n=len(ids), acc_a=(n11 + n10) / len(ids),
                               acc_b=(n11 + n01) / len(ids), delta_pp=100 * (n01 - n10) / len(ids),
                               n11=n11, n10=n10, n01=n01, n00=n00, p=_exact_p(n10, n01)))
            common = [eid for eid in ids if left[eid]['success'] == right[eid]['success'] == '1']
            sa = [steps_by_arm[a][eid] for eid in common]
            sb = [steps_by_arm[b][eid] for eid in common]
            diff = [y - x for x, y in zip(sa, sb, strict=True)]
            efficiency.append(dict(label, n=len(common), mean_a=mean(sa) if sa else None,
                                   mean_b=mean(sb) if sb else None, median_a=median(sa) if sa else None,
                                   median_b=median(sb) if sb else None, mean_delta=mean(diff) if diff else None,
                                   median_delta=median(diff) if diff else None,
                                   p_sign=_exact_p(sum(x > 0 for x in diff), sum(x < 0 for x in diff)) if diff else None))
    return {'mcnemar': paired, 'paired_steps': efficiency, 'loop_closure': loop, 'plan_quality': plans}


def write_tables(output: Path, tables):
    for name, rows in tables.items():
        headers = list(dict.fromkeys(key for row in rows for key in row))
        with output.with_name(f'{output.stem}_{name}.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, headers)
            writer.writeheader()
            writer.writerows(rows)
