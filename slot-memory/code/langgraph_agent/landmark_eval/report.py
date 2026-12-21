from collections import defaultdict
import json
import random
from statistics import mean

from ..stitched_v2.report import atomic, csv_table
from ..stitched_v2.public import digest


def save(path, obj):
    atomic(path, json.dumps({'sha256': digest(obj), 'data': obj}, allow_nan=False))


def load(path):
    record = json.loads(path.read_text())
    if digest(record['data']) != record['sha256']:
        raise ValueError(f'corrupted record {path}')
    return record['data']


def summarize(out, records):
    by_arm, paired, probes = defaultdict(list), defaultdict(dict), defaultdict(list)
    for rec in records:
        for r in rec['decisions']+rec['actors']:
            kind = 'actor' if 'key' in r else 'script'
            group = (kind, rec['level'], rec['n'], r['arm'])
            by_arm[group].append(r)
            key = (rec['seed'], r['pair'])
            cell = paired[group].setdefault(key, {})
            if r['version'] in cell:
                raise ValueError('duplicate decision')
            cell[r['version']] = r
        for r in rec['probes']:
            probes[rec['level'], rec['n'], r['arm'], r['kind'], r['horizon']].append(r)
    summary, contrasts, transitions = [], [], []
    for (level, n, arm, kind, k), rows in probes.items():
        valid = [r for r in rows if r['in_catalog']]
        unique = [r for r in rows if r['unique']]
        transitions.append(dict(level=level, n=n, arm=arm, kind=kind, horizon=k,
                                count=len(rows), available=len(valid),
                                unique_count=len(unique), unique_pose1=mean(r['pose1'] for r in unique),
                                predicts_self=mean(r['predicts_self'] for r in rows),
                                flipped_pose1=mean(r['flipped_pose1'] for r in rows),
                                pose1=mean(r['pose1'] for r in rows),
                                place1=mean(r['place1'] for r in rows),
                                nll=mean(r['nll'] for r in valid) if valid else None))
    for group, rows in by_arm.items():
        kind, level, n, arm = group
        base = dict(stage=kind, level=level, n=n, arm=arm)
        cells = paired[group]
        if not all(set(p) == {0, 1} for p in cells.values()):
            raise ValueError('incomplete pair')
        def both(p):
            return int(p[0]['correct'] and p[1]['correct'])
        vals = {}
        for metric in ('correct', 'invalid', 'success', 'spl', 'goal_seen', 'place1', 'place5',
                       'pose1', 'ambiguous_candidate', 'missing_true_candidate', 'cross_heading1'):
            xs = [r[metric] for r in rows if r.get(metric) is not None]
            if xs:
                vals[metric] = mean(xs)
        summary.append(dict(base, layouts=len({s for s, _ in cells}), pairs=len(cells),
                            both=mean(map(both, cells.values())),
                            flip=mean(bool(p[0]['action'] and p[1]['action'] and
                                           p[0]['action'] != p[1]['action']) for p in cells.values()),
                            **vals))
        for control in ('graph', 'context', 'random', 'slot_0', 'text', 'none'):
            ref = paired.get((kind, level, n, control))
            if control == arm or not ref or not arm.startswith('slot_'):
                continue
            if set(cells) != set(ref):
                raise ValueError('unmatched layouts')
            diff = defaultdict(list)
            for key, p in cells.items():
                diff[key[0]].append(both(p)-both(ref[key]))
            vals = list(map(mean, diff.values()))
            rng = random.Random(20261213)
            draws = sorted(mean(rng.choices(vals, k=len(vals))) for _ in range(2000)) if len(vals)>1 else []
            ds = sum(diff.values(), [])
            contrasts.append(dict(base, control=control, layouts=len(vals), delta=mean(vals),
                                  wins=ds.count(1), losses=ds.count(-1),
                                  low=draws[49] if draws else None, high=draws[1949] if draws else None))
    csv_table(out/'summary.csv', summary)
    csv_table(out/'paired.csv', contrasts)
    csv_table(out/'transition.csv', transitions)
