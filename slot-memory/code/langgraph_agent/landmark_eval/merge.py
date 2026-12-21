"""Merge per-shard landmark_eval records and rebuild the report tables."""
import argparse
from collections import defaultdict
from pathlib import Path

from ..stitched_v2.report import csv_table
from .report import load, summarize


def records(root):
    seen, rows = set(), []
    for path in sorted(root.glob('shard*/*_L*/*.json')):
        data = load(path)
        if not isinstance(data, dict) or 'decisions' not in data:
            continue
        key = (data['seed'], data['level'], data['n'])
        if key in seen:
            raise ValueError(f'duplicate record {key}')
        seen.add(key)
        rows.append(data)
    return rows


def by_layout(rows):
    out = []
    for rec in rows:
        cells = defaultdict(dict)
        means = defaultdict(list)
        for r in rec['decisions'] + rec['actors']:
            kind = 'actor' if 'key' in r else 'script'
            cells[kind, r['arm']].setdefault(r['pair'], {})[r['version']] = r
            for metric in ('correct', 'success', 'spl', 'goal_seen', 'place1', 'pose1'):
                if r.get(metric) is not None:
                    means[kind, r['arm'], metric].append(r[metric])
        for (kind, arm), pairs in sorted(cells.items()):
            both = [int(p[0]['correct'] and p[1]['correct'])
                    for p in pairs.values() if set(p) == {0, 1}]
            row = dict(seed=rec['seed'], level=rec['level'], stage=kind, arm=arm,
                       pairs=len(both), both=sum(both) / len(both) if both else None)
            for metric in ('correct', 'success', 'spl', 'goal_seen', 'place1', 'pose1'):
                xs = means.get((kind, arm, metric))
                row[metric] = sum(xs) / len(xs) if xs else None
            out.append(row)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--out', type=Path)
    args = p.parse_args(argv)
    out = args.out or args.root
    rows = records(args.root)
    if not rows:
        raise SystemExit(f'no shard records under {args.root}')
    summarize(out, rows)
    extraction = [dict(seed=r['seed'], level=r['level'], n=r['n'],
                       poses=len(r['writes']),
                       correct=sum(w.get('correct') for w in r['writes']),
                       valid=sum(w.get('valid') for w in r['writes']),
                       corrected=sum(w.get('corrected', False) for w in r['writes']),
                       strict=sum(w.get('strict', False) for w in r['writes']),
                       before=sum(w['llm_cue'] == w['truth'] if 'llm_cue' in w else w['correct']
                                  for w in r['writes']))
                  for r in rows if r.get('writes')]
    if extraction:
        csv_table(out/'writer.csv', extraction)
    csv_table(out/'by_layout.csv', by_layout(rows))
    print(f'merged {len(rows)} records into {out}', flush=True)


if __name__ == '__main__':
    main()
