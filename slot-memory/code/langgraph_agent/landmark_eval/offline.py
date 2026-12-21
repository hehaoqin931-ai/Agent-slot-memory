"""Replay existing public Writer evidence. Never rerun the VLM or reuse its decisions."""
import argparse
from pathlib import Path

import torch

from .__main__ import SEEDS, evaluate
from .merge import records
from .public import View
from .report import digest, load, save, summarize
from .world import layout, support, queries, observe


def rebuild(rec, g, demos, pairs):
    if rec['layout'] != g.layout_sha256:
        raise ValueError('wrong geometry')
    traces, prefixes = rec['public_traces'], rec['public_prefixes']
    if rec['evidence'] != digest([traces, prefixes]):
        raise ValueError('public evidence mismatch')
    def check(rows, paths):
        result = []
        for row, path in zip(rows, paths, strict=True):
            trace = tuple(View(*v) for v in row)
            if [v[1:] for v in trace] != [v[1:] for v in observe(g, {}, path)]:
                raise ValueError('incompatible motion stream')
            result.append(trace)
        return result
    return check(traces, demos), check(prefixes, [q.prefix for q in pairs])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--objective', choices=['base','contrast','matrix','matrix_contrast'], required=True)
    p.add_argument('--updates', nargs='+', type=int, default=[0,64,128])
    args = p.parse_args()
    args.device, args.actors, args.sampler = 'cpu', [], 'resample'
    torch.set_num_threads(1)
    source = records(args.root)
    if {(r['seed'],r['level'],r['n']) for r in source} != {
            (s,l,16) for s in SEEDS for l in ('L1','L2')}:
        raise ValueError('expected full 12-layout dev pass')
    outputs = []
    config = dict(objective=args.objective, updates=args.updates,
                  source=digest([r['evidence'] for r in source]),
                  code=digest([p.read_text() for p in sorted(Path(__file__).parent.glob('*.py'))]))
    path = args.out/'config.json'
    if path.exists() and load(path) != config:
        p.error('incompatible output directory')
    save(path, config)
    for r in source:
        seed, level, n = r['seed'], r['level'], r['n']
        g = layout(seed)
        demos = support(g)
        pairs = queries(g, demos, 20)
        public = rebuild(r, g, demos, pairs)
        dest = args.out/f'{seed}_{level}'/'16.json'
        if not dest.exists():
            result = evaluate(args, seed, level, n, demos, pairs, g, *public, None)
            save(dest, result)
        row = load(dest)
        if row['evidence'] != r['evidence']:
            raise ValueError('unexpected evidence after replay')
        outputs.append(row)
        print(seed,level,flush=True)
    summarize(args.out, outputs)


if __name__ == '__main__':
    main()
