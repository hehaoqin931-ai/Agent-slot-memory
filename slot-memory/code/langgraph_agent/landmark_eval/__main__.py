"""Run from AgileCode with python -m langgraph_agent.landmark_eval."""
import argparse
from pathlib import Path

import torch

from ..stitched_v2.public import digest
from ..stitched_v2.report import csv_table
from . import symbolic
from .memory import Evidence, Search
from .report import load, save, summarize
from .score import decisions, probes
from .world import layout, marks, observe, pose_path, queries, renderer, support

# First 12 seeds from 41001 with 20 distinct eligible pairs across >=5 junctions.
SEEDS = [41001, 41008, 41010, 41019, 41020, 41030, 41033, 41048, 41052, 41060, 41062, 41068]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=['maze', 'symbolic'])
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--levels', nargs='+', choices=['L0', 'L1', 'L2'], default=['L0', 'L1', 'L2'])
    p.add_argument('--episodes', nargs='+', type=int, choices=[1, 2, 4, 8, 16], default=[16])
    p.add_argument('--pairs', type=int, default=20)
    p.add_argument('--updates', nargs='+', type=int, default=[0, 1, 4, 16, 64])
    p.add_argument('--objective', choices=['base', 'contrast', 'matrix', 'matrix_contrast'], default='base')
    p.add_argument('--device', default='cpu')
    p.add_argument('--sampler', choices=['resample', 'fixed'], default='resample')
    p.add_argument('--writer', choices=['sensor', 'vlm', 'pixel', 'text', 'full', 'crop', 'verified', 'hybrid'], default='sensor')
    p.add_argument('--writer-format', choices=['free', 'choice'], default='free')
    p.add_argument('--actor-input', choices=['rgb', 'text'], default='rgb')
    p.add_argument('--readout', choices=['direct', 'balanced', 'scores'], default='direct')
    p.add_argument('--actor-bias', type=float, default=0.0)
    p.add_argument('--actors', nargs='+', default=[])
    p.add_argument('--endpoint-env', default='LANDMARK_URL')
    p.add_argument('--endpoint-model')
    p.add_argument('--checkpoint')
    p.add_argument('--backend', choices=['vllm', 'sglang'], default='vllm')
    args = p.parse_args(argv)
    if not 1 <= args.pairs <= 20 or min(args.updates)<0:
        p.error('invalid pair count or replay budget')
    for seq in (args.episodes, args.updates, args.seeds, args.actors, args.levels):
        if len(set(seq)) != len(seq):
            p.error('duplicate configuration entry')
    available = {'none', 'oracle', 'wrong', 'text', 'rag', 'graph', 'context', 'random'}
    available.update(f'slot_{u}' for u in args.updates)
    if set(args.actors)-available:
        p.error('unknown arm or missing replay budget')
    if args.writer not in ('sensor','pixel') or args.actors:
        if args.task != 'maze' or not args.endpoint_model or not args.checkpoint:
            p.error('VLM usage requires maze, --endpoint-model and --checkpoint')
    if args.writer_format == 'choice' and args.writer in ('sensor', 'pixel'):
        p.error('choice is only for generated labels')
    if args.task == 'symbolic' and args.writer != 'sensor':
        p.error('symbolic does not run a writer')
    if args.actor_bias and args.readout != 'scores':
        p.error('actor bias requires --readout scores')
    if args.writer in ('verified', 'pixel') and 90731 in args.seeds:
        p.error('calibration layout cannot be evaluated')
    return args


def evaluate(args, seed, level, n, demos, pairs, g, traces, queries_public, vision):
    from .vision import actor_rows
    data = Evidence(traces, queries_public)
    rec = dict(seed=seed, level=level, layout=g.layout_sha256, n=n,
               evidence=digest([traces, queries_public]), decisions=[], actors=[], probes=[],
               updates=[], states={})
    for arm, model, events in data.arms(seed, args.updates, args.sampler, args.device, args.objective):
        before = model.state_digest() if model else None
        search = Search(data, arm, model)
        rows = [dict(r, arm=arm) for r in decisions(g, demos, pairs, search)]
        rec['decisions'].extend(rows)
        if model:
            rec['probes'].extend(dict(r, arm=arm) for r in probes(demos, pairs, data, model))
            if len(events) > len(rec['updates']):
                rec['updates'] = events
            if before != model.state_digest():
                raise RuntimeError('evaluation modified the binder')
            rec['states'][arm] = before
        controls = {'none', 'oracle', 'wrong', 'text', 'rag'} if arm == 'graph' else set()
        arms = [a for a in args.actors if a == arm or a in controls]
        if arms:
            rec['actors'].extend(actor_rows(vision, demos, traces, queries_public, pairs, rows, arms))
    return rec


def maze(args, session, identity):
    from .vision import Vision
    records = []
    extraction = []
    from .recognition import calibrate
    templates = calibrate() if args.writer in ('pixel', 'verified') else None
    need_env = args.writer in ('pixel', 'vlm', 'full', 'crop', 'verified', 'hybrid') or (
        args.actors and args.actor_input == 'rgb')
    for seed in args.seeds:
        g = layout(seed)
        demos = support(g)
        pairs = queries(g, demos, args.pairs)
        private = dict(layout=g.layout_sha256, edges=g.edges, demos=demos,
                       pairs=[vars(q) for q in pairs])
        save(args.out/'private'/f'{seed}.json', private)
        for level in args.levels:
            m = marks(g, level)
            env = vision = None
            folder = args.out/f'{seed}_{level}'
            try:
                for n in args.episodes:
                    dest = folder/f'{n}.json'
                    if dest.exists():
                        records.append(load(dest))
                        continue
                    if vision is None:
                        if need_env:
                            env = renderer(g, m)
                        vision = Vision(env, session, args.out/'requests', identity,
                                        writer=args.writer, constrained=args.writer_format == 'choice',
                                        actor_input=args.actor_input, readout=args.readout,
                                        templates=templates, bias=args.actor_bias)
                    writer = vision if args.writer != 'sensor' else None
                    traces = [observe(g, m, d, writer) for d in demos[:n]]
                    qs = [observe(g, m, q.prefix, writer) for q in pairs]
                    rec = evaluate(args, seed, level, n, demos[:n], pairs, g, traces, qs, vision)
                    rec['public_traces'] = traces
                    rec['public_prefixes'] = qs
                    if writer:
                        keys = {p for path in [*demos[:n], *(q.prefix for q in pairs)]
                                for p in pose_path(path)}
                        rec['writes'] = [vision.writes[p] for p in sorted(keys)]
                    save(dest, rec)
                    records.append(rec)
                    print(seed, level, n, len(rec['decisions']), 'decisions', flush=True)
            finally:
                if env is not None:
                    env.close()
                    env.shadow_window.close()
    for rec in records:
        if 'writes' in rec:
            ws = rec['writes']
            extraction.append(dict(seed=rec['seed'], level=rec['level'], n=rec['n'],
                                   poses=len(ws), correct=sum(w['correct'] for w in ws),
                                   valid=sum(w['valid'] for w in ws),
                                   corrected=sum(w.get('corrected', False) for w in ws),
                                   strict=sum(w.get('strict', False) for w in ws),
                                   before=sum(w.get('llm_cue', w['cue']) == w['truth'] for w in ws)))
    if extraction:
        csv_table(args.out/'writer.csv', extraction)
    summarize(args.out, records)


def main(argv=None):
    args = parse(argv)
    torch.set_num_threads(1)
    config = {k: v for k, v in vars(args).items() if k != 'out'}
    package = Path(__file__).parent
    dependencies = [package.parent/'stitched_v2'/f for f in ('endpoint.py', 'learning.py')]
    config['source'] = digest([p.read_text() for p in sorted(package.glob('*.py'))+dependencies])
    path = args.out/'config.json'
    if path.exists() and load(path) != config:
        raise ValueError('configuration or code changed, choose a new output directory')
    save(path, config)
    if args.task == 'symbolic':
        rows = []
        for seed in args.seeds:
            dest = args.out/f'{seed}.json'
            if not dest.exists():
                save(dest, list(symbolic.run(seed, args.updates, args.sampler, args.device, args.objective)))
            rows.extend(load(dest))
        csv_table(args.out/'symbolic.csv', rows)
        return
    session = None
    identity = [args.endpoint_model, args.checkpoint, args.backend, 0]
    if args.writer not in ('sensor','pixel') or args.actors:
        from ..stitched_v2.endpoint import EndpointSession
        session = EndpointSession(args, {'model': {'checkpoint': args.checkpoint, 'inference_seed': 0}})
    try:
        maze(args, session, identity)
    finally:
        if session:
            session.close()


if __name__ == '__main__':
    main()
