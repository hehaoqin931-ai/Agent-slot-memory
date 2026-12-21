"""Run controlled memory probes and matched, parallel agent evaluations."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from .artifacts import write_json
from .config import Endpoint, Episode, GenerationOptions
from .inference import ScriptedTransport
from .navigation_slot_eval import (
    ARMS as NAV_ARMS, CHECKPOINT, DEFAULT_MANIFEST, MODEL, T26_ARMS, add_encoder_args, configure_encoder, _sha, arm_config, episodes_for, load_manifest, scripted_reply,
)
from .runtime import AgentRuntime


SUITES = ('memory_decision', 'minigrid', 'miniworld', 'scienceworld', 'alfworld')
ARMS = ('window', 'structured_state', *NAV_ARMS, *T26_ARMS)
SW_TASKS = ('find-living-thing', 'find-non-living-thing', 'measure-melting-point-known-substance', 'boil')


def prepare_scienceworld(args):
    from text_agent.envs.scienceworld_env import ScienceWorldAdapter
    from text_agent.eval.manifests import build_scienceworld_manifest

    if min(args.variations_per_task, args.step_limit) < 1:
        raise ValueError('variation count and step limit must be positive')
    adapter = ScienceWorldAdapter(asset_dir=args.sw_asset_dir or None)
    try:
        manifest = build_scienceworld_manifest(
            adapter, split=args.split, tasks=args.tasks,
            variations_per_task=args.variations_per_task, step_limit=args.step_limit,
        )
    finally:
        adapter.close()
    counts = Counter(row['task'] for row in manifest['episodes'])
    short = {task: counts[task] for task in args.tasks if counts[task] < args.variations_per_task}
    if short:
        raise ValueError(f'insufficient {args.split} variations: {short}; choose an explicit alternative split')
    write_json(args.output, manifest)


def make_plan(args):
    groups = {}
    if getattr(args, 'navigation', None) == 'stitched' and args.suite not in ('minigrid', 'miniworld'):
        raise ValueError('stitched navigation requires MiniGrid or MiniWorld')
    if args.suite == 'memory_decision':
        from .memory_decision import build_episodes
        specs = build_episodes(args.streams, args.repetitions, args.seed)
        groups = {e.episode_id: f"{'visible' if e.options['visible_cue'] else 'hidden'}_d{e.options['delay']}"
                  for e in specs}
        # Limit matched pairs rather than arbitrarily dropping the visible control.
        if args.limit is not None:
            specs = specs[:2 * args.limit]
    elif getattr(args, 'navigation', None) == 'stitched':
        from .stitched_navigation import build_stitched_manifest, load_stitched_manifest, stitched_episodes

        path = getattr(args, 'stitched_manifest', None)
        manifest = (load_stitched_manifest(path, args.suite) if path
                    else build_stitched_manifest())
        specs, groups = stitched_episodes(manifest, args.suite, args.limit)
    elif args.suite in ('minigrid', 'miniworld'):
        manifest = load_manifest(args.nav_manifest, domains=(args.suite,))
        specs = episodes_for(manifest, args.suite, args.limit)
        distances = {e['episode_id']: e['distance'] for e in manifest['domains'][args.suite]['episodes']}
        for i, spec in enumerate(specs):
            groups[spec.episode_id] = f'{args.navigation}_{"9to16" if distances[spec.episode_id] <= 16 else "17plus"}'
            spec.memory_stream = f'stream-{i % args.streams:02d}'
            spec.options['navigation_protocol'] = args.navigation
            if args.navigation == 'return':
                spec.task = 'Watch the outbound demonstration. Then return to the starting location.'
                if args.scripted:
                    spec.options['return_decision_limit'] = 8
            if args.scripted and args.navigation == 'seek':
                spec.max_steps = min(8, spec.max_steps)
    elif args.suite == 'scienceworld':
        from text_agent.eval.manifests import load_manifest as load_sw
        from .scienceworld import episode_specs

        if args.sw_manifest is None:
            raise ValueError('ScienceWorld requires --sw-manifest')
        source = load_sw(args.sw_manifest)
        if source.get('env') != 'scienceworld' or not source.get('episode_sha256'):
            raise ValueError('expected a hash-pinned ScienceWorld manifest')
        specs = episode_specs(source, {'asset_dir': args.sw_asset_dir} if args.sw_asset_dir else {},
                              limit=args.limit)
        if args.sw_stream_shards > 1:
            from collections import Counter as _ShardCounter
            shard_idx = _ShardCounter()
            for spec in specs:
                base = 'all' if args.sw_cross_task_stream else spec.task
                seen = shard_idx[base]
                shard_idx[base] += 1
                spec.memory_stream = f'{base}-s{seen % args.sw_stream_shards:02d}'
                groups[spec.episode_id] = spec.task
        else:
            for spec in specs:
                spec.memory_stream = 'all' if args.sw_cross_task_stream else spec.task
                groups[spec.episode_id] = spec.task
    else:
        from text_agent.eval.manifests import load_manifest as load_games
        if args.alfworld_manifest is None or args.alfworld_config is None:
            raise ValueError('ALFWorld requires --alfworld-manifest and --alfworld-config')
        source = load_games(args.alfworld_manifest)
        if source.get('env') != 'alfworld':
            raise ValueError('expected a pinned ALFWorld game manifest')
        config = str(args.alfworld_config.resolve(strict=True))
        config_hash = hashlib.sha256(Path(config).read_bytes()).hexdigest()
        specs = []
        for i, game in enumerate(source['episodes'][:args.limit]):
            files = game['metadata']['game_files']
            if len(files) != 1:
                raise ValueError('each ALFWorld episode must pin exactly one game file')
            file = Path(files[0])
            if not file.is_absolute():
                file = args.alfworld_manifest.parent / file
            files = [str(file.resolve(strict=True))]
            episode = Episode(game['episode_id'], 'alfworld', task=game['task'],
                variation=game['variation'], max_steps=game['step_limit'],
                memory_stream=f'stream-{i % args.streams:02d}',
                options={'alfworld_config': config, 'alfworld_eval': args.alfworld_eval, 'game_files': files,
                         'config_sha256': config_hash,
                         'game_sha256': hashlib.sha256(Path(files[0]).read_bytes()).hexdigest()})
            if args.scripted:
                episode.max_steps = min(4, episode.max_steps)
            specs.append(episode)
            groups[episode.episode_id] = game['metadata'].get('task_family', episode.task)
    return specs, groups


def config_for(args):
    name = 'structured' if args.arm in {'window', 'structured_state'} else args.arm
    cfg = arm_config(name, args.endpoint[0])
    cfg.endpoints = [Endpoint(f'replica-{i}', endpoint, getattr(args, 'served_model', None) or args.model, policy_version=args.checkpoint,
                              max_concurrency=args.per_endpoint)
                     for i, endpoint in enumerate(args.endpoint)]
    cfg.environment_workers = args.workers
    cfg.max_batch_size = min(32, args.workers)
    cfg.max_batch_wait_ms = args.batch_wait_ms
    cfg.actor = replace(cfg.actor, seed=args.seed)
    cfg.summarizer = replace(cfg.summarizer, seed=args.seed)
    if args.arm == 'window':
        cfg.memory_representation = 'structured'
        cfg.memory_enabled = False
    if args.arm == 'structured_state':
        cfg.memory_representation = 'structured'
    if hasattr(args, 'slot_encoder_backend'):
        configure_encoder(cfg, args)
    if getattr(args, 'slot_warm_start', None):
        cfg.slot_warm_start_path = str(args.slot_warm_start)
    if args.suite == 'scienceworld':
        cfg.window = args.sw_window
        cfg.memory_batch = 4
        cfg.prompt_version = 'v2'
        cfg.action_mode = 'free_form'
        cfg.recovery_retries = 2
        cfg.actor = GenerationOptions(max_tokens=1024, temperature=args.sw_temperature, top_p=args.sw_top_p, thinking=False, seed=args.seed)
        cfg.summarizer = replace(cfg.actor, max_tokens=1536, temperature=0, top_p=1)
        if cfg.slot_encoder_backend == 'hf_truncated_vlm':
            raise ValueError('ScienceWorld uses the schema or text hash backend')
    if args.suite == 'memory_decision':
        cfg.action_mode = 'admissible_exact'
    if args.suite == 'alfworld':
        cfg.action_mode = args.alfworld_actions
        cfg.actor = replace(cfg.actor, max_tokens=128)
    if getattr(args, 'navigation', None) == 'stitched':
        if args.arm not in {'window', 'structured', 'slot_graph_only', 'slot_graph_continual',
                            'slot_schema_graph_only', 'slot_schema_graph_continual',
                            'slot_continual_once', 'slot_continual_replay_4', 'slot_schema_continual'}:
            raise ValueError('stitched navigation needs a cross-episode arm, structured, or window')
        cfg.stitch_threshold = getattr(args, 'stitch_threshold', 0.88)
        if cfg.memory_representation == 'slot':
            cfg.slot_scope = 'continual'
            cfg.slot_episode_replay_passes = cfg.slot_episode_replay_passes or 0
            if args.arm in {'slot_graph_only', 'slot_graph_continual', 'slot_schema_graph_only',
                            'slot_schema_graph_continual'}:
                cfg.slot_read_phase = False
                cfg.slot_updates = 0
        # The closure ablation holds the schema, writer and observation encoder fixed.
        if cfg.memory_representation in {'slot', 'landmark_summary'}:
            cfg.slot_encoder_backend = 'schema_only'
            cfg.slot_prompt_version = 'landmark_schema_v3'
    return cfg


def _smoke_reply(request):
    if request.purpose != 'slot_writer':
        if request.metadata['environment'] == 'scienceworld':
            return '{"action":"look around"}'
        if request.metadata['environment'] == 'memory_decision':
            return '{"action":"submit amber"}'
        if request.metadata['environment'] == 'alfworld':
            commands = request.messages[-1]['content'].partition('\nAvailable commands:\n')[2]
            return json.dumps({'action': commands.splitlines()[0] if commands else 'look'})
    return scripted_reply(request)


def _rate(rows):
    counted = [r['success'] for r in rows if r['success'] is not None]
    return {'n': len(rows), 'scored': len(counted), 'success_rate': mean(counted) if counted else None}


def report_rows(specs, groups, result):
    rows = []
    exposure = Counter()
    for spec, outcome in zip(specs, result['results'], strict=True):
        if spec.episode_id != outcome['episode_id']:
            raise ValueError('runtime returned a different episode order')
        stream = spec.memory_stream
        before = exposure[stream]
        exposure[stream] += 1
        binding = outcome.get('slot_binding', {})
        reason = outcome['end_reason']
        rows.append({'episode_id': spec.episode_id, 'group': groups[spec.episode_id], 'stream': stream,
                     'prior_stream_episodes': before, 'success': int(outcome['success']) if reason != 'infra_error' else None,
                     'end_reason': reason, 'error': outcome.get('error'), 'transitions': outcome.get('step', 0),
                     'inherited_optimizer_steps': binding.get('inherited_optimizer_steps', 0),
                     'replayed_edges': binding.get('cross_episode_replayed_edges', 0)})
    return rows


async def run(args):
    specs, groups = make_plan(args)
    if not specs:
        raise ValueError('the evaluated manifest is empty')
    cfg = config_for(args)
    if args.suite == 'scienceworld':
        cfg.environment_workers = min(cfg.environment_workers, len({spec.memory_stream for spec in specs}))
    transport = ScriptedTransport(_smoke_reply, delay_s=0.01) if args.scripted else None
    summary_source = None
    manifest = [{**asdict(spec), 'group': groups[spec.episode_id]} for spec in specs]
    source_path = getattr(args, 'summary_source', None)
    if source_path is not None:
        from .shared_summary import SummarySource
        summary_source = SummarySource(source_path, cfg, _sha(manifest), args.scripted)
    runtime = AgentRuntime(cfg, args.output, transport, summary_source=summary_source)
    write_json(args.output / 'benchmark_manifest.json', manifest)
    try:
        scheduled = specs
        if args.suite in {'minigrid', 'miniworld'} and args.navigation == 'return' and cfg.slot_scope == 'episode':
            scheduled = [replace(spec, memory_stream='') for spec in specs]
        result = await runtime.run(scheduled)
    finally:
        await runtime.close()
    rows = report_rows(specs, groups, result)
    stitched = getattr(args, 'navigation', None) == 'stitched'
    if stitched:
        for row, spec in zip(rows, specs, strict=True):
            role = spec.options['stitched_role']
            row.update(role='query' if role == 'query' else 'demo', trial_id=spec.memory_stream,
                       spl=None, path_ratio=None, cross_episode_stitch_used=None)
            if role == 'query' and row['success'] is not None:
                optimal = spec.options['optimal_action_steps']
                row['path_ratio'] = row['transitions'] / optimal
                row['spl'] = row['success'] * optimal / max(row['transitions'], optimal)
                events = args.output / 'episodes' / spec.episode_id / 'events.jsonl'
                audits = (json.loads(line) for line in events.read_text().splitlines())
                row['cross_episode_stitch_used'] = int(any(
                    event.get('kind') == 'memory_fetch'
                    and event.get('ranking', {}).get('cross_episode_stitch_used')
                    for event in audits
                ))
    scored_rows = [row for row in rows if not stitched or row['role'] == 'query']
    by_group, by_age = defaultdict(list), defaultdict(list)
    by_group_age = defaultdict(lambda: defaultdict(list))
    for row in scored_rows:
        by_group[row['group']].append(row)
        by_age[row['prior_stream_episodes']].append(row)
        by_group_age[row['group']][row['prior_stream_episodes']].append(row)
    summary = {'suite': args.suite, 'arm': args.arm, 'manifest_sha256': _sha(manifest),
               'actor_protocol_sha256': _sha({'actor': asdict(cfg.actor), 'action_mode': cfg.action_mode,
                                               'actor_mode': cfg.actor_mode, 'window': cfg.window,
                                               'summarizer': asdict(cfg.summarizer), 'memory_batch': cfg.memory_batch,
                                               'memory_bytes': cfg.memory_bytes, 'workers': cfg.environment_workers}),
               'model': args.model, 'checkpoint': args.checkpoint, 'scripted': args.scripted,
               'slot_encoder_backend': cfg.slot_encoder_backend, 'slot_encoder_layer': cfg.slot_encoder_layer,
               'slot_prompt_version': cfg.slot_prompt_version,
               'slot_schema_merge_threshold': cfg.slot_schema_merge_threshold,
               'slot_goal_fixed_across_episodes': cfg.slot_goal_fixed_across_episodes,
               'slot_merge_threshold': cfg.slot_merge_threshold, 'slot_scope': cfg.slot_scope,
               'slot_episode_replay_passes': cfg.slot_episode_replay_passes,
               'infra_errors': result['infra_errors'], 'success': _rate(scored_rows),
               'by_group': {str(k): _rate(v) for k, v in by_group.items()},
               'by_exposure': {str(k): _rate(v) for k, v in sorted(by_age.items())},
               'by_group_and_exposure': {k: {str(age): _rate(v) for age, v in sorted(ages.items())}
                                         for k, ages in by_group_age.items()},
               'end_reasons': dict(Counter(row['end_reason'] for row in rows)),
               'slot_binding': result.get('slot_binding')}
    if stitched:
        scored = [row for row in scored_rows if row['success'] is not None]
        demos = [row for row in rows if row['role'] == 'demo']
        summary.update(protocol='stitched_v1', stitch_threshold=cfg.stitch_threshold,
                       demonstrations=_rate(demos), mean_spl=mean(row['spl'] for row in scored) if scored else None,
                       median_path_ratio=median(row['path_ratio'] for row in scored) if scored else None,
                       cross_episode_stitch_rate=mean(row['cross_episode_stitch_used'] for row in scored)
                       if scored else None)
    server = result['inference']
    batch = server['microbatch_sizes']
    queue = sorted(server['queue_wait_ms'])
    summary['throughput'] = {
        'streams': result['scheduled_streams'], 'workers': result['environment_workers'],
        'peak_inflight_requests': server['peak_inflight'], 'request_counts_by_replica': server['requests_by_endpoint'],
        'requests': server['requests'], 'mean_client_batch': mean(batch) if batch else 0,
        'queue_wait_p50_ms': median(queue) if queue else None,
        'queue_wait_p95_ms': queue[int(0.95 * (len(queue) - 1))] if queue else None,
        'wall_seconds': result['actual_wall_seconds'], 'transitions_per_second': result['transitions_per_second'],
        'prompt_tokens': server['prompt_tokens'], 'completion_tokens': server['completion_tokens']}
    write_json(args.output / 'benchmark_summary.json', summary)
    with (args.output / 'episodes.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False))
    return int(bool(result['infra_errors']))


def compare(paths):
    runs = [json.loads((path / 'benchmark_summary.json').read_text()) for path in paths]
    keys = ('suite', 'manifest_sha256', 'actor_protocol_sha256', 'model', 'checkpoint')
    expected = tuple(runs[0][k] for k in keys)
    if any(tuple(run[k] for k in keys) != expected
           or run['scripted'] or run['infra_errors'] for run in runs):
        raise ValueError('comparison requires matching manifests/model and complete, non-scripted results')
    if len({run['arm'] for run in runs}) != len(runs):
        raise ValueError('each arm must have one result directory')
    outcomes = {}
    groups = defaultdict(list)
    for path, run in zip(paths, runs):
        with (path / 'episodes.csv').open(newline='') as handle:
            rows = [row for row in csv.DictReader(handle) if row.get('role') != 'demo']
            outcomes[run['arm']] = {row['episode_id']: int(row['success']) for row in rows}
            if run is runs[0]:
                for row in rows:
                    groups[row['group']].append(row['episode_id'])
    reference = next((arm for arm in ('structured', 'window') if arm in outcomes), runs[0]['arm'])
    results = []
    for arm, scores in outcomes.items():
        base = outcomes[reference]
        if scores.keys() != base.keys() or len(scores) != runs[0]['success']['n']:
            raise ValueError('population differs across run reports')
        results.append({'arm': arm, 'reference': reference, 'success_delta_pp': 100 * mean(
            scores[eid] - base[eid] for eid in scores),
            'delta_pp_by_group': {group: 100 * mean(scores[eid] - base[eid] for eid in ids)
                                  for group, ids in groups.items()},
            'arm_only_success': sum(scores[eid] > base[eid] for eid in scores),
            'reference_only_success': sum(scores[eid] < base[eid] for eid in scores)})
    from .eval_diagnostics import paired_diagnostics

    return {'runs': runs, 'paired_outcomes': results, 'diagnostics': paired_diagnostics(paths, runs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    rollout = sub.add_parser('run')
    rollout.add_argument('--suite', choices=SUITES, required=True)
    rollout.add_argument('--arm', choices=ARMS, required=True)
    rollout.add_argument('--output', type=Path, required=True)
    rollout.add_argument('--workers', type=int, default=16)
    rollout.add_argument('--streams', type=int, default=8)
    rollout.add_argument('--per-endpoint', type=int, default=16)
    rollout.add_argument('--batch-wait-ms', type=float, default=2.0)
    rollout.add_argument('--endpoint', action='append', help='OpenAI-compatible /v1 URL; repeat to use multiple replicas')
    rollout.add_argument('--model', default=MODEL)
    rollout.add_argument('--served-model', help='server alias for the pinned model')
    rollout.add_argument('--checkpoint', default=CHECKPOINT)
    rollout.add_argument('--seed', type=int, default=20261210)
    rollout.add_argument('--repetitions', type=int, default=12, help='delayed decision trials per stream and cue condition')
    rollout.add_argument('--navigation', choices=('seek', 'return', 'stitched'), default='return')
    rollout.add_argument('--summary-source', type=Path, help='reuse exact writer windows from a matched run')
    rollout.add_argument('--stitched-manifest', type=Path)
    rollout.add_argument('--stitch-threshold', type=float, default=0.88)
    rollout.add_argument('--nav-manifest', type=Path, default=DEFAULT_MANIFEST)
    rollout.add_argument('--sw-manifest', type=Path)
    rollout.add_argument('--sw-asset-dir', default='')
    rollout.add_argument('--sw-window', type=int, default=4)
    rollout.add_argument('--sw-temperature', type=float, default=0)
    rollout.add_argument('--sw-top-p', type=float, default=1)
    rollout.add_argument('--sw-cross-task-stream', action='store_true')
    rollout.add_argument('--sw-stream-shards', type=int, default=1,
                         help='split each task stream into this many serial shards to raise eval parallelism')
    rollout.add_argument('--slot-warm-start', type=Path,
                         help='serialized SlotBank state preloaded into every continual stream session')
    rollout.add_argument('--alfworld-config', type=Path)
    rollout.add_argument('--alfworld-manifest', type=Path)
    rollout.add_argument('--alfworld-eval', choices=('eval_in_distribution', 'eval_out_of_distribution'),
                         default='eval_out_of_distribution')
    rollout.add_argument('--alfworld-actions', choices=('free_form', 'admissible_exact'), default='free_form')
    rollout.add_argument('--limit', type=int)
    add_encoder_args(rollout)
    rollout.add_argument('--scripted', action='store_true')
    stitched = sub.add_parser('prepare-stitched')
    stitched.add_argument('--output', type=Path, required=True)
    stitched.add_argument('--layout-seed', type=int, default=20261119)
    stitched.add_argument('--order-seed', type=int, default=20261211)
    stitched.add_argument('--trials-per-domain', type=int, default=60)
    probe = sub.add_parser('color-probe')
    probe.add_argument('--output', type=Path, required=True)
    probe.add_argument('--seeds', type=int, nargs='+', default=[11, 23, 37])
    probe.add_argument('--episodes', type=int, default=32)
    probe.add_argument('--replay-passes', type=int, nargs='+', default=[0, 4])
    prep = sub.add_parser('prepare-scienceworld')
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--split', choices=('train', 'dev', 'test'), default='dev')
    prep.add_argument('--tasks', nargs='+', default=SW_TASKS)
    prep.add_argument('--variations-per-task', type=int, default=16)
    prep.add_argument('--step-limit', type=int, default=100)
    prep.add_argument('--sw-asset-dir', default='')
    comparison = sub.add_parser('compare')
    comparison.add_argument('--runs', type=Path, nargs='+', required=True)
    comparison.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare-stitched':
        from .stitched_navigation import build_stitched_manifest

        write_json(args.output, build_stitched_manifest(args.layout_seed, args.order_seed, args.trials_per_domain))
    elif args.command == 'compare':
        from .eval_diagnostics import write_tables

        report = compare(args.runs)
        write_json(args.output, report)
        write_tables(args.output, report['diagnostics'])
    elif args.command == 'prepare-scienceworld':
        prepare_scienceworld(args)
    elif args.command == 'color-probe':
        from .color_animal_probe import run_probe
        if args.episodes < 1 or min(args.replay_passes) < 0:
            parser.error('episodes must be positive and replay passes nonnegative')
        write_json(args.output, [{'seed': seed, 'extra_passes': passes, 'extra_source': source,
                                 'checkpoints': run_probe(seed, args.episodes, passes, repeat_fresh=source == 'fresh')}
                                for seed in args.seeds for passes in args.replay_passes
                                for source in (('past', 'fresh') if passes else ('none',))])
    else:
        if min(args.streams, args.workers, args.per_endpoint, args.repetitions) < 1 or (args.limit is not None and args.limit < 1):
            parser.error('stream, worker, endpoint, repetition and episode limits must be positive')
        if args.model != MODEL and args.checkpoint == CHECKPOINT:
            parser.error('supply the checkpoint identifier when changing the served model')
        args.endpoint = args.endpoint or ['http://127.0.0.1:8000/v1']
        return asyncio.run(run(args))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
