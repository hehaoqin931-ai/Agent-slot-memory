"""Matched 9B navigation suites for episode-isolated and continual Slot Memory."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import random

from .artifacts import write_json
from .config import Endpoint, Episode, GenerationOptions, RuntimeConfig
from .inference import ScriptedTransport
from .runtime import AgentRuntime


MODEL = 'qwen3p5-vl-multimodal-geometry_xml_sft_9b'
CHECKPOINT = 'ea2bd8b1e741402c9c5c4f39f367c385'
DEFAULT_MANIFEST = Path(__file__).with_name('navigation_slot_9b_manifest.json')
REPLAY_PASSES = (2, 4, 6, 8, 10, 16, 32)
SCHEMA_ARMS = ("slot_schema_episode", "slot_schema_continual",
               "slot_schema_graph_only", "slot_schema_graph_continual")
FROZEN_CONTINUAL_ARMS = ("slot_schema_continual_frozen", "slot_schema_continual_frozen_warm",
                         "slot_schema_continual_frozen_heldout", "slot_schema_continual_frozen_heldout_warm")
ARMS = (*SCHEMA_ARMS, 'structured', 'slot_episode', 'slot_graph_only', 'slot_graph_continual', 'slot_continual_once',
        *(f'slot_continual_replay_{n}' for n in REPLAY_PASSES),
        'slot_schema_continual_replay_512', *FROZEN_CONTINUAL_ARMS)
T26_ARMS = ("slot_pixel_hash", "slot_vlm_aligned", "slot_vlm_landmark_episode")


def add_encoder_args(parser):
    parser.add_argument("--slot-encoder-backend", choices=("schema_only", "hash_fallback", "hf_truncated_vlm"))
    parser.add_argument("--slot-encoder-model-path")
    parser.add_argument("--slot-prompt-version", choices=("landmark_v2", "landmark_schema_v3"))
    parser.add_argument("--slot-schema-merge-threshold", type=float)
    parser.add_argument("--slot-goal-fixed-across-episodes", action="store_true")
    parser.add_argument("--slot-encoder-layer", type=int, default=12)
    parser.add_argument("--slot-encoder-device", default="cuda:0")
    parser.add_argument("--slot-merge-threshold", type=float)
    parser.add_argument("--slot-continual-replay-passes", type=int,
                        help="override replay passes for eligible continual slot arms")


def configure_encoder(cfg, args):
    arm = args.arm
    aligned_arm = arm in T26_ARMS[1:]
    backend = args.slot_encoder_backend
    path = args.slot_encoder_model_path
    if arm == T26_ARMS[0] or (aligned_arm and getattr(args, "scripted", False)):
        backend = "hash_fallback"
    elif aligned_arm or (backend is None and path and arm.startswith("slot_") and arm not in SCHEMA_ARMS):
        backend = "hf_truncated_vlm"
    if arm in SCHEMA_ARMS and backend not in {None, "schema_only"}:
        raise ValueError("schema experiment arms require schema_only")
    cfg.slot_encoder_backend = backend or cfg.slot_encoder_backend
    if args.slot_prompt_version is not None:
        cfg.slot_prompt_version = args.slot_prompt_version
    if args.slot_schema_merge_threshold is not None:
        cfg.slot_schema_merge_threshold = args.slot_schema_merge_threshold
    cfg.slot_goal_fixed_across_episodes = args.slot_goal_fixed_across_episodes
    cfg.slot_encoder_model_path = path
    cfg.slot_encoder_layer = args.slot_encoder_layer
    cfg.slot_encoder_device = args.slot_encoder_device
    if args.slot_merge_threshold is not None and arm != T26_ARMS[0]:
        cfg.slot_merge_threshold = args.slot_merge_threshold
    replay = args.slot_continual_replay_passes
    if replay is not None:
        if not arm.startswith("slot_") or arm in {"slot_episode", "slot_graph_only", "slot_schema_episode", "slot_schema_graph_only"} or replay < 0:
            raise ValueError("continual replay override requires an eligible slot arm and nonnegative passes")
        cfg.slot_scope = "continual"
        cfg.slot_episode_replay_passes = replay
        cfg.slot_replay_samples = 64 if replay else 0
    if arm in T26_ARMS:
        cfg.slot_read_phase = arm != T26_ARMS[1] and replay is not None and replay > 0
        cfg.slot_updates = int(cfg.slot_read_phase)
    if arm == T26_ARMS[1]:
        cfg.slot_landmark_weight = 0
        cfg.slot_macro_max_hops = 0

DOMAINS = ('minigrid', 'miniworld')


def scripted_reply(request):
    if request.purpose == 'slot_writer':
        return '{"entities":[],"facts":[],"uncertainties":[],"attention":[]}'
    return '{"action":"FORWARD"}'


def _geometry(domain, layout_seed):
    if domain == 'minigrid':
        from vlm_minigrid.environment import make_env, map_hash
        from .minigrid import floor_graph
        env = make_env(layout_seed, 'MiniGrid-FourRooms-v0')
        try:
            return floor_graph(env), map_hash(env), {'layout_seed': layout_seed}
        finally:
            env.close()
    from vlm_miniworld_lora_ppo.junction_env import junction_config
    from vlm_miniworld_lora_ppo.maze import MazeGeometry

    cfg = junction_config(layout_seed=layout_seed)
    cfg.validate()
    geometry = MazeGeometry(cfg)
    return geometry.adjacency, geometry.layout_sha256, asdict(cfg)


def _distances(graph, start):
    distance = {start: 0}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for adjacent in graph[cell]:
            if adjacent not in distance:
                distance[adjacent] = distance[cell] + 1
                queue.append(adjacent)
    return distance


def _sha(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_manifest(layout_seed=20261119, order_seed=20261209):
    manifest = {'schema_version': 1, 'layout_seed': layout_seed, 'order_seed': order_seed,
                'episodes_per_domain': 100, 'minimum_distance_exclusive': 8, 'domains': {}}
    for domain in DOMAINS:
        graph, layout_hash, env_cfg = _geometry(domain, layout_seed)
        pairs = []
        for start in sorted(graph):
            for goal, distance in sorted(_distances(graph, start).items()):
                # A detour rules out direct geometric line of sight in the room grid.
                manhattan = sum(abs(a - b) for a, b in zip(start, goal))
                if distance > 8 and (domain == 'minigrid' or distance > manhattan):
                    pairs.append((distance, start, goal))
        rng = random.Random(order_seed)
        chosen = sorted(rng.sample(pairs, 100))
        # Give each block of 20 a similar distance distribution, then randomize inside each block.
        blocks = [chosen[i::5] for i in range(5)]
        episodes = []
        for block in blocks:
            rng.shuffle(block)
            for distance, start, goal in block:
                index = len(episodes)
                heading = index % 4
                episodes.append({'episode_id': f'{domain}-{index + 1:03d}', 'start': list(start),
                                 'goal': list(goal), 'distance': distance, 'seed': order_seed + index,
                                 'heading': heading if domain == 'minigrid' else heading * math.pi / 2})
        manifest['domains'][domain] = {'layout_sha256': layout_hash, 'env_config': env_cfg,
                                        'max_steps': 384, 'episodes': episodes}
    return {**manifest, 'manifest_sha256': _sha(manifest)}


def load_manifest(path, domains=DOMAINS):
    manifest = json.loads(Path(path).read_text())
    digest = manifest.pop('manifest_sha256')
    if (_sha(manifest) != digest or manifest['schema_version'] != 1
            or manifest['episodes_per_domain'] != 100 or manifest['minimum_distance_exclusive'] != 8):
        raise ValueError('invalid navigation manifest digest or version')
    for domain in domains:
        spec = manifest['domains'][domain]
        graph, layout, cfg = _geometry(domain, manifest['layout_seed'])
        episodes = spec['episodes']
        if (layout != spec['layout_sha256'] or cfg != spec['env_config'] or len(episodes) != 100
                or len({(tuple(e['start']), tuple(e['goal'])) for e in episodes}) != 100
                or len({e['episode_id'] for e in episodes}) != 100):
            raise ValueError(f'{domain}: invalid fixed layout or episode set')
        for ep in episodes:
            distance = _distances(graph, tuple(ep['start'])).get(tuple(ep['goal']), 0)
            if distance <= 8 or distance != ep['distance']:
                raise ValueError(f"{ep['episode_id']}: invalid shortest path length")
    return {**manifest, 'manifest_sha256': digest}


def episodes_for(manifest, domain, limit=None):
    spec = manifest['domains'][domain]
    goal = 'Reach the green goal tile.' if domain == 'minigrid' else 'Find and reach the red cube.'
    task = f'{goal} The goal location can change between episodes.'
    return [Episode(row['episode_id'], domain, task=task, seed=row['seed'], max_steps=spec['max_steps'],
                    options={'env_config': spec['env_config'], 'layout_sha256': spec['layout_sha256'],
                             'start': row['start'], 'goal': row['goal'], 'heading': row['heading']})
            for row in spec['episodes'][:limit]]


def arm_config(arm, base_url):
    if arm not in (*ARMS, *T26_ARMS):
        raise ValueError(f'unknown arm {arm}')
    frozen = arm in FROZEN_CONTINUAL_ARMS
    continual = (arm.startswith('slot_continual') or arm.endswith('_continual')
                 or '_continual_' in arm or frozen)
    replay = int(arm.rsplit('_', 1)[-1]) if '_replay_' in arm else 16 if arm == 'slot_schema_continual' else 0
    graph_only = arm in {'slot_graph_only', 'slot_graph_continual', 'slot_schema_graph_only',
                         'slot_schema_graph_continual', *T26_ARMS}
    schema = arm in SCHEMA_ARMS or arm == 'structured' or '_schema_' in arm
    return RuntimeConfig(
        endpoints=[Endpoint('qwen9b', base_url, MODEL, policy_version=CHECKPOINT)],
        actor=GenerationOptions(max_tokens=64, temperature=0, seed=20261209),
        summarizer=GenerationOptions(max_tokens=1536, temperature=0, seed=20261209),
        actor_mode='json_line', environment_workers=1, window=4, memory_batch=4,
        slot_encoder_backend='schema_only' if schema else 'hash_fallback',
        slot_prompt_version='landmark_schema_v3' if schema else 'landmark_v2',
        memory_representation='landmark_summary' if arm == 'structured' else 'slot',
        slot_scope='continual' if continual else 'episode',
        slot_read_phase=not graph_only, slot_updates=int(not graph_only and not frozen),
        slot_replay_capacity=2048, slot_replay_samples=64 if replay else 0,
        slot_episode_replay_passes=(0 if frozen else replay) if continual else None,
    )


def score_results(spec, results):
    rows = []
    if len(results) > len(spec['episodes']):
        raise ValueError('more results than manifest episodes')
    for i, record in enumerate(results):
        ep = spec['episodes'][i]
        if record['episode_id'] != ep['episode_id']:
            raise ValueError('results do not match the manifest order')
        binding = record.get('slot_binding', {})
        completed = record['end_reason'] != 'infra_error'
        rows.append({'episode': i + 1, 'episode_id': ep['episode_id'], 'distance': ep['distance'],
                     'success': int(record['success']) if completed else None, 'end_reason': record['end_reason'],
                     'steps': record.get('step', 0),
                     'inherited_optimizer_steps': binding.get('inherited_optimizer_steps', 0),
                     'optimizer_steps': binding.get('optimizer_steps', 0),
                     'fresh_optimizer_steps': binding.get('fresh_optimizer_steps', 0),
                     'replay_passes': binding.get('replay_passes', 0),
                     'cross_episode_replayed_edges': binding.get('cross_episode_replayed_edges', 0)})

    def rate(items):
        if not items or any(row['success'] is None for row in items):
            return None
        return sum(row['success'] for row in items) / len(items)

    for i, row in enumerate(rows):
        row['cumulative_success_rate'] = rate(rows[:i + 1])
        row['trailing_20_success_rate'] = rate(rows[max(0, i - 19):i + 1]) if i >= 19 else None
    blocks = [{'first': i + 1, 'last': i + len(block), 'success_rate': rate(block),
               'mean_distance': sum(row['distance'] for row in block) / len(block)}
              for i in range(0, len(rows), 20) for block in [rows[i:i + 20]]]
    return {'episodes': len(rows), 'infra_errors': sum(row['success'] is None for row in rows),
            'successes': sum(row['success'] or 0 for row in rows), 'success_rate': rate(rows),
            'blocks_of_20': blocks, 'last_20_success_rate': rate(rows[-20:]) if len(rows) >= 20 else None}, rows


async def run_arm(manifest, domain, arm, output, base_url, scripted=False, limit=None, encoder_args=None):
    cfg = arm_config(arm, base_url)
    if encoder_args is not None:
        configure_encoder(cfg, encoder_args)
    specs = episodes_for(manifest, domain, limit)
    if scripted:
        specs = [replace(spec, max_steps=min(8, spec.max_steps)) for spec in specs]
    runtime = AgentRuntime(cfg, output, ScriptedTransport(scripted_reply) if scripted else None)
    try:
        result = await runtime.run(specs)
    finally:
        await runtime.close()
    metrics, rows = score_results(manifest['domains'][domain], result['results'])
    report = {'environment': domain, 'arm': arm, 'model': MODEL, 'checkpoint': CHECKPOINT,
              'manifest_sha256': manifest['manifest_sha256'], 'scripted': scripted,
              'slot_binding': result.get('slot_binding'), **metrics}
    write_json(Path(output) / 'experiment_result.json', report)
    with (Path(output) / 'learning_curve.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


def collect_reports(root, manifest):
    reports = []
    for domain in DOMAINS:
        for arm in (*ARMS, *T26_ARMS):
            path = root / domain / arm / 'experiment_result.json'
            row = json.loads(path.read_text())
            expected = (domain, arm, MODEL, CHECKPOINT, manifest['manifest_sha256'], False, 100, 0)
            actual = tuple(row[key] for key in ('environment', 'arm', 'model', 'checkpoint', 'manifest_sha256',
                                               'scripted', 'episodes', 'infra_errors'))
            if actual != expected:
                raise ValueError(f'{path}: incomplete or mismatched experimental result')
            reports.append(row)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('run')
    run.add_argument('--environment', choices=DOMAINS, required=True)
    run.add_argument('--arm', choices=(*ARMS, *T26_ARMS), required=True)
    run.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    run.add_argument('--output-root', type=Path, required=True)
    run.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    add_encoder_args(run)
    run.add_argument('--scripted', action='store_true')
    run.add_argument('--limit', type=int, help='smoke only, requires --scripted')
    aggregate = sub.add_parser('aggregate')
    aggregate.add_argument('--output-root', type=Path, required=True)
    aggregate.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    if args.command == 'prepare':
        write_json(args.output, build_manifest())
    elif args.command == 'aggregate':
        manifest = load_manifest(args.manifest, domains=())
        write_json(args.output_root / 'comparison.json', collect_reports(args.output_root, manifest))
    else:
        if args.limit is not None and (not args.scripted or not 1 <= args.limit <= 100):
            parser.error('--limit requires --scripted and must be between 1 and 100')
        manifest = load_manifest(args.manifest, domains=(args.environment,))
        output = args.output_root / args.environment / args.arm
        report = asyncio.run(run_arm(manifest, args.environment, args.arm, output, args.base_url,
                                     scripted=args.scripted, limit=args.limit, encoder_args=args))
        print(json.dumps(report))
        return int(bool(report['infra_errors']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
