import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import time

from . import p0, runtime


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('Must be a positive integer')
    return number


def nonnegative_integer(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('Must be a nonnegative integer')
    return number


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def verify_episodes(local, counters, requested, cap):
    rows = [json.loads(line) for line in (local / 'episodes.jsonl').read_text().splitlines()]
    if (counters['episodes'] != requested or len(rows) != requested or
            sorted(row['seed'] for row in rows) != list(range(requested)) or
            sorted(row['episode'] for row in rows) != list(range(requested))):
        raise RuntimeError('Runtime did not retain every requested episode exactly once')
    if (any(not 1 <= row['steps'] <= cap for row in rows) or
            sum(row['steps'] for row in rows) != counters['steps'] or
            sum(row['success'] for row in rows) != counters['success']):
        raise RuntimeError('Episode summaries disagree with runtime counters')


def publish(local, output):
    archive = local.parent / 'trace.tar'
    with tarfile.open(archive, 'w') as stream:
        stream.add(local, arcname='trace')
    manifest = {'archive': archive.name, 'bytes': archive.stat().st_size,
                'sha256': sha(archive), 'complete': True}
    for name in ('run_config.json', 'meta.json', 'episodes.jsonl'):
        shutil.copyfile(local / name, output / name)
    shutil.copyfile(archive, output / archive.name)
    shutil.copyfile(local / 'summary.json', output / 'summary.json')
    write_json(output / 'artifacts.json', manifest)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engine', choices=('vllm', 'mock'), default='vllm')
    parser.add_argument('--parallel-envs', type=positive_integer, default=32)
    parser.add_argument('--env-workers', type=positive_integer, default=8)
    parser.add_argument('--episodes', type=positive_integer, default=500)
    parser.add_argument('--cap', type=positive_integer, default=256)
    parser.add_argument('--max-tokens', type=positive_integer, default=128)
    parser.add_argument('--model-size', choices=('0.8B', '4B', '8B'), default='0.8B')
    parser.add_argument('--reflection-off', action='store_true')
    parser.add_argument('--reflection-max-tokens', type=positive_integer, default=96)
    parser.add_argument('--reflection-interval', type=positive_integer, default=30)
    parser.add_argument('--reflection-stall-steps', type=positive_integer, default=3)
    parser.add_argument('--reflection-collision-cooldown', type=positive_integer, default=10)
    parser.add_argument('--max-reflections-per-episode', type=nonnegative_integer, default=16)
    args = parser.parse_args(argv)
    if args.engine == 'vllm' and args.model is None:
        parser.error('--model is required for vllm')
    model = args.model.resolve(strict=True) if args.model is not None else None
    if args.engine == 'vllm':
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Exactly one visible CUDA GPU is required')
        model_type = json.loads((model / 'config.json').read_text()).get('model_type')
        if model_type not in ('qwen3_5', 'qwen3_vl'):
            raise ValueError('Mounted model must be native multimodal Qwen3.5 or Qwen3-VL')
    output = args.output.resolve()
    persistent = os.environ.get('PRIMUS_SAVE_CHECKPOINT_DIR')
    if persistent and not output.is_relative_to(Path(persistent).resolve()):
        parser.error('Outputs must remain inside the current job persistent directory')
    output.mkdir(parents=True, exist_ok=False)
    workspace = Path(tempfile.mkdtemp(prefix='vlm_minigrid_reflection_', dir='/tmp'))
    local = workspace / 'trace'
    local.mkdir()
    from .prepare_primus import SOURCE_FILES
    repository = Path(__file__).resolve().parent.parent
    try:
        config = {
            'model': str(model) if model is not None else None,
            'model_size': args.model_size,
            'model_id': os.environ.get('MINIGRID_MODEL_ID'),
            'model_type': json.loads((model / 'config.json').read_text()).get('model_type')
                          if model is not None else None,
            'model_version_uuid': os.environ.get('MINIGRID_MODEL_VERSION') if args.engine == 'vllm' else None,
            'engine': args.engine, 'enable_thinking': False, 'weights_updated': False,
            'environment': 'MiniGrid-DoorKey-8x8-v0',
            'observation': '224x224 RGB plus current visibility-masked local text and explicit inventory sensor',
            'images_per_request': 1,
            'history': 'last five executed action->environment outcome pairs; no self-reported state feedback',
            'actions': p0.ACTION_NAMES,
            'action_ids': p0.ACTION_IDS,
            'action_selection': 'structured choice over current local precondition-valid actions',
            'invalid_output_policy': 'record rejection and execute internal no-op; no directional fallback',
            'external_map': False, 'teacher_demos': False, 'self_marker': False,
            'prompt_version': 'p0-local-feedback-independent-reflection-v1',
            'reasoning_mode': 'separate triggered reflection request followed by a separate structured action request; native thinking remains off',
            'reflection': {
                'enabled': not args.reflection_off,
                'schema': {'check': 'grounded observation/outcome',
                           'subgoal': ['get_key', 'unlock_door', 'reach_goal', 'explore'],
                           'next': 'one immediate intention'},
                'max_output_tokens': args.reflection_max_tokens,
                'stall_steps': args.reflection_stall_steps,
                'periodic_interval': args.reflection_interval,
                'collision_cooldown': args.reflection_collision_cooldown,
                'max_calls_per_episode': args.max_reflections_per_episode,
                'trigger_privilege': 'exact movement is not supplied to the model; trigger uses only executed-action environment outcome',
            },
            'seed_scheme': '0..episodes-1; no replacement or outcome filtering',
            'episodes': args.episodes, 'cap': args.cap,
            'parallel_envs': args.parallel_envs,
            'env_workers': min(args.env_workers, args.parallel_envs),
            'max_tokens': args.max_tokens,
            'engine_config': {
                'max_num_seqs': 256, 'max_model_len': 8192,
                'gpu_memory_utilization': 0.9, 'enable_prefix_caching': True,
                'dtype': 'bfloat16', 'temperature': 0,
            } if args.engine == 'vllm' else None,
            'storage': 'container-local JSONL and PNG; local tar then sequential persistent copy',
            'map_probes': False, 'return_branches': False,
            'base_code_commit': os.environ.get('MINIGRID_BASE_COMMIT'),
            'source_code_commit': os.environ.get('MINIGRID_SOURCE_COMMIT'),
            'source_sha256': {name: sha(repository / name) for name in SOURCE_FILES},
            'scientific_scope': 'frozen sensor-assisted behavior; local symbolic caption and action mask, not pure RGB or hidden-state evidence',
            'evaluation_mode': 'all episode outcomes retained; parsing and capability never gate sampling',
        }
        write_json(local / 'run_config.json', config)
        started = time.monotonic()
        counters = asyncio.run(runtime.run(
            n_envs=args.parallel_envs, n_workers=min(args.env_workers, args.parallel_envs),
            engine_kind=args.engine, model_path=str(model) if model is not None else None,
            cap=args.cap, target_episodes=args.episodes, enable_thinking=False,
            max_tokens=args.max_tokens, out=str(local), save_images=True,
            reflection_enabled=not args.reflection_off,
            reflection_max_tokens=args.reflection_max_tokens,
            reflection_interval=args.reflection_interval,
            reflection_stall_steps=args.reflection_stall_steps,
            reflection_collision_cooldown=args.reflection_collision_cooldown,
            max_reflections_per_episode=args.max_reflections_per_episode,
        ))
        elapsed = time.monotonic() - started
        verify_episodes(local, counters, args.episodes, args.cap)
        summary = {
            'status': 'complete', 'engine': args.engine,
            'enable_thinking': False, 'weights_updated': False, **counters,
            'success_rate': counters['success'] / counters['episodes'],
            'strict_parse_rate': counters['valid'] / counters['steps'],
            'action_valid_rate': counters['action_valid'] / counters['steps'],
            'rejected_action_rate': counters['rejected'] / counters['steps'],
            'forward_success_rate': (counters['forward_success'] / counters['forward_attempts']
                                     if counters['forward_attempts'] else None),
            'pickup_success_rate': (counters['pickup_success'] / counters['pickup_attempts']
                                    if counters['pickup_attempts'] else None),
            'runtime_seconds_including_engine_init': elapsed,
            'agent_steps_per_second_including_engine_init': counters['steps'] / elapsed,
            'output': str(output),
        }
        write_json(local / 'summary.json', summary)
        publish(local, output)
    except Exception as exc:
        failure = {'status': 'engineering_failure', 'error': type(exc).__name__,
                   'message': str(exc), 'local_trace': str(local), 'weights_updated': False}
        for path, record in (
                (output / 'artifacts.json', {'complete': False, 'local_trace': str(local)}),
                (output / 'failure.json', failure), (local / 'failure.json', failure)):
            try:
                write_json(path, record)
            except OSError:
                pass
        print(json.dumps(failure), flush=True)
        raise
    shutil.rmtree(workspace)
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == '__main__':
    main()
