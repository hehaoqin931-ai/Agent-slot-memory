"""Main experiment entry point: supports CLI overrides of base.yaml."""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import queue as queue_mod
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

from ..agent.orchestrator import AgentOrchestrator
from ..core.config import deep_merge, load_config, package_config_dir
from ..core.groups import GROUPS_BY_NAME
from ..env.crafter_wrapper import CrafterEnvWrapper
from ..env.fake_adapter import fake_adapter_factory
from ..eval.metrics import summarize_experiment, write_json
from ..eval.report import write_report
from ..memory.embedder import Embedder
from ..memory.factory import create_memory_backend
from ..vlm.client import MockVLMClient, OpenAICompatibleClient
from ..vlm.policy import VLMPolicy


def build_client(config: Dict[str, Any], mock: bool = False):
    if mock:
        return MockVLMClient(model=str((config.get('vlm') or {}).get('model', 'mock-vlm')))
    vlm = config.get('vlm') or {}
    return OpenAICompatibleClient(
        model=str(vlm.get('model', 'gpt-4o')),
        base_url=str(vlm.get('base_url', '') or ''),
        api_key=str(vlm.get('api_key', '') or 'EMPTY'),
        timeout_s=float(vlm.get('timeout_s', 120) or 120),
        default_temperature=float(vlm.get('temperature', 0.2)),
        default_max_tokens=int(vlm.get('max_tokens', 400)),
        enable_thinking=vlm.get('enable_thinking'),
    )


def build_embedder(config: Dict[str, Any]) -> Embedder:
    memory = config.get('memory') or {}
    return Embedder(
        model_name=str(memory.get('embedder_model', 'all-MiniLM-L6-v2')),
        backend=str(memory.get('embedder_backend', 'auto')),
    )


def build_orchestrator(
    config: Dict[str, Any],
    output_dir: Path,
    mock: bool = False,
    fake_env: bool = False,
    env=None,
) -> AgentOrchestrator:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment = config.get('experiment') or {}
    env_config = config.get('env') or {}
    client = build_client(config, mock=mock)
    embedder = build_embedder(config)
    memory = create_memory_backend(config.get('memory') or {}, client, embedder)
    if env is None:
        env = CrafterEnvWrapper(
            max_steps=int(experiment.get('max_steps_per_episode', 200) or 200),
            image_size=int(env_config.get('image_size', 256) or 256),
            include_hud_summary=bool(env_config.get('include_hud_summary', True)),
            trajectory_dir=output_dir / 'trajectories',
            adapter_factory=fake_adapter_factory if fake_env else None,
        )
    policy = VLMPolicy(client, config.get('vlm') or {})
    return AgentOrchestrator(
        env=env, policy=policy, memory=memory, config=config, output_dir=output_dir,
    )


def _load_resume_rows(rows_path: Path) -> list:
    if not rows_path.exists():
        return []
    rows = []
    for line in rows_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    rows.sort(key=lambda row: int(row.get('episode_id', -1)))
    episode_ids = [int(row.get('episode_id', -1)) for row in rows]
    if episode_ids != list(range(len(rows))):
        raise ValueError(f'non-contiguous resume rows in {rows_path}: {episode_ids[:10]}')
    return rows


def _run_episode_shard_worker(
    config: Dict[str, Any],
    shard_dir: str,
    seeds_subset: list,
    global_ids: list,
    total_episodes: int,
    mock: bool,
    fake_env: bool,
    run_name: str,
    progress: bool,
    result_queue,
) -> None:
    try:
        shard_path = Path(shard_dir)
        shard_path.mkdir(parents=True, exist_ok=True)
        rows_path = shard_path / 'episode_results.jsonl'
        if rows_path.exists():
            rows_path.unlink()
        orchestrator = build_orchestrator(config, shard_path, mock=mock, fake_env=fake_env)

        def _on_episode(index: int, row: Dict[str, Any]) -> None:
            global_index = int(global_ids[index])
            row = dict(row)
            row['episode_id'] = global_index
            with open(rows_path, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
            if progress:
                print(
                    f'[episode] {run_name} ep={global_index + 1}/{total_episodes} '
                    f'seed={row.get("seed")} steps={row.get("steps")} '
                    f'unlocked={row.get("achievements_unlocked")} '
                    f'wall={float(row.get("wall_sec") or 0.0):.1f}s',
                    flush=True,
                )
            result_queue.put(('row', row))

        try:
            orchestrator.run(
                seeds_subset,
                len(seeds_subset),
                on_episode=_on_episode,
            )
        finally:
            orchestrator.close()
        result_queue.put(('done', None))
    except BaseException:
        result_queue.put(('error', traceback.format_exc()))
        raise


def _run_parallel_episodes(
    config: Dict[str, Any],
    output_dir: Path,
    seeds_list: list,
    episode_count: int,
    workers: int,
    mock: bool,
    fake_env: bool,
    run_name: str,
    progress: bool,
    rows_path: Path,
) -> Dict[str, Any]:
    if rows_path.exists():
        rows_path.unlink()
    worker_count = max(1, min(int(workers), int(episode_count)))
    ctx = mp.get_context('spawn')
    result_queue = ctx.Queue()
    shards = []
    for shard_index in range(worker_count):
        start = shard_index * episode_count // worker_count
        end = (shard_index + 1) * episode_count // worker_count
        global_ids = list(range(start, end))
        seeds_subset = [seeds_list[index % len(seeds_list)] for index in global_ids]
        shard_dir = output_dir / '_shards' / f'shard_{shard_index}'
        process = ctx.Process(
            target=_run_episode_shard_worker,
            args=(
                config, str(shard_dir), seeds_subset, global_ids, episode_count,
                mock, fake_env, run_name, progress, result_queue,
            ),
        )
        process.start()
        shards.append(process)
    rows_by_id: Dict[int, Dict[str, Any]] = {}
    errors = []
    done = 0
    while done < worker_count:
        try:
            kind, payload = result_queue.get(timeout=5)
        except queue_mod.Empty:
            for process in shards:
                if process.exitcode not in (None, 0) and not errors:
                    errors.append(f'worker exited with code {process.exitcode}')
            if errors:
                break
            continue
        if kind == 'row':
            row = payload
            rows_by_id[int(row['episode_id'])] = row
            with open(rows_path, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        elif kind == 'done':
            done += 1
        elif kind == 'error':
            errors.append(str(payload))
            break
    for process in shards:
        process.join(timeout=30)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
    if errors:
        raise RuntimeError('parallel episode workers failed:\n' + '\n'.join(errors))
    missing = [index for index in range(episode_count) if index not in rows_by_id]
    if missing:
        raise RuntimeError(f'missing episode rows after parallel run: {missing[:10]}')
    rows = [rows_by_id[index] for index in range(episode_count)]
    with open(rows_path, 'w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    return summarize_experiment(rows, config)


def run_config(
    config: Dict[str, Any],
    output_dir: Path,
    mock: bool = False,
    fake_env: bool = False,
    seeds: Optional[list] = None,
    num_episodes: Optional[int] = None,
    env=None,
    run_name: Optional[str] = None,
    resume: bool = False,
    progress: bool = True,
    episode_workers: int = 1,
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment = config.get('experiment') or {}
    seeds_list = seeds if seeds is not None else (experiment.get('seeds') or [42])
    episode_count = num_episodes if num_episodes is not None else int(
        experiment.get('num_episodes', 1) or 1
    )
    rows_path = output_dir / 'episode_results.jsonl'
    episode_workers = max(1, int(episode_workers or 1))
    if episode_workers > 1:
        if env is not None:
            raise ValueError('episode_workers > 1 is not supported with an injected env')
        initial_rows = []
        if rows_path.exists():
            rows_path.unlink()
    else:
        initial_rows = _load_resume_rows(rows_path) if resume else []
        if not resume and rows_path.exists():
            rows_path.unlink()
    start_episode = len(initial_rows)
    name = run_name or str(experiment.get('name', 'experiment'))
    if progress:
        backend = ((config.get('memory') or {}).get('backend'))
        print(
            f'[run] name={name} backend={backend} episodes={episode_count} '
            f'start_episode={start_episode} seeds={seeds_list[:3]}'
            f'{"..." if len(seeds_list) > 3 else ""} max_steps={experiment.get("max_steps_per_episode")} '
            f'episode_workers={episode_workers}',
            flush=True,
        )

    if episode_workers > 1 and episode_count > 1:
        report = _run_parallel_episodes(
            config, output_dir, seeds_list, episode_count, episode_workers,
            mock, fake_env, name, progress, rows_path,
        )
        report['output_dir'] = str(output_dir)
        write_json(output_dir / 'results.json', report)
        write_report({name: report}, output_dir)
        return report

    def _on_episode(index: int, row: Dict[str, Any]) -> None:
        with open(rows_path, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        if progress:
            print(
                f'[episode] {name} ep={index + 1}/{episode_count} seed={row.get("seed")} '
                f'steps={row.get("steps")} unlocked={row.get("achievements_unlocked")} '
                f'score={float(row.get("crafter_score") or 0.0):.4f} '
                f'invalid={row.get("invalid_actions")} parse_errors={row.get("parse_errors")} '
                f'wall={float(row.get("wall_sec") or 0.0):.1f}s',
                flush=True,
            )

    orchestrator = build_orchestrator(config, output_dir, mock=mock, fake_env=fake_env, env=env)
    try:
        report = orchestrator.run(
            seeds_list,
            episode_count,
            initial_rows=initial_rows,
            start_episode=start_episode,
            resume_memory=bool(resume and start_episode > 0),
            on_episode=_on_episode,
        )
    finally:
        orchestrator.close()
    report['output_dir'] = str(output_dir)
    write_json(output_dir / 'results.json', report)
    write_report({name: report}, output_dir)
    return report


def _summary_without_rows(report: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in report.items() if k not in ('rows', 'config')}


def _label_from_config(config: Dict[str, Any], args) -> str:
    memory = config.get('memory') or {}
    label = str(memory.get('backend', 'none'))
    if not memory.get('enable_recall', True):
        label += '_no_recall'
    if not memory.get('enable_maintenance', True):
        label += '_no_maint'
    if not (config.get('experiment') or {}).get('cross_episode_memory', True):
        label += '_single_episode'
    return label


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(package_config_dir() / 'base.yaml'))
    parser.add_argument('--memory-config', default=None)
    parser.add_argument('--backend', default=None,
                        choices=['none', 'incontext_rag', 'mem0', 'memorybank',
                                 'hipporag', 'reflexion'])
    parser.add_argument('--group', default=None, choices=sorted(GROUPS_BY_NAME),
                        help='apply one of the predefined ablation/comparison groups')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--episodes', type=int, default=None)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--seeds', default=None, help='comma separated seeds')
    parser.add_argument('--seed-start', type=int, default=None)
    parser.add_argument('--seed-count', type=int, default=None)
    parser.add_argument('--base-url', default=None)
    parser.add_argument('--model', default=None)
    parser.add_argument('--api-key', default=None)
    parser.add_argument('--temperature', type=float, default=None)
    parser.add_argument('--max-tokens', type=int, default=None)
    parser.add_argument('--timeout-s', type=float, default=None)
    parser.add_argument('--embedder-backend', default=None,
                        choices=['auto', 'sentence_transformers', 'hashing'])
    parser.add_argument('--run-name', default=None)
    parser.add_argument('--mock', action='store_true', help='use deterministic Mock VLM')
    parser.add_argument('--fake-env', action='store_true', help='use deterministic Fake Crafter adapter')
    parser.add_argument('--disable-maintenance', action='store_true')
    parser.add_argument('--disable-recall', action='store_true')
    parser.add_argument('--no-cross-episode', action='store_true')
    parser.add_argument('--resume', action='store_true',
                        help='resume from episode_results.jsonl and last memory snapshot')
    parser.add_argument('--episode-workers', type=int, default=1,
                        help='split episodes into N contiguous shards run in parallel processes')
    parser.add_argument('--no-progress', action='store_true')
    args = parser.parse_args(argv)

    group_entry = GROUPS_BY_NAME.get(args.group) if args.group else None
    overrides: Dict[str, Any] = {}
    backend_for_config = args.backend
    if group_entry is not None:
        _name, group_backend, group_overrides = group_entry
        overrides = copy.deepcopy(group_overrides)
        overrides.setdefault('memory', {})['backend'] = group_backend
        backend_for_config = args.backend or group_backend
    if args.backend:
        overrides.setdefault('memory', {})['backend'] = args.backend

    memory_config_path = Path(args.memory_config) if args.memory_config else None
    if memory_config_path is None and backend_for_config:
        candidate = package_config_dir() / 'memory' / f'{backend_for_config}.yaml'
        if candidate.exists():
            memory_config_path = candidate

    if args.episodes is not None:
        overrides.setdefault('experiment', {})['num_episodes'] = int(args.episodes)
    if args.max_steps is not None:
        overrides.setdefault('experiment', {})['max_steps_per_episode'] = int(args.max_steps)
    if args.seeds:
        overrides.setdefault('experiment', {})['seeds'] = [
            int(token.strip()) for token in args.seeds.split(',') if token.strip()
        ]
    if args.seed_start is not None or args.seed_count is not None:
        seed_start = 100 if args.seed_start is None else int(args.seed_start)
        seed_count = 100 if args.seed_count is None else int(args.seed_count)
        if seed_count < 1:
            raise ValueError('seed-count must be positive')
        overrides.setdefault('experiment', {})['seeds'] = list(
            range(seed_start, seed_start + seed_count)
        )
        if args.episodes is None and args.seed_count is not None:
            overrides.setdefault('experiment', {})['num_episodes'] = seed_count
    if args.disable_maintenance:
        overrides.setdefault('memory', {})['enable_maintenance'] = False
    if args.disable_recall:
        overrides.setdefault('memory', {})['enable_recall'] = False
    if args.no_cross_episode:
        overrides.setdefault('experiment', {})['cross_episode_memory'] = False
    if args.base_url is not None:
        overrides.setdefault('vlm', {})['base_url'] = args.base_url
    if args.model is not None:
        overrides.setdefault('vlm', {})['model'] = args.model
    if args.api_key is not None:
        overrides.setdefault('vlm', {})['api_key'] = args.api_key
    if args.temperature is not None:
        overrides.setdefault('vlm', {})['temperature'] = float(args.temperature)
    if args.max_tokens is not None:
        overrides.setdefault('vlm', {})['max_tokens'] = int(args.max_tokens)
    if args.timeout_s is not None:
        overrides.setdefault('vlm', {})['timeout_s'] = float(args.timeout_s)
    if args.embedder_backend is not None:
        overrides.setdefault('memory', {})['embedder_backend'] = args.embedder_backend

    config = load_config(Path(args.config), memory_config_path, overrides)
    experiment = config.get('experiment') or {}
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        label = args.group or _label_from_config(config, args)
        output_dir = Path(experiment.get('output_dir', 'runs')) / str(experiment.get('name', 'experiment')) / label
    run_name = args.run_name or args.group
    report = run_config(
        config, output_dir, mock=args.mock, fake_env=args.fake_env,
        run_name=run_name, resume=args.resume, progress=not args.no_progress,
        episode_workers=args.episode_workers,
    )
    print(json.dumps(_summary_without_rows(report), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
