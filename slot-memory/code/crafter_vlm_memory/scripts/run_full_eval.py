"""Parallel full-suite runner for the 9 memory groups against a local vLLM server."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from ..core.config import package_config_dir
from ..core.groups import GROUPS
from ..eval.metrics import write_json
from ..eval.report import write_report

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_command(
    group: str,
    config_path: Path,
    output_dir: Path,
    base_url: str,
    model: str,
    seed_start: int,
    seed_count: int,
    max_steps: int,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
    embedder_backend: str,
    episodes: int,
    episode_workers: int = 1,
    mock: bool = False,
    fake_env: bool = False,
) -> List[str]:
    cmd = [
        sys.executable, '-u', '-m', 'crafter_vlm_memory.scripts.run_experiment',
        '--config', str(config_path),
        '--group', group,
        '--output-dir', str(output_dir / group),
        '--base-url', base_url,
        '--model', model,
        '--seed-start', str(seed_start),
        '--seed-count', str(seed_count),
        '--episodes', str(episodes),
        '--max-steps', str(max_steps),
        '--temperature', str(temperature),
        '--max-tokens', str(max_tokens),
        '--timeout-s', str(timeout_s),
        '--embedder-backend', embedder_backend,
        '--episode-workers', str(max(1, int(episode_workers or 1))),
        '--run-name', group,
        '--resume',
    ]
    if mock:
        cmd.append('--mock')
    if fake_env:
        cmd.append('--fake-env')
    return cmd


def _read_progress(group_dir: Path) -> Dict[str, Any]:
    rows_path = group_dir / 'episode_results.jsonl'
    if not rows_path.exists():
        return {'completed': 0, 'last': None}
    lines = [line for line in rows_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    last = None
    if lines:
        try:
            last = json.loads(lines[-1])
        except json.JSONDecodeError:
            last = None
    return {'completed': len(lines), 'last': last}


def run_full_eval(args) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config) if args.config else package_config_dir() / 'base.yaml'
    if args.groups:
        selected = [name.strip() for name in args.groups.split(',') if name.strip()]
        known = {name for name, _backend, _overrides in GROUPS}
        unknown = [name for name in selected if name not in known]
        if unknown:
            raise SystemExit(f'unknown groups: {unknown}')
    else:
        selected = [name for name, _backend, _overrides in GROUPS]
    base_urls = [url.strip() for url in str(args.base_url).split(',') if url.strip()]
    if not base_urls:
        raise SystemExit('--base-url must provide at least one URL')
    group_base_urls = {
        group: base_urls[index % len(base_urls)]
        for index, group in enumerate(selected)
    }
    print(
        f'[full_eval] model_tag={args.model_tag} model={args.model} base_url={args.base_url} '
        f'groups={selected} seeds={args.seed_start}..{args.seed_start + args.seed_count - 1} '
        f'episodes={args.episodes} max_steps={args.max_steps} out={output_dir}',
        flush=True,
    )
    print(
        f'[full_eval] replicas={len(base_urls)} group_base_urls={group_base_urls}',
        flush=True,
    )

    def launch(group: str) -> subprocess.Popen:
        group_dir = output_dir / group
        group_dir.mkdir(parents=True, exist_ok=True)
        log_path = group_dir / 'run.log'
        log_handle = open(log_path, 'a', encoding='utf-8')
        cmd = _build_command(
            group, config_path, output_dir, group_base_urls[group], args.model,
            args.seed_start, args.seed_count, args.max_steps,
            args.temperature, args.max_tokens, args.timeout_s,
            args.embedder_backend, args.episodes,
            episode_workers=int(getattr(args, 'episode_workers', 1) or 1),
            mock=args.mock, fake_env=args.fake_env,
        )
        print(f'[full_eval] launch {group}: log={log_path}', flush=True)
        return subprocess.Popen(
            cmd, stdout=log_handle, stderr=subprocess.STDOUT,
            cwd=str(REPO_ROOT), env={**os.environ, 'PYTHONUNBUFFERED': '1'},
        )

    processes: Dict[str, subprocess.Popen] = {group: launch(group) for group in selected}
    attempts = {group: 0 for group in selected}
    last_progress = {group: (-1, None) for group in selected}
    last_log_time = 0.0
    while True:
        alive = [group for group, proc in processes.items() if proc.poll() is None]
        now = time.monotonic()
        if now - last_log_time >= args.log_every_sec:
            last_log_time = now
            for group in selected:
                progress = _read_progress(output_dir / group)
                signature = (progress['completed'], (progress['last'] or {}).get('episode_id'))
                if signature == last_progress[group]:
                    continue
                last_progress[group] = signature
                last = progress['last'] or {}
                print(
                    f'[full_eval] status {group} rc={processes[group].poll()} '
                    f'completed={progress["completed"]}/{args.episodes} '
                    f'last_ep={last.get("episode_id")} steps={last.get("steps")} '
                    f'unlocked={last.get("achievements_unlocked")} '
                    f'wall={float(last.get("wall_sec") or 0.0):.1f}s',
                    flush=True,
                )
        if not alive:
            failed = {
                group for group in selected
                if processes[group].poll() not in (0, None)
                or not (output_dir / group / 'results.json').exists()
            }
            if not failed or all(attempts[group] >= args.max_retries for group in failed):
                break
            for group in sorted(failed):
                if attempts[group] >= args.max_retries:
                    continue
                attempts[group] += 1
                print(
                    f'[full_eval] retry {group} attempt={attempts[group]} '
                    f'(previous rc={processes[group].poll()})',
                    flush=True,
                )
                processes[group] = launch(group)
        time.sleep(args.poll_sec)

    arm_status: Dict[str, Any] = {}
    named_reports: Dict[str, Dict[str, Any]] = {}
    for group in selected:
        rc = processes[group].poll()
        progress = _read_progress(output_dir / group)
        results_path = output_dir / group / 'results.json'
        report = None
        if results_path.exists():
            report = json.loads(results_path.read_text(encoding='utf-8'))
            named_reports[group] = report
        arm_status[group] = {
            'returncode': rc,
            'base_url': group_base_urls[group],
            'episodes_completed_in_log': progress['completed'],
            'results_exists': results_path.exists(),
            'results_episodes': (report or {}).get('episodes'),
        }
        if report is not None:
            summary = {k: v for k, v in report.items() if k not in ('rows', 'config')}
            print(f'[full_eval] group {group} ' + json.dumps(summary, ensure_ascii=False),
                  flush=True)
            for row in report.get('rows') or []:
                compact = {
                    key: row.get(key) for key in (
                        'episode_id', 'seed', 'steps', 'achievements_unlocked',
                        'unlocked_names', 'crafter_score', 'invalid_actions',
                        'invalid_action_rate', 'parse_errors', 'requests',
                        'prompt_tokens', 'completion_tokens', 'avg_memory_tokens',
                        'avg_memory_latency_ms', 'avg_decision_latency_ms',
                        'memory_stats', 'wall_sec', 'health',
                    )
                }
                print(f'[full_eval] row {group} ' + json.dumps(compact, ensure_ascii=False),
                      flush=True)
        else:
            print(f'[full_eval] group {group} FAILED rc={rc} '
                  f'completed={progress["completed"]}', flush=True)

    paths = write_report(named_reports, output_dir)
    summary = {
        'model_tag': args.model_tag,
        'model': args.model,
        'base_url': args.base_url,
        'base_urls': base_urls,
        'group_base_urls': group_base_urls,
        'seed_start': args.seed_start,
        'seed_count': args.seed_count,
        'episodes': args.episodes,
        'max_steps': args.max_steps,
        'temperature': args.temperature,
        'max_tokens': args.max_tokens,
        'episode_workers': int(getattr(args, 'episode_workers', 1) or 1),
        'groups': {
            name: {k: v for k, v in report.items() if k not in ('rows', 'config')}
            for name, report in named_reports.items()
        },
        'arm_status': arm_status,
        'report_paths': paths,
    }
    write_json(output_dir / 'suite_summary.json', summary)
    complete = all(
        status['returncode'] == 0
        and status['results_exists']
        and status['results_episodes'] == args.episodes
        for status in arm_status.values()
    )
    print('[full_eval] RESULT ' + json.dumps({
        'model_tag': args.model_tag,
        'complete': complete,
        'groups': len(named_reports),
        'expected_groups': len(selected),
        'arm_status': arm_status,
        'report_paths': paths,
    }, ensure_ascii=False), flush=True)
    return 0 if complete else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(package_config_dir() / 'base.yaml'))
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--model-tag', required=True)
    parser.add_argument('--groups', default=None, help='optional comma separated subset')
    parser.add_argument('--seed-start', type=int, default=100)
    parser.add_argument('--seed-count', type=int, default=100)
    parser.add_argument('--episodes', type=int, default=None)
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--max-tokens', type=int, default=400)
    parser.add_argument('--timeout-s', type=float, default=240.0)
    parser.add_argument('--embedder-backend', default='hashing',
                        choices=['auto', 'sentence_transformers', 'hashing'])
    parser.add_argument('--episode-workers', type=int, default=1,
                        help='parallel contiguous seed shards per group (fresh memory per shard)')
    parser.add_argument('--poll-sec', type=float, default=10.0)
    parser.add_argument('--log-every-sec', type=float, default=60.0)
    parser.add_argument('--max-retries', type=int, default=1)
    parser.add_argument('--mock', action='store_true')
    parser.add_argument('--fake-env', action='store_true')
    args = parser.parse_args(argv)
    if args.episodes is None:
        args.episodes = args.seed_count
    return run_full_eval(args)


if __name__ == '__main__':
    raise SystemExit(main())
