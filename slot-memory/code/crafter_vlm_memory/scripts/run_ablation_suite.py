"""Batch runner for the full memory architecture comparison and ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..core.config import load_config, package_config_dir
from ..core.groups import GROUPS
from ..eval.metrics import write_json
from ..eval.report import write_report
from .run_experiment import _summary_without_rows, run_config


def run_suite(
    base_config_path: Path,
    output_dir: Path,
    mock: bool = False,
    fake_env: bool = False,
    episodes: int | None = None,
    max_steps: int | None = None,
    seeds: List[int] | None = None,
    env=None,
) -> Dict[str, Dict[str, Any]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    named_reports: Dict[str, Dict[str, Any]] = {}
    for group_name, backend, group_overrides in GROUPS:
        overrides = json.loads(json.dumps(group_overrides))
        overrides.setdefault('memory', {})['backend'] = backend
        if episodes is not None:
            overrides.setdefault('experiment', {})['num_episodes'] = int(episodes)
        if max_steps is not None:
            overrides.setdefault('experiment', {})['max_steps_per_episode'] = int(max_steps)
        if seeds is not None:
            overrides.setdefault('experiment', {})['seeds'] = list(seeds)
        memory_path = package_config_dir() / 'memory' / f'{backend}.yaml'
        config = load_config(
            Path(base_config_path), memory_path if memory_path.exists() else None, overrides
        )
        group_dir = output_dir / group_name
        report = run_config(
            config, group_dir, mock=mock, fake_env=fake_env,
            seeds=seeds, num_episodes=episodes, env=env, run_name=group_name,
        )
        named_reports[group_name] = report
    paths = write_report(named_reports, output_dir)
    summary = {
        'groups': {name: _summary_without_rows(report)
                   for name, report in named_reports.items()},
        'report_paths': paths,
    }
    write_json(output_dir / 'suite_summary.json', summary)
    return named_reports


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(package_config_dir() / 'base.yaml'))
    parser.add_argument('--output-dir', default='runs/ablation_suite')
    parser.add_argument('--mock', action='store_true')
    parser.add_argument('--fake-env', action='store_true')
    parser.add_argument('--smoke', action='store_true',
                        help='small smoke test: 3 episodes, 50 steps')
    parser.add_argument('--episodes', type=int, default=None)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--seeds', default=None)
    args = parser.parse_args(argv)

    episodes = args.episodes
    max_steps = args.max_steps
    if args.smoke:
        episodes = 3 if episodes is None else episodes
        max_steps = 50 if max_steps is None else max_steps
    seeds = None
    if args.seeds:
        seeds = [int(token.strip()) for token in args.seeds.split(',') if token.strip()]

    named = run_suite(
        Path(args.config), Path(args.output_dir), mock=args.mock, fake_env=args.fake_env,
        episodes=episodes, max_steps=max_steps, seeds=seeds,
    )
    print(json.dumps({name: _summary_without_rows(report) for name, report in named.items()},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
