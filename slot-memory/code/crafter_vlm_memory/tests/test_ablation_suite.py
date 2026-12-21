"""Phase 3 acceptance test: one-command ablation suite smoke run."""

from __future__ import annotations

import json

from crafter_vlm_memory.core.config import package_config_dir
from crafter_vlm_memory.scripts.run_ablation_suite import GROUPS, run_suite


def test_ablation_suite_smoke(tmp_path):
    output_dir = tmp_path / 'suite'
    names = [name for name, _backend, _overrides in GROUPS]
    reports = run_suite(
        package_config_dir() / 'base.yaml', output_dir,
        mock=True, fake_env=True, episodes=3, max_steps=12, seeds=[42, 43, 44],
    )
    assert set(reports) == set(names)
    for name in names:
        report = reports[name]
        assert report['episodes'] == 3
        assert all(row['steps'] == 12 for row in report['rows'])
        group_dir = output_dir / name
        assert (group_dir / 'results.json').exists()
        assert (group_dir / 'trajectories' / 'episode_0.jsonl').exists()
        assert (group_dir / 'memory' / 'memory_snapshot_ep0.json').exists()
    assert (output_dir / 'comparison.csv').exists()
    assert (output_dir / 'comparison.md').exists()
    assert (output_dir / 'suite_summary.json').exists()

    md = (output_dir / 'comparison.md').read_text()
    for name in names:
        assert name in md
    summary = json.loads((output_dir / 'suite_summary.json').read_text())
    assert set(summary['groups']) == set(names)

    # B1 writes but does not inject memory: recall tokens should be exactly 0
    b1_rows = reports['B1_write_only_no_recall']['rows']
    assert all(row['avg_memory_tokens'] == 0.0 for row in b1_rows)
    # B3 clears memory between episodes: memory snapshot carries no cross-episode state
    # and single-episode config must be reflected in the saved results.
    b3_config = reports['B3_single_episode_only']['config']
    assert b3_config['experiment']['cross_episode_memory'] is False


def test_run_config_resume_continues_episodes(tmp_path):
    from crafter_vlm_memory.core.config import load_config
    from crafter_vlm_memory.scripts.run_experiment import run_config

    base = package_config_dir() / 'base.yaml'
    config = load_config(base, package_config_dir() / 'memory' / 'mem0.yaml', {
        'experiment': {'num_episodes': 2, 'max_steps_per_episode': 6,
                       'seeds': [100, 101], 'cross_episode_memory': True},
        'memory': {'backend': 'mem0', 'embedder_backend': 'hashing'},
    })
    out = tmp_path / 'resume_run'
    first = load_config(base, package_config_dir() / 'memory' / 'mem0.yaml', {
        'experiment': {'num_episodes': 1, 'max_steps_per_episode': 6,
                       'seeds': [100, 101], 'cross_episode_memory': True},
        'memory': {'backend': 'mem0', 'embedder_backend': 'hashing'},
    })
    report1 = run_config(first, out, mock=True, fake_env=True, run_name='M2_mem0', progress=False)
    assert report1['episodes'] == 1
    assert len((out / 'episode_results.jsonl').read_text().splitlines()) == 1

    report2 = run_config(
        config, out, mock=True, fake_env=True, run_name='M2_mem0',
        resume=True, progress=False,
    )
    assert report2['episodes'] == 2
    assert [row['episode_id'] for row in report2['rows']] == [0, 1]
    assert [row['seed'] for row in report2['rows']] == [100, 101]
    assert len((out / 'episode_results.jsonl').read_text().splitlines()) == 2
