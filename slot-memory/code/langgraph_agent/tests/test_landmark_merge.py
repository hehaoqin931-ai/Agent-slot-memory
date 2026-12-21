"""CPU tests for merging per-shard landmark_eval records."""
import csv

import pytest

from langgraph_agent.landmark_eval import merge
from langgraph_agent.landmark_eval.report import save, load

SCRIPT = ['graph', 'context', 'random', 'slot_0', 'slot_64']
ACTORS = ['none', 'oracle', 'graph', 'slot_0']


def record(seed, correct, writes=()):
    decisions = [dict(arm=arm, pair=pair, version=v, action='LEFT', correct=int(correct),
                      success=int(correct), spl=float(correct), goal_seen=1,
                      place1=int(correct), pose1=int(correct))
                 for arm in SCRIPT for pair in range(2) for v in (0, 1)]
    actors = [dict(arm=arm, pair=pair, version=v, key='k', answer='LEFT', action='LEFT',
                   correct=int(correct), invalid=0)
              for arm in ACTORS for pair in range(2) for v in (0, 1)]
    return dict(seed=seed, level='L1', n=16, decisions=decisions, actors=actors,
                probes=[], writes=list(writes))


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_merge_shards(tmp_path):
    for shard, seed in enumerate((41001, 41008)):
        save(tmp_path / f'shard{shard}' / f'{seed}_L1' / '16.json', record(seed, 1))
    merge.main(['--root', str(tmp_path)])
    summary = {(r['stage'], r['arm']): r for r in rows(tmp_path / 'summary.csv')}
    slot = summary['script', 'slot_64']
    assert slot['layouts'] == '2'
    assert slot['pairs'] == '4'
    assert float(slot['both']) == 1.0
    paired = rows(tmp_path / 'paired.csv')
    assert paired and all(r['layouts'] == '2' and r['low'] != '' for r in paired)
    layout = rows(tmp_path / 'by_layout.csv')
    assert len(layout) == 2 * (len(SCRIPT) + len(ACTORS))
    assert not (tmp_path / 'writer.csv').exists()


def test_merge_writer_and_duplicate(tmp_path):
    save(tmp_path / 'shard0' / '41001_L1' / '16.json',
         record(41001, 1, [dict(correct=1, valid=1), dict(correct=0, valid=1)]))
    merge.main(['--root', str(tmp_path)])
    writer = {r['seed']: r for r in rows(tmp_path / 'writer.csv')}
    assert writer['41001']['poses'] == '2'
    assert writer['41001']['correct'] == '1'
    save(tmp_path / 'shard1' / '41001_L1' / '16.json', record(41001, 0))
    with pytest.raises(ValueError, match='duplicate record'):
        merge.main(['--root', str(tmp_path)])


def test_merge_requires_records(tmp_path):
    with pytest.raises(SystemExit):
        merge.main(['--root', str(tmp_path)])
