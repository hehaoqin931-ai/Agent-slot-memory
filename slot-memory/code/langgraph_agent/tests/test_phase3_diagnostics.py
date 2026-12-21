import csv
import json

from langgraph_agent.eval_diagnostics import _moves, _oracle_distances, paired_diagnostics


def test_paired_diagnostics_preserve_exposure_and_step_direction(tmp_path):
    specs = [{'episode_id': f'e{i}', 'environment': 'scienceworld', 'options': {}}
             for i in range(3)]
    paths, runs = [], []
    for arm, outcomes, delta in [('graph', [1, 0, 0], 0), ('replay', [1, 0, 1], -2)]:
        root = tmp_path / arm
        root.mkdir()
        (root / 'benchmark_manifest.json').write_text(json.dumps(specs))
        with (root / 'episodes.csv').open('w') as file:
            writer = csv.writer(file)
            writer.writerow(['episode_id', 'group', 'stream', 'prior_stream_episodes', 'success', 'transitions'])
            for i, result in enumerate(outcomes):
                writer.writerow([f'e{i}', 'boil', 'boil', i, result, 6 + delta])
        paths.append(root)
        runs.append({'arm': arm, 'suite': 'scienceworld'})
    result = paired_diagnostics(paths, runs)
    overall = next(row for row in result['mcnemar'] if row['partition'] == 'overall')
    suffix = next(row for row in result['mcnemar'] if row['partition'] == 'suffix')
    steps = next(row for row in result['paired_steps'] if row['partition'] == 'overall')
    assert (overall['n11'], overall['n10'], overall['n01'], overall['n00']) == (1, 0, 1, 1)
    assert suffix['delta_pp'] == 100
    assert steps['mean_delta'] == -2


def test_oracle_is_action_and_heading_aware():
    graph = {(0, 0): [(0, 1)], (0, 1): [(0, 0)]}
    for domain, heading in [('minigrid', 1), ('miniworld', 3)]:
        distances = _oracle_distances(graph, domain, (0, 1))
        initial = ((0, 0), 0)
        options = _moves(graph, domain, initial)
        assert options['FORWARD'] == initial
        assert distances[initial] == 2
        assert distances[((0, 0), heading)] == 1
        assert distances[options['RIGHT']] == 1


def test_scienceworld_benchmark_isolates_families_and_gates_replay(tmp_path, monkeypatch):
    from langgraph_agent import memory_benchmark
    from text_agent.eval.manifests import sha256_of

    episodes = [{'episode_id': f'{task}-{i}', 'task': task, 'variation': i, 'step_limit': 20}
                for task in ('boil', 'find-living-thing') for i in range(2)]
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'env': 'scienceworld', 'episodes': episodes,
                                    'episode_sha256': sha256_of(episodes)}))
    seen = []

    async def capture(args):
        specs, groups = memory_benchmark.make_plan(args)
        assert [spec.memory_stream for spec in specs] == ['boil'] * 2 + ['find-living-thing'] * 2
        assert list(groups.values()) == [spec.task for spec in specs]
        seen.append(memory_benchmark.config_for(args))
        return 0

    monkeypatch.setattr(memory_benchmark, 'run', capture)
    for arm in ('slot_graph_continual', 'slot_continual_replay_16'):
        monkeypatch.setattr('sys.argv', ['memory_benchmark', 'run', '--suite', 'scienceworld',
                                        '--arm', arm, '--sw-manifest', str(manifest),
                                        '--output', str(tmp_path / arm)])
        assert memory_benchmark.main() == 0
    graph, replay = seen
    assert graph.slot_scope == replay.slot_scope == 'continual'
    assert (graph.slot_updates, graph.slot_read_phase, graph.slot_episode_replay_passes) == (0, False, 0)
    assert (replay.slot_updates, replay.slot_read_phase, replay.slot_episode_replay_passes) == (1, True, 16)
    assert graph.actor == replay.actor and graph.summarizer == replay.summarizer
