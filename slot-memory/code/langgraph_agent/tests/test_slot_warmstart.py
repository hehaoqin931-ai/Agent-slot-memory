import io

import torch
import pytest

from langgraph_agent.slot_binding import MemoryEdge, MemoryNode, SlotBank


def _node(vector, text):
    return MemoryNode(vector, vector, text, [], vector, canonical=vector)


def _bank_with_edges():
    bank = SlotBank(updates=1, replay_capacity=32, replay_samples=4)
    a = torch.zeros(1536)
    a[0] = 1.0
    b = torch.zeros(1536)
    b[1] = 1.0
    c = torch.zeros(1536)
    c[2] = 1.0
    nodes = {("ep0", 0): _node(a, "kitchen"), ("ep0", 1): _node(b, "hallway"),
             ("ep0", 2): _node(c, "lab")}
    edges = [MemoryEdge(("ep0", 0), "FORWARD", ("ep0", 1)),
             MemoryEdge(("ep0", 1), "RIGHT", ("ep0", 2))]
    bank.add(nodes, edges)
    return bank


def test_state_dict_roundtrip_preserves_index_and_graph():
    bank = _bank_with_edges()
    state = bank.state_dict()
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    loaded = SlotBank(updates=1, replay_capacity=32, replay_samples=4)
    loaded.load_state_dict(torch.load(buffer, weights_only=False))

    assert set(loaded.nodes) == set(bank.nodes)
    assert set(loaded.outgoing) == set(bank.outgoing)
    assert dict(loaded.address_to_state) == dict(bank.address_to_state)
    assert {k: dict(v) for k, v in loaded.graph_edges.items()} == \
           {k: dict(v) for k, v in bank.graph_edges.items()}
    assert loaded.optimizer_steps == bank.optimizer_steps

    keys_before, _, phases_before, _ = bank.index()
    keys_after, _, phases_after, _ = loaded.index()
    assert keys_before == keys_after
    assert torch.allclose(phases_before, phases_after)

    probe = torch.zeros(1536)
    probe[0] = 1.0
    match_before = bank.match_state(probe)
    match_after = loaded.match_state(probe)
    assert match_before[0] == match_after[0]
    assert match_before[1] == pytest.approx(match_after[1], abs=1e-6)


def test_load_state_dict_isolates_streams():
    state = _bank_with_edges().state_dict()
    first = SlotBank(updates=1, replay_capacity=32, replay_samples=4)
    second = SlotBank(updates=1, replay_capacity=32, replay_samples=4)
    first.load_state_dict(state)
    second.load_state_dict(state)
    first.add({("ep1", 0): _node(torch.ones(1536), "new place")}, [])
    assert ("ep1", 0) not in second.nodes
    assert ("ep1", 0) in first.nodes


def test_warm_start_config_validation(tmp_path):
    from langgraph_agent.config import RuntimeConfig

    base = RuntimeConfig(endpoints=[{"name": "r0", "base_url": "http://127.0.0.1:1/v1",
                                     "model": "stub", "policy_version": "frozen",
                                     "max_concurrency": 4}])
    with pytest.raises(ValueError, match="warm-start file missing"):
        RuntimeConfig.from_dict({**base.to_dict(), "memory_representation": "slot",
                                 "slot_scope": "continual",
                                 "slot_warm_start_path": str(tmp_path / "missing.pt")})

    bank_file = tmp_path / "bank.pt"
    torch.save(_bank_with_edges().state_dict(), bank_file)
    with pytest.raises(ValueError, match="requires continual"):
        RuntimeConfig.from_dict({**base.to_dict(), "memory_representation": "slot",
                                 "slot_scope": "episode",
                                 "slot_warm_start_path": str(bank_file)})


def test_frozen_and_replay_arm_configs():
    from langgraph_agent.navigation_slot_eval import arm_config

    frozen = arm_config('slot_schema_continual_frozen', 'http://127.0.0.1:1/v1')
    assert frozen.slot_scope == 'continual'
    assert frozen.slot_updates == 0
    assert frozen.slot_read_phase is True
    assert frozen.slot_replay_samples == 0
    assert frozen.slot_episode_replay_passes == 0
    assert frozen.slot_encoder_backend == 'schema_only'
    frozen.validate()

    warm = arm_config('slot_schema_continual_frozen_heldout_warm', 'http://127.0.0.1:1/v1')
    assert warm.slot_scope == 'continual'
    assert warm.slot_updates == 0

    boost = arm_config('slot_schema_continual_replay_512', 'http://127.0.0.1:1/v1')
    assert boost.slot_scope == 'continual'
    assert boost.slot_updates == 1
    assert boost.slot_episode_replay_passes == 512
    assert boost.slot_replay_samples == 64
    boost.validate()


def test_manifest_task_offsets():
    from text_agent.eval.manifests import build_scienceworld_manifest

    class StubAdapter:
        def task_names(self):
            return ['t1', 't2']

        def split_variations(self, split, task=None):
            return iter(range(30))

    manifest = build_scienceworld_manifest(StubAdapter(), split='train', tasks=['t1', 't2'],
                                           variations_per_task=4, step_limit=100,
                                           variation_offset=0, task_offsets={'t2': 10})
    by_task = {}
    for row in manifest['episodes']:
        by_task.setdefault(row['task'], []).append(row['variation'])
    assert by_task['t1'] == [0, 1, 2, 3]
    assert by_task['t2'] == [10, 11, 12, 13]
    assert all(row['split'] == 'train' for row in manifest['episodes'])


def test_sw_stream_sharding_splits_task_streams(tmp_path):
    from langgraph_agent.memory_benchmark import make_plan
    from text_agent.eval.manifests import save_manifest
    import argparse

    manifest = {'schema_version': 1, 'env': 'scienceworld', 'split': 'dev',
                'created_unix': 0, 'step_limit_default': 100,
                'success_rule': {'type': 'scienceworld_score', 'success_score': 100},
                'episodes': [
                    {'episode_id': f'sw-{task}-dev-v{v:02d}', 'env': 'scienceworld',
                     'task': task, 'variation': v, 'split': 'dev', 'step_limit': 100,
                     'simplifications': '', 'metadata': {}}
                    for task in ('boil', 'melt') for v in range(4)]}
    from text_agent.eval.manifests import sha256_of
    manifest['episode_sha256'] = sha256_of(manifest['episodes'])
    manifest_path = tmp_path / 'manifest.json'
    save_manifest(manifest, manifest_path)

    args = argparse.Namespace(suite='scienceworld', limit=None, navigation='return',
                              scripted=False, streams=8, sw_manifest=str(manifest_path),
                              sw_asset_dir=None, sw_cross_task_stream=False,
                              sw_stream_shards=3, alfworld_manifest=None,
                              alfworld_config=None)
    specs, groups = make_plan(args)
    by_stream = {}
    for spec in specs:
        by_stream.setdefault(spec.memory_stream, 0)
        by_stream[spec.memory_stream] += 1
    assert all(name.count('-s') == 1 for name in by_stream)
    assert all(count >= 1 for count in by_stream.values())
    assert len(by_stream) == 3 * len({spec.task for spec in specs})
