"""Phase 2+3 tests: unified memory backend contract, per-route behaviors, ablations."""

from __future__ import annotations

import pytest

from crafter_vlm_memory.core.schemas import MemoryCategory, RecallResult
from crafter_vlm_memory.vlm.prompts import format_memory_block
from memory_helpers import (
    BASE_ACHIEVEMENTS,
    BASE_STATS,
    blocked_move_feedback,
    collect_wood_feedback,
    craft_pickaxe_feedback,
    damage_feedback,
    make_backend,
    make_feedback,
    make_obs,
    make_trajectory,
)

BACKENDS = ['none', 'incontext_rag', 'mem0', 'memorybank', 'hipporag', 'reflexion']


@pytest.mark.parametrize('name', BACKENDS)
def test_memory_backend_contract(name, tmp_path):
    backend = make_backend(name)
    trajectory = make_trajectory(50)
    for feedback in trajectory:
        stats = backend.write_and_maintain(feedback)
        assert isinstance(stats, dict)
    obs = make_obs(step_id=51, inventory={'wood': 2, 'wood_pickaxe': 1})
    result = backend.recall(obs, 'craft wood_pickaxe', top_k=6)
    assert isinstance(result, RecallResult)
    assert result.token_estimate <= backend.max_memory_tokens
    assert result.recall_latency_ms >= 0.0
    backend.on_episode_end(0, trajectory, {
        'survival_steps': 50, 'unlocked_names': ['collect_wood', 'make_wood_pickaxe'],
        'health': 7, 'invalid_actions': 5, 'crafter_score': 0.1,
    })
    path = tmp_path / f'{name}.json'
    backend.save(str(path))
    assert path.exists()
    restored = make_backend(name)
    restored.load(str(path))
    restored_result = restored.recall(obs, 'craft wood pickaxe', top_k=6)
    assert isinstance(restored_result, RecallResult)
    restored.reset(clear_semantic=False)
    assert isinstance(restored.recall(obs, 'craft wood pickaxe'), RecallResult)
    restored.reset(clear_semantic=True)
    assert isinstance(restored.recall(obs, 'craft wood pickaxe'), RecallResult)


@pytest.mark.parametrize('name', BACKENDS)
def test_memory_token_budget_hard_cap(name):
    backend = make_backend(name, max_memory_tokens=60)
    for feedback in make_trajectory(50):
        backend.write_and_maintain(feedback)
    result = backend.recall(make_obs(step_id=51), 'survive and collect wood', top_k=6)
    assert result.token_estimate <= 60


def test_format_memory_block_section_order_and_cap():
    from crafter_vlm_memory.core.schemas import MemoryItem, MemoryScope

    items = [
        MemoryItem(memory_id='a', content='CRAFT rule', category=MemoryCategory.CRAFTING_RULE,
                   scope=MemoryScope.SEMANTIC, episode_id=0, step_id=1),
        MemoryItem(memory_id='b', content='AVOID lesson', category=MemoryCategory.FAILURE_LESSON,
                   scope=MemoryScope.SEMANTIC, episode_id=0, step_id=2),
        MemoryItem(memory_id='c', content='SPATIAL resource at (1,2)',
                   category=MemoryCategory.SPATIAL_RESOURCE, scope=MemoryScope.EPISODIC,
                   episode_id=0, step_id=3),
    ]
    block, kept, tokens = format_memory_block(items, ['do: collected wood'], 600)
    assert block.index('[AVOID / LESSONS]') < block.index('[CRAFTING RULES]')
    assert block.index('[CRAFTING RULES]') < block.index('[SPATIAL / RESOURCES]')
    assert block.index('[SPATIAL / RESOURCES]') < block.index('[RECENT HISTORY]')
    assert 'Recent: do: collected wood' in block
    assert kept == [items[1], items[0], items[2]]
    assert tokens <= 600
    tiny, tiny_kept, tiny_tokens = format_memory_block(items, [], 12)
    assert tiny_tokens <= 12


def test_mem0_dedup_noop_and_maintenance_ablation():
    backend = make_backend('mem0')
    client = backend._test_client
    for step in range(1, 5):
        stats = backend.write_and_maintain(collect_wood_feedback(step_id=step))
    active = [it for it in backend.items if not it.superseded]
    assert len(active) == 1
    assert any('noop' in str(c.get('content', '')).lower() or '"NOOP"' in c['content']
               for c in client.calls)
    assert backend.write_and_maintain(collect_wood_feedback(step_id=5))['noop'] >= 1

    no_maint = make_backend('mem0', enable_maintenance=False)
    for step in range(1, 5):
        no_maint.write_and_maintain(collect_wood_feedback(step_id=step))
    active_off = [it for it in no_maint.items if not it.superseded]
    assert len(active_off) == 4


def test_mem0_recall_disabled_writes_but_does_not_inject():
    backend = make_backend('mem0', enable_recall=False)
    for feedback in make_trajectory(10):
        backend.write_and_maintain(feedback)
    result = backend.recall(make_obs(step_id=11), 'collect wood', top_k=6)
    assert result.items == []
    assert result.formatted_prompt_block == ''
    assert result.token_estimate == 0
    assert any(not it.superseded for it in backend.items)


def test_memorybank_retention_reinforcement_and_cleanup():
    backend = make_backend('memorybank', top_k=20)
    # low-importance collect (already unlocked earlier, so no new achievement)
    backend.write_and_maintain(make_feedback(
        'do', prev_inv={'wood': 1}, next_inv={'wood': 2},
        prev_ach=dict(BASE_ACHIEVEMENTS), next_ach=dict(BASE_ACHIEVEMENTS), step_id=1,
    ))
    # high-importance damage
    backend.write_and_maintain(damage_feedback(step_id=2))
    low = [it for it in backend.items if it.metadata.get('I') == 5.0][0]
    high = [it for it in backend.items if it.metadata.get('I') == 8.0][0]
    assert 0.0 < backend._retention(low) <= 1.0
    assert backend._retention(high) > 0.0

    obs = make_obs(step_id=3, inventory={'wood': 5})
    result = backend.recall(obs, 'collect wood', top_k=20)
    assert result.items
    hit = [it for it in backend.items if it.access_count > 0]
    assert hit and all(float(it.metadata.get('S', 1.0)) > 1.0 for it in hit)

    backend._clock += 1000
    removed = backend._cleanup()
    assert removed >= 1
    assert low.superseded is True
    assert high.superseded is False


def test_hipporag_builds_edge_and_ppr_multihop_recall(tmp_path):
    backend = make_backend('hipporag')
    stats = backend.write_and_maintain(craft_pickaxe_feedback(step_id=2))
    assert stats['persisted'] is True
    assert backend.graph.has_edge('wood_pickaxe', 'wood')
    assert backend.graph['wood_pickaxe']['wood']['relation'] == 'REQUIRES'
    assert backend.graph.has_edge('wood_pickaxe', 'table')
    assert 'wood_pickaxe' in backend.node_to_memories
    assert any('wood_pickaxe' in it.content for it in backend.items)

    obs = make_obs(step_id=3, inventory={'wood': 3})
    result = backend.recall(obs, 'explore', top_k=6)
    assert 'wood' in result.debug_info['seeds']
    assert result.debug_info.get('fallback') != 'vector'
    assert any('wood_pickaxe' in it.content for it in result.items)
    assert '[CRAFTING RULES]' in result.formatted_prompt_block
    assert result.token_estimate <= backend.max_memory_tokens

    path = tmp_path / 'hippo.json'
    backend.save(str(path))
    restored = make_backend('hipporag')
    restored.load(str(path))
    assert restored.graph.has_edge('wood_pickaxe', 'wood')
    restored_result = restored.recall(obs, 'explore', top_k=6)
    assert any('wood_pickaxe' in it.content for it in restored_result.items)


def test_hipporag_reset_keeps_semantic_graph_and_drops_episodic():
    backend = make_backend('hipporag')
    backend.write_and_maintain(craft_pickaxe_feedback(step_id=2))
    ach_next = dict(BASE_ACHIEVEMENTS)
    ach_next['place_table'] = 1
    place = make_feedback(
        'place_table', prev_pos=(32, 32), next_pos=(32, 32),
        prev_inv={'wood': 2}, next_inv={'wood': 0},
        prev_ach=dict(BASE_ACHIEVEMENTS), next_ach=ach_next, step_id=3,
    )
    backend.write_and_maintain(place)
    assert any(str(data.get('scope')) == 'episodic'
               for _u, _v, data in backend.graph.edges(data=True))
    backend.reset(clear_semantic=False)
    assert backend.graph.has_edge('wood_pickaxe', 'wood')
    assert not any(str(data.get('scope')) == 'episodic'
                   for _u, _v, data in backend.graph.edges(data=True))
    assert all(it.scope.value == 'semantic' for it in backend.items)


def test_reflexion_episode_reflection_persists_across_episode_reset():
    backend = make_backend('reflexion')
    for step in range(1, 8):
        backend.write_and_maintain(blocked_move_feedback(step_id=step, action='move_left'))
    trajectory = make_trajectory(10)
    backend.on_episode_end(0, trajectory, {
        'survival_steps': 10, 'unlocked_names': ['collect_wood'],
        'health': 5, 'invalid_actions': 4,
    })
    assert backend.reflections, 'episode end must create reflections'
    contents = ' '.join(it.content for it in backend.reflections)
    assert 'AVOID' in contents or 'STRATEGY' in contents
    count_before = len(backend.reflections)
    backend.reset(clear_semantic=False)
    assert len(backend.reflections) == count_before
    result = backend.recall(make_obs(step_id=1), 'collect wood', top_k=6)
    assert any(it.metadata.get('kind') == 'reflection' for it in result.items)
    assert ('AVOID' in result.formatted_prompt_block
            or 'STRATEGY' in result.formatted_prompt_block)
    backend.reset(clear_semantic=True)
    assert backend.reflections == []
    empty = backend.recall(make_obs(step_id=1), 'collect wood', top_k=6)
    assert empty.items == []


def test_reflexion_rule_cap_merges():
    backend = make_backend('reflexion', reflexion_max_rules=3)
    for episode in range(4):
        backend.on_episode_end(episode, [], {
            'survival_steps': 5, 'unlocked_names': [], 'health': 0, 'invalid_actions': 2,
        })
    assert 0 < len(backend.reflections) <= 3


def test_incontext_rag_working_window_and_no_distillation():
    backend = make_backend('incontext_rag')
    for step in range(1, 5):
        backend.write_and_maintain(blocked_move_feedback(step_id=step, pos=(step, 32)))
    result = backend.recall(make_obs(step_id=5), 'explore', top_k=6)
    assert 'Recent:' in result.formatted_prompt_block
    assert sum(1 for line in result.formatted_prompt_block.splitlines()
               if line.startswith('- Recent:')) <= 5
    # Only the triggered (streak >= 3) raw events are stored, no LLM summaries.
    assert len(backend.items) == 2
    before = len(backend.items)
    backend.on_episode_end(0, make_trajectory(5), {'survival_steps': 5})
    assert len(backend.items) == before
