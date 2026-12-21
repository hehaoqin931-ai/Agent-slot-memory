import asyncio
import json
from pathlib import Path

import httpx
import pytest

from langgraph_agent.cli import scripted_response
from langgraph_agent.config import Endpoint, Episode, GenerationOptions, RuntimeConfig
from langgraph_agent.environments import EnvProcess
from langgraph_agent.hooks import JsonlTrajectorySink
from langgraph_agent.inference import AsyncBatcher, HTTPTransport, ReplicaRegistry, Request, ScriptedTransport
from langgraph_agent.runtime import AgentRuntime
from langgraph_agent.serving import ServerSpec


def test_client_microbatch_is_bounded_and_concurrent():
    async def check():
        cfg = RuntimeConfig([Endpoint('a', 'http://a/v1', 'm', max_concurrency=2)],
                            max_batch_size=4, max_batch_wait_ms=5)
        registry = ReplicaRegistry(cfg.endpoints)
        transport = ScriptedTransport(lambda r: '{}', delay_s=.02)
        batcher = AsyncBatcher(cfg, registry, transport)
        leases = [registry.acquire(str(i)) for i in range(8)]
        try:
            requests = [Request([], [], l, 'actor', GenerationOptions()) for l in leases]
            await asyncio.gather(*(batcher.submit(r) for r in requests))
            assert transport.peak_active == 2
            assert max(batcher.metrics['microbatch_sizes']) == 4
            assert batcher.metrics['requests'] == 8
        finally:
            for l in leases:
                registry.release(l.episode_id)
            await batcher.close()
    asyncio.run(check())


def test_version_barrier_requires_completed_episodes():
    async def check():
        registry = ReplicaRegistry([Endpoint('a', 'http://a/v1', 'm')])
        registry.acquire('ep')
        calls = []
        async def loader(endpoint, version):
            calls.append(version)
        with pytest.raises(RuntimeError):
            await registry.publish('a', 'v2', loader)
        assert not calls
        registry.release('ep')
        await registry.publish('a', 'v2', loader)
        assert calls == ['v2']
        assert registry.acquire('ep2').policy_version == 'v2'
    asyncio.run(check())


def test_slow_memory_calls_do_not_block_new_actor_requests():
    async def check():
        gate = asyncio.Event()
        class Transport:
            async def generate(self, endpoint, req):
                from langgraph_agent.inference import Generation
                if req.purpose == 'memory':
                    await gate.wait()
                return Generation('{}')
            async def close(self):
                pass
        cfg = RuntimeConfig([Endpoint('a', 'http://a/v1', 'm', max_concurrency=4)],
                            max_batch_size=2, max_inflight_batches=2, max_batch_wait_ms=1)
        registry = ReplicaRegistry(cfg.endpoints)
        batcher = AsyncBatcher(cfg, registry, Transport())
        requests = [Request([], [], registry.acquire(str(i)), 'memory' if i in {0, 2} else 'actor',
                            GenerationOptions()) for i in range(6)]
        tasks = [asyncio.create_task(batcher.submit(req)) for req in requests]
        try:
            await asyncio.wait_for(asyncio.gather(*(tasks[i] for i in [1, 3, 4, 5])), 1)
            assert not tasks[0].done() and not tasks[2].done()
        finally:
            gate.set()
            await asyncio.gather(*tasks)
            await batcher.close()
    asyncio.run(check())


def test_environment_receipt_prevents_duplicate_execution():
    env = EnvProcess('fake_scienceworld')
    spec = {'episode_id': 'ep', 'environment': 'fake_scienceworld', 'max_steps': 4}
    try:
        env.reset(spec)
        first = env.step('ep', '0', 'advance')
        second = env.step('ep', '0', 'advance')
        assert first['audit']['counter'] == second['audit']['counter'] == 1
        with pytest.raises(RuntimeError):
            env.step('ep', '0', 'look')
        assert env.step('ep', '1', 'advance')['audit']['counter'] == 2
    finally:
        env.close()
    assert not env.process.is_alive()


def test_expired_receipt_never_reexecutes_a_past_action():
    env = EnvProcess('fake_scienceworld', {'receipt_cache_size': 1})
    try:
        env.reset({'episode_id': 'ep'})
        env.step('ep', '0', 'advance')
        env.step('ep', '1', 'advance')
        with pytest.raises(RuntimeError, match='receipt expired'):
            env.step('ep', '0', 'advance')
        assert env.step('ep', '2', 'advance')['audit']['counter'] == 3
    finally:
        env.close()


def test_real_langgraph_long_episode_memory_and_isolation(tmp_path):
    async def check():
        cfg = RuntimeConfig([Endpoint('a', 'http://a/v1', 'm'), Endpoint('b', 'http://b/v1', 'm')],
                            environment_workers=4, max_batch_size=4)
        transport = ScriptedTransport(scripted_response, .005)
        sink = JsonlTrajectorySink(tmp_path / 'train.jsonl')
        runtime = AgentRuntime(cfg, tmp_path / 'run', transport,
            reward_hooks=[lambda before, action, after, audit: {'shape': .25}], trajectory_sink=sink)
        specs = [Episode(f'ep{i}', 'fake_miniworld' if i % 2 else 'fake_scienceworld',
                         max_steps=30, options={'success_after': 30}) for i in range(4)]
        try:
            summary = await runtime.run(specs)
            assert summary['transitions'] == 120
            assert summary['successes'] == 4
            assert transport.peak_active > 1
            assert not runtime.registry.leases
            for result in summary['results']:
                assert result['step'] == 30
                assert result['memory_version'] >= 1
                assert result['total_reward'] == 8.5
                folder = tmp_path / 'run/episodes' / result['episode_id']
                events = [json.loads(x) for x in (folder / 'events.jsonl').read_text().splitlines()]
                for e in events:
                    if e['kind'] == 'request':
                        assert 'AUDIT_ONLY_DO_NOT_PROMPT' not in json.dumps(e['messages'])
                        if e['purpose'] == 'actor':
                            if result['episode_id'] in {'ep1', 'ep3'}:
                                from vlm_miniworld_lora_ppo.nav_prompts import ACTOR_SYSTEM, render_system
                                ACTOR_SYSTEM = render_system(ACTOR_SYSTEM)
                            else:
                                from text_agent.agent.prompts import ACTOR_SYSTEM_PROMPT as ACTOR_SYSTEM
                            assert e['messages'][0]['content'] == ACTOR_SYSTEM
                manifest = json.loads((folder / 'manifest.json').read_text())
                assert manifest['prompt_source_sha256']
            assert len((tmp_path / 'train.jsonl').read_text().splitlines()) == 120
        finally:
            await runtime.close()
    asyncio.run(check())


def test_bad_memory_retains_prior_snapshot(tmp_path):
    def reply(req):
        if req.purpose.startswith('memory'):
            if req.metadata['batch_range'][1] != 2:
                return '{}'
            return json.dumps({'through_step': 2,
                'known_facts': [{'subject': 'counter', 'relation': 'phase', 'value': 'first',
                                 'status': 'observed', 'evidence_steps': [1]}],
                'completed_subgoals': [], 'tested_actions': [], 'open_questions': []})
        return scripted_response(req)
    async def check():
        cfg = RuntimeConfig([Endpoint('a', 'http://a/v1', 'm')], window=2, memory_batch=2)
        runtime = AgentRuntime(cfg, tmp_path, ScriptedTransport(reply))
        try:
            summary = await runtime.run([Episode('ep', 'fake_scienceworld', max_steps=12,
                                                options={'success_after': 12})])
            result = summary['results'][0]
            assert result['memory_version'] == 1
            assert result['memory_cursor'] == 2
            events = [json.loads(x) for x in (tmp_path / 'episodes/ep/events.jsonl').read_text().splitlines()]
            commits = [e for e in events if e['kind'] == 'memory_commit']
            assert len(commits) == 1
            assert commits[0]['snapshot']['known_facts'][0]['value'] == 'first'
            assert any(e['kind'] == 'memory_failure' for e in events)
        finally:
            await runtime.close()
    asyncio.run(check())


@pytest.mark.parametrize('repair_ok', [True, False])
def test_action_repair_never_adds_an_environment_step(tmp_path, repair_ok):
    def reply(req):
        if req.purpose == 'actor' and req.metadata['step'] == 0:
            return 'not JSON'
        if req.purpose == 'actor_repair' and not repair_ok:
            return 'still not JSON'
        return scripted_response(req)
    async def check():
        runtime = AgentRuntime(RuntimeConfig([Endpoint('a', 'http://a/v1', 'm')]),
                               tmp_path, ScriptedTransport(reply))
        try:
            summary = await runtime.run([Episode('ep', 'fake_scienceworld', max_steps=3)])
            result = summary['results'][0]
            if repair_ok:
                assert result['step'] == 3
                first = json.loads((tmp_path / 'episodes/ep/transitions/000000.json').read_text())
                assert first['audit']['counter'] == 1
            else:
                assert result['step'] == 0
                assert result['end_reason'] == 'format_failure'
                assert not (tmp_path / 'episodes/ep/transitions').exists()
        finally:
            await runtime.close()
    asyncio.run(check())


def test_logit_action_mode_scores_one_constrained_slot(tmp_path):
    seen = {}

    def reply(req):
        seen.update(max_tokens=req.options.max_tokens, extra=dict(req.options.extra_body),
                    roles=[m['role'] for m in req.messages])
        return ' LEFT'

    async def check():
        cfg = RuntimeConfig([Endpoint('a', 'http://a/v1', 'm')], action_mode='logit',
                            action_token_ids=[11, 12, 13], recovery_retries=0)
        runtime = AgentRuntime(cfg, tmp_path, ScriptedTransport(reply))
        try:
            summary = await runtime.run([Episode('ep', 'fake_miniworld', max_steps=2,
                                                  options={'success_after': 2})])
            result = summary['results'][0]
            assert result['success'] and result['step'] == 2
            assert result['training_logprobs_available'] is False  # scripted text has no scores
            assert seen['max_tokens'] == 1
            assert seen['extra']['allowed_token_ids'] == [11, 12, 13]
            assert seen['extra']['logprobs'] is True and seen['extra']['top_logprobs'] == 64
            assert seen['extra']['continue_final_message'] is True
            assert seen['roles'][-1] == 'assistant'
            first = json.loads((tmp_path / 'episodes/ep/transitions/000000.json').read_text())
            assert first['action'] == 'LEFT'
        finally:
            await runtime.close()
    asyncio.run(check())


@pytest.mark.parametrize('backend', ['vllm', 'sglang'])
def test_openai_transport_retry_and_reasoning_split(backend):
    async def check():
        calls = []
        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [{'id': 'm'}]})
            calls.append(json.loads(request.content))
            if len(calls) == 1:
                return httpx.Response(503)
            return httpx.Response(200, json={'choices': [{'message': {'content': '{"action":"look"}',
                'reasoning_content': 'reason'}, 'finish_reason': 'stop', 'logprobs': {'content': []}}],
                'usage': {'prompt_tokens': 5, 'completion_tokens': 8}})
        cfg = RuntimeConfig([Endpoint('a', 'http://fake/v1', 'm', backend=backend)])
        transport = HTTPTransport(cfg)
        await transport.client.aclose()
        transport.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        registry = ReplicaRegistry(cfg.endpoints)
        req = Request([{'role': 'user', 'content': 'x'}], [], registry.acquire('ep'),
                      'actor', GenerationOptions(thinking=True))
        try:
            assert (await transport.ready(cfg.endpoints[0]))['models'] == ['m']
            result = await transport.generate(cfg.endpoints[0], req)
            assert len(calls) == 2
            assert calls[0]['chat_template_kwargs'] == {'enable_thinking': True}
            assert result.final_text == '{"action":"look"}' and result.reasoning_text == 'reason'
            assert result.logprobs is not None
        finally:
            await transport.close()
    asyncio.run(check())


def test_sqlite_checkpoint_tracks_completed_graph(tmp_path):
    async def check():
        cfg = RuntimeConfig([Endpoint('a', 'http://a/v1', 'm')],
                            checkpoint_sqlite=str(tmp_path / 'checkpoints.sqlite'))
        runtime = AgentRuntime(cfg, tmp_path / 'run', ScriptedTransport(scripted_response))
        try:
            await runtime.run([Episode('ep', 'fake_scienceworld', max_steps=3)])
            checkpoint = await runtime.graph.aget_state({'configurable': {'thread_id': 'ep'}})
            assert checkpoint.values['step'] == 3
            assert checkpoint.values['end_reason'] == 'success'
        finally:
            await runtime.close()
    asyncio.run(check())


def test_server_commands_keep_verified_triton_backend():
    argv, env = ServerSpec('vllm', '/existing/model', tensor_parallel=2, gpu_ids='0,1').command()
    assert argv[argv.index('--gdn-prefill-backend') + 1] == 'triton'
    assert env['MAX_JOBS'] == '4'
    assert env['VLLM_GDN_PREFILL_BACKEND'] == 'triton'
    assert env['CUDA_VISIBLE_DEVICES'] == '0,1'
    argv, env = ServerSpec('sglang', '/existing/model').command()
    assert '--gdn-prefill-backend' not in argv


def test_miniworld_json_line_actor_accepts_only_the_action_field():
    from langgraph_agent.bindings import PromptBinding
    cfg = RuntimeConfig([Endpoint('a', 'http://a/v1', 'm')], actor_mode='json_line')
    binding = PromptBinding('fake_miniworld', cfg)
    action, payload = binding.validate_action('{"action": "forward"}', {})
    assert action == 'FORWARD' and payload == {'action': 'forward'}
    with pytest.raises(ValueError, match='unexpected fields'):
        binding.validate_action('{"observation": "wall ahead", "action": "LEFT"}', {})
    with pytest.raises(ValueError, match='LEFT, RIGHT or FORWARD'):
        binding.validate_action('{"action": "UP"}', {})
