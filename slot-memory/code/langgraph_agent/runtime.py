from __future__ import annotations

import asyncio
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .artifacts import EpisodeArchive, write_json
from .bindings import PromptBinding
from .config import Episode, RuntimeConfig
from .environments import EnvProcess
from .inference import AsyncBatcher, Generation, HTTPTransport, Lease, ReplicaRegistry, Request


class AgentState(TypedDict, total=False):
    episode_id: str
    framework_route: str
    spec: dict
    step: int
    observation: dict
    task_text: str
    session_id: str
    lease: dict
    slot_context: dict
    memory_snapshot: dict | None
    memory_version: int
    memory_used_ids: list[str]
    memory_cursor: int
    memory_retry_at: int
    memory_batch_range: list[int] | None
    memory_skipped: list[list[int]]
    decision: dict | None
    generation: dict
    repairs: int
    validation_error: str | None
    validation_kind: str | None
    parse_errors: dict
    recovered: bool
    reasoning_only_truncation: int
    fallback_used: bool
    terminated: bool
    truncated: bool
    started_at: float
    end_reason: str | None
    success: bool
    total_reward: float
    requests: int
    prompt_tokens: int
    completion_tokens: int


class AgentRuntime:
    """A shared inference scheduler running independent per-episode LangGraphs."""

    def __init__(self, cfg: RuntimeConfig, output: str | Path, transport=None,
                 reward_hooks: list[Callable] | None = None, trajectory_sink=None, *, summary_source=None):
        cfg.validate()
        self.slot_encoder = None
        self.summary_source = summary_source
        self.cfg, self.output = cfg, Path(output).resolve()
        persistent = os.environ.get('PRIMUS_SAVE_CHECKPOINT_DIR')
        if persistent and not self.output.is_relative_to(Path(persistent).resolve()):
            raise ValueError('Primus output must be inside the current persistent save_checkpoint directory')
        if (self.output / 'run.json').exists():
            raise FileExistsError("use a fresh output directory; existing episodes must not be overwritten")
        self.output.mkdir(parents=True, exist_ok=True)
        write_json(self.output / 'run.json', {'config': cfg.to_dict(), 'created': time.time(),
                                            'training_enabled': False,
                                            'slot_binding_training_enabled': (
                                                cfg.memory_representation == 'slot' and cfg.slot_updates > 0)})
        self.registry = ReplicaRegistry(cfg.endpoints)
        self.inference = AsyncBatcher(cfg, self.registry, transport or HTTPTransport(cfg))
        self.reward_hooks = reward_hooks or []
        self.trajectory_sink = trajectory_sink
        self.archives: dict[str, EpisodeArchive] = {}
        self.envs: dict[str, EnvProcess] = {}
        self.bindings: dict[str, PromptBinding] = {}
        self.slot_sessions = {}
        self.stitched_demonstrations = {}
        self.slot_banks = {}
        self.graph = None
        self.checkpoint_context = None
        self.running = False
        self.framework = None
        if cfg.uses_slot_framework:
            from .slot_framework import FrameworkRuntime

            self.framework = FrameworkRuntime(self)

    async def setup(self):
        if self.graph is not None:
            return
        if hasattr(self.inference.transport, 'ready'):
            ready = await asyncio.gather(*(self.inference.transport.ready(e) for e in self.cfg.endpoints))
            write_json(self.output / 'servers.json', ready)
        checkpointer = None
        if self.cfg.checkpoint_sqlite:
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
            path = Path(self.cfg.checkpoint_sqlite).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            self.checkpoint_context = AsyncSqliteSaver.from_conn_string(str(path))
            checkpointer = await self.checkpoint_context.__aenter__()
            await checkpointer.setup()
        graph = StateGraph(AgentState)
        for name, node in [('reset', self._reset), ('memory_check', self._memory_check),
                           ('memory_write', self._memory_write), ('actor', self._actor),
                           ('validate', self._validate), ('repair', self._repair),
                           ('execute', self._execute), ('finish', self._finish)]:
            graph.add_node(name, node)
        if self.framework is not None:
            graph.add_node('slot_actor', self.framework.actor)
            graph.add_node('slot_tool_exec', self.framework.tool)
            graph.add_edge('slot_tool_exec', 'slot_actor')
            graph.add_conditional_edges('slot_actor', lambda state: state['framework_route'],
                                        {'tool': 'slot_tool_exec', 'repair': 'slot_actor',
                                         'execute': 'execute', 'finish': 'finish'})
        graph.add_edge(START, 'reset')
        graph.add_edge('reset', 'memory_check')
        decision_node = 'slot_actor' if self.framework is not None else 'actor'
        if self.cfg.uses_landmark_writer:
            decision_node = 'memory_fetch'
            graph.add_node('memory_fetch', self._memory_fetch)
            graph.add_edge('memory_fetch', 'actor')
        graph.add_conditional_edges('memory_check',
                                    lambda s: 'memory_write' if s['memory_batch_range'] else decision_node)
        graph.add_edge('memory_write', decision_node)
        graph.add_edge('actor', 'validate')
        graph.add_conditional_edges('validate', lambda s: 'execute' if not s['validation_error'] else
                                    ('repair' if s['repairs'] < self.cfg.recovery_retries else 'finish'))
        graph.add_edge('repair', 'validate')
        graph.add_conditional_edges('execute', lambda s: 'finish' if s['end_reason'] else 'memory_check')
        graph.add_edge('finish', END)
        self.graph = graph.compile(checkpointer=checkpointer)

    def _binding(self, state):
        kind = state['spec']['environment']
        if kind not in self.bindings:
            factory = self.cfg.prompt_bindings.get(kind)
            if factory:
                import importlib
                module, name = factory.split(':', 1)
                self.bindings[kind] = getattr(importlib.import_module(module), name)(self.cfg)
            else:
                self.bindings[kind] = PromptBinding(kind, self.cfg)
        return self.bindings[kind]

    async def _reset(self, state):
        eid = state['episode_id']
        packet = await asyncio.to_thread(self.envs[eid].reset, state['spec'])
        archive = self.archives[eid]
        public = await asyncio.to_thread(archive.observation, 0, packet)
        binding = self._binding(state)
        map_sources = None
        if self.cfg.memory_representation == 'egocentric_map':
            import hashlib
            import inspect
            from . import egocentric_summary
            from vlm_miniworld_lora_ppo import exploration_map
            map_sources = {}
            for module in (egocentric_summary, exploration_map):
                path = Path(inspect.getfile(module)).resolve()
                map_sources[module.__name__] = {'path': str(path),
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        snapshot = None
        if self.framework is not None:
            self.framework.reset(state)
        if self.cfg.uses_landmark_writer:
            from .slot_binding import SlotBank
            from .slot_context import SlotSession
            domain = state['spec']['environment']
            bank_key = (domain, state['spec'].get('memory_stream', ''))
            bank = self.slot_banks.get(bank_key)
            if bank is None and self.cfg.memory_representation == 'slot':
                if self.slot_encoder is None and self.cfg.slot_encoder_backend == "hf_truncated_vlm":
                    from .vlm_embedder import VLMAlignedEncoder

                    self.slot_encoder = VLMAlignedEncoder(
                        self.cfg.slot_encoder_model_path, self.cfg.slot_encoder_layer,
                        self.cfg.slot_encoder_device,
                    )
                bank = SlotBank(self.cfg.slot_updates, self.cfg.slot_replay_capacity,
                                self.cfg.slot_replay_samples,
                                merge_threshold=self.cfg.slot_merge_threshold,
                                encoder=self.slot_encoder,
                                schema_merge_threshold=self.cfg.slot_schema_merge_threshold,
                                landmark_merge_threshold=self.cfg.slot_landmark_merge_threshold,
                                spatial_merge_floor=self.cfg.slot_spatial_merge_floor)
                if self.cfg.slot_scope == 'continual':
                    if self.cfg.slot_warm_start_path:
                        import re
                        import torch
                        warm_path = Path(self.cfg.slot_warm_start_path)
                        if warm_path.is_dir():
                            stream = bank_key[1]
                            base = re.sub(r'-s\d+$', '', stream)
                            warm_path = warm_path / f'{base}.pt'
                        warm = torch.load(warm_path, weights_only=False)
                        bank.load_state_dict(warm)
                        self.archives[eid].event('slot_warm_start',
                                                 {'nodes': len(bank.nodes), 'edges': len(bank.outgoing),
                                                  'optimizer_steps': bank.optimizer_steps,
                                                  'path': str(warm_path)})
                    self.slot_banks[bank_key] = bank
            action_hint = self.cfg.slot_actions
            if action_hint is None:
                action_hint = ['LEFT', 'RIGHT', 'FORWARD'] if binding.mini else []
            env_cfg = (state['spec'].get('options') or {}).get('env_config') or {}
            grid_nav = domain in {'minigrid', 'fake_minigrid', 'fake_miniworld'} or (
                domain == 'miniworld'
                and bool(env_cfg.get('room_step'))
                and float(env_cfg.get('turn_step_deg', 0)) == 90.0
            )
            self.slot_sessions[eid] = SlotSession(
                eid, bank, self.cfg.slot_read_graph,
                self.cfg.slot_read_phase, action_hint, self.cfg.slot_episode_replay_passes,
                warmup_steps=self.cfg.slot_warmup_steps,
                schema_only=self.cfg.slot_encoder_backend == "schema_only" and bank is not None,
                goal_fixed_across_episodes=self.cfg.slot_goal_fixed_across_episodes,
                task_prefix=public.get('task', state['spec']['task']) or "",
                landmark_weight=self.cfg.slot_landmark_weight,
                macro_max_hops=self.cfg.slot_macro_max_hops,
                phase_ratio_gate=self.cfg.slot_phase_ratio_gate,
                grid_step_navigation=grid_nav,
                stitched_query=state['spec'].get('options', {}).get('navigation_protocol') == 'stitched_query',
                stitch_threshold=self.cfg.stitch_threshold,
            )
        if self.cfg.memory_enabled and binding.mini and self.cfg.memory_representation == 'structured':
            from vlm_miniworld_lora_ppo.nav_memory import empty_snapshot
            snapshot = empty_snapshot()
        await asyncio.to_thread(write_json, archive.root / 'manifest.json',
            {'episode': state['spec'], 'lease': state['lease'],
             'prompt_source': binding.source_path, 'prompt_source_sha256': binding.source_sha256,
             'map_sources': map_sources,
             'runtime_config': self.cfg.to_dict()})
        return {'step': 0, 'observation': public, 'task_text': public.get('task', state['spec']['task']),
                'session_id': packet['session_id'], 'memory_snapshot': snapshot, 'memory_version': 0,
                'memory_used_ids': [], 'memory_cursor': 0, 'memory_retry_at': 0,
                'memory_batch_range': None, 'memory_skipped': [], 'decision': None,
                'repairs': 0, 'validation_error': None, 'validation_kind': None,
                'parse_errors': {}, 'recovered': False, 'reasoning_only_truncation': 0,
                'fallback_used': False, 'terminated': False, 'truncated': False,
                'started_at': time.time(), 'end_reason': None, 'success': False,
                'total_reward': 0., 'requests': 0, 'prompt_tokens': 0, 'completion_tokens': 0}

    async def _memory_check(self, state):
        batch = None
        if self.framework is not None:
            return {'memory_batch_range': None}
        if self.cfg.uses_landmark_writer:
            session = self.slot_sessions[state['episode_id']]
            if session.indexed_through < 0 or state['step'] - state['memory_cursor'] >= self.cfg.memory_batch:
                batch = [state['memory_cursor'], state['step']]
            return {'memory_batch_range': batch}
        if (self.cfg.memory_enabled and self.cfg.memory_representation == 'structured'
                and state['step'] >= state['memory_retry_at']):
            end = self._binding(state).eligible_end(state['step'])
            if end - state['memory_cursor'] >= self.cfg.memory_batch:
                batch = [state['memory_cursor'], state['memory_cursor'] + self.cfg.memory_batch]
        return {'memory_batch_range': batch}

    async def _generate(self, state, purpose, messages, audit_messages, options):
        archive = self.archives[state['episode_id']]
        req = Request(messages, audit_messages, Lease(**state['lease']), purpose, options,
            {'episode_id': state['episode_id'], 'step': state['step'],
             'environment': state['spec']['environment'], 'batch_range': state['memory_batch_range']})
        await asyncio.to_thread(archive.event, 'request',
            {'purpose': purpose, 'step': state['step'], 'messages': audit_messages,
             'lease': state['lease'], 'options': asdict(options), 'metadata': req.metadata})
        try:
            result = await self.inference.submit(req)
        except Exception as exc:
            await asyncio.to_thread(archive.event, 'request_error',
                {'purpose': purpose, 'step': state['step'], 'error': str(exc)})
            raise
        await asyncio.to_thread(archive.event, 'generation',
            {'purpose': purpose, 'step': state['step'], **asdict(result)})
        return result

    async def _memory_write(self, state):
        if self.cfg.uses_landmark_writer:
            return await self._slot_write(state)
        binding = self._binding(state)
        archive = self.archives[state['episode_id']]
        repair = None
        totals = {'requests': state['requests'], 'prompt_tokens': state['prompt_tokens'],
                  'completion_tokens': state['completion_tokens']}
        for attempt in range(2):
            result = None
            try:
                messages, audit = await asyncio.to_thread(binding.summary, archive, state, repair)
                totals['requests'] += 1
                result = await self._generate(state, 'memory' if attempt == 0 else 'memory_repair',
                                              messages, audit, self.cfg.summarizer)
                totals['prompt_tokens'] += result.prompt_tokens
                totals['completion_tokens'] += result.completion_tokens
                patch = None
                if binding.mini:
                    patch, dropped = binding.sanitize_memory(result.final_text, state)
                    if dropped:
                        archive.event('memory_sanitized',
                                      {'range': state['memory_batch_range'], 'dropped': dropped})
                snapshot, version, used_ids = binding.accept_memory(result.final_text, state, patch)
                archive.event('memory_commit', {'range': state['memory_batch_range'],
                    'version_before': state['memory_version'], 'version_after': version, 'snapshot': snapshot})
                return {**totals, 'memory_snapshot': snapshot, 'memory_version': version,
                        'memory_used_ids': used_ids, 'memory_cursor': state['memory_batch_range'][1],
                        'memory_batch_range': None}
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
                archive.event('memory_failure', {'range': state['memory_batch_range'],
                                                'attempt': attempt, 'error': error})
                repair = {'raw': result.final_text, 'problems': [error]} if result is not None else None
        update = {**totals, 'memory_batch_range': None,
                  'memory_retry_at': state['step'] + self.cfg.memory_batch}
        if self.cfg.memory_failure_policy == 'skip':
            update['memory_cursor'] = state['memory_batch_range'][1]
            update['memory_skipped'] = state['memory_skipped'] + [state['memory_batch_range']]
        return update

    async def _slot_write(self, state):
        from .episodic_summary.writer import Settings, SummaryWriter, empty_memory
        session = self.slot_sessions[state['episode_id']]
        archive = self.archives[state['episode_id']]
        start, end = state['memory_batch_range']
        await asyncio.to_thread(session.ingest, archive, end)
        totals = {key: state[key] for key in ('requests', 'prompt_tokens', 'completion_tokens')}
        backend = self.registry.endpoints[state['lease']['endpoint_name']].backend

        async def generate(messages, schema):
            body = dict(self.cfg.summarizer.extra_body)
            if backend == 'sglang':
                body['response_format'] = {'type': 'json_schema', 'json_schema': {
                    'name': 'observation_patch', 'schema': schema, 'strict': True}}
            else:
                body['structured_outputs'] = {'json': schema}
            audit = [{**m, 'content': [item for item in m['content'] if item['type'] != 'image_url']}
                     if isinstance(m['content'], list) else m for m in messages]
            totals['requests'] += 1
            response = await self._generate(state, 'slot_writer', messages, audit,
                                            replace(self.cfg.summarizer, extra_body=body))
            totals['prompt_tokens'] += response.prompt_tokens
            totals['completion_tokens'] += response.completion_tokens
            return response

        writer = SummaryWriter(generate, Settings(prompt_version=self.cfg.slot_prompt_version, max_frames=end - start + 1))
        from .shared_summary import window_digest

        digest = await asyncio.to_thread(window_digest, archive, state['task_text'], start, end)
        cached = (self.summary_source.lookup(state['episode_id'], start, end, digest)
                  if self.summary_source else None)
        if cached is None:
            result = await writer.write_window(session.trace(state), start, end, empty_memory())
        else:
            result = {'patch': cached['patch'], 'committed': cached['summary_accepted'],
                      'allowed': set(cached['allowed']), 'error': cached['error']}
        patch = result.get('patch') if result['committed'] else None
        stats = await asyncio.to_thread(session.commit, start, end, patch, result['allowed'], state['step'])
        await asyncio.to_thread(archive.event, 'slot_write',
                                {'range': [start, end], 'written_at': state['step'],
                                 'summary_accepted': result['committed'], 'error': result['error'],
                                 'binding': stats, 'patch': patch, 'allowed': sorted(result['allowed']),
                                 'window_sha256': digest, 'summary_reused': cached is not None})
        return {**totals, 'memory_cursor': end, 'memory_batch_range': None,
                'memory_version': state['memory_version'] + 1}

    async def _memory_fetch(self, state):
        if state['observation'].get('forced_action'):
            return {'slot_context': {}}
        session = self.slot_sessions[state['episode_id']]
        archive = self.archives[state['episode_id']]
        await asyncio.to_thread(session.ingest, archive, state['step'])
        context, ranking = await asyncio.to_thread(session.fetch, state['step'], state['task_text'],
                                                   self.cfg.window)
        if (session.stitched_query and self.cfg.memory_representation == 'landmark_summary'):
            key = (state['spec']['environment'], state['spec']['memory_stream'])
            demonstrations = self.stitched_demonstrations.get(key, [])
            context['demonstrations'] = [{k: v for k, v in demo.items() if k != 'landmarks'}
                                         for demo in demonstrations]
            # Interleave both demos' landmarks so one long demonstration does not
            # consume the budget before the other contributes evidence.
            from itertools import zip_longest

            context['demonstration_landmarks'] = [
                {'episode_id': demo['episode_id'], **item}
                for items in zip_longest(*(demo['landmarks'] for demo in demonstrations))
                for demo, item in zip(demonstrations, items, strict=True)
                if item is not None
            ]
        from .slot_context import attach_context

        packed = attach_context([{'role': 'user', 'content': '\nmemory = null'}],
                                context, self.cfg.memory_bytes)
        await asyncio.to_thread(archive.event, 'memory_fetch',
                                {'step': state['step'], 'version': state['memory_version'],
                                 'context': context, 'ranking': ranking, 'budgeted_memory_message': packed[0]['content']})
        return {'slot_context': context}

    def _attach_slot_context(self, state, messages, audit):
        if not self.cfg.uses_landmark_writer:
            return messages, audit
        from .slot_context import attach_context
        return tuple(attach_context(source, state['slot_context'], self.cfg.memory_bytes)
                     for source in (messages, audit))

    async def _actor(self, state):
        forced = state['observation'].get('forced_action')
        if forced:
            archive = self.archives[state['episode_id']]
            await asyncio.to_thread(archive.event, 'environment_action', {'step': state['step'], 'action': forced})
            result = Generation(json.dumps({'action': forced}), finish_reason='environment_action')
            return {'generation': asdict(result), 'repairs': 0}
        binding = self._binding(state)
        messages, audit = await asyncio.to_thread(
            binding.actor, self.archives[state['episode_id']], state)
        messages, audit = self._attach_slot_context(state, messages, audit)
        result = await self._generate(state, 'actor', messages, audit, binding.actor_options())
        reasoning_only = int(binding.actor_options().thinking and result.finish_reason == 'length'
                             and not result.final_text.strip())
        return {'generation': asdict(result), 'repairs': 0, 'requests': state['requests'] + 1,
                'prompt_tokens': state['prompt_tokens'] + result.prompt_tokens,
                'completion_tokens': state['completion_tokens'] + result.completion_tokens,
                'reasoning_only_truncation': state['reasoning_only_truncation'] + reasoning_only}

    async def _validate(self, state):
        archive = self.archives[state['episode_id']]
        try:
            action, payload = self._binding(state).validate_action(state['generation']['final_text'], state)
            return {'decision': {'action': action, 'payload': payload}, 'validation_error': None,
                    'validation_kind': None,
                    'recovered': state['recovered'] or state['repairs'] > 0}
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            kind = getattr(exc, 'kind', type(exc).__name__)
            errors = {**state['parse_errors'], kind: state['parse_errors'].get(kind, 0) + 1}
            archive.event('invalid_output', {'step': state['step'], 'error': error, 'kind': kind})
            update = {'decision': None, 'validation_error': error, 'validation_kind': kind,
                      'parse_errors': errors}
            if state['repairs'] >= self.cfg.recovery_retries:
                if self.cfg.fallback_action:
                    archive.event('fallback_action', {'step': state['step'],
                                                      'action': self.cfg.fallback_action})
                    update.update(decision={'action': self.cfg.fallback_action,
                                            'payload': {'fallback': True}},
                                  validation_error=None, fallback_used=True,
                                  recovered=state['recovered'])
                else:
                    update['end_reason'] = 'format_failure'
            return update

    async def _repair(self, state):
        repair = {'text': state['generation']['final_text'],
                  'error': state.get('validation_kind') or ''}
        messages, audit = await asyncio.to_thread(
            self._binding(state).actor, self.archives[state['episode_id']], state, repair)
        messages, audit = self._attach_slot_context(state, messages, audit)
        result = await self._generate(state, 'actor_repair', messages, audit,
                                      self._binding(state).actor_options())
        return {'generation': asdict(result), 'repairs': state['repairs'] + 1,
                'requests': state['requests'] + 1,
                'prompt_tokens': state['prompt_tokens'] + result.prompt_tokens,
                'completion_tokens': state['completion_tokens'] + result.completion_tokens}

    async def _execute(self, state):
        eid, index = state['episode_id'], state['step']
        action = state['decision']['action']
        packet = await asyncio.to_thread(self.envs[eid].step, eid, str(index), action)
        if packet['session_id'] != state['session_id']:
            raise RuntimeError("environment session changed; checkpoint alone cannot restore a world")
        archive = self.archives[eid]
        after = await asyncio.to_thread(archive.observation, index + 1, packet)
        components = {'native': float(packet['reward'])}
        for hook in self.reward_hooks:
            for name, value in hook(state['observation'], action, after, packet['audit']).items():
                if name in components or not math.isfinite(float(value)):
                    raise ValueError('reward hook returned a duplicate or nonfinite component')
                components[name] = float(value)
        record = {'index': index, 'before': state['observation'], 'action': action, 'after': after,
                  'audit': packet['audit'], 'reward_components': components,
                  'terminated': bool(packet['terminated']), 'truncated': bool(packet['truncated']),
                  'collector_truncated': index + 1 >= state['spec']['max_steps'] and not (packet['terminated'] or packet['truncated']),
                  'lease': state['lease'], 'generation': state['generation'], 'decision': state['decision']}
        record = await asyncio.to_thread(archive.transition, index, record)
        if self.trajectory_sink:
            await self.trajectory_sink.write(eid, record)
        success = bool(packet['audit'].get('success', False))
        done = packet['terminated'] or packet['truncated'] or index + 1 >= state['spec']['max_steps']
        reason = ('success' if success else 'environment_end' if packet['terminated'] else 'budget_truncated') if done else None
        if self.framework is not None:
            stats = await asyncio.to_thread(self.framework.write, state, action, packet['reward'], done)
            await asyncio.to_thread(archive.event, 'slot_write', {'step': index + 1, 'binding': stats})
        if done and packet['audit'].get('reason') not in {None, 'continue'}:
            reason = packet['audit']['reason']
        return {'step': index + 1, 'observation': after, 'success': success,
                'total_reward': state['total_reward'] + sum(components.values()),
                'terminated': bool(packet['terminated']), 'truncated': bool(packet['truncated']),
                'end_reason': reason}

    async def _finish(self, state):
        archive = self.archives[state['episode_id']]
        slot = None
        if self.cfg.uses_landmark_writer:
            session = self.slot_sessions[state['episode_id']]
            if session.indexed_through < state['step']:
                state = {**state, **await self._slot_write(
                    {**state, 'memory_batch_range': [state['memory_cursor'], state['step']]})}
            consolidation = await asyncio.to_thread(session.consolidate)
            if consolidation is not None:
                await asyncio.to_thread(archive.event, 'slot_consolidate', consolidation)
            memory = await asyncio.to_thread(session.export)
            options = state['spec'].get('options', {})
            if (options.get('navigation_protocol') == 'stitched_demo'
                    and self.cfg.memory_representation == 'landmark_summary' and state['success']):
                key = (state['spec']['environment'], state['spec']['memory_stream'])
                # Linear, public event history. Each record can be packed independently.
                demo = {'episode_id': state['episode_id'],
                        'actions': [receipt.action for receipt in session.actions],
                        'landmarks': [{'step': i, 'landmarks': items}
                                      for i, items in sorted(session.landmarks.items())]}
                if options.get('stitched_role') == 'demo2' and session.actions:
                    demo['endpoint_feedback'] = session.actions[-1].feedback
                self.stitched_demonstrations.setdefault(key, []).append(demo)
            if self.cfg.memory_representation == 'slot':
                slot = memory
            name = 'slot_memory.json' if slot is not None else 'landmark_summary.json'
            await asyncio.to_thread(write_json, archive.root / name, memory)
        result = {key: state[key] for key in ('episode_id', 'step', 'success', 'end_reason', 'total_reward',
                  'requests', 'prompt_tokens', 'completion_tokens', 'memory_version', 'memory_cursor', 'memory_skipped', 'lease',
                  'terminated', 'truncated', 'fallback_used')}
        result['training_logprobs_available'] = self.cfg.action_mode == 'logit' and state['step'] > 0 and all(
            self._binding(state).has_candidate_scores(
                archive.read_transition(i).get('generation', {}))
            for i in range(state['step']))
        result['memory_representation'] = self.cfg.memory_representation if self.cfg.memory_enabled else 'none'
        if self.framework is not None:
            result['slot_binding'] = await asyncio.to_thread(self.framework.finish, state)
            result['slot_invocation_mode'] = self.cfg.slot_invocation_mode
        if slot is not None:
            result['slot_binding'] = {'scope': self.cfg.slot_scope, **slot['binding'],
                                      'trained_edges': slot['trained_edges']}
        if self.cfg.memory_representation == 'egocentric_map':
            result['map_summary_frames'] = state['step'] + 1
            result['map_summary_through_step'] = state['observation']['summary_map']['through_step']
        initial = (await asyncio.to_thread(archive.read_observation, 0))['audit'].get('score')
        final = (await asyncio.to_thread(archive.read_observation, state['step']))['audit'].get('score')
        result.update(initial_score=initial, final_score=final, score=final,
                      score_delta=final - initial if initial is not None and final is not None else None,
                      wall_sec=time.time() - state['started_at'],
                      protocol={'recovered': state['recovered'],
                                'parse_errors': state['parse_errors'],
                                'reasoning_only_truncation': state['reasoning_only_truncation']},
                      generation={'requests': state['requests'],
                                  'prompt_tokens': state['prompt_tokens'],
                                  'completion_tokens': state['completion_tokens']})
        await asyncio.to_thread(write_json, archive.root / 'result.json', result)
        return {}

    async def run(self, episodes: list[Episode]):
        if self.running:
            raise RuntimeError('a runtime may run only one suite at a time')
        if len({e.episode_id for e in episodes}) != len(episodes):
            raise ValueError('duplicate episode ids')
        if any(e.max_steps <= 0 for e in episodes):
            raise ValueError('max_steps must be positive')
        if any(e.environment == 'crafter' and not e.options.get('factory') for e in episodes):
            if self.framework is None or not all(
                self.framework.same_seed_crafter(asdict(e))
                for e in episodes if e.environment == 'crafter' and not e.options.get('factory')
            ):
                raise ValueError('Native Crafter in LangGraph requires the within-seed Slot bridge')
        if (self.cfg.memory_representation == 'egocentric_map' and
                any(e.environment != 'miniworld' for e in episodes)):
            raise ValueError('egocentric_map supports only native MiniWorld episodes')
        if any((self.output / 'episodes' / e.episode_id).exists() for e in episodes):
            raise FileExistsError('episode id already exists in this run')
        await self.setup()
        self.running = True
        continual = self.cfg.memory_representation == 'slot' and self.cfg.slot_scope == 'continual'
        queues = {}
        for spec in episodes:
            key = (('stream', spec.memory_stream) if continual or spec.memory_stream
                   else ('episode', spec.episode_id))
            if self.framework is not None and self.framework.same_seed_crafter(asdict(spec)):
                key = self.framework.stream_key(asdict(spec))
            queues.setdefault(key, []).append(spec)
        queue = asyncio.Queue()
        for stream in queues.values():
            queue.put_nowait(stream)
        workers = min(self.cfg.environment_workers, len(queues))
        # Artifact writes and environment RPCs go through to_thread; a single
        # event loop previously serialized all lanes on the object-store mount.
        executor = ThreadPoolExecutor(max_workers=max(32, min(128, workers * 2)),
                                      thread_name_prefix='mw-io')
        asyncio.get_running_loop().set_default_executor(executor)
        for _ in range(workers):
            queue.put_nowait(None)
        results = {}
        started = time.monotonic()

        async def scheduled():
            while (stream := await queue.get()) is not None:
                for spec in stream:
                    yield spec

        async def lane():
            env = None
            signature = None
            try:
                async for spec in scheduled():
                    eid = spec.episode_id
                    init_options = {k: v for k, v in spec.options.items()
                                    if k in {'asset_dir', 'jar', 'java_bin', 'simplifications', 'env_config', 'dependency_path', 'factory', 'success_after', 'receipt_cache_size', 'alfworld_config', 'alfworld_eval', 'navigation_protocol'}}
                    if self.cfg.memory_representation == 'egocentric_map':
                        init_options.update(memory_representation='egocentric_map',
                                            map_max_pixels=self.cfg.map_max_pixels)
                    key = json.dumps([spec.environment, init_options], sort_keys=True)
                    lease = None
                    try:
                        if env is None or signature != key:
                            if env:
                                await asyncio.to_thread(env.close)
                            env, signature = EnvProcess(spec.environment, init_options), key
                        self.archives[eid] = EpisodeArchive(self.output, eid,
                                                            cache_size=self.cfg.window + 8)
                        self.envs[eid] = env
                        lease = self.registry.acquire(eid)
                        await self.graph.ainvoke({'episode_id': eid, 'spec': asdict(spec), 'lease': asdict(lease)},
                            {'configurable': {'thread_id': eid}, 'recursion_limit': spec.max_steps * (14 if self.framework is not None else 8) + 100})
                        results[eid] = json.loads(await asyncio.to_thread(
                            (self.archives[eid].root / 'result.json').read_text))
                    except Exception as exc:
                        results[eid] = {'episode_id': eid, 'success': False, 'end_reason': 'infra_error',
                                        'error': f'{type(exc).__name__}: {exc}'}
                        if eid in self.archives:
                            folder = self.archives[eid].root
                            steps = len(list((folder / 'transitions').glob('*.json')))
                            results[eid]['step'] = steps
                            results[eid]['unarchived_execution_possible'] = len(list((folder / 'observations').glob('*.json'))) > steps + 1
                            write_json(self.archives[eid].root / 'result.json', results[eid])
                        if env:
                            await asyncio.to_thread(env.close)
                        env, signature = None, None
                    finally:
                        self.registry.release(eid)
                        session = self.slot_sessions.pop(eid, None)
                        if continual and session is not None:
                            session.bank.finish_episode()
                        if (spec.options or {}).get('navigation_protocol') == 'stitched_query':
                            key = (spec.environment, spec.memory_stream)
                            self.stitched_demonstrations.pop(key, None)
                            self.slot_banks.pop(key, None)
                        if self.framework is not None:
                            self.framework.episodes.pop(eid, None)
                        self.envs.pop(eid, None)
                        self.archives.pop(eid, None)
            finally:
                if env:
                    await asyncio.to_thread(env.close)

        try:
            await asyncio.gather(*(lane() for _ in range(workers)))
            await self.inference.drain()
        finally:
            self.running = False
        wall = time.monotonic() - started
        ordered = [results[e.episode_id] for e in episodes]
        summary = {'episodes': len(ordered), 'successes': sum(r['success'] for r in ordered),
                   'actual_wall_seconds': wall, 'transitions': sum(r.get('step', 0) for r in ordered),
                   'environment_workers': workers, 'scheduled_streams': len(queues),
                   'infra_errors': sum(r['end_reason'] == 'infra_error' for r in ordered),
                   'inference': self.inference.metrics, 'results': ordered}
        if self.cfg.memory_representation == 'slot':
            summary['slot_binding'] = {key: sum(r.get('slot_binding', {}).get(key, 0) for r in ordered)
                                       for key in ('optimizer_steps', 'fresh_optimizer_steps', 'replay_passes',
                                                   'trained_edges', 'phase_reads',
                                                   'transition_reads', 'phase_reranked_reads',
                                                   'phase_gated_reads',
                                                   'cross_episode_replayed_edges')}
        summary['transitions_per_second'] = summary['transitions'] / wall if wall else 0
        write_json(self.output / 'summary.json', summary)
        return summary

    async def update_weights(self, endpoint_name, new_version, loader):
        if self.running:
            raise RuntimeError('weight updates are only allowed between rollout suites')
        await self.inference.drain()
        await self.registry.publish(endpoint_name, new_version, loader)

    async def close(self):
        if self.running:
            raise RuntimeError('finish/cancel the rollout suite before closing the runtime')
        dump_dir = os.environ.get('SLOT_BANK_DUMP_DIR')
        if dump_dir and self.slot_banks:
            import torch
            dump_path = Path(dump_dir)
            dump_path.mkdir(parents=True, exist_ok=True)
            meta = {}
            for (domain, stream), bank in sorted(self.slot_banks.items()):
                file = dump_path / f'{stream}.pt'
                torch.save(bank.state_dict(), file)
                meta[stream] = {'domain': domain, 'nodes': len(bank.nodes),
                                'edges': len(bank.outgoing),
                                'optimizer_steps': bank.optimizer_steps, 'file': file.name}
            (dump_path / 'banks_meta.json').write_text(json.dumps(meta, indent=2))
            print(f'[runtime] dumped {len(meta)} slot banks to {dump_path}', flush=True)
        await self.inference.close()
        if self.checkpoint_context:
            await self.checkpoint_context.__aexit__(None, None, None)
