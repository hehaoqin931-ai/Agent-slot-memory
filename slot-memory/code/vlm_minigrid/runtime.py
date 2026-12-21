import asyncio
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
from pathlib import Path
import time

from cognitive_map_e0sem.agent_runtime.async_engine import MockAsyncEngine, VLLMAsyncEngine

from .env_pool import EnvPool
from . import p0


MISSION = 'use the key to open the door and then get to the goal'
ENV_ACTION_NAMES = ['left', 'right', 'forward', 'pickup', 'drop', 'toggle', 'done']


class ActionEngine(VLLMAsyncEngine):
    def __init__(self, model_path, **kwargs):
        super().__init__(model_path, **kwargs)
        from vllm.sampling_params import StructuredOutputsParams
        self.structured_outputs = StructuredOutputsParams

    async def generate(self, system, user, images=None, max_tokens=None, allowed_actions=None):
        prompt = self._render(system, user, images, demos=None)
        options = {'temperature': 0.0, 'max_tokens': max_tokens or self.max_tokens}
        if allowed_actions is not None:
            options['structured_outputs'] = self.structured_outputs(
                choice=[f'Action: {action}' for action in allowed_actions])
        params = self.SamplingParams(**options)
        last = None
        async for output in self.engine.generate(prompt=prompt, sampling_params=params,
                                               request_id=f'req-{next(self.ids)}'):
            last = output
        self.n_done += 1
        if not last or not last.outputs:
            return '', 0
        output = last.outputs[0]
        token_ids = getattr(output, 'token_ids', None)
        return output.text, len(token_ids) if token_ids is not None else 0


class MockActionEngine(MockAsyncEngine):
    async def generate(self, system, user, images=None, max_tokens=None, allowed_actions=None):
        if allowed_actions is None:
            text = json.dumps({'check': 'The local sensors and feedback are available.',
                               'subgoal': 'explore',
                               'next': 'Use the current observation to choose a useful move.'})
            self.n_done += 1
            return text, len(text.split())
        _, action = await super().generate(system, user, images, max_tokens)
        text = f'Action: {ENV_ACTION_NAMES[action]}'
        return text, len(text.split())


def build_engine(kind, model_path=None, **kwargs):
    if kind == 'mock':
        return MockActionEngine(**kwargs)
    if kind == 'vllm':
        return ActionEngine(model_path, **kwargs)
    raise ValueError(kind)


def outcome_of(prev, cur, action):
    if action == 0:
        return 'turned left'
    if action == 1:
        return 'turned right'
    if action == 2:
        return 'moved' if cur[:2] != prev[:2] else 'blocked'
    if action == 3:
        if cur[3] and not prev[3]:
            return 'got key'
        return 'already carrying' if prev[3] else 'nothing to pickup'
    if action == 5:
        if not prev[4] and cur[4]:
            return 'opened door'
        if prev[4] and not cur[4]:
            return 'closed door'
        if not prev[5] and cur[5]:
            return 'unlocked door'
        return 'nothing to toggle'
    return 'no-op'


async def run(n_envs=32, n_workers=8, engine_kind='mock', model_path=None,
              cap=256, target_episodes=500, enable_thinking=False, max_tokens=128,
              out=None, save_images=True, tile=32, max_num_seqs=256, max_model_len=8192,
              reflection_enabled=True, reflection_max_tokens=96, reflection_interval=30,
              reflection_stall_steps=3, reflection_collision_cooldown=10,
              max_reflections_per_episode=16):
    if enable_thinking:
        raise ValueError('P0 preserves thinking off')
    if reflection_max_tokens < 1 or reflection_interval < 1 or reflection_stall_steps < 1:
        raise ValueError('Reflection budgets and trigger thresholds must be positive')
    if reflection_collision_cooldown < 1 or max_reflections_per_episode < 0:
        raise ValueError('Reflection cooldown must be positive and call cap nonnegative')
    kwargs = {'enable_thinking': False}
    if engine_kind == 'vllm':
        kwargs.update(max_tokens=max_tokens, max_num_seqs=max_num_seqs,
                      max_model_len=max_model_len)
    engine = build_engine(engine_kind, model_path, **kwargs)
    counters = dict.fromkeys(('steps', 'episodes', 'success', 'valid', 'action_valid',
                             'rejected', 'forward_attempts', 'forward_success',
                             'pickup_attempts', 'pickup_success', 'reflection_calls',
                             'action_output_tokens', 'reflection_tokens', 'reflection_invalid',
                             'reflection_suppressed_budget'), 0)
    counters['reflection_trigger_counts'] = {}
    seeds = iter(range(target_episodes))
    episodes = []
    handles = {}
    root = Path(out) if out else None
    if root:
        root.mkdir(parents=True, exist_ok=True)
        if save_images:
            (root / 'images').mkdir(exist_ok=True)
        meta = {'system': p0.SYSTEM, 'mission': MISSION,
                'config': {'n_envs': n_envs, 'n_workers': n_workers,
                           'engine_kind': engine_kind, 'model_path': model_path,
                           'cap': cap, 'target_episodes': target_episodes, 'tile': tile,
                           'enable_thinking': False, 'max_tokens': max_tokens,
                           'reflection': {
                               'enabled': reflection_enabled,
                               'trigger_policy': '3 consecutive no-progress actions; blocked move or failed interaction; every 30 decision steps',
                               'stall_steps': reflection_stall_steps,
                               'periodic_interval': reflection_interval,
                               'collision_cooldown': reflection_collision_cooldown,
                               'max_calls_per_episode': max_reflections_per_episode,
                               'max_output_tokens': reflection_max_tokens,
                               'schema': {'check': 'grounded evidence',
                                          'subgoal': ['get_key', 'unlock_door', 'reach_goal', 'explore'],
                                          'next': 'one concise immediate intention'},
                               'privileged_trigger_signal': 'environment outcome only; exact coordinates are not included in either model prompt',
                           },
                           'save_images': save_images, 'self_marker': False,
                           'n_demos': 0, 'external_map': False,
                           'action_names': p0.ACTION_NAMES,
                           'action_ids': p0.ACTION_IDS,
                           'seed_scheme': 'paired seeds 0..target_episodes-1',
                           'observation_source': 'local visibility-masked symbols plus inventory sensor',
                           'action_selection': 'vLLM structured choice over current allowed actions',
                           'invalid_output_policy': 'record rejection; internal no-op, no directional fallback'},
                'timestamp': datetime.datetime.now().isoformat()}
        (root / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    pool = EnvPool(n_envs, n_workers, tile=tile)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=n_workers * 2)

    def write_step(index, record, image):
        if index not in handles:
            handles[index] = (root / f'env_{index:03d}.jsonl').open('w', encoding='utf-8')
        if record['obs_ref']:
            from PIL import Image
            Image.fromarray(image).save(root / record['obs_ref'])
        handles[index].write(json.dumps(record) + '\n')
        handles[index].flush()

    async def agent(index):
        while True:
            episode = next(seeds, None)
            if episode is None:
                return
            obs, state = await loop.run_in_executor(executor, pool.reset_one, index, episode)
            history = []
            reward_sum = 0.0
            reflection = None
            reflection_reasons_in = []
            no_progress_streak = 0
            stall_armed = True
            last_collision_trigger_step = -reflection_collision_cooldown
            last_interaction_trigger_step = -reflection_collision_cooldown
            episode_reflection_calls = 0
            episode_action_tokens = 0
            episode_reflection_tokens = 0
            episode_reflection_invalid = 0
            episode_trigger_counts = {}
            valid_count, accepted_count, rejected_count = 0, 0, 0
            forward_attempts, forward_success, pickup_attempts, pickup_success = 0, 0, 0, 0
            success, door_opened = False, False
            for step in range(cap):
                view, context = obs.image, obs.context
                reflection_used = reflection
                reflection_triggered_previous = list(reflection_reasons_in)
                user = p0.build_step(MISSION, history, step, context, reflection=reflection_used)
                text, action_tokens = await engine.generate(
                    p0.SYSTEM, user, [view], max_tokens=max_tokens,
                    allowed_actions=context['allowed_actions'])
                action_tokens = max(int(action_tokens), 0)
                episode_action_tokens += action_tokens
                counters['action_output_tokens'] += action_tokens
                requested, valid = p0.parse_action(text)
                accepted = valid and requested in context['allowed_actions']
                reason = (None if accepted else
                          'invalid action output' if not valid else
                          context['blocked_actions'].get(requested, 'not a DoorKey task action'))
                # Keep rejected outputs in the trace without silently steering the agent.
                action = p0.ACTION_IDS[requested] if accepted else 6
                obs, reward, done, info = await loop.run_in_executor(executor, pool.step_one, index, action)
                outcome = outcome_of(state, info, action)
                actual_action = ENV_ACTION_NAMES[action]
                event = p0.feedback(actual_action, outcome, context)
                if not accepted:
                    event += f' (requested {requested or "unparseable"} rejected: {reason})'
                history = (history + [event])[-p0.HISTORY_K:]

                progress = outcome in ('moved', 'got key', 'unlocked door', 'opened door') or reward > 0
                if progress:
                    no_progress_streak = 0
                    stall_armed = True
                else:
                    no_progress_streak += 1
                trigger_reasons = []
                if (outcome == 'blocked' and
                        step - last_collision_trigger_step >= reflection_collision_cooldown):
                    trigger_reasons.append('collision')
                    last_collision_trigger_step = step
                if (outcome in ('nothing to pickup', 'nothing to toggle', 'already carrying') and
                        step - last_interaction_trigger_step >= reflection_collision_cooldown):
                    trigger_reasons.append('failed_interaction')
                    last_interaction_trigger_step = step
                if reflection_enabled and stall_armed and no_progress_streak >= reflection_stall_steps:
                    trigger_reasons.append('stalled')
                    stall_armed = False
                if reflection_enabled and (step + 1) % reflection_interval == 0:
                    trigger_reasons.append('periodic')

                reflection_after = None
                if reflection_enabled and trigger_reasons and not done and step + 1 < cap:
                    for trigger in trigger_reasons:
                        counters['reflection_trigger_counts'][trigger] = (
                            counters['reflection_trigger_counts'].get(trigger, 0) + 1)
                        episode_trigger_counts[trigger] = episode_trigger_counts.get(trigger, 0) + 1
                    if episode_reflection_calls < max_reflections_per_episode:
                        next_context = obs.context
                        reflection_user = p0.build_reflection(
                            MISSION, history, step + 1, next_context, trigger_reasons)
                        reflection_text, reflection_tokens = await engine.generate(
                            p0.REFLECTION_SYSTEM, reflection_user, [obs.image],
                            max_tokens=reflection_max_tokens, allowed_actions=None)
                        reflection = p0.parse_reflection(reflection_text)
                        reflection_reasons_in = list(trigger_reasons) if reflection is not None else []
                        episode_reflection_calls += 1
                        episode_reflection_tokens += reflection_tokens
                        counters['reflection_calls'] += 1
                        counters['reflection_tokens'] += reflection_tokens
                        if reflection is None:
                            episode_reflection_invalid += 1
                            counters['reflection_invalid'] += 1
                        reflection_after = {
                            'trigger_reasons': trigger_reasons,
                            'prompt': reflection_user,
                            'observation_context': next_context,
                            'observation_ref': (
                                f'images/env_{index:03d}_ep{episode:03d}_s{step + 1:03d}.png'
                                if root and save_images else None),
                            'raw': reflection_text,
                            'parsed': reflection,
                            'valid': reflection is not None,
                            'output_tokens': reflection_tokens,
                        }
                    else:
                        counters['reflection_suppressed_budget'] += 1
                        reflection = None
                        reflection_reasons_in = []
                        reflection_after = {'trigger_reasons': trigger_reasons,
                                            'suppressed': 'max_reflections_per_episode'}
                else:
                    reflection = None
                    reflection_reasons_in = []

                counters['steps'] += 1
                counters['valid'] += int(valid)
                counters['action_valid'] += int(accepted)
                counters['rejected'] += int(not accepted)
                valid_count += int(valid)
                accepted_count += int(accepted)
                rejected_count += int(not accepted)
                reward_sum += reward
                if action == 2:
                    forward_attempts += 1
                    forward_success += int(outcome == 'moved')
                    counters['forward_attempts'] += 1
                    counters['forward_success'] += int(outcome == 'moved')
                if action == 3:
                    pickup_attempts += 1
                    pickup_success += int(outcome == 'got key')
                    counters['pickup_attempts'] += 1
                    counters['pickup_success'] += int(outcome == 'got key')
                door_opened |= outcome == 'opened door'
                if root:
                    reference = f'images/env_{index:03d}_ep{episode:03d}_s{step:03d}.png' if save_images else None
                    record = {'env': index, 'episode': episode, 'seed': episode, 'step': step,
                              'thought': text, 'user': user, 'local_context': context,
                              'reflection_in': reflection_used,
                              'reflection_trigger_in': reflection_triggered_previous,
                              'reflection_after': reflection_after,
                              'allowed_actions': context['allowed_actions'], 'request_action': requested,
                              'rejected': not accepted, 'rejection_reason': reason,
                              'action': actual_action, 'action_idx': action, 'valid': valid,
                              'outcome': outcome, 'feedback': event, 'reward': reward, 'done': done,
                              'x': state[0], 'y': state[1], 'dir': state[2], 'has_key': state[3],
                              'door_open': state[4], 'door_unlocked': state[5], 'obs_ref': reference}
                    await loop.run_in_executor(executor, write_step, index, record, view)
                state = info
                if done:
                    success = reward > 0
                    break
            count = step + 1
            counters['episodes'] += 1
            counters['success'] += int(success)
            episodes.append({'env': index, 'episode': episode, 'seed': episode, 'steps': count,
                             'success': success, 'cum_reward': reward_sum,
                             'parse_rate': valid_count / count, 'action_valid_rate': accepted_count / count,
                             'rejected_actions': rejected_count,
                             'forward_attempts': forward_attempts, 'forward_success': forward_success,
                             'pickup_attempts': pickup_attempts, 'pickup_success': pickup_success,
                             'door_opened': door_opened,
                             'reflection_calls': episode_reflection_calls,
                             'action_output_tokens': episode_action_tokens,
                             'reflection_tokens': episode_reflection_tokens,
                             'reflection_invalid': episode_reflection_invalid,
                             'reflection_trigger_counts': episode_trigger_counts})

    started = time.monotonic()
    tasks = [asyncio.create_task(agent(index)) for index in range(n_envs)]
    try:
        await asyncio.gather(*tasks)
        if root:
            ordered = sorted(episodes, key=lambda row: row['episode'])
            (root / 'episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in ordered), encoding='utf-8')
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        executor.shutdown(wait=True)
        for handle in handles.values():
            handle.close()
        pool.close()
    elapsed = time.monotonic() - started
    print(json.dumps({'engine': engine_kind, 'p0': True, **counters,
                      'runtime_seconds': elapsed,
                      'agent_steps_per_second': counters['steps'] / max(elapsed, 1e-9),
                      'model_requests_per_second': (counters['steps'] + counters['reflection_calls']) /
                                                   max(elapsed, 1e-9)}), flush=True)
    return counters
