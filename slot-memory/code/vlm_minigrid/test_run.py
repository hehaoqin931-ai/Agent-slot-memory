import asyncio
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from cognitive_map_e0sem.agent_runtime.env_interface import MiniGridSandboxEnv
from cognitive_map_e0sem.agent_runtime.env_pool import OBJECT_TO_IDX, build_atlas, render
from . import p0, run as R


class P0Tests(unittest.TestCase):
    @staticmethod
    def partial(front=('empty', 'grey', 0), view=7):
        image = np.zeros((view, view, 3), dtype=np.uint8)
        image[..., 0] = OBJECT_TO_IDX['empty']
        name, color, state = front
        image[view // 2, view - 2] = (OBJECT_TO_IDX[name], p0.COLORS.index(color), state)
        return image

    def assert_partition(self, context, allowed):
        self.assertEqual(context['allowed_actions'], allowed)
        self.assertEqual(set(context['blocked_actions']), set(p0.ACTION_NAMES) - set(allowed))
        self.assertTrue(all(context['blocked_actions'].values()))
        self.assertEqual(set(context), {'front', 'visible_objects', 'inventory',
                                       'allowed_actions', 'blocked_actions', 'source'})

    def test_task_action_names_and_original_minigrid_ids(self):
        self.assertEqual(p0.ACTION_NAMES, ['left', 'right', 'forward', 'pickup', 'toggle'])
        self.assertEqual(p0.ACTION_IDS, {'left': 0, 'right': 1, 'forward': 2, 'pickup': 3, 'toggle': 5})
        for name in p0.ACTION_NAMES:
            self.assertEqual(p0.parse_action('Action: ' + name), (name, True))
        for forbidden in ('drop', 'done'):
            self.assertFalse(p0.parse_action('Action: ' + forbidden)[1])

    def test_front_uses_xy_index_and_does_not_modify_input(self):
        for view in (5, 7, 9):
            with self.subTest(view=view):
                partial = self.partial(('key', 'yellow', 0), view)
                partial[view - 2, view // 2] = (OBJECT_TO_IDX['wall'], 5, 0)
                original = partial.copy()
                context = p0.local_context(partial, None)
                self.assertEqual(context['front'], 'yellow key')
                self.assert_partition(context, ['left', 'right', 'pickup'])
                np.testing.assert_array_equal(partial, original)

    def test_closed_open_locked_doors_and_matching_inventory(self):
        inventories = [None, SimpleNamespace(type='key', color='yellow'),
                       SimpleNamespace(type='key', color='blue'),
                       SimpleNamespace(type='ball', color='yellow')]
        for state, label in ((0, 'open'), (1, 'closed'), (2, 'locked')):
            for inventory in inventories:
                with self.subTest(state=state, inventory=inventory):
                    context = p0.local_context(self.partial(('door', 'yellow', state)), inventory)
                    self.assertEqual(context['front'], 'yellow ' + label + ' door')
                    allowed = ['left', 'right'] + (['forward'] if state == 0 else [])
                    if state != 2 or (inventory is not None and inventory.type == 'key'
                                      and inventory.color == 'yellow'):
                        allowed.append('toggle')
                    self.assert_partition(context, allowed)
                    self.assertEqual(context['inventory'], None if inventory is None else
                                     {'type': inventory.type, 'color': inventory.color})

    def test_pickup_only_front_key_with_empty_hands(self):
        partial = self.partial(('key', 'yellow', 0))
        self.assert_partition(p0.local_context(partial, None), ['left', 'right', 'pickup'])
        for inventory in (SimpleNamespace(type='key', color='yellow'),
                          SimpleNamespace(type='ball', color='blue')):
            context = p0.local_context(partial, inventory)
            self.assert_partition(context, ['left', 'right'])
            self.assertIn('occupied', context['blocked_actions']['pickup'])
        for position in ((2, 5), (3, 4), (4, 3)):
            distant = self.partial()
            distant[position] = (OBJECT_TO_IDX['key'], 4, 0)
            context = p0.local_context(distant, None)
            self.assertTrue(any('yellow key' in item for item in context['visible_objects']))
            self.assert_partition(context, ['left', 'right', 'forward'])

    def test_unseen_wall_and_other_obstacles_are_not_passable(self):
        for name in ('unseen', 'wall', 'key', 'ball', 'box', 'lava'):
            with self.subTest(name=name):
                context = p0.local_context(self.partial((name, 'grey', 0)), None)
                expected = ['left', 'right', 'pickup'] if name == 'key' else ['left', 'right']
                self.assert_partition(context, expected)
        for name in ('empty', 'floor', 'goal'):
            with self.subTest(name=name):
                self.assert_partition(p0.local_context(self.partial((name, 'green', 0)), None),
                                      ['left', 'right', 'forward'])
        unseen = p0.local_context(self.partial(('unseen', 'grey', 0)), None)
        empty = p0.local_context(self.partial(), None)
        self.assertNotEqual(unseen['front'], empty['front'])
        self.assertRegex(unseen['front'], 'unseen|unknown')
        self.assertIn('forward', unseen['blocked_actions'])
        self.assertNotIn('forward', empty['blocked_actions'])

    def test_masked_cells_and_self_cell_do_not_leak_objects(self):
        partial = self.partial()
        partial[3, 6] = (OBJECT_TO_IDX['key'], 4, 0)
        partial[2, 4] = (OBJECT_TO_IDX['unseen'], 0, 0)
        partial[4, 3] = (OBJECT_TO_IDX['door'], 4, 2)
        partial[1, 2] = (OBJECT_TO_IDX['key'], 2, 0)
        context = p0.local_context(partial, SimpleNamespace(type='key', color='yellow'))
        self.assertEqual(context['inventory'], {'type': 'key', 'color': 'yellow'})
        self.assertCountEqual(context['visible_objects'], ['yellow locked door@(1,3)', 'blue key@(-2,4)'])
        self.assertNotIn('@(0,0)', ';'.join(context['visible_objects']))
        self.assertNotIn('yellow key@', ';'.join(context['visible_objects']))
        self.assertIn('visibility-masked', context['source'])
        partial[3, 6] = (OBJECT_TO_IDX['box'], 0, 0)
        self.assertEqual(p0.local_context(partial, SimpleNamespace(type='key', color='yellow')), context)
        # The symbol under the agent is not an inventory sensor.
        self.assertIsNone(p0.local_context(partial, None)['inventory'])

    def test_prompt_contains_sensor_context_and_only_five_executed_outcomes(self):
        history = [f'left->rotated OLD_{i}' for i in range(3)] + [
            'right->rotated', 'forward->moved', 'pickup->picked up key',
            'toggle->unlocked door', 'forward->entered open door']
        context = p0.local_context(self.partial(('door', 'yellow', 2)),
                                   SimpleNamespace(type='key', color='yellow'))
        original = list(history)
        text = p0.build_step('Enter the green goal.', history, 11, context)
        self.assertEqual(history, original)
        self.assertIn('yellow locked door', text)
        self.assertIn('yellow key', text)
        self.assertIn('left, right, toggle', text)
        self.assertIn('Step 11', text)
        self.assertNotIn('OLD_', text)
        for item in history[-5:]:
            self.assertIn(item, text)
        self.assertEqual(sorted(text.index(item) for item in history[-5:]),
                         [text.index(item) for item in history[-5:]])
        self.assertIn('(none)', p0.build_step('goal', [], 0, p0.local_context(self.partial(), None)))
        for forbidden in ('Position:', 'Facing:', 'State:', 'Objects:', 'Belief:', 'self-reported',
                          'true_rel_x', 'door_unlocked', 'teacher', 'DEMONSTRATION', 'COGNITIVE MAP'):
            self.assertNotIn(forbidden, text)
            self.assertNotIn(forbidden, p0.SYSTEM)
        self.assertNotRegex(text, r'(?i)global\s*(?:x|y|position|coordinates)\s*[:=]')
        self.assertIn('Reply with one line: Action: <word>', p0.SYSTEM)
        self.assertIn('Do not output a state claim', p0.SYSTEM)

    def test_action_parser_never_recovers_action_from_why_or_invalid_choice(self):
        for text in ('', 'forward', 'Why: forward', 'Why: Action: toggle',
                     'Action: left\nAction: right', 'Action: left or right',
                     'Action: left\nAction: left', 'Action: left.',
                     'Action: left\nWhy: right', 'Action: nonsense\nWhy: pickup'):
            with self.subTest(text=text):
                self.assertEqual(p0.parse_action(text), (None, False))
        self.assertEqual(p0.parse_action('Action: nonsense'), ('nonsense', False))
        self.assertEqual(p0.parse_action(' Action: TOGGLE '), ('toggle', True))

    def test_reflection_schema_is_strict_and_action_prompt_marks_it_untrusted(self):
        valid = '{"check":"front is a yellow key","subgoal":"get_key","next":"face the key and pick it up"}'
        parsed = p0.parse_reflection(valid)
        self.assertEqual(parsed, {'check': 'front is a yellow key', 'subgoal': 'get_key',
                                  'next': 'face the key and pick it up'})
        for invalid in ('not json', '{"check":"x","subgoal":"cheat","next":"y"}',
                        '{"check":"x","subgoal":"explore","next":"y","action":"left"}',
                        '{"check":"","subgoal":"explore","next":"y"}',
                        '{"check":"x","subgoal":"explore","next":"' + 'x' * 201 + '"}'):
            with self.subTest(invalid=invalid):
                self.assertIsNone(p0.parse_reflection(invalid))
        context = p0.local_context(self.partial(), None)
        user = p0.build_step('goal', [], 4, context, reflection=parsed)
        self.assertIn('PREVIOUS REFLECTION (MODEL SUGGESTION, NOT OBSERVATION)', user)
        self.assertIn('Verify this suggestion against the current sensors', user)
        self.assertIn('ALLOWED ACTIONS', user)
        reflection_prompt = p0.build_reflection('goal', ['left->rotated'], 4, context, ['stalled'])
        self.assertIn('"check"', reflection_prompt)
        self.assertIn('"subgoal"', reflection_prompt)
        self.assertIn('"next"', reflection_prompt)
        self.assertIn('stalled', reflection_prompt)

    def test_feedback_reports_environment_not_a_self_belief(self):
        context = p0.local_context(self.partial(('wall', 'grey', 0)), None)
        for action, outcome, detail in (
                ('forward', 'blocked', 'wall'),
                ('pickup', 'nothing to pickup', 'does not approach a distant key'),
                ('pickup', 'already carrying', 'occupied'),
                ('toggle', 'nothing to toggle', 'no operable door')):
            with self.subTest(outcome=outcome):
                feedback = p0.feedback(action, outcome, context)
                self.assertTrue(feedback.startswith(action + '->' + outcome))
                self.assertIn(detail, feedback)
                self.assertNotIn('Position:', feedback)
        self.assertEqual(p0.feedback('left', 'rotated', context), 'left->rotated')


class EnvPoolTests(unittest.TestCase):
    @staticmethod
    def sandbox():
        env = MiniGridSandboxEnv()
        native_render = env._render
        env._render = lambda partial, atlas: native_render(partial, atlas, self_marker=False)
        return env

    def test_own_pool_rgb_and_context_match_marker_free_sandbox(self):
        from .env_pool import EnvPool
        pool = EnvPool(n_envs=2, n_workers=8)
        self.addCleanup(pool.close)
        self.assertEqual(pool.n_workers, 2)
        for index, seed in enumerate((0, 17)):
            env = self.sandbox()
            try:
                expected = env.reset(seed)
                obs, privileged = pool.reset_one(index, seed)
                self.assertIsInstance(obs, p0.Observation)
                self.assertIsInstance(privileged, tuple)
                for action in (None, 0, 1, 2, 3, 5, 6):
                    if action is not None:
                        expected_step = env.step(action)
                        expected = expected_step.obs
                        obs, reward, done, privileged = pool.step_one(index, action)
                        self.assertEqual(reward, expected_step.reward)
                        self.assertEqual(done, expected_step.terminated or expected_step.truncated)
                    u = env._env.unwrapped
                    self.assertEqual(obs.context, p0.local_context(u.gen_obs()['image'], u.carrying))
                    self.assertEqual(privileged[:3], (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir)))
                    self.assertEqual(set(vars(obs)), {'image', 'context'})
                    self.assertEqual(obs.image.shape, (224, 224, 3))
                    self.assertEqual(obs.image.dtype, np.uint8)
                    np.testing.assert_array_equal(obs.image, expected.image)
                    self.assertFalse(np.array_equal(obs.image, render(u.gen_obs()['image'], build_atlas(32),
                                                                      self_marker=True)))
            finally:
                env.close()

    def test_true_gen_obs_mask_hides_object_behind_wall(self):
        from minigrid.core.world_object import Key, Wall
        env = self.sandbox()
        self.addCleanup(env.close)
        env.reset(0)
        u = env._env.unwrapped
        u.agent_pos = np.array((2, 5))
        u.agent_dir = 0
        for y in range(1, 7):
            u.grid.set(3, y, Wall())
        u.grid.set(4, 5, Key('blue'))
        before = p0.local_context(u.gen_obs()['image'], u.carrying)
        self.assertEqual(before['front'], 'wall')
        self.assertNotIn('blue key', ';'.join(before['visible_objects']))
        u.grid.set(4, 5, Key('purple'))
        self.assertEqual(p0.local_context(u.gen_obs()['image'], u.carrying), before)


class RunTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(R.runtime.__name__, __package__ + '.runtime')
        self.environment = mock.patch.dict(os.environ, {'PRIMUS_SAVE_CHECKPOINT_DIR': ''})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def fake_runtime(self, **kwargs):
        root = Path(kwargs['out'])
        self.assertTrue(root.is_relative_to(Path('/tmp')))
        self.assertFalse(kwargs['enable_thinking'])
        self.assertTrue(kwargs['save_images'])
        R.write_json(root / 'meta.json', {'config': kwargs})
        rows = [{'episode': seed, 'seed': seed, 'steps': kwargs['cap'], 'success': False}
                for seed in range(kwargs['target_episodes'])]
        (root / 'episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return {'steps': len(rows) * kwargs['cap'], 'episodes': len(rows),
                'success': 0, 'valid': 0, 'action_valid': 0,
                'rejected': len(rows) * kwargs['cap'], 'forward_attempts': 0,
                'forward_success': 0, 'pickup_attempts': 0, 'pickup_success': 0}

    def test_defaults_use_independent_p0_runtime_and_retain_all_500_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with mock.patch.object(R.runtime, 'run', side_effect=self.fake_runtime) as collect, \
                    redirect_stdout(io.StringIO()):
                summary = R.main(['--engine', 'mock', '--output', str(output)])
            options = collect.call_args.kwargs
            self.assertEqual((options['n_envs'], options['n_workers']), (32, 8))
            self.assertEqual((options['target_episodes'], options['cap'], options['max_tokens']), (500, 256, 128))
            self.assertEqual((summary['episodes'], summary['steps'], summary['success']), (500, 128000, 0))
            self.assertEqual(summary['strict_parse_rate'], 0)
            self.assertNotIn('belief_parse_rate', summary)
            self.assertNotIn('bel_valid', summary)
            self.assertEqual((summary['action_valid'], summary['rejected']), (0, 128000))
            self.assertFalse(Path(options['out']).exists())
            config = json.loads((output / 'run_config.json').read_text())
            self.assertEqual(config['images_per_request'], 1)
            self.assertEqual(config['actions'], p0.ACTION_NAMES)
            self.assertIn('last five', config['history'])
            self.assertIn('executed action->environment outcome', config['history'])
            self.assertNotRegex(config['history'].lower(), 'self[- ]?belief|position|facing')
            self.assertFalse(config['external_map'])
            self.assertFalse(config['teacher_demos'])
            self.assertFalse(config['self_marker'])
            self.assertEqual(config['action_ids'], p0.ACTION_IDS)
            self.assertEqual(config['environment'], 'MiniGrid-DoorKey-8x8-v0')
            self.assertFalse(config['map_probes'])
            self.assertFalse(config['return_branches'])
            self.assertFalse(config['weights_updated'])
            self.assertTrue(config['reflection']['enabled'])
            self.assertEqual(config['reflection']['stall_steps'], 3)
            self.assertEqual(config['reflection']['periodic_interval'], 30)
            manifest = json.loads((output / 'artifacts.json').read_text())
            self.assertTrue(manifest['complete'])
            archive = output / manifest['archive']
            self.assertEqual(manifest['bytes'], archive.stat().st_size)
            self.assertEqual(manifest['sha256'], R.sha(archive))
            with tarfile.open(archive) as stream:
                self.assertIn('trace/episodes.jsonl', stream.getnames())
                self.assertEqual(json.load(stream.extractfile('trace/summary.json')), summary)

    def test_vllm_options_match_verified_runtime_without_real_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            R.write_json(root / 'config.json', {'model_type': 'qwen3_5'})
            torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1))
            with mock.patch.dict('sys.modules', {'torch': torch}), \
                    mock.patch.object(R.runtime, 'run', side_effect=self.fake_runtime) as collect, \
                    mock.patch.dict(os.environ, {'MINIGRID_MODEL_VERSION': 'fixture-version'}), \
                    redirect_stdout(io.StringIO()):
                R.main(['--model', str(root), '--output', str(root / 'run'), '--episodes', '2', '--cap', '3'])
            self.assertEqual(collect.call_args.kwargs['engine_kind'], 'vllm')
            self.assertEqual(collect.call_args.kwargs['model_path'], str(root.resolve()))
            config = json.loads((root / 'run/run_config.json').read_text())
            self.assertEqual(config['model_version_uuid'], 'fixture-version')
            self.assertEqual(config['engine_config'], {
                'max_num_seqs': 256, 'max_model_len': 8192, 'gpu_memory_utilization': 0.9,
                'enable_prefix_caching': True, 'dtype': 'bfloat16', 'temperature': 0})

    def test_vllm_action_engine_uses_dynamic_structured_choices_with_stub_backend(self):
        calls, templates, engine_args = [], [], []

        class Params:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                templates.append((messages, kwargs))
                return json.dumps(messages)

        class Backend:
            @classmethod
            def from_engine_args(cls, args):
                engine_args.append(args)
                return cls()

            async def generate(self, *, prompt, sampling_params, request_id):
                calls.append((prompt, sampling_params, request_id))
                text = sampling_params.structured_outputs.choice[-1]
                yield SimpleNamespace(outputs=[SimpleNamespace(text=text)])

        modules = {name: ModuleType(name) for name in (
            'transformers', 'vllm', 'vllm.sampling_params', 'vllm.v1',
            'vllm.v1.engine', 'vllm.v1.engine.async_llm')}
        modules['transformers'].AutoProcessor = SimpleNamespace(from_pretrained=lambda *a, **k: Processor())
        modules['vllm'].AsyncEngineArgs = Params
        modules['vllm'].SamplingParams = Params
        modules['vllm'].AsyncLLMEngine = Backend
        modules['vllm.sampling_params'].StructuredOutputsParams = Params
        modules['vllm.v1.engine.async_llm'].AsyncLLM = Backend
        for name in ('vllm', 'vllm.v1', 'vllm.v1.engine'):
            modules[name].__path__ = []
        image = np.zeros((224, 224, 3), dtype=np.uint8)

        async def exercise():
            engine = R.runtime.build_engine('vllm', model_path='/fixture/model', enable_thinking=False,
                                            max_tokens=128, max_model_len=8192)
            self.assertIsInstance(engine, R.runtime.ActionEngine)
            for choices, budget in ((['left', 'right'], 17), (['left', 'right', 'toggle'], 128)):
                text, _ = await engine.generate(p0.SYSTEM, 'fixture observation', [image],
                                                 max_tokens=budget, allowed_actions=choices)
                self.assertEqual(p0.parse_action(text), (choices[-1], True))

        with mock.patch.dict('sys.modules', modules):
            asyncio.run(exercise())
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1].structured_outputs.choice, ['Action: left', 'Action: right'])
        self.assertEqual(calls[1][1].structured_outputs.choice,
                         ['Action: left', 'Action: right', 'Action: toggle'])
        self.assertEqual([params.max_tokens for _, params, _ in calls], [17, 128])
        self.assertTrue(all(params.temperature == 0 for _, params, _ in calls))
        self.assertNotEqual(calls[0][2], calls[1][2])
        self.assertEqual(engine_args[0].max_model_len, 8192)
        self.assertTrue(engine_args[0].enable_prefix_caching)
        image_counts = []
        for messages, kwargs in templates:
            self.assertIn([message['role'] for message in messages], (['system'], ['system', 'user']))
            self.assertFalse(kwargs['enable_thinking'])
            image_counts.append(sum(part['type'] == 'image' for message in messages
                                    if isinstance(message['content'], list) for part in message['content']))
        self.assertIn(1, image_counts)
        self.assertTrue(all(count <= 1 for count in image_counts))
        for prompt, _, _ in calls:
            self.assertEqual(len(prompt['multi_modal_data']['image']), 1)

    def test_vllm_reflection_request_is_separate_unconstrained_and_token_bounded(self):
        calls, templates = [], []

        class Params:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                templates.append((messages, kwargs))
                return json.dumps(messages)

        class Backend:
            @classmethod
            def from_engine_args(cls, args):
                return cls()

            async def generate(self, *, prompt, sampling_params, request_id):
                calls.append((prompt, sampling_params, request_id))
                yield SimpleNamespace(outputs=[SimpleNamespace(
                    text='{"check":"front is clear","subgoal":"explore","next":"inspect another corridor"}',
                    token_ids=[1, 2, 3, 4])])

        modules = {name: ModuleType(name) for name in (
            'transformers', 'vllm', 'vllm.sampling_params', 'vllm.v1',
            'vllm.v1.engine', 'vllm.v1.engine.async_llm')}
        modules['transformers'].AutoProcessor = SimpleNamespace(from_pretrained=lambda *a, **k: Processor())
        modules['vllm'].AsyncEngineArgs = Params
        modules['vllm'].SamplingParams = Params
        modules['vllm'].AsyncLLMEngine = Backend
        modules['vllm.sampling_params'].StructuredOutputsParams = Params
        modules['vllm.v1.engine.async_llm'].AsyncLLM = Backend
        for name in ('vllm', 'vllm.v1', 'vllm.v1.engine'):
            modules[name].__path__ = []
        image = np.zeros((224, 224, 3), dtype=np.uint8)

        async def exercise():
            engine = R.runtime.build_engine('vllm', model_path='/fixture/model', enable_thinking=False,
                                            max_tokens=128)
            text, token_count = await engine.generate(
                p0.REFLECTION_SYSTEM, 'reflection fixture', [image], max_tokens=37,
                allowed_actions=None)
            self.assertEqual(token_count, 4)
            self.assertEqual(p0.parse_reflection(text)['subgoal'], 'explore')

        with mock.patch.dict('sys.modules', modules):
            asyncio.run(exercise())
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1].max_tokens, 37)
        self.assertFalse(hasattr(calls[0][1], 'structured_outputs'))
        self.assertEqual(templates[0][0][0]['role'], 'system')
        self.assertEqual(templates[0][0][-1]['role'], 'user')

    def test_filtered_actions_execute_internal_done_without_direction_takeover(self):
        context = p0.local_context(P0Tests.partial(('wall', 'grey', 0)), None)
        executed = []

        class Pool:
            def __init__(self, *args, **kwargs):
                pass

            def reset_one(self, index, seed=None):
                return p0.Observation(np.zeros((224, 224, 3), dtype=np.uint8), context), self.info()

            @staticmethod
            def info():
                return (2, 2, 0, False, False, False, None, None, None)

            def step_one(self, index, action):
                executed.append(action)
                return p0.Observation(np.zeros((224, 224, 3), dtype=np.uint8), context), 0.0, False, self.info()

            def close(self):
                pass

        class Engine:
            def __init__(self):
                self.index = 0

            async def generate(self, system, user, images, *, max_tokens, allowed_actions):
                action = ('forward', 'pickup', 'toggle')[self.index % 3]
                self.index += 1
                return 'Action: ' + action, p0.ACTION_IDS[action]

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with mock.patch.object(R.runtime, 'EnvPool', Pool), \
                    mock.patch.object(R.runtime, 'build_engine', return_value=Engine()), redirect_stdout(io.StringIO()):
                summary = R.main(['--engine', 'mock', '--output', str(output), '--parallel-envs', '1',
                                  '--env-workers', '1', '--episodes', '1', '--cap', '3'])
            self.assertEqual(executed, [6, 6, 6])
            self.assertEqual((summary['steps'], summary['episodes'], summary['action_valid'], summary['rejected']),
                             (3, 1, 0, 3))
            with tarfile.open(output / 'trace.tar') as stream:
                rows = [json.loads(line) for name in stream.getnames() if Path(name).name.startswith('env_')
                        and name.endswith('.jsonl') for line in stream.extractfile(name)]
                rows.sort(key=lambda row: row['step'])
                self.assertEqual([row['request_action'] for row in rows], ['forward', 'pickup', 'toggle'])
                history, expected_users = [], []
                for row in rows:
                    self.assertEqual(row['action'], 'done')
                    self.assertEqual(row['action_idx'], 6)
                    self.assertTrue(row['rejected'])
                    self.assertTrue(row['rejection_reason'])
                    self.assertEqual(row['allowed_actions'], ['left', 'right'])
                    self.assertEqual(row['local_context'], context)
                    expected_users.append(p0.build_step(R.runtime.MISSION, history, row['step'], context))
                    expected_feedback = (p0.feedback('done', row['outcome'], context) +
                                         f' (requested {row["request_action"]} rejected: {row["rejection_reason"]})')
                    self.assertEqual(row['feedback'], expected_feedback)
                    history.append(expected_feedback)
                self.assertEqual([row['user'] for row in rows], expected_users)

    def test_forward_pickup_success_counters_follow_executed_environment_outcomes(self):
        actions = ['forward', 'pickup', 'toggle', 'forward']
        contexts = [p0.local_context(P0Tests.partial(), None),
                    p0.local_context(P0Tests.partial(('key', 'yellow', 0)), None),
                    p0.local_context(P0Tests.partial(('door', 'yellow', 2)),
                                     SimpleNamespace(type='key', color='yellow')),
                    p0.local_context(P0Tests.partial(('goal', 'green', 0)),
                                     SimpleNamespace(type='key', color='yellow'))]
        infos = [(2, 2, 0, False, False, False, (4, 2), (5, 2), (6, 2)),
                 (3, 2, 0, False, False, False, (4, 2), (5, 2), (6, 2)),
                 (3, 2, 0, True, False, False, None, (5, 2), (6, 2)),
                 (3, 2, 0, True, True, True, None, (5, 2), (6, 2)),
                 (4, 2, 0, True, True, True, None, (5, 2), (6, 2))]
        executed = []

        class Pool:
            def __init__(self, *args, **kwargs):
                self.index = 0

            def observation(self):
                return p0.Observation(np.zeros((224, 224, 3), dtype=np.uint8), contexts[min(self.index, 3)])

            def reset_one(self, index, seed=None):
                self.index = 0
                return self.observation(), infos[0]

            def step_one(self, index, action):
                executed.append(action)
                self.index += 1
                return self.observation(), float(self.index == 4), self.index == 4, infos[self.index]

            def close(self):
                pass

        class Engine:
            def __init__(self):
                self.index = 0

            async def generate(self, system, user, images, *, max_tokens, allowed_actions):
                action = actions[self.index]
                self.index += 1
                if action not in allowed_actions:
                    raise AssertionError('fixture action must satisfy the current preconditions')
                return 'Action: ' + action, -1

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(R.runtime, 'EnvPool', Pool), \
                    mock.patch.object(R.runtime, 'build_engine', return_value=Engine()), redirect_stdout(io.StringIO()):
                summary = R.main(['--engine', 'mock', '--output', str(Path(directory) / 'run'),
                                  '--parallel-envs', '1', '--env-workers', '1', '--episodes', '1', '--cap', '8'])
        self.assertEqual(executed, [2, 3, 5, 2])
        self.assertEqual((summary['steps'], summary['episodes'], summary['success']), (4, 1, 1))
        self.assertEqual((summary['valid'], summary['action_valid'], summary['rejected']), (4, 4, 0))
        self.assertEqual((summary['forward_attempts'], summary['forward_success']), (2, 2))
        self.assertEqual((summary['pickup_attempts'], summary['pickup_success']), (1, 1))

    def test_workers_clamped_to_environment_count(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(R.runtime, 'run', side_effect=self.fake_runtime) as collect, \
                redirect_stdout(io.StringIO()):
            R.main(['--engine', 'mock', '--output', str(Path(directory) / 'run'),
                    '--episodes', '1', '--parallel-envs', '1', '--env-workers', '8', '--cap', '1'])
        self.assertEqual(collect.call_args.kwargs['n_workers'], 1)

    def test_cli_rejects_invalid_options_before_creating_outputs(self):
        cases = [[flag, value] for flag in ('--parallel-envs', '--env-workers', '--episodes', '--cap', '--max-tokens')
                 for value in ('0', '-1', '1.5', 'nan')]
        cases += [['--enable-thinking'], ['--engine', 'vllm_offline']]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            for options in cases:
                with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    R.main(['--engine', 'mock', '--output', str(output), *options])
                self.assertFalse(output.exists())
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                R.main(['--output', str(output)])
            self.assertFalse(output.exists())

    def test_rejects_non_native_model_or_multiple_gpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for model_type, devices, error in (('qwen3_5_text', 1, ValueError), ('qwen3_5', 2, RuntimeError)):
                R.write_json(root / 'config.json', {'model_type': model_type})
                torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: devices))
                with mock.patch.dict('sys.modules', {'torch': torch}), self.assertRaises(error):
                    R.main(['--model', directory, '--output', str(root / 'run')])
                self.assertFalse((root / 'run').exists())

    def test_accepts_native_qwen3_vl_model_for_larger_size_condition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            R.write_json(root / 'config.json', {'model_type': 'qwen3_vl'})
            torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1))
            with mock.patch.dict('sys.modules', {'torch': torch}), \
                    mock.patch.object(R.runtime, 'run', side_effect=self.fake_runtime) as collect, \
                    mock.patch.dict(os.environ, {'MINIGRID_MODEL_ID': 'Qwen3-VL-4B'}), \
                    redirect_stdout(io.StringIO()):
                R.main(['--model', str(root), '--output', str(root / 'run'), '--model-size', '4B',
                        '--episodes', '1', '--cap', '1'])
            self.assertEqual(collect.call_args.kwargs['reflection_enabled'], True)
            config = json.loads((root / 'run/run_config.json').read_text())
            self.assertEqual((config['model_size'], config['model_type'], config['model_id']),
                             ('4B', 'qwen3_vl', 'Qwen3-VL-4B'))

    def test_output_no_overwrite_and_persistent_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            keep = root / 'keep'
            keep.mkdir()
            (keep / 'existing.txt').write_text('keep')
            with mock.patch.object(R.runtime, 'run') as collect, self.assertRaises(FileExistsError):
                R.main(['--engine', 'mock', '--output', str(keep)])
            collect.assert_not_called()
            self.assertEqual((keep / 'existing.txt').read_text(), 'keep')
            persistent = root / 'persistent'
            persistent.mkdir()
            with mock.patch.dict(os.environ, {'PRIMUS_SAVE_CHECKPOINT_DIR': str(persistent)}), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                R.main(['--engine', 'mock', '--output', str(root / 'outside')])
            self.assertFalse((root / 'outside').exists())
            (persistent / 'link').symlink_to(root, target_is_directory=True)
            with mock.patch.dict(os.environ, {'PRIMUS_SAVE_CHECKPOINT_DIR': str(persistent)}), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                R.main(['--engine', 'mock', '--output', str(persistent / 'link/escape')])
            self.assertFalse((root / 'escape').exists())

    def test_runtime_failure_is_not_archived_while_writers_may_be_active(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with mock.patch.object(R.runtime, 'run', side_effect=RuntimeError('injected inference failure')), \
                    mock.patch.object(R, 'publish') as publish, redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(RuntimeError, 'injected inference failure'):
                R.main(['--engine', 'mock', '--output', str(output)])
            publish.assert_not_called()
            manifest = json.loads((output / 'artifacts.json').read_text())
            self.assertFalse(manifest['complete'])
            local = Path(manifest['local_trace'])
            self.addCleanup(shutil.rmtree, local.parent)
            self.assertTrue((local / 'failure.json').is_file())
            self.assertFalse((output / 'trace.tar').exists())
            self.assertFalse((output / 'summary.json').exists())

    def test_publish_failure_retains_local_archive_and_incomplete_marker(self):
        copy = shutil.copyfile
        def fail_archive(source, destination):
            if Path(source).name == 'trace.tar':
                raise OSError('injected copy failure')
            return copy(source, destination)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with mock.patch.object(R.runtime, 'run', side_effect=self.fake_runtime), \
                    mock.patch.object(R.shutil, 'copyfile', side_effect=fail_archive), \
                    redirect_stdout(io.StringIO()), self.assertRaisesRegex(OSError, 'copy failure'):
                R.main(['--engine', 'mock', '--output', str(output)])
            manifest = json.loads((output / 'artifacts.json').read_text())
            self.assertFalse(manifest['complete'])
            local = Path(manifest['local_trace'])
            self.addCleanup(shutil.rmtree, local.parent)
            self.assertTrue((local.parent / 'trace.tar').is_file())
            self.assertTrue((local / 'summary.json').is_file())

    def test_failure_reporting_preserves_original_error_when_a_storage_write_fails(self):
        native_write = R.write_json
        for failed_store in ('local', 'persistent'):
            with self.subTest(failed_store=failed_store), tempfile.TemporaryDirectory() as directory:
                output = (Path(directory) / 'run').resolve()
                original = OSError(28, 'trace storage full')
                def write(path, value):
                    if Path(path).name == 'failure.json':
                        persistent = Path(path).parent == output
                        if persistent == (failed_store == 'persistent'):
                            raise OSError(28, 'failure report storage full')
                    return native_write(path, value)
                with mock.patch.object(R.runtime, 'run', side_effect=original), \
                        mock.patch.object(R, 'write_json', side_effect=write), \
                        redirect_stdout(io.StringIO()), self.assertRaises(OSError) as error:
                    R.main(['--engine', 'mock', '--output', str(output)])
                self.assertIs(error.exception, original)
                manifest = json.loads((output / 'artifacts.json').read_text())
                self.assertFalse(manifest['complete'])
                local = Path(manifest['local_trace'])
                self.addCleanup(shutil.rmtree, local.parent)
                report = output / 'failure.json' if failed_store == 'local' else local / 'failure.json'
                self.assertIn('trace storage full', json.loads(report.read_text())['message'])

    def test_final_episode_integrity_rejects_missing_duplicate_or_inconsistent_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{'episode': i, 'seed': i, 'steps': 2, 'success': False} for i in range(2)]
            counters = {'episodes': 2, 'steps': 4, 'success': 0}
            cases = [rows[:1], [rows[0], rows[0]],
                     [rows[0], {**rows[1], 'seed': 3}],
                     [rows[0], {**rows[1], 'steps': 3}],
                     [rows[0], {**rows[1], 'success': True}]]
            for invalid in cases:
                (root / 'episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in invalid))
                with self.subTest(rows=invalid), self.assertRaises(RuntimeError):
                    R.verify_episodes(root, counters, 2, 2)
            (root / 'episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            R.verify_episodes(root, counters, 2, 2)

    def test_cpu_pool_fake_closed_loop_single_rgb_short_history_and_all_40_pngs_replay(self):
        class RecordingEngine:
            def __init__(self):
                self.requests, self.inflight, self.peak = [], 0, 0

            async def generate(self, system, user, images, *, max_tokens, allowed_actions):
                self.requests.append((system, user, len(images), images[0].shape,
                                      images[0].dtype, list(allowed_actions), max_tokens))
                self.inflight += 1
                self.peak = max(self.peak, self.inflight)
                try:
                    await asyncio.sleep(0.02)
                    # Turns are valid in every context and cannot finish a goal early.
                    return 'Action: left', -1
                finally:
                    self.inflight -= 1
        engine = RecordingEngine()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with mock.patch.object(R.runtime, 'build_engine', return_value=engine), redirect_stdout(io.StringIO()):
                summary = R.main(['--engine', 'mock', '--output', str(output), '--parallel-envs', '2',
                                  '--env-workers', '2', '--episodes', '5', '--cap', '8', '--reflection-off'])
            self.assertEqual((summary['episodes'], summary['steps']), (5, 40))
            self.assertEqual((summary['valid'], summary['action_valid'], summary['rejected']), (40, 40, 0))
            self.assertNotIn('bel_valid', summary)
            self.assertNotIn('belief_parse_rate', summary)
            self.assertGreaterEqual(engine.peak, 2)
            self.assertEqual(len(engine.requests), 40)
            self.assertTrue(all(system == p0.SYSTEM and count == 1 and shape == (224, 224, 3)
                                and dtype == np.uint8 and max_tokens == 128
                                for system, _, count, shape, dtype, _, max_tokens in engine.requests))
            expected_requests = []
            with tarfile.open(output / 'trace.tar') as stream:
                names = stream.getnames()
                self.assertEqual(sum(name.endswith('.png') for name in names), 40)
                records = [json.loads(line) for name in names if Path(name).name.startswith('env_')
                           and name.endswith('.jsonl') for line in stream.extractfile(name)]
                self.assertEqual(len(records), 40)
                references = set()
                metadata = json.load(stream.extractfile('trace/meta.json'))
                self.assertEqual(metadata['system'], p0.SYSTEM)
                self.assertEqual(metadata['config']['n_demos'], 0)
                self.assertFalse(metadata['config']['external_map'])
                self.assertFalse(metadata['config']['self_marker'])
                for seed in range(5):
                    env = EnvPoolTests.sandbox()
                    try:
                        obs = env.reset(seed)
                        history = []
                        episode = sorted((r for r in records if r['seed'] == seed), key=lambda r: r['step'])
                        self.assertEqual([r['step'] for r in episode], list(range(8)))
                        for row in episode:
                            u = env._env.unwrapped
                            context = p0.local_context(u.gen_obs()['image'], u.carrying)
                            user = p0.build_step(R.runtime.MISSION, history, row['step'], context)
                            expected_requests.append((user, context['allowed_actions']))
                            self.assertEqual(row['local_context'], context)
                            self.assertEqual((row['x'], row['y'], row['dir']),
                                             (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir)))
                            self.assertEqual(row['allowed_actions'], context['allowed_actions'])
                            self.assertEqual(row['user'], user)
                            references.add(row['obs_ref'])
                            with Image.open(stream.extractfile('trace/' + row['obs_ref'])) as image:
                                np.testing.assert_array_equal(np.asarray(image), obs.image)
                            for field in ('request_action', 'rejected', 'rejection_reason', 'thought',
                                          'action', 'action_idx', 'valid', 'outcome', 'reward', 'done'):
                                self.assertIn(field, row)
                            self.assertEqual((row['request_action'], row['action'], row['action_idx']),
                                             ('left', 'left', 0))
                            self.assertTrue(row['valid'])
                            self.assertFalse(row['rejected'])
                            result = env.step(row['action_idx'])
                            self.assertEqual(row['reward'], result.reward)
                            self.assertEqual(row['done'], result.terminated or result.truncated)
                            history = (history + [p0.feedback(row['action'], row['outcome'], context)])[-5:]
                            obs = result.obs
                    finally:
                        env.close()
                self.assertEqual(len(references), 40)
            self.assertCountEqual([(user, allowed) for _, user, _, _, _, allowed, _ in engine.requests],
                                  expected_requests)
            for _, user, _, _, _, _, _ in engine.requests:
                for forbidden in ('true_rel_x', 'door_unlocked', 'Position:', 'Facing:', 'Belief:', 'COGNITIVE MAP'):
                    self.assertNotIn(forbidden, user)

    def test_reflection_triggers_on_stall_and_periodic_then_feeds_next_action(self):
        context = p0.local_context(P0Tests.partial(), None)
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        info = (2, 2, 0, False, False, False, None, None, None)

        class Pool:
            def __init__(self, *args, **kwargs):
                pass

            def reset_one(self, index, seed=None):
                return p0.Observation(image, context), info

            def step_one(self, index, action):
                return p0.Observation(image, context), 0.0, False, info

            def close(self):
                pass

        class Engine:
            def __init__(self):
                self.actions = []
                self.reflections = []

            async def generate(self, system, user, images, *, max_tokens, allowed_actions):
                if allowed_actions is None:
                    self.reflections.append((system, user, max_tokens))
                    return ('{"check":"front is empty","subgoal":"explore",'
                            '"next":"turn toward a new visible corridor"}', 11)
                self.actions.append((user, list(allowed_actions)))
                return 'Action: left', -1

        engine = Engine()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with mock.patch.object(R.runtime, 'EnvPool', Pool), \
                    mock.patch.object(R.runtime, 'build_engine', return_value=engine), \
                    redirect_stdout(io.StringIO()):
                summary = R.main(['--engine', 'mock', '--output', str(output),
                                  '--parallel-envs', '1', '--env-workers', '1',
                                  '--episodes', '1', '--cap', '35'])
            self.assertEqual(summary['reflection_calls'], 2)
            self.assertEqual(summary['reflection_tokens'], 22)
            self.assertEqual(summary['reflection_invalid'], 0)
            self.assertEqual(summary['reflection_trigger_counts'], {'stalled': 1, 'periodic': 1})
            self.assertEqual(len(engine.actions), 35)
            self.assertEqual([request[2] for request in engine.reflections], [96, 96])
            with tarfile.open(output / 'trace.tar') as archive:
                rows = [json.loads(line) for line in archive.extractfile('trace/env_000.jsonl')]
            self.assertEqual(rows[2]['reflection_after']['trigger_reasons'], ['stalled'])
            self.assertEqual(rows[2]['reflection_after']['observation_context'], context)
            self.assertEqual(rows[2]['reflection_after']['observation_ref'],
                             'images/env_000_ep000_s003.png')
            self.assertIn('REFLECTION TRIGGER\nstalled', rows[2]['reflection_after']['prompt'])
            self.assertIsNone(rows[2]['reflection_in'])
            self.assertEqual(rows[3]['reflection_in']['subgoal'], 'explore')
            self.assertEqual(rows[3]['reflection_trigger_in'], ['stalled'])
            self.assertIn('PREVIOUS REFLECTION', rows[3]['user'])
            self.assertEqual(rows[29]['reflection_after']['trigger_reasons'], ['periodic'])
            self.assertEqual(rows[29]['reflection_after']['observation_ref'],
                             'images/env_000_ep000_s030.png')
            self.assertEqual(rows[30]['reflection_trigger_in'], ['periodic'])
            self.assertEqual(rows[30]['reflection_in']['check'], 'front is empty')

        engine = Engine()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(R.runtime, 'EnvPool', Pool), \
                mock.patch.object(R.runtime, 'build_engine', return_value=engine), \
                redirect_stdout(io.StringIO()):
            summary = R.main(['--engine', 'mock', '--output', str(Path(directory) / 'cap'),
                              '--parallel-envs', '1', '--env-workers', '1',
                              '--episodes', '1', '--cap', '3'])
        self.assertEqual(summary['reflection_calls'], 0)
        self.assertEqual(engine.reflections, [])

    def test_invalid_model_text_records_all_steps_without_direction_takeover(self):
        class InvalidEngine:
            async def generate(self, system, user, images, *, max_tokens, allowed_actions):
                # A conflicting engine action hint is deliberately not trusted.
                return 'Why: Action: forward', 2
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with mock.patch.object(R.runtime, 'build_engine', return_value=InvalidEngine()), redirect_stdout(io.StringIO()):
                summary = R.main(['--engine', 'mock', '--output', str(output),
                                  '--parallel-envs', '2', '--env-workers', '1', '--episodes', '3', '--cap', '4'])
            self.assertEqual((summary['episodes'], summary['steps']), (3, 12))
            self.assertEqual((summary['valid'], summary['action_valid'], summary['rejected'], summary['success']),
                             (0, 0, 12, 0))
            for field in ('forward_attempts', 'forward_success', 'pickup_attempts', 'pickup_success'):
                self.assertEqual(summary[field], 0)
            self.assertNotIn('bel_valid', summary)
            self.assertNotIn('belief_parse_rate', summary)
            with tarfile.open(output / 'trace.tar') as stream:
                names = stream.getnames()
                records = [json.loads(line) for name in names if Path(name).name.startswith('env_')
                           and name.endswith('.jsonl') for line in stream.extractfile(name)]
                self.assertEqual(len(records), 12)
                self.assertEqual(sum(name.endswith('.png') for name in names), 12)
                expected_users, actual_users = [], []
                for seed in range(3):
                    env = EnvPoolTests.sandbox()
                    try:
                        initial = env.reset(seed)
                        episode = sorted((r for r in records if r['seed'] == seed), key=lambda r: r['step'])
                        self.assertEqual([r['step'] for r in episode], list(range(4)))
                        history = []
                        for row in episode:
                            context = p0.local_context(env._env.unwrapped.gen_obs()['image'],
                                                       env._env.unwrapped.carrying)
                            actual_users.append(row['user'])
                            expected_users.append(p0.build_step(R.runtime.MISSION, history, row['step'], context))
                            u = env._env.unwrapped
                            self.assertEqual((row['x'], row['y'], row['dir']),
                                             (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir)))
                            self.assertEqual(row['action_idx'], 6)
                            self.assertEqual(row['action'], 'done')
                            self.assertIsNone(row['request_action'])
                            self.assertFalse(row['valid'])
                            self.assertTrue(row['rejected'])
                            self.assertTrue(row['rejection_reason'])
                            self.assertEqual(row['thought'], 'Why: Action: forward')
                            self.assertEqual(row['local_context'], context)
                            self.assertEqual(row['reward'], 0)
                            self.assertFalse(row['done'])
                            with Image.open(stream.extractfile('trace/' + row['obs_ref'])) as image:
                                np.testing.assert_array_equal(np.asarray(image), initial.image)
                            env.step(6)
                            expected_feedback = (p0.feedback('done', row['outcome'], context) +
                                                 ' (requested unparseable rejected: invalid action output)')
                            self.assertEqual(row['feedback'], expected_feedback)
                            history = (history + [expected_feedback])[-5:]
                    finally:
                        env.close()
                self.assertEqual(actual_users, expected_users)


if __name__ == '__main__':
    unittest.main()
