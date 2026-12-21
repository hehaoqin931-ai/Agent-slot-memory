import ast
import base64
import contextlib
import io
import hashlib
import json
import lzma
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from . import prepare_primus as P


class PrepareTests(unittest.TestCase):
    def test_source_roundtrip_and_hashes(self):
        candidate = P.prepare()
        env = candidate['job_config']['minigrid_runtime_env']
        encoded = ''.join(env[f'MINIGRID_SOURCE_{i}'] for i in range(int(env['MINIGRID_SOURCE_CHUNKS'])))
        raw = lzma.decompress(base64.b64decode(encoded))
        self.assertEqual(hashlib.sha256(raw).hexdigest(), candidate['source_sha256'])
        source = json.loads(raw)
        self.assertEqual(set(source), set(P.SOURCE_FILES))
        self.assertNotIn('vlm_minigrid/environment.py', source)
        required = {
            'vlm_minigrid/__init__.py', 'vlm_minigrid/run.py',
            'vlm_minigrid/p0.py', 'vlm_minigrid/runtime.py', 'vlm_minigrid/env_pool.py',
            'vlm_minigrid/prepare_primus.py', 'vlm_minigrid/test_run.py',
            'vlm_minigrid/test_prepare.py',
            'cognitive_map_e0sem/__init__.py', 'cognitive_map_e0sem/agent_runtime/__init__.py',
            'cognitive_map_e0sem/agent_runtime/async_engine.py',
            'cognitive_map_e0sem/agent_runtime/env_interface.py',
            'cognitive_map_e0sem/agent_runtime/env_pool.py',
        }
        self.assertEqual(set(source), required)
        self.assertNotIn('cognitive_map_e0sem/agent_runtime/runtime.py', source)
        self.assertNotIn('cognitive_map_e0sem/agent_runtime/prompts.py', source)
        for name, text in source.items():
            self.assertEqual(text, (Path(P.__file__).resolve().parent.parent / name).read_text())
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), candidate['files_sha256'][name])
            compile(text, name, 'exec')
        self.assertTrue(all(len(v) <= 5000 for k, v in env.items() if k.startswith('MINIGRID_SOURCE_') and k[-1].isdigit()))

    def test_command_and_safe_configuration(self):
        candidate = P.prepare()
        command = candidate['docker_command']
        self.assertNotIn('\n', command)
        self.assertLessEqual(len(command), 8196)
        subprocess.run(['bash', '-n', '-c', command], check=True)
        self.assertEqual(shlex.split(command)[:4], ['bash', '-o', 'pipefail', '-c'])
        bootstrap = candidate['bootstrap_python']
        self.assertIn(shlex.quote(bootstrap), shlex.split(command)[-1])
        compile(bootstrap, '<bootstrap>', 'exec')
        self.assertEqual((candidate['gpus'], candidate['spot'], candidate['accept_spot']), (1, 0, 0))
        self.assertFalse(candidate['aimaster_enabled'])
        self.assertEqual(len(candidate['base_commit']), 40)
        self.assertFalse(candidate['model_mount_verified'])
        for forbidden in ('/Users/', 'transformers==', 'torch==', 'git rev-parse'):
            self.assertNotIn(forbidden, command)
        self.assertEqual(candidate['status'], 'prepared_not_submitted')
        self.assertEqual(candidate['sampling']['episodes'], 500)
        self.assertEqual(candidate['execution_mode'], 'sampling')
        self.assertFalse(candidate['sampling_started'])
        self.assertFalse(candidate['weights_updated'])
        self.assertIn('all episode outcomes retained', candidate['evaluation_mode'])
        protocol = candidate['protocol_change'].lower()
        self.assertIn('not comparable to r9', protocol)
        self.assertIn('r10', protocol)
        self.assertIn('rgb', protocol)
        scope = protocol + '; ' + candidate['pipeline'].lower()
        self.assertRegex(scope, r'no[^.;]*teacher')
        self.assertRegex(scope, r'no[^.;]*map')
        self.assertRegex(candidate['job_name'].lower(), r'p0')
        self.assertEqual(candidate['job_name'], P.NAME)
        self.assertRegex(candidate['pipeline'].lower(), r'independent|isolated')
        self.assertNotIn('self-reported position', protocol)
        self.assertEqual(candidate['sampling']['max_model_len'], 8192)
        self.assertEqual((candidate['sampling']['images_per_request'], candidate['sampling']['history_k']), (1, 5))
        self.assertEqual((candidate['sampling']['seeds_start'], candidate['sampling']['seeds_stop']), (0, 500))
        self.assertEqual((candidate['sampling']['parallel_envs'], candidate['sampling']['env_workers']), (32, 8))
        self.assertEqual((candidate['sampling']['cap'], candidate['sampling']['max_tokens']), (256, 128))
        self.assertTrue(candidate['sampling']['enable_prefix_caching'])
        self.assertFalse(candidate['sampling']['enable_thinking'])
        self.assertEqual(candidate['model_version_uuid'], '771531d36b734c50b14f53121ef199d6')
        self.assertIn('PRIMUS_JOB_CONFIG_FILE_PATH', bootstrap)
        self.assertIn('os.chdir(root)', bootstrap)
        env = candidate['job_config']['minigrid_runtime_env']
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0')
        self.assertEqual(env['MINIGRID_BASE_COMMIT'], candidate['base_commit'])
        self.assertEqual(env['MINIGRID_SOURCE_COMMIT'], candidate['source_commit'])
        self.assertEqual(env['MINIGRID_MODEL_VERSION'], candidate['model_version_uuid'])
        self.assertEqual(env['MINIGRID_MODEL_SIZE'], '0.8B')
        self.assertEqual(env['MINIGRID_MODEL_TYPE'], 'qwen3_5')
        self.assertIn('PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME', bootstrap)
        self.assertNotIn('--enable-thinking', bootstrap)
        self.assertNotIn('--test-seeds', bootstrap)
        self.assertEqual((candidate['sampling']['reflection_enabled'],
                          candidate['sampling']['reflection_max_tokens'],
                          candidate['sampling']['reflection_interval'],
                          candidate['sampling']['reflection_stall_steps']), (True, 96, 30, 3))
        for flag, value in (('--reflection-max-tokens', '96'), ('--reflection-interval', '30'),
                            ('--reflection-stall-steps', '3'),
                            ('--reflection-collision-cooldown', '10'),
                            ('--max-reflections-per-episode', '16')):
            self.assertIn(f'"{flag}","{value}"', bootstrap)

    def test_model_size_variants_require_exact_binding_for_4b_and_8b(self):
        for size in ('4B', '8B'):
            candidate = P.prepare(size, model_version_uuid=f'{size}-version',
                                  model_checkpoint_uuid=f'{size}-checkpoint')
            self.assertEqual(candidate['model_size'], size)
            self.assertEqual(candidate['model_type'], 'qwen3_vl')
            self.assertEqual(candidate['model_version_uuid'], f'{size}-version')
            self.assertEqual(candidate['model_checkpoint_uuid'], f'{size}-checkpoint')
            self.assertFalse(candidate['requires_model_version_binding'])
            environment = candidate['job_config']['minigrid_runtime_env']
            self.assertEqual(environment['MINIGRID_MODEL_SIZE'], size)
            self.assertEqual(environment['MINIGRID_MODEL_TYPE'], 'qwen3_vl')
            self.assertEqual(environment['MINIGRID_MODEL_VERSION'], f'{size}-version')
            self.assertIn(size.lower(), candidate['job_name'])
            self.assertIn(candidate['job_name'] + '_bootstrap/launch.log', candidate['bootstrap_log'])
            self.assertTrue(candidate['output'].endswith(candidate['job_name']))
        unbound = P.prepare('8B')
        self.assertEqual(unbound['status'], 'model_binding_required')
        self.assertTrue(unbound['requires_model_version_binding'])
        self.assertIsNone(unbound['model_version_uuid'])

    def test_launcher_preserves_failure_and_persistent_log(self):
        candidate = P.prepare()
        launcher = shlex.split(candidate['docker_command'])[-1]
        start, stop = launcher.index('{ '), launcher.rindex('; }')
        failure = 'import sys; print("injected bootstrap failure", file=sys.stderr); sys.exit(17)'
        launcher = launcher[:start] + '{ ' + shlex.quote(sys.executable) + ' -B -c ' + shlex.quote(failure) + launcher[stop:]
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(['bash', '-o', 'pipefail', '-c', launcher],
                                    env={**os.environ, 'PRIMUS_SAVE_CHECKPOINT_DIR': directory},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 17)
            log = Path(directory) / (P.NAME + '_bootstrap') / 'launch.log'
            self.assertIn('injected bootstrap failure', log.read_text())
            self.assertFalse((Path(directory) / P.NAME).exists())

    def test_full_bootstrap_runs_isolated_deployed_package(self):
        candidate = P.prepare()
        native_run = subprocess.run
        dependency_path = os.environ.get('PYTHONPATH', '')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            configuration = root / 'config.json'
            configuration.write_text(json.dumps(candidate['job_config']))
            weights = root / 'weights'
            weights.mkdir()
            (weights / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5'}))
            deployed = root / 'deployed'
            deployed.mkdir()
            runtime = {**os.environ, 'PRIMUS_JOB_CONFIG_FILE_PATH': str(configuration),
                       'PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR': str(root),
                       'PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME': 'weights',
                       'PRIMUS_SAVE_CHECKPOINT_DIR': str(root)}

            def tests(argv, **kwargs):
                pythonpath = str(deployed) + (os.pathsep + dependency_path if dependency_path else '')
                result = native_run([sys.executable, *argv[1:]], capture_output=True, text=True, cwd=deployed,
                                    env={**os.environ, 'PYTHONPATH': pythonpath}, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                return result

            with mock.patch.dict(os.environ, runtime, clear=True), \
                    mock.patch('tempfile.mkdtemp', return_value=str(deployed)), \
                    mock.patch('subprocess.run', side_effect=tests) as run, \
                    mock.patch('os.chdir') as chdir, mock.patch('os.execvp') as launch, \
                    contextlib.redirect_stdout(io.StringIO()):
                exec(candidate['bootstrap_python'], {})
            run.assert_called_once()
            chdir.assert_called_once_with(deployed)
            self.assertEqual({p.relative_to(deployed).as_posix() for p in deployed.rglob('*.py')}, set(P.SOURCE_FILES))
            for name in P.SOURCE_FILES:
                self.assertEqual(hashlib.sha256((deployed / name).read_bytes()).hexdigest(), candidate['files_sha256'][name])
            executable, argv = launch.call_args.args
            self.assertEqual(executable, 'python')
            self.assertEqual(argv[:4], ['python', '-B', '-m', 'vlm_minigrid.run'])
            self.assertEqual(argv[argv.index('--model') + 1], str(weights.resolve()))
            self.assertEqual(argv[argv.index('--output') + 1], str(root / P.NAME))
            for flag, value in (('--parallel-envs', '32'), ('--env-workers', '8'), ('--episodes', '500'),
                                ('--cap', '256'), ('--max-tokens', '128'), ('--model-size', '0.8B'),
                                ('--reflection-max-tokens', '96'), ('--reflection-interval', '30'),
                                ('--reflection-stall-steps', '3'),
                                ('--reflection-collision-cooldown', '10'),
                                ('--max-reflections-per-episode', '16')):
                self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_corrupt_source_or_unexpected_paths_stop_before_deployment(self):
        candidate = P.prepare()
        base_env = candidate['job_config']['minigrid_runtime_env']
        encoded = ''.join(base_env[f'MINIGRID_SOURCE_{i}'] for i in range(int(base_env['MINIGRID_SOURCE_CHUNKS'])))
        source = json.loads(lzma.decompress(base64.b64decode(encoded)))
        for failure in ('hash', 'path'):
            env = dict(base_env)
            if failure == 'hash':
                env['MINIGRID_SOURCE_SHA256'] = '0' * 64
            else:
                raw = json.dumps({**source, '../escape.py': 'pass'}).encode()
                env['MINIGRID_SOURCE_0'] = base64.b64encode(lzma.compress(raw)).decode()
                env['MINIGRID_SOURCE_CHUNKS'] = '1'
                env['MINIGRID_SOURCE_SHA256'] = hashlib.sha256(raw).hexdigest()
            with tempfile.TemporaryDirectory() as directory:
                config = Path(directory) / 'config.json'
                config.write_text(json.dumps({'minigrid_runtime_env': env}))
                with mock.patch.dict(os.environ, {'PRIMUS_JOB_CONFIG_FILE_PATH': str(config)}, clear=True), \
                        mock.patch('tempfile.mkdtemp') as deploy, mock.patch('subprocess.run') as tests, \
                        mock.patch('os.execvp') as launch, contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaises(AssertionError):
                    exec(candidate['bootstrap_python'], {})
                deploy.assert_not_called()
                tests.assert_not_called()
                launch.assert_not_called()

    def test_bootstrap_reads_exact_symlinked_model_iteration(self):
        statements = []
        active = False
        for statement in ast.parse(P.prepare()['bootstrap_python']).body:
            if isinstance(statement, ast.Assign):
                target = statement.targets[0]
                if isinstance(target, ast.Name) and target.id == 'mount':
                    active = True
                if isinstance(target, ast.Name) and target.id == 'out':
                    break
            if active:
                statements.append(statement)
        code = compile(ast.Module(body=statements, type_ignores=[]), '<model-mount>', 'exec')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mount, model = root / 'mount', root / 'weights'
            mount.mkdir()
            model.mkdir()
            (model / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5'}))
            (mount / 'Qwen3.5-0.8B').symlink_to(model, target_is_directory=True)
            (mount / 'config.json').write_text(json.dumps({'model_type': 'other'}))
            env = {'PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR': str(mount),
                   'MINIGRID_MODEL_TYPE': 'qwen3_5',
                   'PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME': 'Qwen3.5-0.8B'}
            scope = {'e': env, 'pathlib': __import__('pathlib'), 'json': json}
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(code, scope)
            self.assertEqual(scope['model'], model.resolve())
            self.assertEqual(json.loads(output.getvalue())['model_mount'], str(model.resolve()))
            (model / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5_text'}))
            with self.assertRaisesRegex(AssertionError, 'architecture does not match'):
                exec(code, scope)
            env['PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME'] = 'missing'
            with self.assertRaises(FileNotFoundError):
                exec(code, scope)


if __name__ == '__main__':
    unittest.main()
