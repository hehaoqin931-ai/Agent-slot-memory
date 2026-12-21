from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

from .config import Endpoint, Episode, RuntimeConfig
from .inference import ScriptedTransport
from .runtime import AgentRuntime
from .serving import ServerSpec


def scripted_response(req):
    mini = req.metadata['environment'] in {'miniworld', 'fake_miniworld', 'minigrid', 'fake_minigrid'}
    if req.purpose == 'slot_writer':
        return json.dumps({'entities': [], 'facts': [], 'uncertainties': [], 'attention': []})
    if req.purpose.startswith('memory'):
        end = req.metadata['batch_range'][1]
        if mini:
            return json.dumps({'through_step': end,
                'upsert': {'last_place_hypothesis': None, 'places': [], 'exits': [], 'edges': [],
                           'goal_sightings': [], 'failed_attempts': []},
                'clear_last_place_hypothesis': False, 'delete': []})
        return json.dumps({'through_step': end, 'known_facts': [], 'completed_subgoals': [],
                           'tested_actions': [], 'open_questions': []})
    if mini:
        return json.dumps({'observation': 'scripted observation', 'belief_update': 'scripted unknown',
                           'decision_note': 'scripted execution check', 'action': 'FORWARD'})
    if req.metadata['environment'] == 'scienceworld':
        return json.dumps({'action': ['look around', 'open cupboard', 'pick up apple'][req.metadata['step'] % 3]})
    return json.dumps({'action': 'advance'})


async def execute(cfg, specs, output, scripted=False):
    transport = ScriptedTransport(scripted_response, delay_s=0.01) if scripted else None
    runtime = AgentRuntime(cfg, output, transport)
    try:
        summary = await runtime.run(specs)
        print(json.dumps({'output': str(runtime.output), 'episodes': summary['episodes'],
            'successes': summary['successes'], 'transitions': summary['transitions'],
            'actual_wall_seconds': summary['actual_wall_seconds'],
            'microbatch_sizes': summary['inference']['microbatch_sizes'],
            'backend_peak_concurrency': transport.peak_active if transport else None}, indent=2))
        return 1 if any(x['end_reason'] == 'infra_error' for x in summary['results']) else 0
    finally:
        await runtime.close()


def build_runtime_config(args) -> RuntimeConfig:
    if args.config:
        cfg = RuntimeConfig.from_dict(json.loads(Path(args.config).read_text()))
    else:
        cfg = RuntimeConfig([Endpoint('gpu0', args.base_url, args.served_model_name)],
                            environment_workers=args.concurrency)
    representation = getattr(args, 'memory_representation', '') or cfg.memory_representation
    cfg = replace(
        cfg,
        window=args.window,
        action_mode=args.action_mode,
        prompt_version=args.prompt_version,
        recovery_retries=args.recovery_retries,
        fallback_action=args.fallback_action,
        memory_enabled=bool(args.memory or representation == 'slot'),
        memory_representation=representation,
        memory_batch=args.memory_batch,
        environment_workers=args.concurrency,
        text_agent_path=args.text_agent_path,
        actor=replace(cfg.actor, max_tokens=args.max_tokens,
                      temperature=args.temperature, top_p=args.top_p),
    )
    cfg.validate()
    return cfg


def run_scienceworld(args) -> int:
    from .scienceworld import add_text_agent_path, episode_specs, run_suite

    add_text_agent_path(args.text_agent_path)
    from text_agent.envs.scienceworld_env import ScienceWorldAdapter
    from text_agent.eval.manifests import (build_scienceworld_manifest, load_manifest,
                                           save_manifest)

    if args.java_bin:
        os.environ['PATH'] = args.java_bin + os.pathsep + os.environ.get('PATH', '')
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest) if args.manifest else out / f'manifest_{args.split}.json'
    if manifest_path.is_file():
        manifest = load_manifest(manifest_path)
    else:
        adapter = ScienceWorldAdapter(asset_dir=args.asset_dir or None, jar=args.jar or None)
        try:
            tasks = [item for item in args.tasks.split(',') if item] or None
            manifest = build_scienceworld_manifest(adapter, split=args.split, tasks=tasks,
                                                   variations_per_task=args.variations_per_task,
                                                   step_limit=args.step_limit)
        finally:
            adapter.close()
        save_manifest(manifest, manifest_path)
    shutil.copy2(manifest_path, out / 'manifest.json')

    cfg = build_runtime_config(args)
    options = {'asset_dir': args.asset_dir or None, 'jar': args.jar or None,
               'java_bin': args.java_bin or None,
               'dependency_path': args.text_agent_path or None}
    specs = episode_specs(manifest, options, args.limit)
    print(f'[run] manifest={manifest_path} episodes={len(specs)} '
          f'conditions={args.conditions} prompt_version={cfg.prompt_version} '
          f'action_mode={cfg.action_mode}', flush=True)

    def transport_factory(arm):
        return ScriptedTransport(scripted_response, delay_s=0.01) if args.scripted else None

    conditions = [item.strip() for item in args.conditions.split(',') if item.strip()]
    job = asyncio.run(run_suite(specs, cfg, out, conditions,
                                transport_factory=transport_factory, manifest=manifest))
    print(json.dumps(job['summary'], ensure_ascii=False, indent=2))
    return int(bool(job['infra_errors']))


def main():
    parser = argparse.ArgumentParser(description='LangGraph multi-environment actor/memory framework')
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('--config', required=True)
    run.add_argument('--episodes', required=True)
    run.add_argument('--output', required=True)
    run.add_argument('--scripted', action='store_true', help='no model server; graph plumbing only')
    smoke = sub.add_parser('smoke')
    smoke.add_argument('--output', required=True)
    smoke.add_argument('--real-environments', action='store_true')
    smoke.add_argument('--asset-dir')
    smoke.add_argument('--miniworld-dependencies')
    sw = sub.add_parser('scienceworld', help='run the frozen text agent from a text_agent manifest')
    sw.add_argument('--output', required=True)
    sw.add_argument('--manifest', default='', help='text_agent manifest; built when missing')
    sw.add_argument('--config', default='', help='runtime JSON with endpoints; defaults to one local endpoint')
    sw.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    sw.add_argument('--served-model-name', default='qwen3p5')
    sw.add_argument('--asset-dir', default=os.environ.get('SCIENCEWORLD_ASSET_DIR'))
    sw.add_argument('--jar', default='')
    sw.add_argument('--java-bin', default='')
    sw.add_argument('--text-agent-path', default=os.environ.get('TEXT_AGENT_PATH'),
                    help='checkout whose text_agent prompts/parsing/menu must be used')
    sw.add_argument('--split', default='dev', choices=['train', 'dev', 'test'])
    sw.add_argument('--variations-per-task', type=int, default=2)
    sw.add_argument('--tasks', default='')
    sw.add_argument('--step-limit', type=int, default=100)
    sw.add_argument('--limit', type=int, default=0)
    sw.add_argument('--conditions', default='off,on')
    sw.add_argument('--prompt-version', default='v2', choices=['v1', 'v2', 'v3'])
    sw.add_argument('--action-mode', default='free_form',
                    choices=['free_form', 'admissible_exact', 'admissible_menu'])
    sw.add_argument('--window', type=int, default=8)
    sw.add_argument('--recovery-retries', type=int, default=1)
    sw.add_argument('--fallback-action', default='')
    sw.add_argument('--memory', action='store_true', help='text_memory instead of short_window')
    sw.add_argument('--memory-representation', default='', choices=['', 'structured', 'slot'],
                    help='structured JSON summary (baseline) or slot memory')
    sw.add_argument('--memory-batch', type=int, default=4)
    sw.add_argument('--max-tokens', type=int, default=4096)
    sw.add_argument('--temperature', type=float, default=0.6)
    sw.add_argument('--top-p', type=float, default=0.95)
    sw.add_argument('--concurrency', type=int, default=8)
    sw.add_argument('--scripted', action='store_true', help='no model server; scripted replies')
    serve = sub.add_parser('server-command')
    serve.add_argument('--backend', choices=['vllm', 'sglang'], default='vllm')
    serve.add_argument('--model-path', required=True)
    serve.add_argument('--port', type=int, default=8000)
    serve.add_argument('--tensor-parallel', type=int, default=1)
    serve.add_argument('--pipeline-parallel', type=int, default=1)
    serve.add_argument('--gpu-ids', help='e.g. 0 for one replica, or 0,1 for TP=2')
    args = parser.parse_args()
    if args.command == 'server-command':
        cmd, env = ServerSpec(args.backend, args.model_path, args.port,
                             args.tensor_parallel, args.pipeline_parallel, gpu_ids=args.gpu_ids).command()
        print(json.dumps({'argv': cmd, 'environment': env, 'launched': False}, indent=2))
        return 0
    if args.command == 'run':
        cfg = RuntimeConfig.from_dict(json.loads(Path(args.config).read_text()))
        specs = [Episode(**x) for x in json.loads(Path(args.episodes).read_text())]
        return asyncio.run(execute(cfg, specs, args.output, args.scripted))
    if args.command == 'scienceworld':
        return run_scienceworld(args)
    cfg = RuntimeConfig([Endpoint('gpu0', 'http://127.0.0.1:8000/v1', 'scripted'),
                         Endpoint('gpu1', 'http://127.0.0.1:8001/v1', 'scripted')], environment_workers=4)
    specs = [Episode(f'fake-{i}', 'fake_miniworld' if i % 2 else 'fake_scienceworld',
                     max_steps=12, options={'success_after': 12}) for i in range(4)]
    if args.real_environments:
        workspace = Path(__file__).resolve().parents[3]
        specs += [Episode('real-scienceworld', 'scienceworld', 'find-animal', variation=150,
                          max_steps=3, options={'asset_dir': args.asset_dir or str(workspace / 'ScienceWorld/oss_upload/scienceworld_t5_assets'),
                                              'java_bin': str(workspace / 'ScienceWorld/.conda/bin')}),
                  Episode('real-miniworld', 'miniworld', max_steps=3,
                          options={'dependency_path': args.miniworld_dependencies or str(workspace / 'artifacts/vlm_maze_lora_20261123/python_deps')})]
    return asyncio.run(execute(cfg, specs, args.output, scripted=True))


if __name__ == '__main__':
    raise SystemExit(main())
