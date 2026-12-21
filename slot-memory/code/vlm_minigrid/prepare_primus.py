import argparse
import base64
import hashlib
import json
import lzma
from pathlib import Path
import shlex
import subprocess


NAME = 'vlm-minigrid-qwen35-08b-p0-reflection500-g1-r1-20261114'
BASE_COMMIT = '8d605c5fe4eb05f314b1aa699552918574bbc370'
IMAGE = 'hub.docker.alibaba-inc.com/sm-primus/docpo-verl-vllm024-cu130:v8-20260813'
MODELS = {
    '0.8B': {'model_id': 'Qwen/Qwen3.5-0.8B', 'model_type': 'qwen3_5',
             'model_version_uuid': '771531d36b734c50b14f53121ef199d6',
             'model_checkpoint_uuid': '2a1c4a3dcd214195a8b640daf00da4c9'},
    '4B': {'model_id': 'Qwen3-VL-4B', 'model_type': 'qwen3_vl',
           'model_version_uuid': None, 'model_checkpoint_uuid': None},
    '8B': {'model_id': 'Qwen3-VL-8B', 'model_type': 'qwen3_vl',
           'model_version_uuid': None, 'model_checkpoint_uuid': None},
}
SOURCE_FILES = (
    'vlm_minigrid/__init__.py', 'vlm_minigrid/run.py',
    'vlm_minigrid/prepare_primus.py', 'vlm_minigrid/test_run.py', 'vlm_minigrid/test_prepare.py',
    'vlm_minigrid/p0.py', 'vlm_minigrid/env_pool.py', 'vlm_minigrid/runtime.py',
    'cognitive_map_e0sem/__init__.py', 'cognitive_map_e0sem/agent_runtime/__init__.py',
    'cognitive_map_e0sem/agent_runtime/async_engine.py',
    'cognitive_map_e0sem/agent_runtime/env_pool.py',
    'cognitive_map_e0sem/agent_runtime/env_interface.py',
)


def prepare(model_size='0.8B', model_version_uuid=None, model_checkpoint_uuid=None, model_id=None):
    repository = Path(__file__).resolve().parent.parent
    if model_size not in MODELS:
        raise ValueError(f'Unsupported MiniGrid model size: {model_size}')
    selected = dict(MODELS[model_size])
    if model_version_uuid is not None:
        selected['model_version_uuid'] = model_version_uuid
    if model_checkpoint_uuid is not None:
        selected['model_checkpoint_uuid'] = model_checkpoint_uuid
    if model_id is not None:
        selected['model_id'] = model_id
    name = NAME if model_size == '0.8B' else NAME.replace('qwen35-08b', f'qwen3vl-{model_size.lower()}')
    source_commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repository,
                                   check=True, capture_output=True, text=True).stdout.strip()
    source = {name: (repository / name).read_text() for name in SOURCE_FILES}
    raw = json.dumps(source, sort_keys=True).encode()
    digest = hashlib.sha256(raw).hexdigest()
    encoded = base64.b64encode(lzma.compress(raw)).decode()
    chunks = [encoded[i:i + 5000] for i in range(0, len(encoded), 5000)]
    env = {f'MINIGRID_SOURCE_{i}': chunk for i, chunk in enumerate(chunks)}
    env.update(MINIGRID_SOURCE_CHUNKS=str(len(chunks)), MINIGRID_SOURCE_SHA256=digest,
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='0',
               PYTHONUNBUFFERED='1', SDL_VIDEODRIVER='dummy', OMP_NUM_THREADS='4',
               MINIGRID_BASE_COMMIT=BASE_COMMIT, MINIGRID_SOURCE_COMMIT=source_commit,
               MINIGRID_MODEL_SIZE=model_size, MINIGRID_MODEL_ID=selected['model_id'],
               MINIGRID_MODEL_TYPE=selected['model_type'])
    if selected['model_version_uuid']:
        env['MINIGRID_MODEL_VERSION'] = selected['model_version_uuid']
    bootstrap = (
        'import os,base64,lzma,json,hashlib,tempfile,pathlib,subprocess; '
        'e=os.environ; '
        'e.update(json.loads(pathlib.Path(e["PRIMUS_JOB_CONFIG_FILE_PATH"]).read_text())["minigrid_runtime_env"]); '
        'raw=lzma.decompress(base64.b64decode("".join(e["MINIGRID_SOURCE_"+str(i)] '
        'for i in range(int(e["MINIGRID_SOURCE_CHUNKS"]))))); '
        'assert hashlib.sha256(raw).hexdigest()==e["MINIGRID_SOURCE_SHA256"]; '
        'print(json.dumps({"bootstrap_stage":"source_verified"}),flush=True); '
        'src=json.loads(raw); '
        f'assert set(src)==set({SOURCE_FILES!r}); '
        'root=pathlib.Path(tempfile.mkdtemp(prefix="vlm_minigrid_",dir="/tmp")); '
        '[(root/n).parent.mkdir(parents=True,exist_ok=True) for n in src]; '
        '[(root/n).write_text(t) for n,t in src.items()]; '
        'e["PYTHONPATH"]=str(root); '
        'os.chdir(root); '
        'subprocess.run(["python","-B","-m","unittest","vlm_minigrid.test_run","-v"],check=True); '
        'print(json.dumps({"bootstrap_stage":"engineering_tests_passed"}),flush=True); '
        'mount=pathlib.Path(e["PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR"]); '
        'model=(mount/e["PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME"]).resolve(strict=True); '
        'config=json.loads((model/"config.json").read_text()); '
        'assert config.get("model_type")==e["MINIGRID_MODEL_TYPE"], "Mounted model architecture does not match selected model"; '
        'print(json.dumps({"model_mount":str(model),"model_type":config["model_type"]}),flush=True); '
        f'out=pathlib.Path(e["PRIMUS_SAVE_CHECKPOINT_DIR"])/{name!r}; '
        'os.execvp("python",["python","-B","-m","vlm_minigrid.run","--model",str(model),'
        '"--output",str(out),"--parallel-envs","32","--env-workers","8",'
        '"--episodes","500","--cap","256","--max-tokens","128",'
        '"--model-size",e["MINIGRID_MODEL_SIZE"],"--reflection-max-tokens","96",'
        '"--reflection-interval","30","--reflection-stall-steps","3",'
        '"--reflection-collision-cooldown","10","--max-reflections-per-episode","16"])'
    )
    command = ('cd /root/code/AgileCode && python -m pip install --disable-pip-version-check '
               '-i https://mirrors.cloud.aliyuncs.com/pypi/simple '
               '"minigrid==3.1.0" "gymnasium==1.3.0" '
               f'&& python -u -c {shlex.quote(bootstrap)}')
    log_directory = f'"${{PRIMUS_SAVE_CHECKPOINT_DIR:?}}/{name}_bootstrap"'
    launcher = (f'log_dir={log_directory}; mkdir "$log_dir" && '
                f'{{ {command}; }} 2>&1 | tee "$log_dir/launch.log"')
    command = f'bash -o pipefail -c {shlex.quote(launcher)}'
    if '\n' in command or len(command) > 8196:
        raise ValueError('Primus launch command must be one line and at most 8196 characters')
    return {
        'status': ('model_binding_required' if selected['model_version_uuid'] is None
                   else 'prepared_not_submitted'),
        'job_name': name, 'stage': 'edu_pigai_rl',
        'execution_mode': 'sampling', 'sampling_started': False, 'weights_updated': False,
        'evaluation_mode': 'frozen pretrained VLM; all episode outcomes retained',
        'pipeline': 'Isolated P0 runtime with local caption, inventory, structured action choice and reliable feedback; no external map or teacher demos',
        'protocol_change': 'DoorKey five-action sensor-assisted task, one current RGB plus local text and inventory, k5 reliable outcomes; differs from r10 pure RGB input and is not comparable to r9 FourRooms exploration/return probes',
        'model_size': model_size, 'model_type': selected['model_type'],
        'model_version_uuid': selected['model_version_uuid'], 'model_id': selected['model_id'],
        'model_checkpoint_uuid': selected['model_checkpoint_uuid'],
        'requires_model_version_binding': selected['model_version_uuid'] is None,
        'sampling': {'episodes': 500, 'seeds_start': 0, 'seeds_stop': 500,
                     'parallel_envs': 32, 'env_workers': 8, 'cap': 256,
                     'max_tokens': 128, 'enable_thinking': False,
                     'reflection_enabled': True, 'reflection_max_tokens': 96,
                     'reflection_interval': 30, 'reflection_stall_steps': 3,
                     'reflection_collision_cooldown': 10,
                     'max_reflections_per_episode': 16,
                     'reflection_schema': {'check': 'grounded evidence',
                                           'subgoal': ['get_key', 'unlock_door', 'reach_goal', 'explore'],
                                           'next': 'one concise immediate intention'},
                     'max_num_seqs': 256, 'max_model_len': 8192,
                     'gpu_memory_utilization': 0.9, 'enable_prefix_caching': True,
                     'images_per_request': 1, 'history_k': 5},
        'storage': 'container-local step JSONL/PNG; uncompressed local tar copied sequentially to persistent output',
        'docker_image': IMAGE, 'base_commit': BASE_COMMIT, 'source_commit': source_commit,
        'resource_pool': 'lingjun-a800-edu-surui',
        'node_spec_uuid': '2208e74bf66a4d43bed15ab8b11d81ff',
        'nodes': 1, 'gpus': 1, 'spot': 0, 'accept_spot': 0,
        'service_account': 'default', 'aimaster_enabled': False, 'enable_xpfs': False,
        'job_config': {'minigrid_runtime_env': env}, 'docker_command': command,
        'command_characters': len(command), 'bootstrap_python': bootstrap,
        'bootstrap_log': '$PRIMUS_SAVE_CHECKPOINT_DIR/' + name + '_bootstrap/launch.log',
        'source_sha256': digest,
        'files_sha256': {n: hashlib.sha256(t.encode()).hexdigest() for n, t in source.items()},
        'output': '$PRIMUS_SAVE_CHECKPOINT_DIR/' + name, 'model_mount_verified': False,
        'required_preflight': ['Verify the exact model can be mounted with authorized access',
                               'Recheck live resource availability and Service Account',
                               'Verify installed vLLM/Transformers and native model support',
                               'Require complete unique episodes and successful artifact publication; capability scores never gate sampling'],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-size', choices=tuple(MODELS), default='0.8B')
    parser.add_argument('--model-version-uuid')
    parser.add_argument('--model-checkpoint-uuid')
    parser.add_argument('--model-id')
    args = parser.parse_args()
    candidate = prepare(args.model_size, args.model_version_uuid,
                        args.model_checkpoint_uuid, args.model_id)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(candidate, stream, indent=2)
    args.output.chmod(0o600)
    print(json.dumps({'candidate': str(args.output), 'status': candidate['status'],
                      'command_characters': candidate['command_characters'],
                      'source_sha256': candidate['source_sha256']}))


if __name__ == '__main__':
    main()
