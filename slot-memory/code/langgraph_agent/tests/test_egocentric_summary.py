import asyncio
import hashlib
import io
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from langgraph_agent.artifacts import EpisodeArchive
from langgraph_agent.bindings import PromptBinding
from langgraph_agent.config import Endpoint, Episode, RuntimeConfig
from langgraph_agent.egocentric_summary import EgocentricSummary
from vlm_miniworld_lora_ppo.junction_env import junction_config, landmark_records
from vlm_miniworld_lora_ppo.maze import MazeGeometry


def config(**kwargs):
    return RuntimeConfig([Endpoint('a', 'http://a/v1', 'm')],
                         memory_representation='egocentric_map', actor_mode='json_line', **kwargs)


def test_map_is_ego_oriented_and_hides_unseen_landmarks():
    geometry = MazeGeometry(junction_config(rows=5, cols=5))
    xy = geometry.cell_center((2, 2))
    env = SimpleNamespace(geometry=geometry, landmarks=landmark_records(geometry),
                          agent_xy=xy, agent=SimpleNamespace(dir=0))
    summary = EgocentricSummary(env)
    # A deliberately tiny known patch east of the agent; all other ground
    # and landmarks remain unseen despite being in the renderer's geometry.
    summary.map.seen[:] = ((summary.map._xx > xy[0]+2) &
                          (summary.map._xx < xy[0]+3) &
                          (abs(summary.map._zz-xy[1]) < .2))
    assert not summary.map.seen_landmarks
    def known_pixels(heading):
        data, _ = summary.map.render_png(xy, heading)
        pixels = np.asarray(Image.open(io.BytesIO(data)))
        allowed = {(23,32,41), (89,134,124), (255,255,255)}
        assert set(map(tuple, pixels.reshape(-1,3))) <= allowed
        return np.argwhere(np.all(pixels == (89,134,124), axis=-1)), pixels.shape[0]//2
    points, center = known_pixels(0)
    assert points[:,0].mean() < center  # east is forward at dir=0
    points, center = known_pixels(math.pi/2)
    assert points[:,1].mean() > center  # east is right when facing north


def test_current_map_transport_and_stale_guard(tmp_path):
    archive = EpisodeArchive(tmp_path, 'ep')
    cfg = config()
    binding = PromptBinding('miniworld', cfg)
    for step in range(2):
        data = io.BytesIO()
        Image.new('RGB', (121,121), (step,80,90)).save(data, format='PNG')
        archive.observation(step, {'public': {
            'frame': np.full((224,224,3), step, np.uint8),
            'summary_map_png': data.getvalue(),
            'summary_map': {'through_step': step, 'extent_m': 12.0}},
            'audit': {'private': 'AUDIT_ONLY_DO_NOT_PROMPT'}})
    archive.transition(0, {'action': 'RIGHT'})
    state = {'step': 1, 'task_text': 'Find and reach the red cube.',
             'memory_snapshot': None, 'spec': {'options': {'env_config': {
                 'action_mode': 'junction', 'forward_step': 1, 'turn_step_deg': 45}}}}
    messages, audit = binding.actor(archive, state)
    content = audit[1]['content']
    refs = [x for x in content if x['type']=='image_reference']
    assert len(refs) == 3  # current map + two real frames
    assert refs[0]['path'].endswith('summary_maps/000001.png')
    assert refs[0]['sha256'] == hashlib.sha256(open(refs[0]['path'], 'rb').read()).hexdigest()
    text = json.dumps(audit)
    assert 'Updated through frame 1' in text
    assert 'executed_action=RIGHT' in text
    assert 'AUDIT_ONLY' not in text and 'memory = null' not in text
    assert sum(x['type']=='image_url' for x in messages[1]['content']) == 3
    archive._observations[1]['public']['summary_map']['through_step'] = 0
    with pytest.raises(ValueError, match='stale'):
        binding.actor(archive, state)


def test_map_config_and_environment_guard(tmp_path):
    with pytest.raises(ValueError, match='requires memory_enabled'):
        config(memory_enabled=False).validate()
    from langgraph_agent.runtime import AgentRuntime
    from langgraph_agent.inference import ScriptedTransport
    async def check():
        runtime = AgentRuntime(config(), tmp_path/'run', ScriptedTransport(lambda r: '{}'))
        try:
            with pytest.raises(ValueError, match='native MiniWorld'):
                await runtime.run([Episode('ep', 'fake_scienceworld')])
        finally:
            await runtime.close()
    asyncio.run(check())


def test_real_minworld_map_rollout_without_writer(tmp_path):
    pytest.importorskip('miniworld')
    from langgraph_agent.inference import ScriptedTransport
    from langgraph_agent.runtime import AgentRuntime
    from langgraph_agent.miniworld import build_suite
    async def check():
        # Use the same valid-suite construction as today's 5x5 launcher.
        specs = [Episode(**s) for s in build_suite(total=1, max_steps=4,
                                                  rows=5, cols=5, skip_invalid=True)]
        seen = []
        def respond(req):
            seen.append(req)
            return '{"action": "RIGHT"}'
        runtime = AgentRuntime(config(environment_workers=1), tmp_path/'run',
                               ScriptedTransport(respond))
        try:
            result = await runtime.run(specs)
            assert result['transitions'] == 4, result
            assert len(seen) == 4 and all(r.purpose=='actor' for r in seen)
            folder = tmp_path/'run/episodes'/specs[0].episode_id
            assert len(list((folder/'summary_maps').glob('*.png'))) == 5
            hashes=[]
            for step in range(5):
                obs=json.loads((folder/'observations'/f'{step:06d}.json').read_text())['public']
                assert obs['summary_map']['through_step'] == step
                hashes.append(obs['summary_map_sha256'])
            assert len(set(hashes)) > 1
            for step, req in enumerate(seen):
                refs=[x for x in req.audit_messages[1]['content'] if x['type']=='image_reference']
                assert refs[0]['path'].endswith(f'summary_maps/{step:06d}.png')
            assert result['results'][0]['memory_version']==0
            assert result['results'][0]['map_summary_frames']==5
        finally:
            await runtime.close()
    asyncio.run(check())
