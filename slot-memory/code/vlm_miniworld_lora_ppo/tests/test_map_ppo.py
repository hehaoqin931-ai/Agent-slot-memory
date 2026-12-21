"""Map-memory PPO tests: image parity, frozen histories and actual CPU gradients."""
import json
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vlm_miniworld_lora_ppo.map_memory import digest, pixels, protocol_history
from vlm_miniworld_lora_ppo.serving import JsonLinePromptBuilder, VllmActorSampler
from vlm_miniworld_lora_ppo.summary_ppo import (
    EpisodeMemory, FrameArchive, FrozenSummaryWriter, MemoryRunner, SummaryPPOConfig,
    _build_writer, _ppo_update, _writer_processor, collect_rollout, compute_gae,
    fixed_parity_batch, save_scripted_preflight, score_rollout_values)
from vlm_miniworld_lora_ppo.tests.test_serving import (
    FakeProcessor, _FakeEngine, _Output, _Completion, _Item, _candidates)
from vlm_miniworld_lora_ppo.tests.test_summary_ppo import FakeActor


def cfg(**kwargs):
    return SummaryPPOConfig(memory_mode='egocentric_map', **kwargs)


def history(side=121):
    return protocol_history(([np.zeros((8,8,3), np.uint8)], [], [], None, 0),
                            cfg(map_max_pixels=side))


def test_map_image_is_identical_in_vllm_and_hf_pack(monkeypatch):
    class Processor(FakeProcessor):
        def __call__(self, text=None, images=None, **kwargs):
            self.images = images
            self.text = text
            return super().__call__(text, images, **kwargs)
    processor = Processor()
    builder = JsonLinePromptBuilder(processor)
    h = history()
    builder.pack([h], torch.device('cpu'), torch.float32)
    hf_images = [np.asarray(x) for x in processor.images[0]]
    engine = _FakeEngine([_Output([_Completion([12], [{11:_Item(-1),12:_Item(-2),13:_Item(-3)}])], [1,2])])
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(SamplingParams=lambda **kw: kw))
    sampler = VllmActorSampler('/no-model', builder, engine=engine)
    sampler.decide([h], _candidates(), 1.)
    request = engine.requests[0]
    assert request['prompt'] == processor.text[0]
    served_images = [np.asarray(x) for x in request['multi_modal_data']['image']]
    assert len(hf_images) == len(served_images) == 2
    assert hf_images[0].shape == (121,121,3)
    assert hf_images[1].shape == (8,8,3)
    assert all(np.array_equal(a,b) for a,b in zip(hf_images,served_images))
    assert 'summary = egocentric' in request['prompt']


def test_map_grouping_accounts_for_visual_dimensions_and_avoids_png_cache():
    builder = JsonLinePromptBuilder(FakeProcessor())
    small, large = history(121), history(512)
    assert builder.lengths([small])[0] != builder.lengths([large])[0]
    assert all(not isinstance(value, bytes) for key in builder._len_cache for value in key)
    stale = list(small); stale[3] = dict(stale[3], through_step=1)
    with pytest.raises(ValueError, match='stale'):
        builder.pack([stale], torch.device('cpu'), torch.float32)


def test_map_mode_never_loads_writer(monkeypatch, tmp_path):
    from vlm_miniworld_lora_ppo import summary_ppo
    def forbidden(*args, **kwargs):
        raise AssertionError('writer loaded in map mode')
    monkeypatch.setattr(summary_ppo, 'VllmSummarySampler', forbidden)
    assert _writer_processor('/does-not-exist', 'egocentric_map') is None
    from vlm_miniworld_lora_ppo.junction_env import junction_config
    writer = _build_writer(Path('/does-not-exist'), None, junction_config(), cfg(), 'float32')
    state = EpisodeMemory(0); state.map_snapshot = history()[3]
    # Need a current initial history for the cadence guard.
    from vlm_miniworld_lora_ppo.nav_summary import SummaryConfig
    state.reset(0, np.zeros((8,8,3), np.uint8), False, SummaryConfig())
    state.map_snapshot = history()[3]
    assert writer.update_due([SimpleNamespace(memory=state)]) == (0,0)
    assert writer.sampler is None
    report = save_scripted_preflight(str(tmp_path), cfg())
    assert report['actor_image_count'] == 5 and not report['writer_loaded']


def test_model_preflight_skips_writer_loading(monkeypatch, tmp_path):
    from vlm_miniworld_lora_ppo import run_summary_ppo
    from vlm_miniworld_lora_ppo.junction_env import junction_config
    policy=TinyPolicy()
    policy.action_ids=torch.tensor([11,12,13])
    policy.forward_inputs=lambda inputs: SimpleNamespace(
        logits=torch.zeros((1,3)),value=torch.zeros(1))
    monkeypatch.setattr(run_summary_ppo,'build_ppo_policy',lambda *a,**kw:(policy,{}))
    monkeypatch.setattr(run_summary_ppo,'resolve_action_candidates',lambda *a,**kw:_candidates())
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace())
    result=run_summary_ppo.run_preflight('/fake-actor',str(tmp_path),cfg(),junction_config(),
                                        writer_model_path='/missing-writer')
    assert result['status']=='preflight_pass' and not result['writer_loaded']
    assert result['actor_images_max']==5


def test_map_full_config_preserves_sixteen_card_training_controls():
    root=Path(__file__).resolve().parents[1]/'configs'
    base=json.loads((root/'miniworld_summary_actor_ppo_full.json').read_text())
    mapped=json.loads((root/'miniworld_map_actor_ppo_full.json').read_text())
    assert mapped['env']==base['env'] and mapped['data']==base['data']
    delta={k for k in mapped['summary_ppo'] if mapped['summary_ppo'][k]!=base['summary_ppo'].get(k)}
    assert delta=={'memory_mode','map_max_pixels'}
    cfg().validate(16)
    batch=fixed_parity_batch(__import__('vlm_miniworld_lora_ppo.config',fromlist=['EnvConfig']).EnvConfig(),cfg(),7)
    assert all(row[3]['through_step']==row[4]+len(row[0])-1 for row in batch)
    assert all(len(JsonLinePromptBuilder(FakeProcessor()).messages(row)[1])==len(row[0])+1 for row in batch)


class TinyPolicy:
    """Trainable LoRA/value stand-in; no pretrained weights or model download."""
    def __init__(self):
        from vlm_miniworld_lora_ppo.policy import LoRALinear
        self.processor=FakeProcessor()
        self.builder=JsonLinePromptBuilder(self.processor)
        self.device=torch.device('cpu'); self.dtype=torch.float32
        self.model=LoRALinear(torch.nn.Linear(3,3), rank=2, alpha=4)
        self.value_head=torch.nn.Linear(3,1)
        self.seen=[]
    def trainable_parameters(self):
        return [p for p in list(self.model.parameters())+list(self.value_head.parameters()) if p.requires_grad]
    def forward_histories(self, histories, group_chunk=8):
        from vlm_miniworld_lora_ppo.policy import PolicyOutput
        self.seen.extend((row[3]['through_step'],digest(row[3])) for row in histories)
        values=[]
        for row in histories:
            _, images=self.builder.messages(row)
            values.append([float(np.asarray(images[0]).mean())/255,
                           float(np.asarray(images[-1]).mean())/255, 1.])
        features=torch.tensor(values)
        return PolicyOutput(logits=self.model(features),value=self.value_head(features).squeeze(-1),hidden=features)


def test_real_map_rollout_snapshot_bootstrap_and_ppo_gradient(tmp_path):
    pytest.importorskip('miniworld')
    from langgraph_agent.miniworld import build_suite
    from vlm_miniworld_lora_ppo.junction_env import junction_config
    from vlm_miniworld_lora_ppo.env import make_env
    from vlm_miniworld_lora_ppo.config import PpoConfig
    env_cfg=junction_config(rows=5,cols=5)
    options=build_suite(total=1,rows=5,cols=5,skip_invalid=True)[0]['options']
    spec={'task_id':0,'pair':(tuple(options['start']),tuple(options['goal'])),
          'heading':options['heading'],'seed':0}
    settings=cfg(n_envs_per_rank=1,rollout_steps=4,microbatch=2,
                 local_minibatch=4,ppo_epochs=1)
    env=make_env(env_cfg)
    try:
        runner=MemoryRunner(env,env_cfg,PpoConfig(),np.random.default_rng(1),[spec['pair']],1,0,settings,0)
        runner.start(spec)
        initial=digest(runner.context()[3])
        policy=TinyPolicy(); actor=FakeActor(actions=[1]*4)
        writer=FrozenSummaryWriter(None,memory_mode='egocentric_map')
        archive=FrameArchive(tmp_path/'frames')
        rollout=StringIO(); values=StringIO()
        chains, metrics=collect_rollout(policy,actor,writer,[runner],settings,PpoConfig(),[spec['pair']],3,1,
            StringIO(),StringIO(),tmp_path,rollout_log=rollout,frame_archive=archive)
        assert not policy.seen  # No learner forward during actor sampling.
        transitions=[t for c in chains for t in c.transitions]
        assert len(transitions)==4 and metrics['writer_calls']==0
        assert [t.history[3]['through_step'] for t in transitions]==[0,1,2,3]
        assert chains[0].end_history[3]['through_step']==4
        frozen=[digest(t.history[3]) for t in transitions]
        # Subsequent environment changes must not mutate sampled map snapshots.
        runner.act('RIGHT')
        assert frozen==[digest(t.history[3]) for t in transitions]
        score_rollout_values(policy,chains,settings,values)
        assert (4,digest(chains[0].end_history[3])) in policy.seen
        assert compute_gae(chains,settings)==4
        before=[p.detach().clone() for p in policy.trainable_parameters()]
        optimizer=torch.optim.Adam(policy.trainable_parameters(),lr=.01)
        result=_ppo_update(policy,transitions,settings,optimizer,np.random.default_rng(5))
        assert result['optimizer_steps']==1
        assert all(torch.isfinite(p).all() for p in policy.trainable_parameters())
        assert any(not torch.equal(a,b) for a,b in zip(before,policy.trainable_parameters()))
        assert policy.model.lora_B.grad is not None and policy.model.lora_B.grad.abs().sum()>0
        assert policy.value_head.weight.grad is not None and policy.value_head.weight.grad.abs().sum()>0
        assert frozen==[digest(t.history[3]) for t in transitions]
        logged=[json.loads(line) for line in rollout.getvalue().splitlines()]
        for item,t in zip(logged,transitions):
            assert item['map_sha256']==digest(t.history[3])
            assert list((tmp_path/'frames'/item['map_frame_sha256'][:2]).glob(item['map_frame_sha256']+'.png'))
        runner.start(spec)
        assert runner.memory.t==0 and digest(runner.context()[3])==initial
    finally:
        env.close()
