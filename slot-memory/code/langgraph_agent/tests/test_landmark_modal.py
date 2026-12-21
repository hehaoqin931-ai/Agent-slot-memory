"""Regression tests for Writer, modality isolation, counterbalancing and transition changes."""
import json
import numpy as np
import pytest
import torch

from langgraph_agent.landmark_eval import __main__ as cli, merge
from langgraph_agent.landmark_eval.actor_probe import margin, decode
from langgraph_agent.landmark_eval.memory import Evidence, Search
from langgraph_agent.landmark_eval.recognition import crop, parse_code, recognize, CODES
from langgraph_agent.landmark_eval.report import load
from langgraph_agent.landmark_eval.vision import Vision
from langgraph_agent.landmark_eval.world import layout, marks, support, observe, queries
from langgraph_agent.landmark_eval.symbolic import run


def test_parse_conservative():
    for c in CODES:
        assert parse_code(c.upper()) == c
    assert parse_code(' "Gold four dots." ') == 'gold_four_dots'
    for invalid in ('', 'blue', 'cross', 'red_circle', 'blue_circle and lime_cross'):
        assert parse_code(invalid) == 'unknown'
    assert crop(np.zeros((224,224,3),np.uint8)).shape == (256,256,3)
    with pytest.raises(ValueError):
        crop(np.zeros((128,128,3),np.uint8))


def test_margin():
    assert decode(1., 1.) == ''
    assert decode(-1., -2.) == 'LEFT'
    with pytest.raises(ValueError):
        margin({})
    with pytest.raises(ValueError):
        margin({'logprobs': {'content':[{'top_logprobs':[dict(token='A',logprob=0)]}]}})


@pytest.mark.parametrize('backend,readout', [('vllm','balanced'), ('sglang','scores')])
def test_no_rgb_full_pipeline(tmp_path, monkeypatch, backend, readout):
    import httpx
    monkeypatch.setenv('LANDMARK_URL', 'http://example.invalid/v1')
    def fail(*a):
        raise AssertionError('text-only run initialized renderer')
    monkeypatch.setattr(cli, 'renderer', fail)
    logs = []

    async def get(self, url, **k):
        return httpx.Response(200, request=httpx.Request('GET',url),json={'data':[{'id':'mock'}]})

    async def post(self,url,*,json,**kw):
        content = json['messages'][0]['content']
        assert len(content)==1 and content[0]['type']=='text'
        prompt = content[0]['text']
        assert 'seed' not in prompt and 'pair_id' not in prompt
        logs.append(prompt)
        if backend == 'sglang':
            assert 'regex' in json
        else:
            assert 'choice' in json['structured_outputs']
        choice = dict(finish_reason='stop',message={'content':'pink_star'})
        if json.get('logprobs'):
            assert json['top_logprobs']==2
            lhs, rhs = ('A','B') if readout=='balanced' else ('LEFT','RIGHT')
            a = ('branch: LEFT' in prompt) != ('A = RIGHT' in prompt)
            values = [dict(token=lhs,logprob=-.1 if a else -3),
                      dict(token=rhs,logprob=-3 if a else -.1)]
            choice.update(logprobs=dict(content=[dict(top_logprobs=values)]),finish_reason='length')
        else:
            assert 'Description:' in prompt
        return httpx.Response(200, request=httpx.Request('POST',url),json={'choices':[choice]})
    monkeypatch.setattr(httpx.AsyncClient,'get',get)
    monkeypatch.setattr(httpx.AsyncClient,'post',post)
    root = tmp_path/'shard0'
    cli.main(['maze','--seeds','41001','--levels','L1','--updates','0','--pairs','2',
              '--episodes','1','--writer','text','--writer-format','choice','--actor-input','text',
              '--actors','oracle','wrong','none','text','slot_0','--readout',readout,
              '--backend',backend,'--out',str(root),'--endpoint-model','mock','--checkpoint','mock'])
    assert logs
    rec = load(root/'41001_L1'/'1.json')
    assert all(w['raw']=='pink_star' for w in rec['writes'])
    assert all(r['correct']==int(r['arm']=='oracle') for r in rec['actors'] if r['arm'] in ('oracle','wrong'))
    assert len(merge.records(tmp_path))==1
    assert all(not json.loads(p.read_text())['frames'] for p in (root/'requests').glob('*.json'))


def test_fixed_sensor_preserves_actions():
    g = layout(41001)
    d = support(g)
    m = marks(g,'L2')
    q = queries(g,d,2)
    data = Evidence([observe(g,m,t) for t in d],[observe(g,m,t.prefix) for t in q])
    for arm,model,events in data.arms(13,[0,4],'resample','cpu','matrix_contrast'):
        if model:
            search = Search(data, arm, model)
            assert search.retrieve(0)
            assert torch.isfinite(search.pred).all()
            assert all(e['action_loss'] >= 0 for e in events)


def test_symbolic_matrix_no_mask():
    rows=list(run(51001,[0,64,128],'resample','cpu','matrix'))
    end=next(r for r in rows if r['split']=='held' and r['arm']=='slot_128')
    assert end['exact_lookup']==0 and end['top1'] > .5 and end['predicts_self'] < .25


def test_pixel_and_verified(tmp_path):
    pytest.importorskip('miniworld')
    from langgraph_agent.landmark_eval.world import renderer, at
    from langgraph_agent.landmark_eval.recognition import calibrate
    ref = calibrate()
    g = layout(41001)
    class Fake:
        def actor(self, request):
            assert request['frames'][0].shape == (256,256,3)
            return {'text': 'bad output'}
    for level in ['L2','L0']:
        m = marks(g,level)
        env = renderer(g,m)
        try:
            vision = Vision(env, Fake(), tmp_path, ['mock'], writer='verified', templates=ref)
            for c in g.cells:
                rgb=at(env,c,0)
                assert recognize(rgb, ref)[0]==m.get(c,{}).get('id','none')
            if m:
                assert vision.write(g.cells[0],0)==m[g.cells[0]]['id']
                assert vision.writes[g.cells[0],0]['llm_cue']=='unknown'
        finally:
            env.close()
            env.shadow_window.close()


def test_calibration_is_independent():
    from langgraph_agent.landmark_eval.calibration import split_eval
    rows = [dict(plain_margin=margin,mode='text',pair=i,advice=a)
            for i in range(2) for a,margin in [('LEFT',2),('RIGHT',1)]]
    rows[-1]['plain_margin'] = 100
    result = list(split_eval(rows, 1))
    assert [r['bias'] for r in result] == [1.5,1.5]
    assert [r['follows'] for r in result] == [1,0]


def test_hybrid_needs_model_shape():
    from langgraph_agent.landmark_eval.recognition import hybrid
    frame = np.zeros((224,224,3), np.uint8)
    frame[172:] = (31,122,242)
    assert hybrid(frame, 'four dots') == 'blue_four_dots'
    assert hybrid(frame, 'gold_circle') == 'blue_circle'
    assert hybrid(frame, 'circle or star') == 'unknown'
    assert hybrid(frame, '') == 'unknown'
