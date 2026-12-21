from argparse import Namespace
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from langgraph_agent.landmark_eval.validation.tunnel.phase import fit
from langgraph_agent.landmark_eval.validation.tunnel.preflight import generate
from langgraph_agent.slot_v3 import actor
from langgraph_agent.slot_v3.analysis import summarize
from langgraph_agent.slot_v3.campaign import run,merge,load
from langgraph_agent.slot_v3.learner import train,schedule
from langgraph_agent.slot_v3.worlds import history,composition,vectors
from langgraph_agent.slot_v3.reader import (
    counts,discrete,SlotTransitionReader,choose,history_inputs,fuse_history,
    graph_tables,roll_table,plan
)
from langgraph_agent.slot_v3.scoring import graph_metrics


@pytest.fixture(scope='module',autouse=True)
def cpu():
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('objective',['matrix','base'])
def test_vmapped_matches_legacy_and_no_contamination(objective):
    p,_=history(81001,3,0.,'iid')
    other,_=history(81002,3,.2,'iid')
    checked = {}
    for step,b,rows in fit(11,generate(81001)[0],objective):
        target = torch.stack([b.scores(rows,[(a,)]*8,b.bind(rows)) for a in p.actions],1)/8
        checked[step.replace('slot_','')] = target.numpy()
    outputs=[]
    for second in (other,p):
        part={}
        for j,k,mat,_,audit in train([p,second],[11,29],objective,'cpu',[0,64],'resample',False):
            if j==0:
                np.testing.assert_allclose(mat,checked[k],atol=3e-4)
                part[k]=audit['weights']
        outputs.append(part)
    assert outputs[0]==outputs[1] and set(outputs[0])==set(checked)


def test_frozen_evidence_and_samplers():
    p,t=history(81001,3,.1,'iid')
    original=p.fingerprint()
    fixed,resample,recent=[schedule(p,11,64,s) for s in ('fixed','resample','recent')]
    assert fixed[:4]==resample[:4] and fixed[4]==fixed[3]!=resample[4]
    assert recent[-1]==list(range(40,72))
    assert len(p.events())==counts(p).sum()==72
    q=replace(p,questions=tuple(reversed(p.questions)))
    def state(r):
        return [a['weights'] for _,_,_,_,a in train([r],[11],'matrix','cpu',[0,64],'resample',False)]
    assert state(p)==state(q)
    assert original==p.fingerprint()


def test_history_controls_and_systematic_errors():
    p,t=history(81001,3,0.,'iid')
    q,_=history(81001,3,.2,'systematic')
    assert p.questions==q.questions and p.episodes!=q.episodes
    assert max((counts(q)>0).sum(-1).ravel())==1
    for h in (4,8,16):
        x,m,g=history_inputs(p,h)
        assert np.all(x[::2]!=x[1::2]) and np.array_equal(m[::2],m[1::2])
        assert np.array_equal(g[::2],g[1::2])
        y=np.array([a for a,path in zip(t.answers,t.paths) if len(path)==h])
        for mat in discrete(p).values():
            assert np.all(choose(roll_table(mat,x,m),g)[1]==y)
    c=counts(p)
    assert np.array_equal(fuse_history(c,np.random.default_rng(3).random(c.shape)),discrete(p)['assignment'])


def test_reader_projection_and_belief():
    p,t=history(81003,3,0.,'iid')
    x,m,g=history_inputs(p,16)
    reader=SlotTransitionReader(discrete(p)['assignment'])
    path,actions=reader.project(x,m)
    for k in (4,0):
        z,vals=reader.soft(x,m,k)
        assert np.array_equal(z,path)
        np.testing.assert_allclose(vals.sum(-1),1.)
    assert np.array_equal(choose((path,actions),g)[1],t.answers[-24:])


@pytest.mark.parametrize('seed',[89001,89002,89003,89004,89005])
def test_composition_no_leakage(seed):
    p,t=composition(seed)
    scrambled,truth=composition(seed,True)
    assert t.answers==truth.answers and p.fingerprint()!=scrambled.fingerprint()
    assert len(p.events())==176 and len(vectors(p.names))==64
    seen={e:i for i,b in enumerate(p.episodes) for e in b}
    assert [t.splits.count(k) for k in ('seen','reverse','held')]==[176,16,64]
    hold=set()
    for (s,a,g),part in zip(t.transitions,t.splits):
        if part=='held':
            assert (s,a,g) not in seen and (g,(a+2)%4,s) not in seen
            hold.add((s,a,g))
    for (s,_,goal),ans,path in zip(p.questions,t.answers,t.paths):
        route=list(zip((s,)+path[:-1],[ans]*3,path))
        assert path[-1]==goal and sum(e in hold for e in route)==1
        assert len({seen[e] for e in route if e in seen})==2
    tables=graph_tables(p)
    assert graph_metrics(p,t,tables['factor'],'factor')[0]['arrival']==1
    assert (plan(tables['reverse_table'],p.questions)[0]==-1).all()


def test_shard_resume_incomplete_and_corruption(tmp_path):
    a=Namespace(stage='v3',split='smoke',worlds=2,inits=[11],budgets=[0,64],
                batch=1,device='cpu',shards=2,rank=0,out=tmp_path)
    run(a)
    with pytest.raises(ValueError,match='incomplete'):
        merge(tmp_path)
    a.rank=1
    run(a)
    merge(tmp_path)
    assert load(tmp_path/'complete.json')['cells']==4
    expected=(tmp_path/'summary.csv').read_bytes()
    f=tmp_path/'records/factor-r1-e0/89002.json'
    f.unlink()
    run(a)
    merge(tmp_path)
    assert expected==(tmp_path/'summary.csv').read_bytes()
    a.batch=2
    with pytest.raises(ValueError,match='incompatible'):
        run(a)
    f.write_text(json.dumps({'data':{},'sha256':'wrong'}))
    with pytest.raises(ValueError,match='corrupted'):
        merge(tmp_path)


def test_missing_arm_rejected(tmp_path):
    r=dict(condition='test',seed=1,rows=[dict(arm='a',h=3)])
    with pytest.raises(ValueError,match='different arm'):
        summarize(tmp_path,[r,dict(r,seed=2,rows=[])],'v3')


class Follow:
    def logits(self,prompts,labels):
        logits=np.zeros((len(prompts),len(labels)))
        for i,p in enumerate(prompts):
            if 'Suggested action: ' in p:
                word=p.split('Suggested action: ')[1].splitlines()[0]
                for j,c in enumerate(labels):
                    if c+' = '+word in p:
                        logits[i,j]=2
        return logits,[100]*len(prompts)


@pytest.mark.parametrize('stage',['v1','v2','v3'])
def test_actor_mapping_and_oracle_negative_control(stage):
    r=actor.evaluate(stage,94001,Follow(),4,2)
    rows={row['arm']:row for row in r['rows']}
    assert rows['oracle']['correct']==1 and rows['wrong']['correct']==0
    assert rows['wrong']['follow_count']==4 and rows['none']['ties']==1
    assert rows['slot']['correct']==rows['slot']['planner_correct'] or rows['slot']['coverage']<1
    assert len(r['keys']['raw'][0])==(4 if stage=='v3' else 2)


def test_vector_has_identical_initial_parameters():
    from langgraph_agent.slot_v3.learner import template
    matrix=template(11,'matrix').state_dict()
    other=template(11,'vector').state_dict()
    assert matrix.keys()==other.keys()
    assert all(torch.equal(matrix[k],v) for k,v in other.items())


def test_no_query_changes_matching_or_counts():
    p,_=history(81001,3,.1,'iid')
    q=replace(p,questions=())
    assert np.array_equal(discrete(p)['assignment'],discrete(q)['assignment'])
    assert np.all(discrete(p)['assignment'].sum(0)==1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA acceptance on allocation only')
def test_cuda_batch():
    cells=[history(seed,3,.1,'iid')[0] for seed in (81001,81002)]
    for obj in ('matrix','base','vector'):
        results=list(train(cells,[11,29],obj,'cuda',[0,64],'resample',True))
        assert len(results)==6 and np.isfinite(results[-1][2]).all()
