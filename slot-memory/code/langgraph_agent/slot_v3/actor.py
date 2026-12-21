"""Frozen local Qwen actor. Scores first-token choices, with a cyclic label rotation."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from ..landmark_eval.report import load,save,csv_table
from ..stitched_v2.public import digest
from .analysis import summarize
from .campaign import fingerprint
from .learner import train
from .reader import (SlotTransitionReader, history_inputs, choose, graph_tables, discrete,
                     plan, roll_table, fill_missing, counts, fuse_history)
from .scoring import score
from .worlds import build


class Frozen:
    def __init__(self,path,device):
        from transformers import AutoTokenizer, AutoModelForImageTextToText
        self.tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.tokenizer.padding_side = 'left'
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if device=='cuda' else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            path,dtype=dtype,local_files_only=True).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def logits(self,prompts,labels):
        ids = [self.tokenizer.encode(c,add_special_tokens=False) for c in labels]
        if any(len(row)!=1 for row in ids):
            raise ValueError('candidate codes must be single tokens')
        texts = [self.tokenizer.apply_chat_template([dict(role='user',content=p)],
                 add_generation_prompt=True,enable_thinking=False,tokenize=False) for p in prompts]
        batch = self.tokenizer(texts,return_tensors='pt',padding=True,add_special_tokens=False)
        logits = self.model(input_ids=batch.input_ids.to(self.device),
                            attention_mask=batch.attention_mask.to(self.device),
                            logits_to_keep=1,use_cache=False).logits
        return logits[:,-1,[r[0] for r in ids]].float().cpu().numpy(),batch.attention_mask.sum(1).tolist()


def advice(p,stage):
    models = {}
    for _,step,matrix,_,_ in train([p],[11],'matrix','cpu',[0,64,128],'resample',False):
        models[step] = matrix
    if stage=='v3':
        tables = graph_tables(p)
        def hard(m):
            return np.eye(len(m))[m.argmax(-1)]
        choices = {name:plan(hard(m),p.questions)[0] for name,m in models.items()}
        choices['table'] = plan(tables['reverse_table'],p.questions,True)[0]
        choices['factor'] = plan(tables['factor'],p.questions)[0]
        choices['fusion128'] = plan(fill_missing(counts(p),hard(models['128'])),p.questions)[0]
        choices['fusion'] = plan(fill_missing(counts(p),hard(models['64'])),p.questions)[0]
    else:
        x,m,g = history_inputs(p,16)
        choices = {name:choose(SlotTransitionReader(mat).project(x,m),g)[1] for name,mat in models.items()}
        choices['table'] = choose(roll_table(discrete(p)['assignment'],x,m),g)[1]
        choices['fusion128'] = choose(roll_table(fuse_history(counts(p),models['128']),x,m),g)[1]
        choices['fusion'] = choose(roll_table(fuse_history(counts(p),models['64']),x,m),g)[1]
    for old,new in [('random','random_slot'),('0','online'),('64','slot'),('128','slot128')]:
        choices[new] = choices.pop(old)
    return choices


def prompt(p,q,memory,rotation):
    s,moves,g = q
    k = 2 if moves else 4
    names = p.actions if moves else ('dax','wug','kiv','zop')
    if moves:
        introduction = ('The initial state was '+p.names[s]+'. The following actions were executed in order: '+
                        ' '.join(names[a] for a in moves)+'. No state was visible on the way. '
                        'Choose one final action to reach '+p.names[g]+'.')
    else:
        introduction = ('You are in '+p.names[s]+'. Reach '+p.names[g]+
                        ' in the fewest actions. Choose the first action. dax and kiv are inverses. '
                        'wug and zop are inverses.')
    if memory=='raw':
        evidence = 'Observed transitions (state action successor):\n'+'\n'.join(
           f'{p.names[u]} {names[a]} {p.names[v]}' for u,a,v in p.events().values())
    else:
        evidence = 'Suggested action: '+('unavailable' if memory<0 else names[memory])
    codes = 'ABCD'[:k]
    order = [(j+rotation)%k for j in range(k)]
    mapping = ', '.join(f'{c} = {names[a]}' for c,a in zip(codes,order))
    return (introduction+'\n'+evidence+'\nUse available memory. '+mapping+
            '. Return exactly one code from '+', '.join(codes)+'.'),order


def evaluate(stage,seed,model,batch,pairs):
    cond = {'v1':(3,0.,'iid'),'v2':(3,.1,'iid'),'v3':(1,0.,'factor')}[stage]
    p,t = build(stage,seed,cond)
    h,k = (3,4) if stage=='v3' else (16,2)
    ids = [i for i,(_,m,_) in enumerate(p.questions) if (not m or len(m)==h)][:pairs*2]
    methods = advice(p,stage)
    y = np.array(t.answers)[ids]
    # Only these two intervention arms can access private answer labels.
    methods.update(none=[-1]*len(y),raw=['raw']*len(y),oracle=y,wrong=(y+1)%k)
    prompts,lookups = {},{}
    for arm,actions in methods.items():
        for i,j in enumerate(ids):
            for rotation in range(k):
                text,order = prompt(p,p.questions[j],actions[i],rotation)
                key = digest(text)
                prompts[key] = text
                lookups[arm,i,rotation] = (key,order)
    keys = sorted(prompts,key=lambda x:len(prompts[x]))
    scored = {}
    for offset in range(0,len(keys),batch):
        part = keys[offset:offset+batch]
        logits,lengths = model.logits([prompts[k] for k in part],'ABCD'[:k])
        if not np.isfinite(logits).all():
            raise ValueError('invalid Actor scores')
        for key,ls,n in zip(part,logits,lengths,strict=True):
            scored[key] = dict(logits=ls.tolist(),tokens=n)
    rows,refs = [],{}
    for arm,actions in methods.items():
        links = [[lookups[arm,i,r] for r in range(k)] for i in range(len(y))]
        refs[arm] = [[key for key,_ in row] for row in links]
        logits = np.array([[np.array(scored[key]['logits'])[np.argsort(order)] for key,order in row]
                           for row in links])
        token_counts = [scored[key]['tokens'] for row in refs[arm] for key in row]
        for mode,val in [('balanced',logits.mean(1)),('direct',logits[:,0])]:
            pred = val.argmax(1)
            ties = (val==val.max(1,keepdims=True)).sum(1)>1
            metrics = score(y,pred,ties)
            metrics['mean_tokens'] = float(np.mean(token_counts))
            metrics['flip'] = float(np.mean(pred[::2]!=pred[1::2]))
            if arm not in ('raw','none'):
                a = np.array(actions[:len(y)])
                metrics.update(coverage=float(np.mean(a>=0)),
                               follow_count=int((pred==a).sum()),advice_count=int((a>=0).sum()),
                               planner_correct=float(np.mean(y==a)))
            rows.append(dict(arm=arm if mode=='balanced' else arm+'_direct',h=h,**metrics))
    return dict(seed=seed,condition=stage,rows=rows,evidence=p.fingerprint(),public=asdict(p),
                scores=scored,keys=refs,advice={k:list(map(int,v[:len(y)])) for k,v in methods.items()
                                      if k!='raw'},answers=y.tolist())


def aggregate(root):
    cfg=load(root/'manifest.json')
    if cfg['code']!=fingerprint():
        raise ValueError('actor code mismatch')
    records=[]
    for s in cfg['seeds']:
        r=load(root/'records'/f'{s}.json')
        if r['manifest']!=digest(cfg) or r['seed']!=s:
            raise ValueError('actor manifest mismatch')
        records.append({k:r[k] for k in ('condition','seed','rows')})
    n,c=summarize(root,records,cfg['stage'],actor=True)
    csv_table(root/'by_world.csv',(dict(seed=r['seed'],**{k:v for k,v in row.items() if k!='pred'})
                                   for r in records for row in r['rows']))
    result=dict(complete=True,manifest=digest(cfg),cells=len(records),summary=n,contrasts=c)
    save(root/'complete.json',result)
    print('SLOT_ACTOR_RESULT',json.dumps(result),flush=True)


def main():
    import transformers
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['v1','v2','v3','merge'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',type=Path)
    p.add_argument('--checkpoint')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--pairs',type=int,default=12)
    p.add_argument('--split',choices=['smoke','dev','confirm'],default='smoke')
    a=p.parse_args()
    if a.stage=='merge':
        return aggregate(a.out)
    if not a.model or not a.checkpoint or not 0<=a.rank<a.shards or a.batch<=0 or not 1<=a.pairs<=12:
        p.error('need local model path, immutable checkpoint ID and valid shard parameters')
    if a.split=='confirm' and a.pairs!=12:
        p.error('confirmation requires twelve pairs')
    torch.set_num_threads(4 if a.device=='cpu' else 1)
    if a.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('missing CUDA')
    start={'smoke':94001,'dev':95001,'confirm':77001}[a.split]+100*['v1','v2','v3'].index(a.stage)
    seeds=list(range(start,start+{'smoke':1,'dev':8,'confirm':80}[a.split]))
    cfg=dict(stage=a.stage,seeds=seeds,code=fingerprint(),batch=a.batch,pairs=a.pairs,
             checkpoint=a.checkpoint,model_config=digest(json.loads((a.model/'config.json').read_text())),
             device=a.device,torch=str(torch.__version__),transformers=transformers.__version__)
    path=a.out/'manifest.json'
    if path.exists() and load(path)!=cfg:
        raise ValueError('change output directory')
    if a.rank==0:
        save(path,cfg)
    model=None
    for seed in seeds[a.rank::a.shards]:
        path=a.out/'records'/f'{seed}.json'
        if path.exists():
            rec=load(path)
            if rec['manifest']!=digest(cfg) or rec['seed']!=seed:
                raise ValueError('incompatible Actor record')
            continue
        if model is None:
            model=Frozen(a.model,a.device)
        r=evaluate(a.stage,seed,model,a.batch,a.pairs)
        save(path,dict(manifest=digest(cfg),**r))
        print('actor',seed,len(r['scores']),flush=True)
    if a.shards==1:
        aggregate(a.out)


if __name__=='__main__':
    main()
