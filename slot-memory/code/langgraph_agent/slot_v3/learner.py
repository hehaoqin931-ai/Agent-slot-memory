"""Independent Binder replicas batched with vmap. No private scoring objects."""
from functools import lru_cache
import random

import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

from ..slot_binding import SlotBank, phase_features
from ..landmark_eval.memory import MatrixTransition
from ..stitched_v2.learning import tensor_digest
from ..stitched_v2.public import digest
from .worlds import vectors


class VectorTransition(MatrixTransition):
    """Same initialized parameters as MatrixTransition, nonperiodic state and cosine readout."""
    def bind(self, rows):
        return nn.functional.normalize(self.router(rows),dim=-1)

    def predict(self, phase, action):
        w = self.proj(action).reshape(-1,self.slots,self.slots)
        return nn.functional.normalize(torch.bmm(w,phase.unsqueeze(-1)).squeeze(-1),dim=-1)


class Core(nn.Module):
    def __init__(self, init, objective):
        super().__init__()
        base = SlotBank(0,0,0,seed=init).binder
        if objective in ('matrix','vector'):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(init)
                base = (MatrixTransition if objective=='matrix' else VectorTransition)(base)
        elif objective!='base':
            raise ValueError(objective)
        self.net = base

    def forward(self, x, a=None):
        return self.net.bind(x) if a is None else self.net.predict(x,a)


@lru_cache(maxsize=32)
def template(init, objective):
    return Core(init,objective)


@lru_cache(maxsize=2)
def controls(actions):
    return SlotBank(0,0,0,seed=0).action_vectors(actions)


def schedule(public, init, updates, sampler):
    episodes = public.episodes
    size = len(episodes[0])
    n = len(episodes)*size
    if any(len(b)!=size for b in episodes):
        raise ValueError('uneven online batches')
    if sampler not in ('fixed','resample','recent'):
        raise ValueError(sampler)
    rng = random.Random(init)
    fresh = [list(range(j,j+size)) for j in range(0,n,size)]
    k = min(n,32)
    fixed = rng.sample(range(n),k)
    replay = []
    for i in range(updates):
        batch = fixed if i==0 or sampler=='fixed' else rng.sample(range(n),k)
        replay.append(list(range(n-k,n)) if sampler=='recent' else batch)
    return fresh+replay


class Ensemble:
    """Same optimizer settings as Binder. Sum world losses so gradients are independent."""
    def __init__(self, public, inits, objective, device):
        models = [template(i,objective) for i in inits]
        weights,buffers = stack_module_state(models)
        if buffers:
            raise ValueError('unexpected model buffers')
        self.vector = objective=='vector'
        self.params = {k:nn.Parameter(v.detach().to(device)) for k,v in weights.items()}
        self.optim = torch.optim.AdamW(self.params.values(),lr=.003,foreach=False)
        self.bind = vmap(lambda w,x:functional_call(models[0],w,(x,)))
        self.step = vmap(lambda w,x,a:functional_call(models[0],w,(x,a)))
        self.rows = vectors(public.names).to(device).expand(len(inits),-1,-1)
        self.actions = controls(public.actions).to(device)
        self.world = torch.arange(len(inits),device=device)[:,None]

    def update(self, events):
        x,a,y = events.unbind(-1)
        z = self.bind(self.params,self.rows)
        pred = self.step(self.params,z[self.world,x],self.actions[a])
        if self.vector:
            sim = (pred @ z.transpose(1,2)) * (z.size(-1)/.08)
        else:
            sim = phase_features(pred) @ phase_features(z).transpose(1,2) / .08
        # Same negatives as the original Binder: only states in this update.
        mask = torch.zeros(z.shape[:2],device=z.device,dtype=torch.bool)
        mask.scatter_(1,x,True)
        mask.scatter_(1,y,True)
        denom = sim.masked_fill(~mask[:,None,:],-torch.inf).logsumexp(-1)
        pos = sim.gather(2,y.unsqueeze(-1)).squeeze(-1)
        target = z[self.world,y]
        penalty = (1-(pred*target).sum(-1) if self.vector else (1-(pred-target).cos()).mean(-1))
        loss = (denom-pos+penalty).mean(1)
        self.optim.zero_grad(set_to_none=True)
        loss.sum().backward()
        self.optim.step()
        return loss.detach()

    @torch.no_grad()
    def predict(self, questions, continuous):
        z = self.bind(self.params,self.rows)
        b,n,d = z.shape
        k = len(self.actions)
        pred = self.step(self.params,z.repeat_interleave(k,dim=1),
                         self.actions.repeat(n,1).expand(b,-1,-1))
        def sim(p):
            if self.vector:
                return p @ z.transpose(1,2)
            return (phase_features(p) @ phase_features(z).transpose(1,2))/d
        matrix = sim(pred).reshape(b,n,k,n).cpu().numpy()
        free = {}
        if continuous:
            for h in (4,8,16):
                part = [[(s,m) for s,m,_ in batch if len(m)==h] for batch in questions]
                src = torch.tensor([[s for s,_ in row] for row in part],device=z.device)
                moves = torch.tensor([[m for _,m in row] for row in part],device=z.device)
                phase = z[self.world,src]
                history = []
                for a in moves.unbind(-1):
                    phase = self.step(self.params,phase,self.actions[a])
                    history.append(sim(phase).argmax(-1))
                final = self.step(self.params,phase.repeat_interleave(2,dim=1),
                                  self.actions[:2].repeat(src.size(1),1).expand(b,-1,-1))
                free[h] = (torch.stack(history,2).cpu().numpy(),
                           sim(final).reshape(b,-1,2,n).cpu().numpy())
        return matrix,free


def train(public, inits, objective, device, budgets, sampler, continuous):
    """Yield snapshots as arrays. Evaluation never receives the optimizer or model."""
    model = Ensemble(public[0],inits,objective,device)
    offset = len(public[0].episodes)
    plans = [schedule(p,i,max(budgets),sampler) for p,i in zip(public,inits,strict=True)]
    pool = torch.tensor([list(p.events().values()) for p in public],device=device)
    fresh = torch.tensor([s[:offset] for s in plans],device=device)
    replay = torch.tensor([s[offset:] for s in plans],device=device,dtype=torch.long)
    losses = []
    for i in range(offset+max(budgets)+1):
        u = i-offset
        if i==0 or u in budgets:
            before = tensor_digest(model.params)
            mat,free = model.predict([p.questions for p in public],continuous)
            if before != tensor_digest(model.params):
                raise ValueError('evaluation modified parameters')
            loss = torch.stack(losses,1).cpu().tolist() if losses else [[] for _ in plans]
            for j in range(len(plans)):
                audit = dict(steps=i,loss=loss[j],schedule=digest(plans[j][:i]),
                             distinct_replay=len({x for batch in plans[j][offset:i] for x in batch}),
                             weights=tensor_digest({k:v[j] for k,v in model.params.items()}))
                yield j,('random' if i==0 else str(u)),mat[j],{h:(x[j],y[j]) for h,(x,y) in free.items()},audit
        if u<max(budgets):
            ids = fresh[:,i] if u<0 else replay[:,u]
            losses.append(model.update(pool[model.world,ids]))
