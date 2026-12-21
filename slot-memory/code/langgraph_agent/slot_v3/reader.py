"""Public-only transition readers. No seed, held-edge IDs or gold labels."""
from functools import lru_cache
import numpy as np


def counts(p):
    n = len(p.names)
    table = np.zeros((n,len(p.actions),n))
    for e in p.events().values():
        table[e] += 1
    return table


def assignment(weights):
    """Maximal one-to-one matching for each of three 8-state permutations."""
    n = len(weights)
    result = np.zeros_like(weights)
    for a in range(weights.shape[1]):
        @lru_cache(None)
        def solve(mask):
            i = mask.bit_count()
            if i==n:
                return 0.,()
            best = None
            for t in range(n):
                if mask & (1<<t):
                    continue
                val,rest = solve(mask|(1<<t))
                val += weights[i,a,t]
                if best is None or val>best[0]:
                    best = val,(t,)+rest
            return best
        result[np.arange(n),a,list(solve(0)[1])] = 1
        solve.cache_clear()
    return result


def normalize(w):
    return w/w.sum(-1,keepdims=True).clip(min=1e-20)


def probability(sim):
    return normalize(np.exp((sim.astype(float)-sim.max(-1,keepdims=True))/.08))


def fuse_history(empirical,sim):
    # Max assignment with a bounded neural tie breaker. An extra real vote always wins.
    return assignment(empirical+probability(sim)/(len(empirical)+1))


def discrete(p):
    c = counts(p)
    return {'majority':normalize((c==c.max(-1,keepdims=True)).astype(float)),
            'counts':normalize(c),'assignment':assignment(c)}


def history_inputs(p,h):
    ids = [i for i,(_,seq,_) in enumerate(p.questions) if len(seq)==h]
    x,m,g = zip(*(p.questions[i] for i in ids))
    return np.array(x),np.array(m),np.array(g)


class SlotTransitionReader:
    def __init__(self, matrix):
        if not np.isfinite(matrix).all():
            raise ValueError('non-finite transitions')
        self.sim = matrix
        self.successors = matrix.argmax(-1)

    def project(self, x, moves):
        path = []
        for a in moves.T:
            x = self.successors[x,a]
            path.append(x)
        return np.stack(path,1), self.sim[x,:2]

    def soft(self,x,moves,k):
        # Belief over known states. These tasks have a complete public catalog.
        probs = probability(self.sim)
        dist = np.eye(len(probs))[x]
        path = []
        for a in moves.T:
            dist = np.einsum('bi,bij->bj',dist,probs[:,a].transpose(1,0,2))
            if 0<k<len(probs):
                cut = np.argsort(-dist,axis=1,kind='stable')[:,k:]
                np.put_along_axis(dist,cut,0.,axis=1)
                dist = normalize(dist)
            path.append(dist.argmax(-1))
        return np.stack(path,1),np.einsum('bi,iaj->baj',dist,probs[:,:2])


def roll_table(matrix,x,moves):
    dist = np.eye(len(matrix))[x]
    path = []
    for a in moves.T:
        dist = np.einsum('bi,bij->bj',dist,matrix[:,a].transpose(1,0,2))
        path.append(dist.argmax(-1))
    return np.stack(path,1),np.einsum('bi,iaj->baj',dist,matrix[:,:2])


def choose(result,goal,identity=False):
    path,final = result
    scores = (final.argmax(-1)==goal[:,None]) if identity else final[np.arange(len(goal)),:,goal]
    return path,scores.argmax(1),scores[:,0]==scores[:,1]


def factor_table(p):
    """Known inductive bias: action A/C changes color, B/D changes animal."""
    n = len(p.names)
    lookup = {tuple(s.split('/')):i for i,s in enumerate(p.names)}
    factors = list(lookup)
    votes = {}
    for x,a,y in p.events().values():
        j = a%2
        key = a,factors[x][j]
        row = votes.setdefault(key,{})
        target = factors[y][j]
        row[target] = row.get(target,0)+1
    result = np.zeros((n,4,n))
    for s,pair in enumerate(factors):
        for a in range(4):
            row = votes.get((a,pair[a%2]),{})
            if row:
                target = list(pair)
                target[a%2] = max(row,key=row.get)
                result[s,a,lookup[tuple(target)]] = 1
    return result


def graph_tables(p):
    c = counts(p)
    reverse = c.copy()
    for s,a,t in p.events().values():
        reverse[t,(a+2)%4,s] = 1
    # Nearest observed public factor context, same action, no output factor substitution.
    names = np.array([s.split('/') for s in p.names])
    affinity = (names[:,None,:]==names[None,:,:]).sum(-1)
    context = c.copy()
    for a in range(4):
        candidates = np.where(c[:,a].sum(-1)>0)[0]
        chosen = candidates[affinity[:,candidates].argmax(-1)]
        context[:,a] = c[chosen,a]
    return dict(table=c,reverse_table=reverse,context=context,factor=factor_table(p))


def fill_missing(observed,model):
    return np.where(observed.sum(-1,keepdims=True)>0,observed,model)


def plan(table,questions,unbounded=False):
    """Shortest route with public edges, max three moves, no forced detour on failure."""
    nxt = np.where(table.max(-1)>0,table.argmax(-1),-1)
    n,k = nxt.shape
    if unbounded:
        # All-pairs shortest paths on the observed graph, optionally with reverse edges.
        dist = np.full((n,n),n+1)
        src,a = np.where(nxt>=0)
        dist[src,nxt[src,a]] = 1
        np.fill_diagonal(dist,0)
        for mid in range(n):
            dist = np.minimum(dist,dist[:,mid,None]+dist[None,mid,:])
        s = np.array([q[0] for q in questions])
        g = np.array([q[2] for q in questions])
        remaining = np.where(nxt[s]>=0,dist[nxt[s],g[:,None]],n+1)
        best = remaining.min(1)
        ties = ((remaining==best[:,None]).sum(1)>1)&(best<n)
        return np.where(best<n,remaining.argmin(1),-1),ties,nxt
    frontier = nxt[:,:,None]
    actions = np.full(len(questions),-1)
    ties = np.zeros(len(questions),bool)
    starts = np.array([s for s,_,_ in questions])
    goals = np.array([t for _,_,t in questions])
    for depth in range(3):
        found = (frontier[starts]==goals[:,None,None]).any(-1)
        new = (actions<0)&found.any(-1)
        ties[new] = found[new].sum(1)>1
        actions[new] = found[new].argmax(1)
        if depth<2:
            frontier = np.where(frontier[...,None]<0,-1,nxt[frontier]).reshape(n,k,-1)
    return actions,ties,nxt
