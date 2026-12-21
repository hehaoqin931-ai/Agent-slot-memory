"""Private scoring. Inference functions in reader only see public inputs."""
import numpy as np
from .reader import (history_inputs, SlotTransitionReader, choose, roll_table, plan,
                     counts, fuse_history, fill_missing)


def mean(x):
    return float(np.mean(x))


def score(y,pred,ties):
    ok = pred==y
    return dict(n=len(ok),correct=mean(ok),both=mean(ok[::2]&ok[1::2]),
                ties=mean(ties),abstain=mean(pred<0),pred=pred.tolist())


def history_metrics(p,t,mat,arm,free=None,empirical=None,main=False):
    out = []
    s,a,d = np.array(t.transitions).T
    single = mean(mat[s,a].argmax(1)==d)
    reader = SlotTransitionReader(mat)
    fused = fuse_history(empirical,mat) if empirical is not None else None
    for h in (4,8,16):
        x,m,g = history_inputs(p,h)
        ids = [i for i,q in enumerate(p.questions) if len(q[1])==h]
        truth = np.array([t.paths[i] for i in ids])
        y = np.array(t.answers)[ids]
        def emit(method,res,identity=False):
            path,pred,ties = choose(res,g,identity)
            first = np.where((path!=truth).any(1),(path!=truth).argmax(1)+1,h+1)
            out.append(dict(arm=arm+'/'+method,h=h,one_step=single,
                            end_state=mean(path[:,-1]==truth[:,-1]),first_error=mean(first),
                            **score(y,pred,ties)))
        if free is None:
            emit('table',roll_table(mat,x,m))
            continue
        projected = reader.project(x,m)
        emit('project',projected)
        emit('identity',projected,True)
        if free:
            emit('continuous',free[h])
            emit('continuous_id',free[h],True)
        if main:
            emit('soft4',reader.soft(x,m,4))
            emit('soft_all',reader.soft(x,m,0))
            emit('swap_anchor',reader.project(x.reshape(-1,2)[:,::-1].ravel(),m))
            emit('reverse_order',reader.project(x,m[:,::-1]))
        if fused is not None:
            emit('fusion',roll_table(fused,x,m))
            out[-1]['one_step'] = mean(fused[s,a].argmax(1)==d)
    return out


def graph_metrics(p,t,table,arm):
    unrestricted = arm=="graph_bfs"
    pred,ties,nxt = plan(table,p.questions,unrestricted)
    y = np.array(t.answers)
    labels = np.array(t.splits)
    s,a,d = np.array(t.transitions).T
    ok = nxt[s,a]==d
    by_split = {kind:mean(ok[labels==kind]) for kind in ('seen','reverse','held')}
    lookup = {(i,j):k for i,j,k in t.transitions}
    # Execute chosen first action and replan on actual public state for up to three steps.
    nodes = np.array([q[0] for q in p.questions])
    goal = np.array([q[2] for q in p.questions])
    cur = pred
    alive = np.ones(len(nodes),bool)
    for k in range(3):
        alive &= cur>=0
        nodes = np.array([lookup[x,b] if b>=0 else x for x,b in zip(nodes,cur)])
        if k<2:
            cur = plan(table,[(int(x),(),int(g)) for x,g in zip(nodes,goal)],unrestricted)[0]
    return [dict(arm=arm,h=3,**score(y,pred,ties),**by_split,
                 arrival=mean(alive&(nodes==goal)))]


def snapshot(p,t,stage,arm,mat,free,main):
    if stage!='v3':
        return history_metrics(p,t,mat,arm,free,counts(p) if stage=='v2' else None,main)
    hard = np.eye(len(mat))[mat.argmax(-1)]
    empirical = counts(p)
    rows = graph_metrics(p,t,hard,arm+'/project')
    rows += graph_metrics(p,t,fill_missing(empirical,hard),arm+'/fusion')
    if main:
        rows += graph_metrics(p,t,fill_missing(empirical,hard[:,[1,2,3,0]]),arm+'/wrong_action')
    return rows
