import argparse
from pathlib import Path
import torch
from .campaign import run,merge


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='task',required=True)
    cmd=sub.add_parser('run')
    cmd.add_argument('stage',choices=['v1','v2','v3'])
    cmd.add_argument('--split',choices=['smoke','dev','confirm'],default='smoke')
    cmd.add_argument('--worlds',type=int)
    cmd.add_argument('--inits',nargs='+',type=int,default=[11,29,47])
    cmd.add_argument('--budgets',nargs='+',type=int,default=[0,4,16,64,128])
    cmd.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    cmd.add_argument('--batch',type=int,default=4)
    cmd.add_argument('--rank',type=int,default=0)
    cmd.add_argument('--shards',type=int,default=1)
    for x in (cmd,sub.add_parser('merge')):
        x.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.task=='merge':
        return merge(a.out)
    if a.worlds is None:
        a.worlds={'smoke':2,'dev':12,'confirm':80}[a.split]
    if not 1<=a.worlds<=999 or not 0<=a.rank<a.shards or a.batch<1:
        p.error('invalid size or shard')
    if len(set(a.inits))!=len(a.inits) or min(a.inits)<0 or a.budgets!=sorted(set(a.budgets)) or min(a.budgets)!=0 or 64 not in a.budgets:
        p.error('unique nonnegative seeds and increasing budgets including 0 and 64 required')
    if a.split=='confirm' and (a.worlds<80 or a.inits!=[11,29,47] or a.budgets!=[0,4,16,64,128]):
        p.error('use the frozen confirmation grid or run --split dev')
    run(a)


if __name__=='__main__':
    main()
