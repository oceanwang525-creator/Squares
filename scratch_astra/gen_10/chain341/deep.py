import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_9\validate']
import numpy as np,json,time
from pathlib import Path
from decimal import Decimal as D
from corner_soc import _serialize,_clearance,_box
from score_union import judge,split,transport
from audit import novelty,full_check
from runner import incumbent
from corner_soc_sparse import run_sparse_soc
from family_bricks import sat_max_overlap
from sqp_ipm_polish import ipm_exact_hessian_polish
H=Path(__file__).resolve().parent
src=H.parents[1]/'gen_9/breathe/post-wave1-341-14.npz'
n=341
with np.load(src,allow_pickle=False) as z: start=z['q'][0]
book,get=incumbent(); p=get(n); orig=book.read_text(encoding='utf-8'); raw=split(orig)
inc=D(judge((n,raw[n-1]))[1])
def record(tag,x,**other):
    row=_serialize(x)
    actual=judge((n,row))[1]
    d=D(actual)-inc if actual is not None else None
    stats=dict(tag=tag,base=book.name,old=str(inc),side=actual,deficit=str(d),novelty=novelty(x,p),vs_seed=novelty(x,start),maxpen=float(sat_max_overlap(x)),**other)
    assert x.shape==(341,3)
    if d is not None:
        np.savez(H/f'{tag}.npz',q=x[None],deficit=[float(d)],source=['chain/chain341:0'],tags=[tag])
        (H/f'{tag}.csv').write_bytes(row.encode('utf8'))
        if d<0:
            stats['proof']=full_check((raw,split(transport(orig))),n,x)
    print(json.dumps(stats),flush=True)
    with (H/'trace.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(stats)+'\n')
    return float(d) if d is not None else 1e100
def cancel():return (H/'STOP.txt').exists()

record('initial',start)
tr={}
a=run_sparse_soc(start,steps=40,budget=35.,initial_radius=.00035,trace=tr,cancelled=cancel)
if a is None:a=start.copy()
best=record('deep',a,soc=tr)
if cancel() or best<0:sys.exit(0)
for k,r in enumerate([.00011,.0012]):
    t=time.monotonic()
    _,h=ipm_exact_hessian_polish(a.copy(),max_iters=68,do_buckling=(k==0))
    if h is not None and sat_max_overlap(h)<.01:
        h,l=_clearance(h)
        if l<_box(a)[1]:
            new=record(f'hess{k}',h,seconds=time.monotonic()-t)
            if new<best:best=new;a=h
    if cancel() or best<0:break
    tr={}
    b=run_sparse_soc(a,steps=40,budget=35.,initial_radius=r,trace=tr,cancelled=cancel)
    new=record(f'restart{k}',b if b is not None else a,radius=r,soc=tr)
    if new<best:best=new;a=b
    if cancel() or best<0:break

