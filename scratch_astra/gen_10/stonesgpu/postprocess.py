import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_10\bridge',rf'{ROOT}\scratch_astra\gen_10\stonesgpu']
from pathlib import Path
import numpy as np
import time,json
import runner as r
from merge_contact_opt import extent
from prep import metrics,wrap,incumbent,mask
import strict as s
D=Path(ROOT)/"scratch_astra/gen_10/stonesgpu"
R=D.parent
r.GEN=D
s.D=D
from concurrent.futures import ProcessPoolExecutor,as_completed
from run import _init_v16_lp
from score_union import judge,split,transport
import corner_soc,corner_soc_sparse
from corner_soc import _clearance,_serialize,_certify
from corner_soc_sparse import run_sparse_soc
from decimal import Decimal
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from prepare import ns0
def edges(x):
    i,j,_,_,g,_=r.contacts(x)
    near=g.min(1)<.015
    return set(zip(np.minimum(i,j)[near],np.maximum(i,j)[near]))
def retained(q,p,v):
    it=metrics(q,p)
    z=q[:,:2].copy();z[:,1]*=it['flip']
    for _ in range(it['turn']):z=np.c_[-z[:,1],z[:,0]]
    _,idx=linear_sum_assignment(cdist(z,p[:,:2],metric='sqeuclidean'))
    E=edges(p[idx]);a=edges(q)^E;b=edges(v)^E
    return dict(parent=int(len(a)),kept=int(len(a&b)),new=int(len(b-a)),end=int(len(b)),drift=float(np.max(abs(wrap(v[:,2]-q[:,2])))),d4_parent=metrics(v,q)['d4'],d4_inc=metrics(v,p)['d4'])
def one(job):
    n,j,arm=job; start=time.monotonic();_init_v16_lp()
    corner_soc.MARGIN=corner_soc_sparse.MARGIN=Decimal('0')
    book,get=incumbent();p=get(n);inc=float(extent(p))
    with np.load(D/f'in{n}.npz') as z:parent=z['q'][j];tag=str(z['tags'][j])
    with np.load(D/f'out{n}.npz') as z:
        ok=np.flatnonzero((z['arm']==arm)&(z['idx']==j))
        i=ok[z['deficit'][ok].argmin()];x=r.pose(z['q'][i]);ds=float(z['deficit'][i])
    _,h=r.ipm_exact_hessian_polish(x,max_iters=32,do_buckling=True)
    q,L=_clearance(min([f for f in (x,h) if f is not None],key=lambda f:r.stats(f)[2]))
    trace={};stop=lambda:(D/'STOP_POST.txt').exists()
    v=run_sparse_soc(q,steps=36,budget=30.,initial_radius=.00035,engine='ipm',trace=trace,cancelled=stop)
    if v is None or extent(v)>L:v=q
    v=r.pose(v);out=D/f'post-{n}-{j}{arm}'
    raw=judge((n,_serialize(v)))[1]
    delta=float(extent(v))-inc
    np.savez(out.with_suffix('.npz'),q=v[None],source=[tag],deficit=[delta])
    result=dict(n=n,j=j,arm=arm,index=int(i),src=tag,base=book.name,initial=ds,ipm=L-inc,final=delta,raw=raw,soc=trace,retained=retained(parent,p,v),seconds=time.monotonic()-start)
    if raw and delta<1e-10:
        text=book.read_text();proof=_certify((split(text),split(transport(text))),n,v)
        if proof:
            out.with_suffix('.csv').write_bytes(proof[0].encode('utf8'))
            result['proof']=proof[1]
    out.with_suffix('.json').write_text(json.dumps(result))
    return result
if __name__=='__main__':
    assert 'gpu_runtime' not in sys.modules
    tasks=[]
    for n in ns0:
        with np.load(D/f'out{n}.npz') as z: count=1+int(z['idx'].max())
        for j in range(count):
            for arm in 'AB':
                if not (D/f'post-{n}-{j}{arm}.json').exists():tasks.append((n,j,arm))
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs=[pool.submit(one,t) for t in sorted(tasks,key=lambda a:(a[1]>0,a[0]!=401,a[0]!=636,a[1]))]
        for future in as_completed(jobs):
            item=future.result()
            print(json.dumps(item),flush=True)
            with (D/'post.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
    print('FINISHED',len(tasks),flush=True)

