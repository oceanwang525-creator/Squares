import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_10\bridge']
from pathlib import Path
import numpy as np
import time,json
import runner as r
from merge_contact_opt import extent
D=Path(__file__).resolve().parent;G9=D.parent.parent/'gen_9';ROOT=Path(ROOT)
r.GEN=D
from prep import cases,metrics,incumbent,wrap
import corner_soc,corner_soc_sparse
from decimal import Decimal
from corner_soc import _serialize,_certify,_clearance
from corner_soc_sparse import run_sparse_soc
from score_union import judge,split,transport
from run import _init_v16_lp
from sqp_ipm_polish import ipm_exact_hessian_polish
from concurrent.futures import ProcessPoolExecutor,as_completed
stop=lambda:(D/'STOP_POST.txt').exists()
def one(job):
    n,arm,prefix=job
    _init_v16_lp()
    corner_soc.MARGIN=corner_soc_sparse.MARGIN=Decimal('0')
    if stop():return 'stopped'
    assert 'gpu_runtime' not in sys.modules
    base,get=incumbent();inc=float(extent(get(n)))
    with np.load(D/f'prep{n}.npz',allow_pickle=False) as z:ref=z['original'].copy()
    with np.load(D/f'{prefix}{n}.npz',allow_pickle=False) as z:
        ids=np.flatnonzero(z['arm']==arm)
        i=int(ids[np.argmin(z['deficit'][ids])])
        x=r.pose(z['q'][i]);src=str(z['source'][i]);delta=float(z['deficit'][i])
    t=time.monotonic()
    _,h=ipm_exact_hessian_polish(x,max_iters=32,do_buckling=True)
    q,L=_clearance(min([x,h],key=lambda v:r.stats(v)[2]))
    trace={}
    v=run_sparse_soc(q,steps=36,budget=30.,initial_radius=.00035,engine='ipm',trace=trace,cancelled=stop)
    if stop():return 'stopped'
    if v is None or extent(v)>L:v=q
    raw=judge((n,_serialize(v)))[1]
    stat=metrics(v,get(n));d=float(extent(v))-inc
    row=dict(n=n,arm=arm,i=i,source=src,base=base.name,initial=delta,IPM=L-inc,final=d,raw=raw,soc=trace,seconds=time.monotonic()-t,bridge_drift=float(np.max(abs(wrap(v[-13:,2]-ref[-13:,2])))),**stat)
    out=D/f'post-{prefix}{n}{arm}'
    np.savez(out.with_suffix('.npz'),q=v[None],source=np.array([src]),deficit=[d],d4=[stat['d4']])
    if d<0:
        text=base.read_text()
        proof=_certify((split(text),split(transport(text))),n,v)
        if proof:
            out.with_suffix('.csv').write_bytes(proof[0].encode('utf8'));row['proof']=proof[1]
    out.with_suffix('.json').write_text(json.dumps(row,indent=2))
    return row
def main():
    prefix=sys.argv[1];assert prefix in ('ab','strict')
    ns=list(map(int,sys.argv[2:])) or [401,636,499,585,582,449,989,461,758,637,703,981,530]
    assert set(ns)<=set(cases)
    fut=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        until=time.monotonic()+115.
        for n in ns:
            while not (D/f'{prefix}{n}.npz').is_file() and time.monotonic()<until and not stop():time.sleep(.3)
            if not (D/f'{prefix}{n}.npz').is_file():raise FileNotFoundError(n)
            for arm in ('A','B') if prefix=='ab' else ('B',):
                if not (D/f'post-{prefix}{n}{arm}.json').is_file():fut.append(pool.submit(one,(n,arm,prefix)))
        for f in as_completed(fut):
            result=f.result()
            print(json.dumps(result),flush=True)
            with (D/f'post-{prefix}.jsonl').open('a') as out:out.write(json.dumps(result)+'\n')
        print('Finished',len(fut),flush=True)
if __name__=='__main__':main()

