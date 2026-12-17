import os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
from pathlib import Path
import time,json,numpy as np
import runner as r
from sqp_ipm_polish import ipm_exact_hessian_polish
from corner_soc import _clearance,_serialize
from corner_soc_sparse import run_sparse_soc
here=Path(__file__).resolve().parent
stop=Path(ROOT)/'STOP.txt'
L=25.79389547830263
for arm in ('dealias','legacy'):
    z=np.load(here/('641_'+arm+'.npz'),allow_pickle=False)
    for k in range(2):
        if stop.exists():sys.exit()
        q=z['q'][k]
        init=_clearance(q)[1]
        f,a=ipm_exact_hessian_polish(r.pose(q),w_base=0.,h_base=0.,max_iters=24,do_buckling=True)
        p,side=_clearance(a) if a is not None else _clearance(q)
        if side>init:p,side=_clearance(q)
        t={}
        b=run_sparse_soc(p,steps=8,budget=4.,engine='ipm',cancelled=stop.exists,trace=t)
        cand,v=_clearance(b) if b is not None else (p,side)
        row=dict(arm=arm,k=k,initial=init-L,s3=side-L,s4=v-L,trace=t)
        print(json.dumps(row),flush=True)
        with (here/'post.jsonl').open('a',encoding='utf8') as fp:fp.write(json.dumps(row)+'\n')
        if v<L:(here/f'cand641_{arm}_{k}.csv').write_text(_serialize(cand),encoding='utf8',newline='')
