import os,sys
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive']
import numpy as np
from pathlib import Path
from audit import center,signed_sat
import runner as r
import json,time
D=Path(__file__).resolve().parent;sys.path[:0]=[str(D),str(D.parent/'mincut')]
from backbone_mincut import analyze
from run import _init_v16_lp
from catalog import d4
from audit import graph,judge,_serialize
import fullspan_fault_slip as fs
_init_v16_lp()
book,get=r.incumbent()
ROWS=[]
for n in [585,401,636,804,853,499,530]:
    q,L=center(get(n));T=L-.0006
    b=analyze(q,budget=2.2)
    if b is None:continue
    r1=fs.paired_fault_seed(q,T,n+21,b)
    if r1 is None:continue
    p,m,d=r1
    assert d['x']['cross_budget']<L and d['y']['cross_budget']<L
    u=fs.relax(q,T,320);op,oe=fs.quality(u,T);g0=graph(q)
    cases=[]
    for alpha in (.40,.53,.66,.80,1.0):
        zh=q.copy();zh[:,:2]+=alpha*(p[:,:2]-q[:,:2])
        zh[:,2]+=alpha*fs._wrap(p[:,2]-q[:,2])
        z=fs.relax(zh,T,320);peak,e=fs.quality(z,T)
        change=(np.linalg.norm(z[:,:2]-q[:,:2],axis=1)>.010)|(abs(fs._wrap(z[:,2]-q[:,2]))>.02)
        s=b.survives(change);delta=d4(z,q)[0]
        entry=dict(n=n,graph=len(graph(z)^g0),target=T,controlE=oe,controlPeak=op,peak=peak,energy=e,d4=delta,changed=int(change.sum()),survivors=s,alpha=alpha,load=float(b.stress[change].sum()))
        if peak<2e-5:
            clean=z.copy();clean[:,:2]*=(1+3e-13)/(1.-peak)
            raw=judge((n,_serialize(clean)))[1];entry['raw']=raw
            if raw and float(raw)<L:(D/f'heat-{n}-{alpha}.csv').write_bytes(_serialize(clean).encode('utf8'))
        ROWS.append(entry)
        if not any(s) and delta>.04:cases.append((entry,z,m))
    cases.sort(key=lambda r:r[0]['energy'])
    if cases:
        A,Q,M=zip(*cases)
        np.savez(D/f'paired{n}.npz',Q=Q,L=np.full(len(Q),T),masks=M,tags=[f"{n}:{v['alpha']}" for v in A],source_ids=np.array(d['ids']))
        print('BEST',A[0],flush=True)
    (D/'homotopy.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in ROWS))
print('Finished',len(ROWS),flush=True)

