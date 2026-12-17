import os,sys
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive']
import numpy as np
from pathlib import Path
from audit import center,signed_sat
import runner as r
import time,json
D=Path(__file__).resolve().parent;sys.path[:0]=[str(D),str(D.parent/'mincut')]
from backbone_mincut import analyze
from run import _init_v16_lp
_init_v16_lp()
import fullspan_fault_slip as fs
from catalog import d4
from audit import graph,judge,_serialize
book,get=r.incumbent()
rows=[];ticks=time.monotonic()
for n in [401,636,804,499,530,853,585,582,602,341,303,449,989,758,981,637,653,643,461,859]:
    if (D/'STOP.txt').exists():break
    q,L=center(get(n));T=L-.0006
    b=analyze(q,budget=3.)
    if b is None:print('no backbone',n,flush=True);continue
    r1=fs.paired_fault_seed(q,T,21+n,b)
    if r1 is None:print('no crossing',n,flush=True);continue
    p,m,d=r1
    assert len(p)==n and not any(b.survives(d['ids']))
    target=q.copy();xid=np.array(d['ids']);theta=fs._wrap(p[xid,2]-q[xid,2])
    variants=[]
    for alpha in (1.,.32,.12):
        v=p.copy()
        v[xid,:2]=q[xid,:2]+alpha*(p[xid,:2]-q[xid,:2])
        v[xid,2]=q[xid,2]+alpha*theta
        variants.append((alpha,v))
    ctrl=fs.relax(q,T,210);op,oe=fs.quality(ctrl,T);g0=graph(q)
    best=[]
    for alpha,x in variants:
        z=fs.relax(x,T,210);peak,e=fs.quality(z,T)
        dx=np.linalg.norm(z[:,:2]-q[:,:2],axis=1);da=abs(fs._wrap(z[:,2]-q[:,2]))
        altered=(dx>.01)|(da>.02)
        survivors=list(b.survives(altered));load=b.stress[altered].sum()
        record=dict(n=n,d4=d4(z,q)[0],graph=len(graph(z)^g0),peak=peak,energy=e,target=T,controlPeak=op,controlE=oe,post_survivors=survivors,changed=int(altered.sum()),load=float(load),alpha=alpha,cutLen=len(xid),joint=len(d['junction']))
        if peak<2e-5:
            clean=z.copy();clean[:,:2]*=(1+3e-13)/(1.-peak)
            raw=judge((n,_serialize(clean)))[1];record['raw']=raw
            if raw and float(raw)<L:(D/f'double-{n}-{alpha}.csv').write_bytes(_serialize(clean).encode('utf8'))
        best.append((record,z,m));rows.append(record)
    best.sort(key=lambda t:(any(t[0]['post_survivors']),t[0]['d4']<.04,t[0]['energy']))
    A,Q,M=zip(*best)
    np.savez(D/f'cross{n}.npz',Q=Q,L=np.full(len(Q),T),masks=M,tags=[f"{n}:{v['alpha']}" for v in A],source_ids=xid)
    (D/'double.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    print(n,[(a['alpha'],round(a['peak'],6),round(a['d4'],3),a['post_survivors']) for a in A],flush=True)
print('Finished',len(rows),time.monotonic()-ticks)

