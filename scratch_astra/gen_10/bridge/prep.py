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
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from family_bricks import half_extent
from functools import lru_cache
@lru_cache(maxsize=1)
def incumbent():
    return r.incumbent()
def wrap(a):
    return (a+np.pi/4)%(np.pi/2)-np.pi/4
def metrics(q,p):
    q=r.pose(q);p=r.pose(p)
    tree=cKDTree(p[:,:2]);best=np.inf
    for flip in (1,-1):
        z=q[:,:2].copy();z[:,1]*=flip
        for turn in range(4):
            d,i=tree.query(z)
            if d.max()<best:best=d.max()
            if flip==1 and turn==0 or err>d@d:
                if len(np.unique(i))!=len(q):
                    _,i=linear_sum_assignment(cdist(z,p[:,:2],'sqeuclidean'))
                dist=np.linalg.norm(z-p[i,:2],axis=1)
                if flip==1 and turn==0 or err>dist@dist:
                    err=dist@dist;rot=wrap(q[:,2]-flip*p[i,2]);slot=int(np.abs(rot).argmax())
                    hit=dict(d4_rms=float(np.sqrt(err/len(p))),aligned_max=float(dist.max()),angle_delta=float(abs(rot[slot])),angle_slot=slot,turn=turn,flip=flip)
            z=np.c_[-z[:,1],z[:,0]]
    return dict(d4=float(best),**hit)
def mask(q,L):
    # The last 13 original rows are exactly the MILP bridge replacement.
    # Preserve that tag rather than applying the source's broad grain mask.
    band=cKDTree(q[-13:,:2]).query(q[:,:2])[0] < 1.75
    assert band[-13:].all() and 13<=band.sum()<len(q)*.5
    return band.astype(np.uint8)
def seeds(ns):
    for n in ns:
        p=G9/'orthbridge'/f'bridge{"B" if n in [401,636,499] else ""}{n}.npz'
        with np.load(p,allow_pickle=False) as z:
            q=z['Q'][0].copy();L=float(z['L'][0]);t=str(z['tags'][0])
            assert q.shape==(n,3) and np.isfinite(q).all()
        yield n,q,L,p,t
cases=(401,636,585,582,449,989,461,758,637,703,981,530,499)
def prep(ns):
    book,get=incumbent()
    for n,q,L,p,t in seeds(ns):
        start=time.monotonic()
        inc=float(extent(get(n))); m=mask(q,L)
        peak=max(float(r.stats(q)[1]),float(np.max(abs(q[:,:2])+half_extent(q[:,2])[:,None]-.5*L)))
        met=metrics(q,get(n))
        print(n,p.name,t,'inc',inc,'L',L,'peak',peak,'mask',m.sum(),'d4',met['d4'],'rad',met['angle_delta'],flush=True)
        assert np.isfinite(L) and abs((inc-L)-.00075)<5e-5
        a=r._alm_prepolish(q,L,outer_iters=14,inner_iters=160)
        assert a is not None and np.isfinite(a).all()
        a=r.pose(a)
        row=dict(n=n,book=book.name,input=p.name,tag=t,inc=inc,L=L,peak=peak,mask=int(m.sum()),initial=met,ALM=metrics(a,get(n)),ALM_delta=float(extent(a))-inc,seconds=time.monotonic()-start)
        np.savez(D/f'prep{n}.npz',original=q,alm=a,mask=m,L=L,inc=inc,tag=t,book=book.name)
        (D/f'prep{n}.json').write_text(json.dumps(row,indent=2))
        print('ALM',n,row['ALM_delta'],row['ALM']['d4'],row['ALM']['angle_delta'],round(row['seconds'],3),flush=True)
    assert 'gpu_runtime' not in sys.modules
if __name__=='__main__':prep(list(map(int,sys.argv[1:])) or cases)

