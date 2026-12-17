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
ns0=(401,582,636,758,989)
inputs={401:[('bridgechildren/next-postA-0',0),('bridgechildren/postchildren401',0),('bridgechildren/postchildren401',1),('d4children/grand401',0),('bridgechildren/proved401',0),('bridge/prep401',0)],
        636:[('preserve/final_636_anchor',0),('rookchildren/rook2_636',0),('rookchildren/feasible3_636',1)],
        758:[('d4children/d4kid758',0),('rookchildren/feasible3_758',0)],
        989:[('rookchildren/rook2_989',0),('rookchildren/feasible2_989',2)],
        582:[('bridge/prep582',0)]}
def prep(n):
    book,get=incumbent();inc=float(extent(get(n)))
    seeds=[];masks=[];As=[];target=[];tags=[]
    for path,k in inputs[n]:
        with np.load(R/(path+'.npz'),allow_pickle=False) as z:
            if 'original' in z:
                q=z['original'];a=z['alm'];m=z['mask'];l=float(z['L'])
            else:
                q=r.pose(z['Q' if 'Q' in z else 'q'][k]);l=inc-.00060
                if 'masks' in z:m=z['masks'][k]
                else:
                    from scipy.spatial import cKDTree
                    xy=q[:,:2];tree=cKDTree(get(n)[:,:2])
                    delta=min([tree.query(xy[:,::a]*[b,c])[0] for a in [1,-1] for b in [1,-1] for c in [1,-1]],key=lambda d:d.max())
                    m=cKDTree(xy[delta>delta.max()*.42]).query(xy)[0]<1.6
                a=r._alm_prepolish(q,l,outer_iters=14,inner_iters=160)
            assert q.shape==a.shape==(n,3) and np.isfinite(np.r_[q,a]).all()
            assert 0<m.sum()<n/2 and m.shape==(n,) and l<inc
            seeds.append(q);masks.append(m);As.append(r.pose(a));target.append(l);tags.append(f'{path}:{k}')
            print(n,tags[-1],l,int(m.sum()),round(float(r.stats(a)[2])-inc,8),flush=True)
    np.savez(D/f'in{n}.npz',q=seeds,masks=np.array(masks,np.uint8),a=As,L=target,tags=tags,inc=inc,book=book.name)
if __name__=='__main__':
    for n in ns0:prep(n)
    assert 'gpu_runtime' not in sys.modules

