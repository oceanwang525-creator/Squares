import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import json,inspect,time,math,itertools
from pathlib import Path
import self_learner as sl
from self_learner import *
from run import load_incumbents
root=Path(ROOT)
gs,Ls,tilts=load_incumbents(root/'optimized-22.065097071689993.csv')
def d4_leq(p,q,threshold):
    """Equivalent to original _basin_dist_d4(p,q) <= threshold, threshold >= .025.
    The original function may early exit at .025; only the predicate is preserved.
    """
    if threshold < .025: return sl._basin_dist_d4(p,q)<=threshold
    if abs(p[:,0].mean()) > .15 or abs(p[:,1].mean()) > .15: p=sl._center_pose(p)
    if abs(q[:,0].mean()) > .15 or abs(q[:,1].mean()) > .15: q=sl._center_pose(q)
    tree=sl.cKDTree(q[:,:2])
    signs=np.array([(1,1),(1,-1),(-1,1),(-1,-1)])
    pts=p[:,:2]
    probes=pts[::max(1,len(pts)//24)][:24]
    test=np.vstack((probes*signs[:,None,:],probes[:,::-1]*signs[:,None,:]))
    survived=(tree.query(test.reshape(-1,2),k=1)[0].reshape(8,-1).max(1)<=threshold)
    for i in np.flatnonzero(survived):
        xy=(pts if i<4 else pts[:,::-1])*signs[i%4]
        if tree.query(xy,k=1)[0].max()<=threshold: return True
    return False
samples=[]
for n in [449,461,853,998,499,341,602,804,303]:
    f=root/'.elite_archive'/('n_%d.npz'%n)
    if not f.exists(): continue
    with np.load(f,allow_pickle=False) as data: elite=data['arrs'][:7]
    print(n,'archive samples',len(elite))
    samples.extend(itertools.combinations([gs[n],*elite],2))
    for rot in [False,True]:
        for sx,sy in [(1,1),(1,-1),(-1,1),(-1,-1)]:
            p=sl._center_pose(gs[n])
            q=p.copy()
            q[:,:2]=(q[:,1::-1] if rot else q[:,:2])*[sx,sy]
            q[:,2]*=sx*sy*(-1 if rot else 1)
            samples.append((p,q))
for threshold in [.055,.065]:
    start=time.perf_counter()
    a=[sl._basin_dist_d4(p,q)<=threshold for p,q in samples]
    mid=time.perf_counter()
    b=[d4_leq(p,q,threshold) for p,q in samples]
    end=time.perf_counter()
    assert a==b
    print('threshold',threshold,'pairs',len(samples),'positive',sum(a),'mismatches',sum(i!=j for i,j in zip(a,b)),'orig_s',mid-start,'probe_s',end-mid,'speedup',(mid-start)/(end-mid))

