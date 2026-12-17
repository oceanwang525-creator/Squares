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

from audit import feat,signed_sat
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
def assign(q):
    y=feat(p);z=feat(q);best=1e100
    for flip in (1,-1):
        for turn in range(4):
            x=z.copy();x[:,1]*=flip;x[:,3]*=flip
            for _ in range(turn):x[:,:2]=np.c_[-x[:,1],x[:,0]]
            C=cdist(y,x,'sqeuclidean')
            _,cols=linear_sum_assignment(C)
            d=C[np.arange(len(cols)),cols]
            if d.mean()<best:
                permutation=cols.copy();best=d.mean();err=np.sqrt(d)
    return permutation,err
def edges(q,t):
    i,j,ov=signed_sat(q);return set(zip(i[ov>=-t],j[ov>=-t]))
q=np.load(H/'deep.npz')['q'][0]
a,da=assign(start);b,db=assign(q)
R=[]
for cut in (.015,.005,.001,.0001,.00001,1e-6,1e-8):
    E=edges(p,cut);A=edges(start[a],cut);B=edges(q[b],cut)
    u,v=E^A,E^B
    R.append(dict(t=cut,old=len(E),seed=len(A),result=len(B),seed_delta=len(u),result_delta=len(v),retained_delta=len(u&v),novel_vs_both=len(v-u)))
    print(R[-1])
mask=np.zeros((2,n),bool)
for j,(x,m,d) in enumerate(((start,a,da),(q,b,db))):
    u=edges(p,.015)^edges(x[m],.015)
    idx=np.unique(np.array(list(u)).ravel())
    keep=m[np.union1d(idx,np.flatnonzero(d>.009))]
    mask[j]=cKDTree(x[keep,:2]).query(x[:,:2])[0]<1.46
print('mask',mask.sum(axis=1))
np.savez(H/'chainpair341.npz',q=np.stack([start,q]),mask=mask.astype('uint8'),tags=np.asarray(['chainraw341','chaindeep341']),deficit=np.array([1.2420901310355e-5,-6.9245983346e-10]),target=float(inc))
(H/'contact-change.json').write_text(json.dumps(dict(entries=R,seam_size=mask.sum(axis=1).tolist(),permutation_consistent=bool((a==b).all())),indent=2),encoding='utf8')

