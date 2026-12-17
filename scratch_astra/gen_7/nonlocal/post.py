import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
import numpy as np,json,time
from scipy.optimize import minimize
from scipy.spatial import cKDTree,Voronoi
from pathlib import Path
from family_bricks import rect_bbox,sat_max_overlap,half_extent
from long_ipm import _joint_obj_grad
import soc
OUT=Path(__file__).parent
BASE=Path(ROOT)/'optimized-22.065064333777370.csv'

sys.path.insert(0,str(OUT))
from rook import *
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


from corner_soc_sparse import run_sparse_soc
from corner_soc import _clearance
from score_union import judge,transport,header
from sqp_ipm_polish import ipm_exact_hessian_polish
from decimal import Decimal
def process(f,ix,inc):
 n=len(f['q'][ix]);p=f['q'][ix];t=time.monotonic()
 s,L=_clearance(p);orig=L
 if L<inc+.003:
    b,q=ipm_exact_hessian_polish(s,max_iters=24,do_buckling=False)
    q,w=_clearance(q)
    if w<L:s,L=q,w
 tr={};start=L
 q=run_sparse_soc(s,steps=11,engine='ipm',budget=5.5 if L-inc<.001 else 1.7,trace=tr,initial_radius=.003 if L-inc>.00001 else .00045)
 if q is not None:
    q,w=_clearance(q)
    if w<L:s,L=q,w
 rec=dict(n=n,k=int(ix),inc=inc,raw_L=orig,after_ipm=start,L=L,delta=inc-L,sec=time.monotonic()-t,trace=tr,control=bool(f['control'][ix]))
 if L<inc:
    txt=header+''.join('%d,%d,%d,%s,%s,%s\n'%(n*(n-1)//2+i,n,i,*(repr(float(x)) for x in row)) for i,row in enumerate(s))
    c=[judge((n,b))[1] for b in [txt,transport(txt)]]
    rec['dual']=c
    if all(c) and max(map(float,c))<inc:
        fn=OUT/f'candidate_{n}_{ix}_{time.time_ns()}.csv';fn.write_bytes(txt.encode())
        rec['file']=fn.name
 return rec
def main():
 db=np.loadtxt(BASE,delimiter=',',skiprows=1,usecols=(3,4,5))
 files=sorted([f for f in (OUT.parent/'fixed').glob('*.npz') if f.stem.startswith(('chain','rook'))],key=lambda f:({'chain636':0,'chain449':1,'rook325':2}.get(f.stem,3),f.stem))
 jobs=[]
 for f in files:
    F=np.load(f)
    if not len(F['q']):continue
    for ctl in (False,True):
        ii=np.flatnonzero(F['control']==ctl)
        if not len(ii):continue
        ix=ii[np.argmin(F['deficit'][ii])]
        jobs.append((f,ix))
 for f,ix in jobs:
    if (Path(ROOT)/'STOP.txt').exists():break
    F=np.load(f);n=len(F['q'][ix]);p,inc=case(db,n)
    rec=process(F,ix,inc);rec['source']=f.name
    print(rec,flush=True)
    with (OUT/'polish.jsonl').open('a') as fp:fp.write(json.dumps(rec)+'\n')
if __name__=='__main__':main()

