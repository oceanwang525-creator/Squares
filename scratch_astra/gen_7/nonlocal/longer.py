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


def main():
 db=np.loadtxt(BASE,delimiter=',',skiprows=1,usecols=(3,4,5))
 recs=[]
 for n in [636,449,325,539,409,589,413]:
    if (Path(ROOT)/'STOP.txt').exists():break
    p,inc=case(db,n);f=np.load(OUT/f'chain{n}.npz');L=f['L'].item()
    p0=p.copy(); O=cKDTree(p[:,:2]); sols=[]
    for k,q in enumerate(f['Q'][:2]):
       z=q.copy(); pre=viol(z,L);e=0.
       for _ in range(3):
          z,e=relax(z,L,290)
       d,j=O.query(z[:,:2])
       a=abs(wrap(p0[j,2]-z[:,2]))
       rec=dict(n=n,k=k,L=L,pre=pre,post=viol(z,L),energy=e,max_disp=float(d.max()),max_tilt=float(np.degrees(a.max())),holes=n-len(np.unique(j)),turns=int((a>.12).sum()))
       print(rec,flush=True);sols.append(z);recs.append(rec)
    np.savez(OUT/f'relax{n}.npz',Q=np.stack(sols),L=L,ref=f['ref'].item(),incumbent=inc)
 (OUT/'relax.json').write_text(json.dumps(recs))
if __name__=='__main__':main()

