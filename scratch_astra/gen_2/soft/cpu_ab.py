import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']

from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE))
from soft_void import metrics, length
import numpy as np, time, json
from long_ipm import _alm_prepolish as alm, _inflated as inflate
from sqp_ipm_polish import ipm_exact_hessian_polish as polish
def run(kind='soft',masked=False):
 for n in (804,303,401,785):
  f=HERE/f'{kind}_{n}.npz'
  if not f.exists():continue
  inp=np.load(f)
  L0=float(inp['inc']);L=float(inp['L'])
  tags=inp['tags'];qs=inp['q']
  for j in ([0,next((i for i,t in enumerate(tags) if 'void' in t),1)] if kind=='soft' else [0,min(2,len(qs)-1)]):
   t0=time.monotonic();q=qs[j].copy()
   ret=alm(q,L,outer_iters=9,inner_iters=108)
   a,g,z=inflate(ret)
   b,p=polish(z,max_iters=24,do_buckling=True);b,g,p=inflate(p)
   if min(a,b)<L0-1e-10:
    win=z if a<b else p;np.save(HERE/f'{kind}_promising{n}_{j}.npy',win)
   print(json.dumps(dict(kind=kind,n=n,ix=j,tag=str(tags[j]),peak=metrics(q,L)[0],alm=a,ipm=b,inc=L0,delta=min(a,b)-L0,t=time.monotonic()-t0)))
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'soft')

