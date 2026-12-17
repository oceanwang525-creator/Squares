import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import json,time
import numpy as np
from long_ipm import _alm_prepolish
from sqp_ipm_polish import ipm_exact_hessian_polish
from merge_contact_opt import contacts,extent
from score_union import judge,transport
from decimal import Decimal
D=Path(__file__).resolve().parent
def fmt(a):
 n=len(a)
 return 'id,n,square_id,x,y,angle\n'+''.join(f'{n*(n-1)//2+i},{n},{i},{x!r},{y!r},{t!r}\n' for i,(x,y,t) in enumerate(a.tolist()))
runs=[]
for n,k in [(804,0),(853,0),(853,4)]:
 d=np.load(D/f'glide{n}.npz')
 L=float(d['L']);p=d['inc'].copy();p[:,:2]-=L/2
 f0=fmt(p);ref=tuple(judge((n,u))[1] for u in [f0,transport(f0)])
 if any(t is None for t in ref): print(n,'float incumbent representation failed',ref)
 q=d['q']; tag=d['tags'];sm=q[2*k:2*k+2]
 for a in [.125,.25,.5]:
  for k2,z in enumerate(sm):
   now=time.perf_counter()
   u=p+a*(z-p)
   for md,delta in [('soft',-.00004),('tight',-.0002)]:
    u=_alm_prepolish(u,L+delta,outer_iters=9,inner_iters=125)
   _,u=ipm_exact_hessian_polish(u,max_iters=32,do_buckling=True)
   assert np.isfinite(u).all()
   u[:,:2]*=(1.+3e-13)/(1.+contacts(u)[4].min(initial=0.));ll=float(extent(u))
   raw=trans=None
   print(n,str(tag[2*k+k2]),a,'dL',round(ll-L,12),'time',round(time.perf_counter()-now,3),flush=True)
   if ll<L-1e-9:
    c=fmt(u);raw=judge((n,c))[1];trans=judge((n,transport(c)))[1]
    print('dual',raw,trans,'ref',ref,flush=True)
    if all(x is not None for x in (raw,trans,*ref)) and max(raw,trans)<max(ref)-Decimal('1e-9'):
     f=D/f'candidate_cont_{tag[2*k+k2]}_{a}.csv'
     f.write_text(c,encoding='utf8')
   runs.append({'n':n,'tag':str(tag[2*k+k2]),'amp':a,'delta':ll-L,'raw':str(raw),'transport':str(trans)})
   (D/'cont.json').write_text(json.dumps(runs,indent=2))

