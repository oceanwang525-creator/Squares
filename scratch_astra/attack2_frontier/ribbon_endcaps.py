import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
import numpy as np, pandas as pd,json
from pathlib import Path
from decimal import Decimal as D
base=Path(ROOT)
p=min((p for p in base.glob('optimized-*.csv') if p.with_suffix('.json').exists()),key=lambda p:max(map(D,json.loads(p.with_suffix('.json').read_text())['scores'])))
T=pd.read_csv(p,usecols=['x','y','angle'],float_precision="round_trip").to_numpy()
def get(n):return T[n*(n-1)//2:n*(n+1)//2].copy()
from merge_contact_opt import extent,contacts,geometry

from periodic_grow import _canon_tr,_filter_in_box as filt,_konig_mis_merge as mis
from long_ipm import _alm_prepolish
from sqp_ipm_polish import ipm_exact_hessian_polish
from score_union import judge,transport,mp
mp.mp.dps=95
def gl(x):return contacts(x)[4].min(initial=0.)
def cert(x):
 n=len(x);q=x.copy()
 q[:,:2]*=(1+3e-12)/(1.+gl(q))
 raw='id,n,square_id,x,y,angle\n'+''.join(f'{n*(n-1)//2+k},{n},{k},{row[0]!r},{row[1]!r},{row[2]!r}\n' for k,row in enumerate(q.tolist()))
 a,b=judge((n,raw))[1],judge((n,transport(raw)))[1]
 print("dual",n,a,b)
 if a is not None and b is not None and max(D(a),D(b))<D(str(extent(get(n))))-D("1e-9"):
  print("WIN",n,max(D(a),D(b)))
  dest=base/"scratch_astra"/"attack2_frontier"/("candidate-%d-%.14f.csv"%(n,float(max(D(a),D(b)))))
  if not dest.exists():dest.write_text(raw,encoding="utf-8")
 return q
def trial(n,m,offsets,tol=.015,rev=False):
 q,l=_canon_tr(get(m))
 P=extent(get(n))
 k=round(P-l)
 L=l+k
 copies=[filt(q+[u,v,0],L,wtol=tol) for u,v in offsets]
 if rev:copies.reverse()
 u=copies[0]
 for other in copies[1:]:
  u=mis(u,other,tol=tol)
 return u

def grid_trial(m,n,tol,rev,shift=0):
 q,l=_canon_tr(get(m))
 d=round(extent(get(n))-l); L=l+d
 assert d>=1
 # Add x- and y-extensions separately to allow independent endcaps
 vert=filt(q+[shift,d,0.0],L,wtol=tol); horiz=filt(q+[d,shift,0.0],L,wtol=tol)
 old=filt(q,L,wtol=tol)
 if rev&1:vert,horiz=horiz,vert
 if rev&2:
  u=mis(mis(vert,horiz,tol),old,tol)
 else:
  u=mis(mis(old,vert,tol),horiz,tol)
 k=int(L)
 I,J=np.mgrid[0:k,0:k]
 mask=(I<d+2)|(J<d+2)
 edge=np.column_stack((L-.5-I[mask],L-.5-J[mask],np.zeros(sum(mask.ravel()))))
 return mis(edge,u,tol=tol) if rev&4 else mis(u,edge,tol=tol)

n,m=605,655
k=-1
offs=[(0,0),(k,0),(0,k),(k,k)]
for r in (False,True):
 u=trial(n,m,offs,.05,r)
 print(n,m,r,len(u),extent(u),gl(u))
 w=_alm_prepolish(u,24.998,outer_iters=10,inner_iters=128)
 print("ALM",extent(w),gl(w))
 f,z=ipm_exact_hessian_polish(w,max_iters=32,do_buckling=False)
 print("IPM",f,extent(z),gl(z))
 cert(z)

for n,m,t in ((605,556,.00494),(877,818,.006),(867,810,.005)):
 rank=[]
 for r in range(8):
  u=grid_trial(m,n,t,r)
  if len(u)!=n:continue
  L=extent(u); g=gl(u)
  cnt=(contacts(u)[4].min(1)<-1.e-6).sum()
  print(n,m,r,len(u),L,g,cnt)
  if any((abs(c[0]-L)<1e-8 and c[1]==cnt) for c in rank):continue
  rank.append((L,cnt,u))
 if rank:
  zs=[]
  for _,count,u in sorted(rank,key=lambda x:x[1])[:3]:
   w=_alm_prepolish(u,extent(get(n))-.0002,outer_iters=12,inner_iters=155)
   f,z=ipm_exact_hessian_polish(w,max_iters=23,do_buckling=True)
   print("IPM",n,extent(w),f,extent(z),gl(z))
   zs.append(z)
  cert(min(zs,key=lambda z:extent(z)/(1+gl(z))))

