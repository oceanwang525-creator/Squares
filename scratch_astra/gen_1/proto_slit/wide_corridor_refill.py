import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import numpy as np, math, time
from scipy.spatial import cKDTree
from scipy.optimize import minimize, milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from pathlib import Path
from merge_contact_opt import contacts,extent
from score_union import judge,transport
START=time.monotonic()
f=Path(ROOT)/'scratch_astra/gen_1/phase_map/sameS_slit_probe.py'
s=f.read_text()
exec(s[s.index('def cut_options'):s.index('def run(')])
def get_seed(n,L):
 p=[]
 with (Path(ROOT)/'optimized-22.065097071689993.csv').open() as f:
  next(f)
  for l in f:
   i=int(l.split(',',2)[1])
   if i>n:break
   if i==n:p.append(tuple(map(float,l.strip().split(',')[3:])))
 p=np.asarray(p)
 X,Cx=cut_options(p,0,L);Y,Cy=cut_options(p,1,L)
 B=p.shape[0];arg=None
 for dx,x,ix in X:
  if dx>B:break
  for dy,y,iy in Y:
   if dy>B:break
   m=ix|iy
   z=m.bit_count()
   if z<B:B=z;arg=(x,y,m)
 x,y,m=arg
 out=np.array([(m>>i)&1 for i in range(n)],bool)
 p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
 r=(abs(np.sin(p[:,2]))+abs(np.cos(p[:,2])))*.5
 off=np.column_stack((p[:,0]>x,p[:,1]>y))
 q=p.copy()
 q[:,:2]-=off*[Cx,Cy]
 lo=(q[~out,:2]-r[~out,None]).min(0);hi=(q[~out,:2]+r[~out,None]).max(0);shift=L*.5-(lo+hi)*.5
 q[:,:2]+=shift
 return q[~out],q[out],np.array([x,y])+shift, L-(hi-lo)
def jgap(a,b):
 dx=b[...,0]-a[...,0];dy=b[...,1]-a[...,1];u=a[...,2];v=b[...,2]
 cu,su=np.cos(u),np.sin(u);cv,sv=np.cos(v),np.sin(v)
 t=u-v;r=(1+abs(np.sin(t))+abs(np.cos(t)))*.5
 return np.maximum.reduce((abs(dx*cu+dy*su),abs(dx*su-dy*cu),abs(dx*cv+dy*sv),abs(dx*sv-dy*cv)))-r
def safe(p):
 g=contacts(p)[4].min(initial=0)
 p=p.copy()
 if g<0:p[:,:2]*=(1+3e-12)/(1+g)
 return extent(p),p
def dc(p):
 n=len(p)
 raw='id,n,square_id,x,y,angle\n'+''.join(f'{n*(n-1)//2+k},{n},{k},{x!r},{y!r},{a!r}\n' for k,(x,y,a) in enumerate(p.tolist()))
 return [judge((n,r))[1] for r in (raw,transport(raw))]
n=861; L=28.8100608
q, removed, cuts, slack=get_seed(n,L)
print('SEED',len(q),safe(q)[0],'cuts',cuts,'slack',slack,'removed',len(removed),'sec',round(time.monotonic()-START,2))
print('ANGLES',np.unique(np.rint(q[abs(q[:,2])>.05,2]*80),return_counts=True))

from collections import Counter
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected')
def grids(cent,axis,radius):
 x,y=cent
 s=np.r_[0,.12,.24,.37,.50,.63,.75,.88]
 if axis==1:
  xx=np.arange(x-radius,x+radius+.01,.163)
  yy=np.arange(L-DEPTH+.35,L-.50,.13)
 else:
  xx=np.arange(L-DEPTH+.35,L-.50,.13)
  yy=np.arange(y-radius,y+radius+.01,.163)
 T=np.array([0.,.24,.36,.445,.472,.52,.61,-.08])
 X,Y,A=np.meshgrid(xx,yy,T,indexing='ij')
 p=np.column_stack((X.ravel(),Y.ravel(),A.ravel()))
 r=(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))*.5
 e=1e-11
 p=np.vstack((p,np.column_stack((p[:,0] if axis==1 else L-r-e,p[:,1] if axis==0 else L-r-e,p[:,2]))))
 return p
def cand(Q,axis,center,rad,mode):
 k=(np.abs(Q[:,1-axis]-center[1-axis])<rad+.20)&(Q[:,axis]>L-DEPTH)
 frozen=Q[~k];hot=Q[k]
 p=grids(center,axis,rad)
 phase=np.array([0.,.014,-.014,.035,-.035,.066,-.066,.12,-.12]) if mode else np.array([0.])
 tangent=1-axis
 a=hot[:,None,:]*np.ones((1,len(phase),1))
 a[:,:,tangent]+=phase
 w=np.exp(-((hot[:,tangent]-center[tangent])/2.2)**2)
 b=hot[:,None,:]*np.ones((1,len(phase),1))
 b[:,:,axis]+=w[:,None]*phase[None,:]
 b[:,:,tangent]-=np.sign(hot[:,tangent]-center[tangent])[:,None]*w[:,None]*phase[None,:]*.85
 u=hot[:,None,:]*np.ones((1,1,1));ang=np.array([0.,.02,-.02,.06,-.06]) if mode else np.array([0.])
 u=np.repeat(u,len(ang),axis=1);u[:,:,2]+=ang
 if mode:
  # Sub-grid variants around frozen-interaction contact events, including continuous peak gaps.
  work=np.vstack((p, a.reshape(-1,3),b.reshape(-1,3),u.reshape(-1,3)))
 else:
  work=np.vstack((p,hot))
 work=np.vstack((hot,work))
 def margin(z):
  fro=cKDTree(frozen[:,:2]); ds,j=fro.query(z[:,:2],k=16)
  border=(1+0*z[:,2])*(abs(np.cos(z[:,2]))+abs(np.sin(z[:,2])))*.5
  return np.minimum(jgap(z[:,None,:],frozen[j]).min(1),np.minimum(z[:,:2],L-z[:,:2]).min(1)-border)
 m=margin(work)
 keep=np.unique(np.round(work,7),axis=0,return_index=True)[1]
 keep=np.sort(keep)
 return frozen, hot, work[keep],m[keep],margin
def pack(hot,P,G,tol,limit):
 selected=G>=-tol
 P=P[selected];G=G[selected]
 if len(P)<len(hot)+1:return 0,None,len(P),0
 # Keep dense exact contact alternatives but avoid a thousand almost coincident choices.
 density=np.floor(P[:,:2]/.22).astype(int)
 ko=np.column_stack((density,np.floor((P[:,2]+.08)/.34).astype(int)))
 ordered=np.lexsort((-G,ko[:,2],ko[:,1],ko[:,0]))
 pts=[]
 for j in ordered:
  if not pts or np.any(ko[j]!=ko[pts[-1]]):pts.append(j)
 chosen=np.unique(np.r_[np.arange(min(len(hot),len(P))),pts])
 P=P[chosen];G=G[chosen]
 i,j=cKDTree(P[:,:2]).query_pairs(1.42,output_type='ndarray').T
 gg=jgap(P[i],P[j]); mask=gg<-tol
 i,j=i[mask],j[mask]
 # Fast exact greedy/post-stretch exchange warm fallback; the graph stores every SAT conflict.
 adj=np.eye(len(P),dtype=bool);adj[i,j]=True;adj[j,i]=True
 gbest=np.arange(min(len(hot),len(P)));ng=len(gbest)
 rng=np.random.default_rng(804+int(1e4*tol))
 degree=adj.sum(1)
 for k0 in range(260):
  if k0==0: cur=np.empty(0,int)
  elif k0%3==0:
   top=max(1,min(len(gbest),3+k0%5))
   cur=np.setdiff1d(gbest,rng.choice(gbest,size=top,replace=False),assume_unique=True)
  else:cur=np.empty(0,int)
  avail=np.ones(len(P),bool)
  if len(cur):avail[adj[cur].any(0)]=False
  order=np.argsort(.004*degree-rng.exponential(.6,len(P))-(G*2))
  Lq=list(cur)
  for j0 in order:
   if avail[j0]:Lq.append(j0);avail[adj[j0]]=False
  if len(Lq)>ng:gbest=np.array(Lq);ng=len(gbest)
 # Witness-point clique: if shrunken square interiors contain the same witness, compatibility is impossible.
 cx=np.arange(P[:,0].min()-.1,P[:,0].max()+.1,.23)
 cy=np.arange(P[:,1].min()-.1,P[:,1].max()+.1,.23)
 C=np.stack(np.meshgrid(cx,cy),axis=-1).reshape(-1,2)
 d=C[:,None,:]-P[None,:,:2]
 c,s=np.cos(P[:,2]),np.sin(P[:,2])
 W=(np.abs(d[:,:,0]*c+d[:,:,1]*s)<.499-tol)&(np.abs(-d[:,:,0]*s+d[:,:,1]*c)<.499-tol)
 clique_ok=W.sum(1)>=2
 W=W[clique_ok]
 good=np.ones(len(i),bool)
 for k0 in range(0,len(i),3000):
  sl=slice(k0,k0+3000);good[sl]=~np.any(W[:,i[sl]]&W[:,j[sl]],axis=0)
 i,j=i[good],j[good]
 r,k=W.nonzero(); rr=np.arange(len(i))+len(W); ncon=len(W)+len(i)
 C=coo_matrix((np.ones(len(r)+2*len(rr)),(np.r_[r,rr,rr],np.r_[k,i,j])),shape=(ncon,len(P))).tocsc()
 # For fixed occupancy, prefer greater original-SAT clearance.
 sol=milp(-np.ones(len(P))-.025*np.minimum(G,.15),integrality=np.ones(len(P),int),
  bounds=Bounds(np.zeros(len(P)),np.ones(len(P))),
  constraints=LinearConstraint(C,-np.inf,np.ones(ncon)),options={'time_limit':limit,'threads':1,'mip_rel_gap':0.})
 surv=P[gbest] if sol.x is None or np.sum(sol.x>.5)<ng else P[sol.x>.5]
 return len(surv),surv,len(P),ncon
results={}
# Two independent opposite wall endpoint corridors, same seed for control and treatment.
tests=[(1,np.array([3.30,L]),2.05),(0,np.array([L,6.45]),2.05)]

for mode in (0,1):
 for radius,DEPTH in ((2.65,4.),(3.25,4.45)):
  Q=q.copy()
  for k,(axis,P,r) in enumerate(tests):
   if mode:
    # Smoothly shift the pressure region's tangent phase; source slack sets maximum normal adjustment.
    tang=1-axis
    w=np.clip((Q[:,axis]-(L-DEPTH-1.45))/2.0,0,1)*np.exp(-((Q[:,tang]-P[tang])/3.3)**2)
    Q[:,tang]+=w*np.clip((Q[:,tang]-P[tang])*.008,-.021,.021)
    Q[:,axis]+=np.minimum(w*slack[axis]*.38,np.maximum(0,L-Q[:,axis]-(abs(np.cos(Q[:,2]))+abs(np.sin(Q[:,2])))*.5-1e-11))
   cold,hot,W,clear,margin=cand(Q,axis,P,radius,mode)
   print('ZONE',mode,radius,k,'old',len(hot),'candidates',len(W),'wallsec',round(time.monotonic()-START,2))
   winner=(len(hot),hot,0.)
   for tol in (0,.022,.047,.078,.105):
    best,p,cols,rows=pack(hot,W,clear,tol,.9)
    print('MIP',mode,radius,k,tol,'count',best,'old',len(hot),'matrix',rows,cols,'sec',round(time.monotonic()-START,2))
    if best>winner[0]:winner=(best,p,tol)
    if best>len(hot):break
    if time.monotonic()-START>37:break
   best,p,t=winner
   if best>len(hot):
    Q=np.vstack((cold,p))
    print('GAIN',mode,radius,k,best-len(hot),t,'rawSAT',contacts(Q)[4].min(initial=0),'inflated',safe(Q)[0])
  print('PACKRESULT',mode,radius,len(Q),safe(Q)[0],round(time.monotonic()-START,2))
  results[mode,radius]=Q
  if time.monotonic()-START>37:break
 if time.monotonic()-START>37:break
from long_ipm import _alm_prepolish
import family_polish as fp
linprog=fp.linprog
def single(*args,**kwargs):
 kwargs.setdefault('options',{})['threads']=1
 return linprog(*args,**kwargs)
fp.linprog=single
for mode,Q in results.items():
 if len(Q)<804:continue
 if len(Q)>804: Q=Q[:804]
 R=_alm_prepolish(Q,L,outer_iters=12,inner_iters=170)
 g,S=safe(R)
 if g>L+1e-9:
  gg,PP=fp.free_slp_polish(S,iters=10,trust0=.009)
  gg,PP=safe(PP)
  if gg<g:g,S=gg,PP
 print('DUAL',mode,len(S),g,dc(S),'sec',round(time.monotonic()-START,2))
 if g<28.822075253385105-1e-9:
  print('WIN',repr(S.tolist()))

