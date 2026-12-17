import os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
os.chdir(ROOT)
import numpy as np, csv, math,time
from collections import Counter
from merge_contact_opt import extent,contacts
db={}
NN=[303,804]
with open('optimized-22.065097071689993.csv') as f:
 next(f)
 for l in f:
  n=int(l.split(',',2)[1])
  if n>max(NN):break
  if n in NN:db.setdefault(n,[]).append(list(map(float,l.strip().split(',')[3:])))
for n,pp in db.items():
 db[n]=p=np.array(pp)
 p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4

# Offline diagnostic pilot. Never writes to the live solver, archive, or merge paths.
# Candidate acceptance is reserved for the coordinator after both official scores.
from merge_contact_opt import geometry
from score_union import judge,transport,D
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from long_ipm import _alm_prepolish
from sqp_ipm_polish import ipm_exact_hessian_polish
def center(p,L):
 a=p.copy()
 cr=a[:,None,:2]+geometry(a)[1]
 a[:,:2]+=L*.5-(cr.min(axis=(0,1))+cr.max(axis=(0,1)))*.5
 return a
def cap(p,L,E=.0,N=21):
 m=int(L)
 yy=(.5+np.arange(m)[:,None]+np.linspace(0,L-m,N)).ravel()
 c=np.cos(p[:,2]);s=np.sin(p[:,2]); r=(1+c+abs(s))/2-E
 z=yy[:,None]-p[:,1]
 a,b=np.where(abs(z)<r)
 d=z[a,b];c=c[b];s=s[b];R=r[b]
 u=(d*c)/s; h=R/abs(s)
 lo=p[b,0]+np.maximum(np.maximum(-R,(-R-d*s)/c),u-h)
 hi=p[b,0]+np.minimum(np.minimum( R,( R-d*s)/c),u+h)
 I=np.lexsort((lo,a))
 bounds=np.searchsorted(a,np.arange(len(yy)+1))
 lo=lo[I].tolist();hi=hi[I].tolist()
 count=[]; coords=[]
 for i,y in enumerate(yy):
  pts=[];cur=.50000000001
  for j in range(bounds[i],bounds[i+1]):
   if hi[j]<=cur or hi[j]<=lo[j]:continue
   if lo[j]>L-.5:break
   if cur<=lo[j]:
    k=1+int(lo[j]-cur)
    pts.extend([cur+t for t in range(k)])
    cur+=k
   cur=max(cur,hi[j]+1.e-10)
  if cur<=L-.50000000001:pts.extend([cur+t for t in range(1+int(L-.50000000001-cur))])
  count.append(len(pts)); coords.append(pts)
 count=np.array(count).reshape(m,N)
 for i in range(1,m):count[i]+=np.maximum.accumulate(count[i-1])
 j=N-1; aa=[]
 for i in reversed(range(m)):
  j=count[i,:j+1].argmax()
  aa.extend([(x,yy[i*N+j],0.) for x in coords[i*N+j]])
 return np.vstack((p,aa))
def cert(a):
 n=len(a)
 lines=['id,n,square_id,x,y,angle\n']+[f'{n*(n-1)//2+k},{n},{k},{r[0]!r},{r[1]!r},{r[2]!r}\n' for k,r in enumerate(a.tolist())]
 raw=''.join(lines); _,v=judge((n,raw)); _,w=judge((n,transport(raw)))
 return (v,w)
def lanes(p,ax):
 axes,off=geometry(p)
 i,j=cKDTree(p[:,:2]).query_pairs(1.18,output_type='ndarray').T
 v=p[i,:2]-p[j,:2]
 keep=(np.abs((v*axes[i,1-ax,:]).sum(1))<.13)&(abs(p[i,2]-p[j,2])<.08)
 i,j=i[keep],j[keep]
 nn,ll=connected_components(coo_matrix((np.ones_like(i),(i,j)),shape=(len(p),len(p))),directed=False)
 return [np.flatnonzero(ll==k) for k in np.argsort(-np.bincount(ll)) if np.sum(ll==k)>=6]
def inflate(a):
 gap=contacts(a)[4].min(initial=0)
 q=a.copy()
 if gap<0:q[:,:2]*=(1+3.e-12)/(1+gap)
 return extent(q),q

t0=time.monotonic()
for n in (303,804):
 b=db[n]; L0=extent(b); L=L0-.002
 p=center(b,L);t=p[abs(p[:,2])>.08]
 print('B',n,'L',L0,'n_tilt',len(t),'true_tilt_extent',extent(t),'counts',[[len(l) for l in lanes(t,ax)] for ax in (0,1)])
 test=[]
 for ax in (0,1):
  mask=lanes(t,ax)
  for k,ids in enumerate(mask[:3]):
   ang=t[ids,2].mean()+ax*np.pi/2
   for slip in [0,-.04,.04,-.27,.27]:
    if k and slip==0:continue
    q=t.copy()
    q[ids,:2]+=slip*np.array([np.cos(ang),np.sin(ang)])
    for orient in (0,1):
     if orient:q=q[:,[1,0,2]];q[:,2]*=-1
     for e in (0,.01,.035,.065):
      a=cap(q,L,e,25); test.append((len(a),ax,k,slip,orient,e,a))
      if len(a)>=n:break
 print('caps',[(e,max([r[0] for r in test if r[5]<=e]),len([r for r in test if r[5]<=e and r[0]>=n])) for e in (0,.01,.035,.065)],'cases',len(test))
 sel=sorted([r for r in test if r[0]>=n and r[3]!=0],key=lambda r:(r[5],abs(r[3]),r[0]))[:4]
 if not sel:sel=sorted([r for r in test if r[3]!=0],key=lambda r:-r[0])[:2]
 for cnt,ax,k,s,ori,e,a in sel:
  if cnt<n: print('discard',cnt,ax,k,s,ori,e);continue
  z=a[:n].copy()
  q=_alm_prepolish(z,L,outer_iters=6,inner_iters=67)
  if q is None:print('err');continue
  f,u=inflate(q)
  ll,qq=ipm_exact_hessian_polish(u,max_iters=10,do_buckling=False)
  g,qq=inflate(qq)
  print('pilot',cnt,ax,k,s,ori,e,'alm',round(f,9),'ipm',round(g,9),'dual',cert(qq),'t',round(time.monotonic()-t0,1))
  if g<L0-1e-9:print('candidate',cert(qq),repr(qq.tolist()))
print('elapsed',time.monotonic()-t0)

t0=time.monotonic()
for n in (303,804):
 b=db[n];L0=extent(b)
 p=center(b,L0); ids=np.flatnonzero(abs(p[:,2])>.08); t=p[ids]
 trials=[]
 for ax in (0,1):
  for k,l in enumerate(lanes(t,ax)):
   ang=t[l,2].mean()+ax*np.pi/2
   V=np.array([np.cos(ang),np.sin(ang)])
   for shift in [-.075,.075,-.0125,.0125,-.001,.001,-.32,.32]:
    q=p.copy();q[ids[l],:2]+=shift*V
    h=np.minimum(contacts(q)[4].min(1),0)
    trials.append((float(np.linalg.norm(h)**2+(extent(q)-L0)**2),ax,k,shift,q))
 print('trials',n,len(trials))
 best=(float('inf'),None)
 for s in [.001,.0125,.075,.32]:
  a,ax,k,sh,q=min([r for r in trials if abs(r[3])==s],key=lambda r:r[0])
  u=_alm_prepolish(q,L0,outer_iters=7,inner_iters=93)
  if u is None:print('err');continue
  f,u=inflate(u)
  ll,qq=ipm_exact_hessian_polish(u,max_iters=13,do_buckling=False)
  g,qq=inflate(qq)
  print('pilot',n,ax,k,sh,'alm',round(f,12),'ipm',round(g,12),'t',round(time.monotonic()-t0,1))
  if g<best[0]:best=(g,qq)
  if g<L0-1e-9:print('candidate',cert(qq),repr(qq.tolist()))
 print('DUAL',n,best[0],cert(best[1]),'t',time.monotonic()-t0)
print('elapsed',time.monotonic()-t0)

def refill(p,L,ids,th,E=.02):
 # convert k from one grain to other using SAT obstacle event rows in local frame
 c,s=math.cos(th),math.sin(th);T=np.array([[c,-s],[s,c]])
 z=(p[:,:2]-L/2)@T
 a,b=z[ids].min(0)-.56; A,B=z[ids].max(0)+.56
 ok=(z[:,0]>a-1.45)&(z[:,0]<A+1.45)&(z[:,1]>b-1.45)&(z[:,1]<B+1.45);ok[ids]=False
 X,Y=z[ok].T; g=(p[ok,2]-th+np.pi/4)%(np.pi/2)-np.pi/4
 C=np.cos(g);S=np.sin(g); R=(1+C+np.abs(S))*.5-E
 W=(L-abs(c)-abs(s))*.5+E
 # Independent rows at exact axis-contact events + propagation across aligned neighboring lanes
 events=np.r_[b,B,Y+R+1e-8,Y-R-1.e-8, -W,W]
 ygrid=(events[:,None]+np.arange(-1-int(B-b),2+int(B-b))).ravel()
 yy=np.unique(np.r_[np.arange(b,B+.0002,.065),ygrid[(ygrid>=b)&(ygrid<=B)]].round(7))
 dy=yy[:,None]-Y
 i,j=np.where(np.abs(dy)<R-1.e-7)
 d=dy[i,j];v=S[j];u=C[j];r=R[j]
 l=np.maximum(-r,(-r-d*v)/u);h=np.minimum(r,(r-d*v)/u)
 K=abs(v)>1.e-9
 d0=(d[K]*u[K])/v[K];d1=r[K]/abs(v[K])
 l[K]=np.maximum(l[K],d0-d1);h[K]=np.minimum(h[K],d0+d1)
 l+=X[j];h+=X[j]; ix=np.lexsort((l,i)); l=l[ix].tolist();h=h[ix].tolist()
 ptr=np.searchsorted(i,np.arange(len(yy)+1))
 left=np.maximum(a,(-W+s*yy)/c);right=np.minimum(A,(W+s*yy)/c)
 if abs(s)>1.e-9:
  left=np.maximum(left,-c*yy/s-W/abs(s));right=np.minimum(right,-c*yy/s+W/abs(s))
 else:
  left[abs(yy)>W+1.e-8]=A+1
 pred=np.searchsorted(yy,yy-1+1e-7,side='right')
 out=[[]]; diff=[]
 for k,y in enumerate(yy.tolist()):
  cur=float(left[k]);end=float(right[k]); pts=[]
  for ii in range(ptr[k],ptr[k+1]):
   if h[ii]<=cur or h[ii]<=l[ii]:continue
   if l[ii]>end:break
   if cur<=l[ii]+1e-8:
    t=1+int(l[ii]+1e-8-cur)
    pts.extend([(cur+j1,y) for j1 in range(t)])
    cur+=t
   cur=max(cur,h[ii])
  if cur<=end+1.e-8:pts.extend([(cur+j1,y) for j1 in range(1+int(end+1.e-8-cur))])
  diff.append(pts)
  if len(out[pred[k]])+len(pts)>len(out[-1]):out.append(out[pred[k]]+pts)
  else:out.append(out[-1])
 if len(out[-1])<len(ids):return len(out[-1]),None
 q=p.copy();q[ids,:2]=np.array(out[-1][:len(ids)])@T.T+L/2
 q[ids,2]=th
 return len(out[-1]),q
def run(n):
 p=db[n];L0=extent(p);L=L0-.0008;p=center(p,L)
 tilt=np.flatnonzero(abs(p[:,2])>.08);aa=np.flatnonzero(abs(p[:,2])<.03)
 T=cKDTree(p[tilt,:2]);A=cKDTree(p[aa,:2]); rng=np.random.default_rng(n)
 trials=[];best={(k,mode):999 for k in (6,9,12,18) for mode in (0,1)}
 for mode in (0,1):
  src,dst,ts,td=(tilt,aa,T,A) if not mode else (aa,tilt,A,T)
  near,j=td.query(p[src,:2])
  I=np.flatnonzero(near<1.32);rng.shuffle(I)
  for k in (6,9,12,18):
   for m in I[:19]:
    _,jj=ts.query(p[src[m],:2],k)
    ids=src[jj];th=p[dst[j[m]],2] if mode else 0
    for e in (.015,.06,.12):
     cnt,q=refill(p,L,ids,th,e)
     best[k,mode]=min(best[k,mode],k-cnt)
     if q is not None:
      h=np.minimum(contacts(q)[4].min(1),0)
      trials.append((float(np.linalg.norm(h)**2+(extent(q)-L0)**2),k,mode,m,e,q));break
 print('schema',n,'best_deficit',best,'success',len(trials),'elapsed',round(time.monotonic()-t0,2))
 for side in (0,1):
  pool=sorted([trial for trial in trials if trial[2]==side],key=lambda r:r[0])[:3]
  best_f=1e5;best_q=None
  for a,k,mode,m,e,q in pool:
   v=_alm_prepolish(q,L,outer_iters=9,inner_iters=105)
   if v is None:continue
   f,v=inflate(v)
   ll,qq=ipm_exact_hessian_polish(v,max_iters=18,do_buckling=False)
   g,qq=inflate(qq)
   print('n',n,'n_orth_jump',(-1 if mode else 1)*k,'seed',int(m),e,'alm',round(f,9),'ipm',round(g,9))
   if g<best_f:best_f=g;best_q=qq
   if g<L0-1e-9:print('candidate',cert(qq),repr(qq.tolist()))
  if best_q is not None:print('DUAL',n,side,best_f,cert(best_q))
t0=time.monotonic()
for n in (303,804):run(n)
print('elapsed',time.monotonic()-t0)
