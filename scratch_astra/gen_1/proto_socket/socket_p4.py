# P4 donor cut / correlated socket replacement. Offline; no solution writes.
# Run with bundled runtime: python.exe -I -B -X utf8 -u socket_p4.py [base|repair|cycle]
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import csv,io,json,math,time,collections,warnings
from decimal import Decimal as D
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.optimize import linprog, OptimizeWarning
from merge_contact_opt import extent, contacts, geometry
from long_ipm import _alm_prepolish as alm
from sqp_ipm_polish import ipm_exact_hessian_polish as ipm
from score_union import split,header,judge,transport
root=Path(ROOT)
frozen=json.loads((root/'scratch_astra/gen_1/coord/gen1_baseline.json').read_text(encoding='utf8'))
blocks=split((root/frozen['data']).read_text(encoding='utf8'))
by_n={x['n']:D(x['L']) for x in frozen['rows']}
def load(n):
 rows=list(csv.DictReader(io.StringIO(blocks[n-1])))
 return np.array([[float(r[k]) for k in ('x','y','angle')] for r in rows])
def boxes(p):
 h=(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))/2
 return p[:,:2]-h[:,None], p[:,:2]+h[:,None]
def inflate(p):
 g=contacts(p)[4].min(initial=0)
 z=p.copy()
 z[:,:2]*=(1+3e-12)/(1+g)
 return extent(z),z
def scan(a,b,L,n):
 low=b-L;high=a
 eps=2e-13
 xa=(low[:,0].min(),high[:,0].max(),a[:,0].min(),b[:,0].max()-L)
 ya=(low[:,1].min(),high[:,1].max(),a[:,1].min(),b[:,1].max()-L)
 anchored=[(sum(np.all((low<=p+eps)&(high>=p-eps),axis=1)),p) for x in xa for y in ya for p in (np.array([x,y]),)]
 anchored.sort(key=lambda x:-x[0])
 ties=[];best=0
 for x in np.unique(np.r_[low[:,0],high[:,0]]):
  flags=(low[:,0]<=x+eps)&(high[:,0]>=x-eps)
  if sum(flags)<best:continue
  ys=np.unique(np.r_[low[flags,1],high[flags,1]])
  count=np.searchsorted(np.sort(low[flags,1]),ys+eps,side='right')-np.searchsorted(np.sort(high[flags,1]),ys-eps,side='left')
  top=int(count.max(initial=0))
  if top>=best:
   if top>best:ties=[];best=top
   ties.extend(np.column_stack([np.full(sum(count==best),x),ys[count==best]]))
 uniq={}
 for t in ties:
  inside=np.flatnonzero(np.all((low<=t+eps)&(high>=t-eps),axis=1))
  uniq.setdefault(tuple(inside.tolist()),[]).append(t)
 return anchored[0],best,uniq
warnings.filterwarnings('ignore',category=OptimizeWarning)
def sat_gaps(q):
 p=q[:,:2]
 pair=cKDTree(p).query_pairs(1.44,output_type="ndarray")
 i,j=pair.T
 dx,dy=(p[i]-p[j]).T
 ci,si=np.cos(q[i,2]),np.sin(q[i,2]);cj,sj=np.cos(q[j,2]),np.sin(q[j,2])
 co,so=ci*cj+si*sj,si*cj-ci*sj
 v=np.maximum.reduce([abs(dx*ci+dy*si),abs(dx*si-dy*ci),abs(dx*cj+dy*sj),abs(dx*sj-dy*cj)])-.5*(1+abs(co)+abs(so))
 return float(v.min(initial=0.))
def cert(n,L,z):
 a,b=boxes(z)
 z=z.copy(); z[:,:2]-=a.min(axis=0)
 raw=header+''.join(f'{n*(n-1)//2+i},{n},{i},{x!r},{y!r},{ang!r}\n' for i,(x,y,ang) in enumerate(z.tolist()))
 aa=judge((n,raw));bb=judge((n,transport(raw)))
 print('CERT',n,str(aa)[:230],str(bb)[:230], 'base',str(L),flush=True)
def lp(q,dx=.11,da=None,site=None):
 N=len(q);p=q[:,:2];a=q[:,2]
 C,S=np.cos(a),np.sin(a)
 h=.5*(abs(C)+abs(S));dh=.5*(-np.sign(C)*S+np.sign(S)*C)
 jx=np.arange(0,3*N,3);jy=jx+1;ja=jx+2; jl=3*N
 cols=[];rows=[];values=[];rhs=[];R=0
 def append(c,v,b):
  nonlocal R
  lens=len(b)
  for x,y in zip(c,v):
   cols.append(np.broadcast_to(x,lens));values.append(np.broadcast_to(y,lens));rows.append(np.arange(R,R+lens))
  R+=lens;rhs.append(b)
 for k in (0,1):
  j=jx+k
  for s in (1,-1):
   append([j,ja,jl],[float(s),dh,-.5],-s*p[:,k]-h)
 radius=1.41422+2*np.sqrt(2)*dx
 pair=cKDTree(p).query_pairs(radius,output_type='ndarray');i,j=pair.T
 xx,yy=(p[i]-p[j]).T
 ci,si,cj,sj=C[i],S[i],C[j],S[j]
 co,so=ci*cj+si*sj,si*cj-ci*sj
 h=.5*(1+abs(co)+abs(so)); dh=.5*(-np.sign(co)*so+np.sign(so)*co)
 nn=np.stack((ci,-si,cj,-sj),axis=1);mm=np.stack((si,ci,sj,cj),axis=1)
 pr=nn*xx[:,None]+mm*yy[:,None];k=np.argmax(abs(pr),axis=1);u=np.arange(len(i))
 s=np.sign(pr[u,k]);s[s==0]=1
 nx=nn[u,k]*s;ny=mm[u,k]*s
 v=xx*nx+yy*ny
 grad=-ny*xx+nx*yy
 dai=np.where(k<2,grad,0)-dh;daj=np.where(k>=2,grad,0)+dh
 append([jx[i],jy[i],ja[i],jx[j],jy[j],ja[j]],[-nx,-ny,-dai,nx,ny,-daj],v-h-2e-10)
 A=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(R,3*N+1)).tocsr()
 B=np.concatenate(rhs)
 if site is None:ws=np.full(N,dx)
 else:ws=dx*np.clip(1.28-np.linalg.norm(p-site,axis=1)/14,.35,1.)
 if da is None:rot=np.zeros(N)
 else:
  rot=np.asarray(da)
  step=np.clip(np.abs(a)*.2,.0,rot)
  rot=np.where(abs(a)<.034,step,rot)
 wh=np.column_stack((ws,ws,rot)).ravel()
 bounds=np.c_[-wh,wh].tolist()+[[0,None]]
 obj=np.zeros(3*N+1);obj[-1]=1.
 res=linprog(obj,A_ub=A,b_ub=B,bounds=bounds,method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':2e-10,'dual_feasibility_tolerance':2e-10})
 if not res.success:return None
 z=q+res.x[:-1].reshape(N,3);f,zz=inflate(z)
 return res.fun,z,f,zz
def centered(z):
 z=z.copy()
 a,b=boxes(z)
 z[:,:2]-=(b.max(0)+a.min(0))*.5
 return z
def optimize(z,site,target):
 t=time.monotonic();z=centered(z);f0,v0=inflate(z);bc=(f0,v0);raw=z.copy()
 hist=[]
 for rep,rad in enumerate([.22,.10,.075,.051,.037,.024,.017,.029,.043,.030,.018,.01,.006,.004,.01]):
  if time.monotonic()-t>6:break
  r=np.linalg.norm(z[:,:2]-z[-1,:2],axis=1)
  da=np.clip(1.10-r/9,.24,1.)*min(.049,rad)
  res=lp(z,rad,da,z[-1,:2])
  if res is None:continue
  ll,q,f,v=res
  hist.append((round(ll-target,5),round(f-target,5)))
  if f<bc[0]:bc=(f,v)
  z=centered(q)
  if f<target-1e-8:break
 return bc[0],bc[1],hist
def seeds(p,base,ix,origin,L):
 off=origin+L*.5;p=p.copy()
 p[:,:2]-=off
 q=p[np.r_[base,ix]].copy()
 j=len(q)-1
 z=q[j].copy()
 h=.5*(abs(np.cos(z[2]))+abs(np.sin(z[2])))
 axis=np.argmax(abs(z[:2]));side=np.sign(z[axis]);normal=np.eye(2)[axis]*side
 tang=np.eye(2)[1-axis]
 near=np.linalg.norm(q[:,:2]-z[:2],axis=1)
 core=q[(near<3.7)&(abs(q[:,2])>.10)]
 mode=float(np.median(core[:,2])) if len(core) else z[2]
 impact=abs(z[axis])+h-L*.5
 out=[('overhang',q.copy())]
 for step,rot in [(0.,0.),(.18,0.),(-.18,0.),(.33,0.),(-.33,0.),(0.,.6),(.21,.6),(-.21,.6),(0.,1.),(.21,1.),(-.21,1.)]:
  v=q.copy()
  # Expand contact/socket a tapered strip by dragging its neighbors in cut phase.
  th=z[2]*(1-rot)+rot*mode
  vo=np.array([np.cos(th),np.sin(th)])
  if abs(vo@tang)<.5:vo=vo[::-1]*np.array([-1,1])
  if vo@tang<0:vo=-vo
  taper=np.clip(1-near/4.2,0,1)
  s=(q[:,:2]-z[:2])@tang
  pull=taper*(abs(step)*.26*np.sign(s)-.19*step)
  v[:,:2]+=pull[:,None]*vo-taper[:,None]*normal*max(0.,impact)*.37
  h=.5*(abs(np.cos(th))+abs(np.sin(th)))
  v[j,2]=th
  v[j,:2]=z[:2]+step*vo-normal*max(0.,impact)*.76
  out.append((f'phase{step:+.2f}/rot{rot}',v))
 # phase-reset zipper from the three most coherent wall neighbors.
 for j2 in np.argsort(near+5*(abs(q[:,2])<.10))[1:5]:
  a=q[j2,2]; c,s=np.cos(a),np.sin(a)
  for e in ((c,s),(-c,-s),(-s,c),(s,-c)):
   pt=q[j2,:2]+e
   if np.linalg.norm(pt-z[:2])>.64:continue
   o=q.copy();o[-1]=np.r_[pt,a]
   out.append(('registered',o))
 return out
def repair(q,inc,tmax=18):
 t0=time.monotonic()
 z=centered(q); f,_=inflate(z)
 out=(f,z); history=[]
 for dr,da in ((.014,.007),(.009,.011),(.021,.006),(.012,.005),(.03,.009),(.025,.011),(.015,.007),(.022,.009),(.010,.004),(.018,.005),(.009,.004),(.009,.007),(.006,.003)):
  if time.monotonic()-t0>tmax:break
  r=np.linalg.norm(z[:,:2]-z[-1,:2],axis=1)
  m=da*np.clip(1.20-r/8.5,.08,1.)
  w=lp(z,dr,m,z[-1,:2])
  if w is None:continue
  pred,q0,rawf,_=w
  for frac in (1.0,.5):
   p=z+frac*(q0-z)
   u=lp(p,max(.016,dr),None)
   if u is None:continue
   ll,v,f,u=u
   old=out[0]
   if f<old:
    out=(f,u);z=centered(v)
   history.append((round(pred-inc,6),round(rawf-inc,6),round(f-inc,6)))
   if f<old-1e-6:break
 print('REPAIR_TRACE',len(history),history[-1:] if history else [],flush=True)
 return out

def base():
 t0=time.monotonic()
 for n,d in ((401,530),(785,842)):
  p=load(d);p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
  a,b=boxes(p);inc=float(by_n[n]);L=inc-.002;t=time.monotonic()
  (kc,oc),k,uniq=scan(a,b,L,n)
  qa=p[np.flatnonzero(np.all((b-L<=oc+2e-13)&(a>=oc-2e-13),axis=1))]
  print('A',n,d,'anchored',int(kc),'exact',k,'window_sets',len(uniq),'inflated anchor',inflate(qa)[0],'time',time.monotonic()-t,flush=True)
  ts=time.monotonic();tested=[];count=0
  for indices,locs in uniq.items():
   ix=np.array(indices);o=np.mean(locs,axis=0)
   outside=np.setdiff1d(np.arange(d),ix)
   ov=np.maximum(b[outside]-o-L,o-a[outside]).max(1)
   near=np.argsort(ov)
   for w in near[:1]:
    if ov[w]>.45:continue
    for tag,q in seeds(p,ix,outside[w],o,L):
     r=lp(q,.26,None,q[-1,:2]);count+=1
     if r is None:continue
     ll,p0,f,v=r; tested.append((f,tag,p0,v))
     if tag=='overhang':print('cut LP',n,'tile',outside[w],'pen',round(float(ov[w]),6),'witness',ll,'inflated',f,flush=True)
    if time.monotonic()-t0>94:break
  print('B-fixed',n,'capacity',n if tested else k,'scans',count,'feas LP',len(tested),'best expanded',min((t[0] for t in tested),default=0.),'secs',time.monotonic()-ts,flush=True)
  tested.sort(key=lambda item:item[0])
  best=[]
  for r,(L0,tag,q,feas) in enumerate(tested):
   if r and any(np.max(abs(feas[-1]-v[-1]))<.02 for _,_,_,v in best):continue
   bsize,v,trail=optimize(q,q[-1,:2],inc)
   if bsize>=inc-1e-9:
    vv=alm(v,inc-.002,outer_iters=8,inner_iters=140)
    if vv is not None:
     gg,final=inflate(vv)
     if gg<bsize:bsize,v=gg,final
    gg,final=ipm(v,max_iters=31,do_buckling=True)
    gg,final=inflate(final)
    if gg<bsize:bsize,v=gg,final
   best.append((bsize,tag,L0,v))
   print('B-nonlinear',n,tag,'fixed-only',L0,'final',bsize,'delta',bsize-inc,'trace',trail[:4],trail[-2:],'time',time.monotonic()-t0,flush=True)
   if bsize<inc-1e-9:cert(n,by_n[n],v)
   if len(best)>=5 or time.monotonic()-t0>108:break
  if best:
   q=min(best,key=lambda v:v[0]);print('RESULT',n,'delta',q[0]-inc,'best',q[:3],'s',time.monotonic()-t,flush=True)

def one_pass():
 t0=time.monotonic()
 for n,d in ((401,530),(785,842)):
  p=load(d);p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
  a,b=boxes(p);inc=float(by_n[n]);L=inc-.002
  _,k,uniq=scan(a,b,L,n);tested=[]
  for i, (inds,locs) in enumerate(uniq.items()):
   if i==2:break
   ix=np.array(inds);o=np.mean(locs,axis=0); outside=np.setdiff1d(np.arange(d),ix)
   w=np.argmin(np.maximum(b[outside]-o-L,o-a[outside]).max(1))
   for tag,q in seeds(p,ix,outside[w],o,L):
    if tag not in ('overhang','registered','phase-0.18/rot0.0','phase+0.21/rot0.6'):continue
    r=lp(q,.26,None,q[-1,:2])
    if r is not None:tested.append((r[2],tag,r[1]))
  tested.sort(key=lambda e:e[0])
  for f,tag,q in tested[:1]:
   ff,qq=repair(q,inc)
   print('REPAIR_FIXED',n,tag,'first',f,'best',ff,'delta',ff-inc,'time',time.monotonic()-t0,flush=True)
   v=alm(qq,inc-.002,outer_iters=11,inner_iters=190)
   f,v=inflate(v)
   f1,v1=ipm(v,max_iters=38,do_buckling=True)
   f1,v1=inflate(v1)
   if f1<f:f,v=f1,v1
   print('REPAIR_FINAL',n,'L',f,'delta',f-inc,'process secs',time.monotonic()-t0,flush=True)
   if f<inc-1e-9:cert(n,by_n[n],v)

def cycles():
 t0=time.monotonic()
 for n,d in ((401,530),(785,842)):
  p=load(d);p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
  a,b=boxes(p);inc=float(by_n[n]);L=inc-.002
  _,k,uniq=scan(a,b,L,n);tested=[]
  for i, (inds,locs) in enumerate(uniq.items()):
   if i==2:break
   ix=np.array(inds);o=np.mean(locs,axis=0); outside=np.setdiff1d(np.arange(d),ix)
   w=np.argmin(np.maximum(b[outside]-o-L,o-a[outside]).max(1))
   for tag,q in seeds(p,ix,outside[w],o,L):
    if tag not in ('overhang','registered','phase-0.18/rot0.0','phase+0.21/rot0.6'):continue
    r=lp(q,.26,None,q[-1,:2])
    if r is not None:tested.append((r[2],tag,r[1]))
  tested.sort(key=lambda e:e[0])
  for f,tag,q in tested[:1]:
   for cycle in range(6 if n==401 else 4):
    if time.monotonic()-t0>49:break
    ff,qq=repair(q,inc,9)
    print('CYCLE_FIXED',n,cycle,'start',f,'finish',ff,'time',time.monotonic()-t0,flush=True)
    if ff<f:f,q=ff,qq
    vv=alm(q,inc-.00015,outer_iters=10,inner_iters=168)
    fv,vv=inflate(vv)
    fv1,vv1=ipm(vv,max_iters=28,do_buckling=cycle%2==0)
    fv1,vv1=inflate(vv1)
    fn=min(f,fv,fv1)
    if fn==fv:f,q=fv,vv
    if fn==fv1:f,q=fv1,vv1
    print('CYCLE_OPT',n,cycle,'L',f,'dL',f-inc,'time',time.monotonic()-t0,flush=True)
    if f<inc-1e-9:
     cert(n,by_n[n],q)
     print('WIN_AT',n,cycle,tag,flush=True)
     break
    if cycle>1 and ff>=f-1e-6 and abs(fv-f)<1e-8:break

if __name__=='__main__':
 mode=sys.argv[1] if len(sys.argv)>1 else 'base'
 {'base':base,'repair':one_pass,'cycle':cycles}[mode]()
