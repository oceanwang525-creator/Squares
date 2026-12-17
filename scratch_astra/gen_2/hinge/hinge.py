import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']

# G2. Free-angle hinge / lane defect seeder; CENTRED positions [B,n,3].
from pathlib import Path
import json, hashlib, time, argparse
import numpy as np
from scipy.spatial import cKDTree
from math import pi
HERE=Path(__file__).resolve().parent

def dd(p,mask):
 return cKDTree(p[mask,:2]).query(p[:,:2])[0]

def mkzip(p,size=14):
 # From Gen1/P3: retain only the geometry of the joint, not its fixed-angle LP.
 a=p[:,2]
 c=np.select([a>.15,a<-.15],[1,-1],0)
 assert np.any(c==1) and np.any(c==-1) and np.count_nonzero(c==0)>=size
 ds=[dd(p,c==i) for i in [1,-1]]
 rank=np.maximum(*ds)+.40*np.abs(ds[0]-ds[1])
 order=np.where(c==0)[0]
 Q=order[np.argsort(rank[order])[:size]]
 tgt=p[Q,:2]
 sel=np.isin(np.arange(len(p)),Q)
 dist=dd(p,sel)
 mask=dist<3.05
 _,_,vt=np.linalg.svd(tgt-tgt.mean(axis=0),full_matrices=False)
 tangent=vt[0];normal=tangent[::-1]*[-1,1]
 xy=p[:,:2]
 h=(xy-tgt.mean(0))@normal
 if h[c==1].mean()<h[c==-1].mean():normal*=-1
 near=np.exp(-.8*np.maximum(dist-1,0))
 s=(xy-tgt.mean(0))@tangent
 bend=np.clip(s/(np.std(s[Q])+1e-6),-1.,1.)
 return c,tangent,normal,ds,sel,mask,near,bend

def center(p):
 p=p.copy()
 p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
 r=.5*(np.cos(p[:,2])+np.abs(np.sin(p[:,2])))
 lo=np.min(p[:,:2]-r[:,None],0);hi=np.max(p[:,:2]+r[:,None],0)
 L=max(hi-lo)
 p[:,:2]-=.5*(hi+lo)
 return p,L

def prepared(p,h):
 c,t,m,ds,S,M,w,b=mkzip(p,h)
 slots=np.flatnonzero(S); slots=slots[np.argsort(p[slots,:2]@t)]
 order=np.zeros(len(p),dtype=int); order[slots]=np.arange(h)
 theta=np.array([np.median(p[c==sg,2]) for sg in [-1,1]])
 signs=np.sign(ds[1]-ds[0]); signs[signs==0]=1
 # Choose a crystal axis per grain, closest to the hinge tangent, then orient consistently.
 U=np.zeros((len(p),2))
 lanes=[]
 for sg,a in zip([-1,1],theta):
  G=(c==sg)
  u=np.array([np.cos(a),np.sin(a)]); v=u[::-1]*[-1.,1.]
  if abs(t@u)<abs(t@v): u=v
  u*=1 if t@u>=0 else -1; U[G]=u
  v=u[::-1]*[-1.,1.]
  g=np.flatnonzero(G); seed=g[np.argmin(dd(p,S)[g])]
  # Aligned lane through nearest tilted block. Avoid disconnected co-linear segments.
  ids=g[np.abs((p[g,:2]-p[seed,:2])@v)<.29]
  ids=ids[np.argsort(p[ids,:2]@u)]
  split=np.where(np.diff(p[ids,:2]@u)>1.55)[0]+1
  run=next(r for r in np.split(ids,split) if seed in r)
  lanes.append((sg,u,run,seed))
 return c,t,m,S,M,w,b,order,theta,signs,U,lanes

def rawseed(p,meta,mode,sgn,lev):
 c,t,m,S,M,w,b,ordr,theta,d,U,lanes=meta
 bysg=lambda s:np.where(s>0,theta[1],theta[0])
 alt=np.where((ordr+lev)%2==0,1,-1)*sgn
 delta=(.012,.027,.052,.091)[lev]*sgn
 mix=(.3,.55,.81,1.0)[lev]
 q=p.copy()
 # Opposite tangent shifts of the two domains, with compliant shoulders.
 q[:,:2]+=delta*(w[:,None]*(c[:,None]*U+S[:,None]*d[:,None]*t))
 q[:,:2]+=.22*delta*(w*(c-d*S))[:,None]*m
 q[:,2]+=.09*delta*(c-d*S)*w
 move=S.copy()
 if mode==0: # hinge embraces nearest or opposite sign
  aim=bysg(d*sgn)
 elif mode==1: # anti-ferromagnetic AA hinge teeth
  aim=bysg(alt)
 elif mode==2: # contiguous tilted wedge and a flattened domain tip
  aim=bysg(sgn*np.where(b>=0,1,-1))
  for sg,u,run,seed in lanes:
   q[seed,2]*=1-mix;move[seed]=True
 elif mode==3: # travelling phase front through AA bridge
  aim=bysg(np.full(len(p),sgn))
  select=np.abs(b-sgn*(.6-.35*lev))<.52
  aim=np.where(select,aim,0.)
  if not np.any(select&S):aim[S]=bysg(sgn)
 elif mode==4: # dislocation climb at the end of each lane
  aim=np.zeros(len(p))
  for sg,u,run,seed in lanes:
   q[run,:2]+=1.35*delta*sg*u
   tip=run[0 if sg*sgn>0 else -1]
   q[tip,2]*=1-mix;move[[tip,seed]]=True
   z=np.flatnonzero(S)
   slot=z[np.argmin(np.linalg.norm(p[z,:2]-p[seed,:2],axis=1))]
   aim[slot]=bysg(sg)
 elif mode==5: # transition through intermediate angles
  aim=.5*(bysg(d*sgn)+np.where((ordr+lev)%3==0,0.,bysg(-d*sgn)))
  q[:,:2]+=.45*delta*(S*alt)[:,None]*m
 elif mode==6: # tri-state, lane shoulders follow the glide
  aim=np.where((ordr+lev)%3==0,0.,bysg(alt))
  for sg,u,run,seed in lanes:
   q[run,:2]+=.7*delta*sg*u
   q[seed,2]=(1-mix)*p[seed,2]+mix*bysg(-sg)
   move[seed]=True
 else: # low displacement localized joint unclamping
  aim=bysg(d*sgn)
  z=np.flatnonzero(S)
  z=z[np.argsort(dd(p,c!=0)[z])]
  move[:]=False;move[z[:2+2*lev]]=True
  aim[~move]=0.
  q[:,:2]-=.68*delta*(w*b)[:,None]*t
 q[S,2]=(1-mix)*p[S,2]+mix*aim[S]
 # Q (or a small dilation) gets higher probability during SA; never strict/frozen.
 if lev==3:move|=M&(w>.74)
 return q,move

def sat(q,L,ij,update=False,mob=None):
 # Signed exact four-axis SAT, including its angular derivatives. Rechoose active axes
 # after each Jacobi pass: nonlinear preconditioning only, no separation-axis LP or MILP.
 i,j=ij
 a=q[:,2]; x=q[:,:2]; ca=np.cos(a);sa=np.sin(a)
 dif=x[j]-x[i];dx=dif[:,0];dy=dif[:,1]
 pp=np.stack([dx*ca[i]+dy*sa[i],dy*ca[i]-dx*sa[i],dx*ca[j]+dy*sa[j],dy*ca[j]-dx*sa[j]],axis=1)
 k=np.argmax(np.abs(pp),axis=1)
 proj=pp[np.arange(len(k)),k];da=a[j]-a[i]
 cd=np.cos(da);sd=np.sin(da)
 pen=.5*(1+np.abs(cd)+np.abs(sd))-np.abs(proj)
 wall=np.abs(x)+.5*(ca+np.abs(sa))[:,None]-.5*L
 if not update:
  return np.array([max(0,pen.max(),wall.max()),np.square(np.maximum(pen,0)).sum()+np.square(np.maximum(wall,0)).sum()])
 ix=np.flatnonzero(pen>1e-7)
 I=i[ix];J=j[ix];K=k[ix];owner=np.where(K<2,I,J)
 vv=(K%2)!=0;sg=np.sign(proj[ix])
 u=sg[:,None]*np.c_[np.where(vv,-sa[owner],ca[owner]),np.where(vv,ca[owner],sa[owner])]
 e=pen[ix]
 dp=.5*(np.sign(sd[ix])*cd[ix]-np.sign(cd[ix])*sd[ix])
 rot=np.einsum("ij,ij->i",dif[ix],u[:,::-1]*[-1.,1.])
 z=np.zeros_like(q)
 np.add.at(z,I,np.c_[-e[:,None]*u,e*dp])
 np.add.at(z,J,np.c_[ e[:,None]*u,-e*dp])
 np.add.at(z[:,2],owner,e*rot)
 pw=np.maximum(wall,0)
 z[:,:2]-=np.sign(x)*pw
 z[:,2]-=.5*(ca*np.sign(sa)-sa)*pw.sum(axis=1)
 q+=mob*z

def generate(p,L,passes=6):
 meta=[prepared(p,k) for k in [12,20,28]]
 ij=cKDTree(p[:,:2]).query_pairs(2.12,output_type='ndarray').T
 seeds=[];masks=[];tags=[];diag=[];kern=[]
 # Interleave low/high amplitudes and complementary signs even when subsampling.
 for b in range(192):
  h=(b//8+b%8)%3;mode=b%8;lev=(3*(b//24)+b//8%3+mode)%4;sgn=1 if ((b//96+mode+b//8%3)%2) else -1
  q,move=rawseed(p,meta[h],mode,sgn,lev)
  w=meta[h][5]
  mob=(.105+.033*w+.04*move)[:,None]*np.array([1.,1.,.52])
  before=sat(q,L,ij)
  for _ in range(passes):sat(q,L,ij,True,mob)
  xymax=np.max(np.linalg.norm(q[:,:2]-p[:,:2],axis=1))
  ij2=ij if xymax<.35 else cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
  after=sat(q,L,ij2)
  diag.append([*before,*after,xymax,np.max(np.abs(q[:,2]-p[:,2])),np.count_nonzero(np.abs(q[:,2]-p[:,2])>.05)])
  seeds.append(q); masks.append(move);tags.append([mode,[12,20,28][h],sgn,lev]);kern.append(meta[h][3])
 assert len(set(map(tuple,tags)))==192
 names=['capture','alternate','wedge','wave','climb','mid','tristate','local']
 tags_text=[f'hinge_{names[m]}_h{sz}_s{s:+d}_l{l}' for m,sz,s,l in tags]
 return dict(q=np.array(seeds),mask=np.array(masks,np.uint8),inc=p,L=float(L),tags=np.asarray(tags_text),params=np.asarray(tags),metrics=np.asarray(diag),Q=np.array(kern,np.uint8))

def write(n,df,path):
 t0=time.monotonic()
 p,L=center(df[df.n==n][['x','y','angle']].to_numpy().copy())
 d=generate(p,L)
 A=d['q']; E=d['metrics']
 assert A.shape==(192,n,3) and np.isfinite(A).all()
 assert np.max(E[:,2])<.35 and np.count_nonzero(E[:,3]<E[:,1])>=180
 assert len(np.unique(A.reshape(192,-1),axis=0))==192
 out=HERE/f'hinge_{n}.npz'
 tmp=out.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**d,source=path.name)
 os.replace(tmp,out)
 # Matched angle-only ablation: same x,y, same stochastic SA mask, same chain order.
 # Control angles reset to incumbent at the start only, not constrained during SA or relaxation.
 ctrl=HERE/f'control_{n}.npz'
 control=A.copy();control[:,:,2]=p[None,:,2]
 tmp=ctrl.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,q=control,inc=p,L=L,mask=d['mask'],tags=np.array([s.replace('hinge_','control_') for s in d['tags']]),params=d['params'],Q=d['Q'],source=path.name)
 os.replace(tmp,ctrl)
 print(n,L,'median metrics premax/E postmax/E maxshift anglerad #rot>0.05',np.median(E,axis=0).round(6),'worst',E.max(0).round(6),'pass',int((E[:,3]<E[:,1]).sum()),'seconds',round(time.monotonic()-t0,2))
 return out

if __name__=='__main__':
 import pandas as pd
 from decimal import Decimal
 parser=argparse.ArgumentParser()
 parser.add_argument('ns',type=int,nargs='*',default=[449,602,341,499,853])
 args=parser.parse_args()
 pairs=[p for p in Path(ROOT).glob('optimized-*.csv') if p.with_suffix('.json').is_file()]
 path=min(pairs,key=lambda p:max(map(Decimal,json.loads(p.with_suffix('.json').read_text())['scores'])))
 assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads(path.with_suffix('.json').read_text())['sha256']
 print(path)
 df=pd.read_csv(path)
 for n in args.ns:write(n,df,path)

