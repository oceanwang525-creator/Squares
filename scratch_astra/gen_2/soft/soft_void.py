import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
from scipy.spatial import cKDTree,Voronoi
import numpy as np, json, math, time
HERE=Path(__file__).resolve().parent
priority={804:861,303:339,401:530,785:842}
def radius(a):return .5*(abs(np.cos(a))+abs(np.sin(a)))
def bbox(p):
 h=radius(p[:,2])[:,None];return (p[:,:2]-h).min(0),(p[:,:2]+h).max(0)
def wrap(a):return (a+np.pi/4)%(np.pi/2)-np.pi/4
def center(p):
 p=p.copy();a,b=bbox(p);p[:,:2]-=(a+b)*.5;p[:,2]=wrap(p[:,2]);return p
def length(p):a,b=bbox(p);return float((b-a).max())
def sat(a,b):
 x,y=np.moveaxis(a[...,:2]-b[...,:2],-1,0)
 c,s=np.cos(a[...,2]),np.sin(a[...,2]);u,v=np.cos(b[...,2]),np.sin(b[...,2])
 return .5+radius(a[...,2]-b[...,2])-np.maximum.reduce([abs(c*x+s*y),abs(c*y-s*x),abs(u*x+v*y),abs(u*y-v*x)])
def metrics(p,L):
 i,j=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray').T
 ov=np.maximum(0,np.r_[sat(p[i],p[j]),(abs(p[:,:2])+radius(p[:,2])[:,None]-L*.5).ravel()])
 return np.array([ov.max(initial=0),np.dot(ov,ov),np.sum(ov>1e-7)],float)
def snapshot():
 f=min(Path(ROOT).glob('optimized-*.csv'),key=lambda f:float(f.stem[10:]))
 x=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))
 return f.name,[None]+[center(x[n*(n-1)//2:n*(n+1)//2]) for n in range(1,1001)]
def anchored(p,L,n):
 """Return rigid donor subsets and geometrically adjacent external neighbors, without moving any relative interior positions."""
 a,b=bbox(p);h=radius(p[:,2])[:,None]
 for k in range(4):
  o=np.where([(k>>d)&1 for d in range(2)],b-L,a)
  v=p.copy();v[:,:2]-=o+L*.5
  pen=(abs(v[:,:2])+h-L*.5).max(1)
  ix=np.argsort(pen);w=int((pen<=1e-11).sum())
  yield k,v[ix[:min(w,n)]],v[ix[min(w,n):n]],v[ix[:n]],float(pen[ix[n-1]])
def sites(q,ext,L,theta):
 """Reoptimize multiple distinct hole centers with exact SAT score for five insertion angles. No incumbent rotations locked in later solves."""
 tree=cKDTree(q[:,:2]);vor=Voronoi(q[:,:2]).vertices
 vor=vor[(abs(vor)<=L/2-.25).all(1)]
 # Include every boundary gap with quarter-edge discretization, then refine with pattern search.
 a=np.arange(-L*.5+.49,L*.5-.43,.22)
 e=np.column_stack((a,np.full_like(a,L*.5-.50)))
 pts=np.vstack([ext[:,:2],vor,e,e[:,::-1],-e,-e[:,::-1]])
 pt,idx=tree.query(pts,k=1)
 pts=pts[pt>.759]
 out=[]
 for th in (0,theta,-theta,theta/2,-theta/2):
  r=radius(th);border=L/2-r
  def evalp(x):
   v=np.column_stack([x,np.full(len(x),th)])
   ids=tree.query(x,k=min(12,len(q)))[1]
   g=np.maximum(0,sat(v[:,None,:],q[ids]))
   return g.max(axis=1)*.60+np.sqrt((g*g).sum(1))*.4
  xy=np.clip(pts,-border,border);g=evalp(xy)
  xx=[]
  for j in np.argsort(g):
   if not xx or ((np.asarray(xx)-xy[j])**2).sum(1).min()>.45:
    xx.append(xy[j])
    if len(xx)>=7:break
  pos=np.array(xx)
  for step in (.083,.0415,.02075,.010375,.0051875,.00259375):
   options=np.clip(pos[:,None,:]+step*np.array([[x,y] for x in (0,1,-1) for y in (0,1,-1)]),-border,border)
   score=evalp(options.reshape(-1,2)).reshape(len(pos),-1)
   pos=options[np.arange(len(pos)),score.argmin(axis=1)]
  best=evalp(pos)
  out.append(np.column_stack([pos,np.full(len(pos),th),best]))
 return out
def bundles(q,ext,L,theta):
 banks=sites(q,ext,L,theta);allp=np.vstack(banks)
 for j,bank in enumerate(banks):
  for rank in range(3):
   cur=[bank[np.argsort(bank[:,3])[rank]]]
   z=bank if rank==0 else allp
   for _ in range(len(ext)-1):
    pen=np.maximum(0,sat(z[:,None,:3],np.array(cur)[None,:,:3])).max(1)
    cur.append(z[np.argmin(z[:,3]+pen*2)])
   yield f'voidA{j}_r{rank}',np.vstack((q,np.array(cur)[:,:3]))
def open_lane(p,sites,L,phi,amount):
 """Use smooth directional strain to spread a local defect over both sides of the parent lane, all rotations free."""
 z=p.copy()
 for site in sites:
  x=site[:2];delta=p[:,:2]-x
  u=np.array([math.cos(phi),math.sin(phi)]);v=np.array([-u[1],u[0]])
  if abs(x@u)<abs(x@v):u,v=v,-u
  if x@u<0:u=-u
  along=delta@u;across=delta@v
  taper=np.exp(-(across/1.50)**2-(along/5)**2)
  slide=-np.minimum(np.maximum(0,abs(x)+radius(site[2])-L*.5).max(),.42)*.58
  z[:,:2]+=(slide*taper)[:,None]*u+(np.tanh(across*1.65)*amount*taper)[:,None]*v
  z[:,2]+=taper*amount*.20*np.tanh(across*2.)
 return z
def soft(q,n,L):
 theta=float(np.median(abs(q[abs(q[:,2])>.10,2]))) if np.any(abs(q[:,2])>.10) else math.atan(.5)
 crops=sorted(anchored(q,L,n),key=lambda x:(-len(x[1]),x[-1]))
 out=[]
 for k,base,ext,full,pen in crops:
  d=n-len(base)
  if d<=2 and d>0 and len(base)>=n-2 and len(out)<36:
   for tag,z in bundles(base,ext,L,theta):
    out.append((f'c{k}_{tag}',z))
  if pen>.365:continue
  out.append((f'c{k}_overhang{d}',full))
  for a in (.08,-.09,.16):
   v=open_lane(full,ext,L,np.sign(ext[0,2])*theta if d else theta,a)
   out.append((f'c{k}_elastic{a}',v))
 return out
def export(n,d,snap,pop):
 t0=time.monotonic();inc=length(pop[n]);L=28.8100608 if n==804 else inc-.002
 seq=soft(pop[d],n,L)
 vals=np.array([metrics(z,L) for t,z in seq]);ix=np.argsort(vals[:,0]*.50+np.sqrt(vals[:,1])*.50)
 tags=np.array([seq[i][0] for i in ix]);Q=np.stack([seq[i][1] for i in ix])
 assert Q.shape==(len(seq),n,3) and np.isfinite(Q).all()
 file=HERE/f'soft_{n}.npz'
 np.savez(file,q=Q,L=L,tags=tags,inc=inc,donor=d,mask=np.ones(Q.shape[:2],np.int32),metrics=vals[ix],snapshot=snap)
 print(file.name,Q.shape,'target',L,'inc',inc,'best',tags[0],vals[ix[0]],'best_void',next(((t,v.tolist())for t,v in zip(tags,vals[ix]) if 'void' in t),None),'sec',time.monotonic()-t0)
if __name__=='__main__':
 snap,pop=snapshot()
 for n in priority:export(n,priority[n],snap,pop)

