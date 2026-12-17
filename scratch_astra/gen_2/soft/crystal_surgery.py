import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']

from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE))
from soft_void import *
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from collections import defaultdict
def domains(p):
 # Gen1 Xray grain partition, pitch axis = stronger of the two reciprocal lattice peaks
 i,j=cKDTree(p[:,:2]).query_pairs(1.44,output_type='ndarray').T
 good=abs(wrap(p[i,2]-p[j,2]))<.06
 ii,jj=i[good],j[good]
 k,l=connected_components(coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(len(p),len(p))),directed=False)
 out=[]
 for g in np.argsort(np.bincount(l))[::-1]:
  ids=np.flatnonzero(l==g)
  if len(ids)<8:continue
  w=p[ids];theta=np.angle(np.mean(np.exp(4j*w[:,2])))/4
  if abs(theta)<.075:continue
  a,b=math.cos(theta),math.sin(theta)
  uv=np.array([[a,b],[-b,a]])
  order=np.mean(np.exp(2j*np.pi*w[:,:2]@uv.T),axis=0)
  ax=int(np.argmax(abs(order)));u=uv[ax];phase=np.angle(order[ax])/(2*np.pi)
  lanes=np.rint(w[:,:2]@u-phase).astype(int)
  out.append((ids,ax,theta,u,lanes,float(abs(order[ax]))))
 return out
def profile(p,axis,width):
 """Delete width lattice periods. No x/y cut through an oblique grain. Opposite shoulders move half each.
 tilt mode 0: along u with compensating v shear to meet endpoint caps;
 tilt mode 1: same, but ease the residual longitudinal phase away from the cut;
 tilt mode 2: exact unit displacement along u, then angular/elastic repair.
 """
 grains=domains(p);aa=np.ones(len(p),bool)
 for ids,*_ in grains:aa[ids]=False
 outside=length(p);w=.5*width
 span=np.array([outside,outside]);span[axis]-=width
 e=np.eye(2)[axis]
 # Include all available wall phases plus dither near orthogonal transition coordinates.
 centers=np.unique(np.round(p[aa,axis],1))
 centers=np.unique(np.r_[centers,centers+.34,centers-.34])
 centers=centers[(centers>=-outside*.5+w-.05)&(centers<=outside*.5-w+.05)]
 seen=set();out=defaultdict(list)
 for s in centers:
  scales=[]
  for ids,k,theta,u,lanes,order in grains:
   low,high=p[ids,axis].min(),p[ids,axis].max()
   if s+w<low-.15 or s-w>high+.15: continue
   if k!=axis:break
   scales.append((ids,u,lanes))
  else:
   if len(scales)>1:continue
   rm=(abs(p[:,axis]-s)<w)
   shift=-np.where(p[:,axis]>s,w,-w)[:,None]*e
   if not scales:candidates=[(rm,shift,'aa',())]
   else:
    ids,u,lanes=scales[0]
    lane_ids=np.unique(lanes)
    centers0=np.array([p[ids[lanes==il],axis].mean() for il in lane_ids])
    cuts=np.array([(centers0[k]+centers0[k+width-1])*.5 for k in range(len(lane_ids)+1-width)])
    candidates=[]
    for ix in np.flatnonzero(abs(cuts-s)<1.27):
     pivot=lane_ids[ix]+(width-1)*.5
     r=rm.copy();r[ids]=abs(lanes-pivot)<w
     tangent=e-u*u[axis]
     t=np.where(lanes>pivot,-w,w)[:,None]
     for mode in range(3):
      dz=shift.copy()
      if mode==0:dz[ids]=t*(u+tangent)
      if mode==1:
       # A one-period crystal cut followed by strain relaxation on each intact shoulder.
       residual=(1.-u[axis])*np.clip((abs(lanes-pivot)-w+.5)/2.5,0.,1.)
       dz[ids]=t*(u+tangent-residual[:,None]*u)
      if mode==2:dz[ids]=t*u
      candidates.append((r,dz,f'k{pivot:g}m{mode}',(int(ix),int(mode))))
   for r,dz,tag,code in candidates:
    key=(r.tobytes(),code,(dz[~r,axis]>.0).tobytes())
    if key in seen:continue
    seen.add(key)
    z=p[~r].copy();z[:,:2]+=dz[~r]
    met=metrics(z,span)
    nrm=int(r.sum())
    err=float(met[0]+.46*math.sqrt(met[1]))
    out[nrm].append((err,met[0],r,dz,f'{axis}@{s:.2f}_{tag}'))
 for a in out.values():a.sort(key=lambda x:x[0])
 return out
def paired(p,n,L,limit=32):
 w=round(length(p)-L);x=profile(p,0,w);y=profile(p,1,w)
 print('profiles',n,w,{k:[len(v),round(v[0][0],4)] for k,v in x.items()},{k:[len(v),round(v[0][0],4)] for k,v in y.items()})
 offers=[];unique=set();delta=len(p)-n
 for k,fx in x.items():
  for j,fy in y.items():
   if not 0<=k+j-delta<=w*w+2*w:continue
   for ax in (fx[:8]+[v for v in fx if not v[-1].endswith("_aa")][:8]):
    for ay in (fy[:8]+[v for v in fy if not v[-1].endswith("_aa")][:8]):
     gone=ax[2]|ay[2]
     if gone.sum()!=delta:continue
     if ax[-1].endswith('_aa') and ay[-1].endswith('_aa'):continue
     q=p[~gone].copy();q[:,:2]+=ax[3][~gone]+ay[3][~gone]
     bins=q[:,:2].round(4).tobytes()
     if bins in unique:continue
     unique.add(bins)
     met=metrics(q,L)
     if met[0]>.99999:continue
     loss=float(met[0]+.5*math.sqrt(met[1]))
     offers.append((loss,ax[-1]+'_'+ay[-1],q,met))
 offers.sort(key=lambda t:t[0])
 print('pairs',n,len(offers),[(t[1],np.round(t[3],5).tolist()) for t in offers[:3]])
 selected=[];count=defaultdict(int)
 for item in offers:
  # Limit geometrically equivalent orthogonal row choices.
  key=(round(item[3][0],4),round(item[3][1],5))
  if count[key]>=2:continue
  count[key]+=1;selected.append(item)
  if len(selected)==min(9,limit):break
 # Full nonlinear exact SAT at fixed target, including every angle and center.
 from scipy.optimize import minimize
 from long_ipm import _joint_obj_grad
 result=[]
 def energy(x):
  e,g=_joint_obj_grad(np.r_[x,L],1.0)
  return e-L,g[:-1]
 for _,tag,q,m0 in selected:
  out=minimize(energy,q.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':48,'maxcor':7,'ftol':1e-13})
  z=out.x.reshape(-1,3)
  m=metrics(z,L)
  if m[0]<.35:result.append((m[0]+.5*np.sqrt(m[1]),tag+'_annealed',z,m))
 result.sort(key=lambda e:e[0])
 return result
def export_crystal(n,d,snap,pop):
 t=time.monotonic()
 inc=length(pop[n]);L=28.8100608 if n==804 else inc-.002
 offers=paired(pop[d],n,L)
 if not offers: return
 tags=np.array([t[1] for t in offers]);Q=np.stack([t[2] for t in offers])
 assert Q.shape==(len(offers),n,3) and np.isfinite(Q).all()
 file=HERE/f'crystal_{n}.npz'
 np.savez(file,q=Q,L=L,tags=tags,inc=inc,donor=d,mask=np.ones(Q.shape[:2],np.int32),metrics=np.array([t[3] for t in offers]),snapshot=snap)
 print(file.name,Q.shape,'target',L,'inc',inc,'best',tags[0],offers[0][3],'sec',time.monotonic()-t)
if __name__=='__main__':
 snap,pop=snapshot()
 for n in priority:export_crystal(n,priority[n],snap,pop)

