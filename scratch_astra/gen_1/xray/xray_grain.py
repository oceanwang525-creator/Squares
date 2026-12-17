import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
from pathlib import Path
import numpy as np, json, math, csv, time
from scipy.spatial import cKDTree, Delaunay
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linprog
root=Path(ROOT); dat=root/'.public-merge-inputs'
def wrap(t):return (t+np.pi/4)%(np.pi/2)-np.pi/4
def radi(p):return .5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))
def side(p):
 r=radi(p)
 return float(np.max((p[:,:2]+r[:,None]).max(0)-(p[:,:2]-r[:,None]).min(0)))
def recenter(p):
 r=radi(p);p=p.copy();p[:,:2]-=.5*((p[:,:2]-r[:,None]).min(0)+(p[:,:2]+r[:,None]).max(0))
 return p
def boxcase(p):
 i,j=cKDTree(p[:,:2]).query_pairs(1.48,output_type='ndarray').T
 d=p[j,:2]-p[i,:2];a=p[i,2];b=p[j,2]
 c,s=np.cos(np.column_stack((a,a+np.pi/2,b,b+np.pi/2))),np.sin(np.column_stack((a,a+np.pi/2,b,b+np.pi/2)))
 u0=d[:,0,None]*c+d[:,1,None]*s
 u=abs(u0)
 r=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
 g=u.max(1)-r
 return i,j,np.linalg.norm(d,axis=1),np.abs(wrap(a-b)),g,u,u0,c,s,r
def parts(p,ij):
 i,j,d,dt,*_=ij
 keep=(dt<=.060)&(d<1.44)
 n,C=connected_components(coo_matrix((np.ones(keep.sum()),(i[keep],j[keep])),shape=(len(p),len(p))).tocsr(),directed=False)
 sizes=np.bincount(C); order=np.argsort(sizes)[::-1]
 ang=np.angle(np.bincount(C,weights=np.cos(4*p[:,2]))+1j*np.bincount(C,weights=np.sin(4*p[:,2])))/4
 return C,sizes,order,ang
def load_inc():
 f=min(root.glob('optimized-*.csv'),key=lambda f:float(f.stem[10:]))
 # faster full CSV reader
 x=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))
 return f.name,[x[n*(n-1)//2:n*(n+1)//2] for n in range(1,1001)]
def read_candidates(ns):
 result={}
 files=sorted(list(dat.glob('eligible-cycle-*.csv'))+[root/'merged-22.15798556090.csv'])
 for f in files:
  groups={}
  with f.open(encoding='utf-8-sig',errors='replace') as fp:
   reader=csv.reader(fp); next(reader,None)
   for vals in reader:
    if len(vals)!=6:continue
    try:n=int(vals[1])
    except ValueError:continue
    if n not in ns:continue
    try: groups.setdefault(n,[]).append(tuple(map(float,vals[3:6])))
    except ValueError:continue
  for n,p in groups.items():
   if len(p)!=n:continue
   p=np.array(p)
   if not np.isfinite(p).all():continue
   L=side(p)
   if n in result and L>=result[n][0]-1e-12:continue
   if boxcase(p)[4].min(initial=0)<-5e-9:continue
   result[n]=(L,f.name,p)
 return result
inc,ps=load_inc()
L=np.array(list(map(side,ps)))
ref=json.loads((dat/'leader_ref.json').read_text())
leader=np.array([ref[str(i)] for i in range(1,1001)],dtype=float)
delta=(L-leader)/np.sqrt(np.arange(1,1001))
top=np.argsort(delta)[-30:][::-1]+1
print('snapshot',inc,'top',top.tolist(),'laggers',(delta>1e-8).sum(),'ahead',(delta<-1e-8).sum(),flush=True)

def dist_field(p,points,tree=None):
 if tree is None:tree=cKDTree(p[:,:2])
 _,j=tree.query(points,k=min(len(p),8))
 if j.ndim==1:j=j[:,None]
 d=points[:,None,:]-p[j,:2]
 c=np.cos(p[j,2]);s=np.sin(p[j,2])
 dx=abs(c*d[:,:,0]+s*d[:,:,1])-.5;dy=abs(c*d[:,:,1]-s*d[:,:,0])-.5
 dist=np.hypot(np.maximum(0,dx),np.maximum(0,dy))+np.minimum(0,np.maximum(dx,dy))
 return dist.min(1),j[np.arange(len(j)),dist.argmin(1)]
def circ_center(p,ij):
 b=p[ij[:,0],:2];v=p[ij[:,1],:2]-b;w=p[ij[:,2],:2]-b
 u=(v*v).sum(1)*.5;t=(w*w).sum(1)*.5
 det=v[:,0]*w[:,1]-v[:,1]*w[:,0]
 sel=abs(det)>1e-10
 out=np.column_stack((u*w[:,1]-t*v[:,1],v[:,0]*t-w[:,0]*u))[sel]/det[sel,None]+b[sel]
 return out,ij[sel]
def shadows(p,ij,L):
 i,j,d,dt,g,_,u0,c,s,r=ij
 k=(g<.045)&(d<1.48)
 i=i[k];j=j[k];g=g[k];dt=dt[k];n=len(p)
 v=u0[k];k1=np.argmax(abs(v),axis=1);row=np.arange(len(i))
 normal=np.column_stack((c[k][row,k1],s[k][row,k1]))*np.sign(v[row,k1,None])
 columns=np.column_stack((2*i,2*i+1,2*j,2*j+1)).ravel().tolist()
 values=np.column_stack((normal,-normal)).ravel().tolist()
 rows=np.repeat(row,4).tolist();rhs=g.tolist();n_edge=len(i)
 r0=radi(p)
 for dim in (0,1):
  for sign in (-1,1):
   gap=L/2-r0-sign*p[:,dim];ids=np.flatnonzero(gap<.05)
   cols=np.column_stack((2*ids+dim,np.full(len(ids),2*n)))
   columns+=cols.ravel().tolist()
   values+=np.tile([sign,-.5],len(ids)).tolist()
   rows+=np.repeat(np.arange(len(ids))+len(rhs),2).tolist()
   rhs+=gap[ids].tolist()
 A=coo_matrix((values,(rows,columns)),shape=(len(rhs),2*n+1)).tocsr()
 obj=np.zeros(2*n+1);obj[-1]=1
 res=linprog(obj,A_ub=A,b_ub=rhs,bounds=[(-.012,.012)]*(2*n)+[(-.024,.024)],method='highs',options={'primal_feasibility_tolerance':1e-9,'threads':1})
 if not res.success:return {'lp_gain':None}
 la=-res.ineqlin.marginals[:n_edge]
 active=la>1e-8
 sr=(dt>.10)&active
 def concentration(x):
  if not len(x) or x.sum()==0:return 0.
  return float(np.sort(x)[-min(10,len(x)):].sum()/x.sum())
 return dict(lp_gain=-float(res.fun),lp_count=int(active.sum()),lp_seam=int(sr.sum()),lp_seam_mass=float(la[sr].sum()/max(la.sum(),1e-50)),lp_seam_top10=concentration(la[sr]))
def skyline(p,C,order,ang):
 # Close semi-periodic signal; sweep exact polygon intersections, not AABBs.
 best=[]
 for g in order:
  if abs(ang[g])<.09 or len(p[C==g])<8:continue
  q=p[C==g];a=p[C!=g]
  fr=np.ptp(q[:,:2],axis=0)
  if fr[0]>fr[1]:q=q[:,[1,0,2]].copy();q[:,2]*=-1;a=a[:,[1,0,2]].copy();a[:,2]*=-1
  rr=radi(q)
  ymin=np.min(q[:,1]-rr);ymax=np.max(q[:,1]+rr)
  yy=np.arange(ymin+.10,ymax-.10,.08)
  c=np.cos(q[:,2]);s=np.sin(q[:,2]);rc=np.column_stack((c,-s));rs=np.column_stack((s,c))
  corners=q[:,None,:2]+.5*np.stack((rc+rs,rc-rs,-rc-rs,-rc+rs),axis=1)
  other=np.roll(corners,-1,axis=1)
  xi=corners[:,:,0];yi=corners[:,:,1];xf=other[:,:,0];yf=other[:,:,1]
  dy=yf-yi
  v=(yy[:,None,None]-yi)/np.where(abs(dy)>1e-12,dy,1)
  x=xi+v*(xf-xi)
  valid=(v>=0)&(v<=1)&(abs(dy)>1e-12)
  minx=np.min(np.where(valid,x,np.inf),axis=(1,2));maxx=np.max(np.where(valid,x,-np.inf),axis=(1,2))
  ok=np.isfinite(minx)&np.isfinite(maxx)
  if ok.sum()<30:continue
  def err(u):
   u=u[ok]
   y=yy[ok];y=(y-y.mean())/np.ptp(y)
   res=u-np.polynomial.polynomial.polyval(y,np.polynomial.polynomial.polyfit(y,u,3))
   return float(np.quantile(res,.9)-np.quantile(res,.1))
  # area available to orthogonal centers inside enclosing grain AABB.
  ra=radi(a);wa=(a[:,1]>=ymin)&(a[:,1]<=ymax)
  inward1=a[:,0]+ra-np.min(q[:,0]-rr)
  inward2=np.max(q[:,0]+rr)-(a[:,0]-ra)
  inbb=wa&(inward1>.04)&(inward2>.04)&(abs(a[:,2])<.09)
  # only count squares at actual contact interface, not AA in diagonal AABB corners
  dd,t=cKDTree(q[:,:2]).query(a[:,:2],k=1)
  e0=dd<1.40
  best.append(dict(size=len(q),angle_deg=float(ang[g]*180/np.pi),walk_max=max(err(minx),err(maxx)),rect_intrusion_count=int((inbb&e0).sum()),mean_intrusion=float(np.mean(np.minimum(inward1,inward2)[inbb&e0])) if (inbb&e0).any() else 0.))
  if len(best)>=2:break
 return best
def inspect(p,name,detail=True):
 p=recenter(p)
 p[:,2]=wrap(p[:,2])
 L=side(p); a=np.abs(p[:,2])
 ij=boxcase(p)
 i,j,d,dt,g,*_=ij
 C,s,o,t=parts(p,ij)
 major=np.isin(C,o[(s[o]>=max(6,.018*len(p)))&(np.abs(t[o])>.10)])
 aa=a<=.09
 tight=(g<=1e-5)&(g>=-5e-9)
 unlike=(dt>.10)&tight
 aa_rot=(aa[i]^aa[j])&unlike
 opposing=(p[i,2]*p[j,2]<0)&(~aa[i])&(~aa[j])&unlike
 nbr=np.bincount(np.r_[i[unlike],j[unlike]],minlength=len(p))
 deg=np.bincount(np.r_[i[tight],j[tight]],minlength=len(p))
 seam_ids=nbr>0
 theta=np.max(abs(t[o[:min(4,len(o))]]),initial=0)
 dual_area=min(int((p[:,2]>.10).sum()),int((p[:,2]<-.10).sum()))
 diff_major=np.min(abs(wrap(p[:,2,None]-t[o[(s[o]>=max(6,.018*len(p)))&(np.abs(t[o])>.10)]])),axis=1,initial=1.)
 hinge=~aa&seam_ids&(diff_major>.045)
 x=dict(name=name,n=len(p),side=L,rho=len(p)/(L*L),aa=int(aa.sum()),dual_area=dual_area,theta_deg=float(theta*180/np.pi),tilt=int((~aa).sum()),grains=[(int(s[k]),float(t[k]*180/np.pi)) for k in o[:5]],seam=int(unlike.sum()),aa_rot=int(aa_rot.sum()),opp=int(opposing.sum()),hinge=int(hinge.sum()),active=int(tight.sum()),deg_min=float(np.mean(deg<=2)),gap=float(g.min(initial=0)))
 if detail:
  tree=cKDTree(p[:,:2])
  tr=Delaunay(p[:,:2]); z,tid=circ_center(p,tr.simplices)
  ok=(abs(z).max(axis=1)<L/2)&(abs(z).max(axis=1)>0)
  z=z[ok];tid=tid[ok]
  dc,owner=dist_field(p,z,tree);mixed=np.ptp(C[tid],axis=1)>0
  rr=np.minimum(dc,L/2-abs(z).max(axis=1))
  x['delaunay_cavity_peak']=float(rr.max(initial=0))
  x['delaunay_large_mixed']=int((mixed&(rr>=.10)).sum())
  x['delaunay_large_same']=int((~mixed&(rr>=.10)).sum())
  h=math.ceil(L/.13); axis=(np.arange(h)+.5)*L/h-L/2
  pts=np.stack(np.meshgrid(axis,axis),axis=-1).reshape(-1,2)
  dd,own=dist_field(p,pts,tree); diff=dd>.065
  labs,num=label(diff.reshape(h,h))
  area=np.bincount(labs.ravel())[1:]*(L/h)**2
  x['void_components']=int(num)
  x['void_large_area']=float(area.max(initial=0))
  x['void_seam_share']=float(np.mean(seam_ids[own][diff])) if diff.any() else 0.
  x['void_wall_share']=float(np.mean((L/2-abs(pts[diff]).max(1))<1.25)) if diff.any() else 0.
  for name0,mask in [('join',seam_ids[own]),('bulk',~seam_ids[own])]:
   x['void_area_'+name0]=float(np.sum(diff&mask)*(L/h)**2)
  x['sky']=skyline(p,C,o,t)
  x.update(shadows(p,ij,L))
 return x

def zipper(p):
 p=recenter(p);p[:,2]=wrap(p[:,2])
 ij=boxcase(p)
 i,j,d,dt,g=ij[:5]
 C,s,o,t=parts(p,ij)
 aa=abs(p[:,2])<.09
 aonly=aa[i]^aa[j]
 tight=g<=1e-5
 close=(g<=.025)&(d<1.42)
 ia,jt=np.where(aa[i],i,j),np.where(aa[i],j,i)
 def relay(mask):
  conn={}
  for a,b in zip(ia[mask&aonly],jt[mask&aonly]):
   if s[C[b]]>=6 and abs(t[C[b]])>.10:conn.setdefault(int(a),set()).add(int(C[b]))
  rr={a:gs for a,gs in conn.items() if len(gs)>1}
  same=[k for k,gs in rr.items() if np.ptp(np.sign(t[list(gs)]))==0]
  dual=[k for k,gs in rr.items() if np.ptp(np.sign(t[list(gs)]))>0]
  return rr,same,dual,conn
 rr,same,dual,conn=relay(tight)
 roll,near,nop,con2=relay(close)
 ro=2
 adj=coo_matrix((np.ones(np.sum(close&aa[i]&aa[j])),(i[close&aa[i]&aa[j]],j[close&aa[i]&aa[j]])),shape=(len(p),len(p))).tocsr()
 adj=adj+adj.T
 # AA two-edge path connecting two major tilted grains (counts AA pairs, not unique chains).
 A=adj.tocoo()
 bridge=[(int(x),int(y)) for x,y in zip(A.row,A.col) if x<y and x in con2 and y in con2 and len(con2[x]|con2[y])>1]
 # protect all AA >3 contact neighborhood. anchor families one tight link each.
 dd=np.bincount(np.r_[i[tight],j[tight]],minlength=len(p))
 tt=(~aa[i])&(~aa[j])&(t[C[i]]*t[C[j]]<0)&(dt>.1)&tight
 pure=np.unique(C[~aa]).size
 H=roll
 return dict(z_tight_same=len(same),z_tight_opp=len(dual),z_near_same=len(near),z_near_opp=len(nop),z2=len(bridge),direct_opposite=int(tt.sum()),loose_aa=float(np.mean(dd[aa]<=2)) if aa.any() else 0.,loose_tilt=float(np.mean(dd[~aa]<=2)) if (~aa).any() else 0.,relay_top=[p[v].tolist() for v in list(H)[:8]])

from collections import Counter
from warnings import filterwarnings
filterwarnings('ignore',message='Unrecognized options detected')
start=time.monotonic()
allg=[]
for n,p in enumerate(ps,1):allg.append(inspect(p,inc,False))
print('geometric census done',round(time.monotonic()-start,2),flush=True)
def regime(x):
 if x['tilt']<.026*x['n']:return 0
 if x['dual_area']>=.07*x['n'] and x['theta_deg']<43: return 2
 return 1
ns=list(map(int,top))
refs=read_candidates(set(ns))
def geom_match(ns):
 unused=set(np.where(delta<-1e-8)[0]+1);out={}
 ranked={n:sorted(unused,key=lambda k:(int(regime(allg[n-1])!=regime(allg[k-1])),2.0*abs(math.isqrt(n)-math.isqrt(k))+abs((n-math.isqrt(n)**2)-(k-math.isqrt(k)**2))/5.,abs(n-k),delta[k-1])) for n in ns}
 for n in ns:
  k=next(k for k in ranked[n] if k in unused)
  out[n]=int(k);unused.remove(k)
 return out
matchup=geom_match(ns)
res=[]
for n in ns:
 k=matchup[n]
 x,y=inspect(ps[n-1],inc),inspect(ps[k-1],inc)
 z0=refs.get(n)
 z=None if z0 is None or z0[0]>=L[n-1]-1e-8 else inspect(z0[2],z0[1])
 def fmt(z):
  if not z:return '-'
  return f'{z["n"]}:{z["tilt"]}/{z["aa"]},S{z["seam"]},D{z["opp"]},H{z["hinge"]},v{z["delaunay_large_mixed"]}/{z["delaunay_large_same"]},a{z["void_large_area"]:.2f},s{z["void_seam_share"]:.2f},l{z["lp_seam_mass"]:.3f},P{z["lp_seam"]},q{z["lp_gain"]:.2e},sky'+','.join(f'{o["rect_intrusion_count"]}:{o["walk_max"]:.2f}' for o in z['sky'])
 print(fmt(x),fmt(y),fmt(z),flush=True)
 res.append(dict(behind=x,lead_control=y,offline_better_same_n=z,official_ref=float(leader[n-1]),best_archived_same_n=None if z0 is None else z0[:2]))
champ=[x for x,gap in zip(allg,delta) if gap<-1e-8];lag=[x for x,gap in zip(allg,delta) if gap>1e-6];lead=[x for x,gap in zip(allg,delta) if gap<=1e-6]
print('elapsed',round(time.monotonic()-start,2),'regime counts',[(len(g),Counter(map(regime,g))) for g in (champ,lead,lag)],flush=True)
for key in ['tilt','hinge','seam','aa_rot','opp','deg_min','theta_deg']:
 print('counts',key,[float(np.median([x[key] for x in g])) for g in (champ,lag,[v['behind'] for v in res],[v['lead_control'] for v in res])])
for key in ['seam','opp','hinge','delaunay_large_mixed','delaunay_large_same','void_large_area','void_seam_share','void_wall_share','lp_seam_mass','lp_seam']:
 d=np.array([z['behind'][key]-z['lead_control'][key] for z in res])
 print('paired',key,float(np.median(d)),int((d>0).sum()),int((d<0).sum()))
for g in ('behind','lead_control'):
 print('sky summaries',g, np.median([v[g]['sky'][0]['walk_max'] for v in res if v[g]['sky']]),np.median([v[g]['sky'][0]['rect_intrusion_count'] for v in res if v[g]['sky']]))

print('direct',*[sum(v[g]['opp']>0 for v in res) for g in ('behind','lead_control')])
for eps in (1e-6,1e-5,1e-4,1e-3,.005,.025):
 bins=[]
 for g in ('behind','lead_control'):
  vals=[];aa_vals=[];t_vals=[]
  for v in res:
   p=ps[v[g]['n']-1];i,j,d,dt,gp=boxcase(p)[:5];q=gp<=eps
   deg=np.bincount(np.r_[i[q],j[q]],minlength=len(p));aa=abs(wrap(p[:,2]))<.09
   vals.append(float(np.mean(deg<=2)));aa_vals.append(float(np.mean(deg[aa]<=2)));t_vals.append(float(np.mean(deg[~aa]<=2)))
  bins.append([round(float(np.median(v)),5) for v in (vals,aa_vals,t_vals)])
 print('degree_sweep',eps,bins)
def phase_strat(p):
 p=recenter(p);p[:,2]=wrap(p[:,2])
 ij=boxcase(p);i,j,dc,dt,g=ij[:5];C,s,o,ang=parts(p,ij);aa=abs(p[:,2])<.09
 ia,jt=np.where(aa[i],i,j),np.where(aa[i],j,i)
 out=[]
 for z in o:
  if s[z]<8 or abs(ang[z])<.10:continue
  via_near=(aa[i]^aa[j])&(g<.05)&(C[jt]==z)
  if via_near.sum()<5:continue
  dxy=p[ia[via_near],:2]-p[jt[via_near],:2]
  ax=np.argmax(abs(dxy),axis=1)
  for dim in (0,1):
   for sgn in (-1,1):
    h=(ax==dim)&(sgn*dxy[:,dim]>0)
    group=np.unique(ia[via_near][h])
    if len(group)<5:continue
    phase=p[group,1-dim]
    od=phase.argsort();phase=phase[od]
    vr=p[group[od],dim]
    # compare projected row shift as cyclic distance and separate partitions when boundary turns sharply
    hop=np.diff(phase)
    r=abs((hop+.5)%1-.5)
    close=(np.diff(vr)<1.03)&(abs(np.diff(vr))<1.03)&(hop>.55)&(hop<1.50)
    if close.sum()<3:continue
    out.append((int(len(group)),float(np.median(r[close])),int(np.sum(r[close]>.05)),int(close.sum())))
 return out
for n in [804,499,303,401,341,602,449,853,636,530,491,810,730,842]:
 print('phase transitions',n,phase_strat(ps[n-1]))

for v in res:
 for g in ('behind','lead_control'):
  q=ps[v[g]['n']-1]
  v[g]['zipper']=zipper(q)
  v[g]['phase_steps']=phase_strat(q)
# local outputs only; never update live
if '--save' in sys.argv:
 out=root/'scratch_astra'/'gen_1'/'xray'
 for nm,val in [('top30_pairs.json',res),('census_1000.json',allg)]:
  with (out/nm).open('x',encoding='utf-8') as f:json.dump(val,f,ensure_ascii=False,indent=1)

