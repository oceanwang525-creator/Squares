import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import io,json,hashlib,time,itertools
from decimal import Decimal
import numpy as np
from scipy.spatial import cKDTree
from merge_contact_opt import contacts,extent
from score_union import judge,transport
from sqp_ipm_polish import _select_active_constraints,_eval_g_J_H,ipm_exact_hessian_polish
from long_ipm import _alm_prepolish
D=Path(__file__).resolve().parent
P=D.parent.parent/'gen_2/profile';sys.path.insert(0,str(P))
import tip_glide as old
s=old.s
def stress(p,L):
 n=len(p);z=np.r_[p.flatten(),0.,0.,L];C=_select_active_constraints(p,0.,0.,L,gap_cut=.008)
 g,J,_=_eval_g_J_H(z,n,C,0.,0.,False)
 # Estimate a separate distribution of compression force for x/y resistance:
 # fit J^T λ ≈ e_L and counterpenalize slack contacts/unrelated walls.
 K=J.tocsr().copy(); w=np.r_[np.ones(3*n),2.,2.,2.]
 J=K.multiply(w).tocsr(); JT=J.T.tocsr(); pen=.012+1200*np.maximum(g,0.)**2
 probe=np.full(len(g),1./np.sqrt(len(g)))
 b=JT@probe;nv=np.linalg.norm(J@b+pen*probe)
 for _ in range(15):
  b=JT@probe;c=J@b+pen*probe;nv=np.linalg.norm(c);probe=c/nv
 ids=np.r_[C[0],C[5]];js=np.r_[C[1],C[5]]
 mp=len(C[0]);u=np.zeros((len(g),2))
 a=p[C[0],2]+C[2]*np.pi/2;u[:mp]=np.c_[np.cos(a),np.sin(a)]
 u[mp:]=np.eye(2)[C[7]//2]
 weights=[]
 for side in range(2):
  b=np.zeros(J.shape[1]);b[-1]=2.
  rhs=J@b
  d=pen+np.r_[np.zeros(mp),5.*(C[7]//2!=side)]
  x=np.zeros(len(g));y=x.copy()
  for k in range(1400):
   nx=np.maximum(0.,y+(rhs-J@(JT@y)-d*y)/(nv+5.2))
   y=nx+(k/(k+3.0))*(nx-x);x=nx
  weights.append(x); print(len(p),'stress',side,'residual',np.linalg.norm(JT@x-b),'mass',np.round(np.sum(x[mp:].reshape(-1,1)*(C[7][:,None]==np.arange(4)),axis=0),4), 'eff',round(x.sum()**2/(x@x),2),flush=True)
 return C,g,np.array(weights),ids,js,u

def energy(p,L):
 _i,_j,_r,_n,G,_O=contacts(p);g=np.maximum(0.,-G.min(axis=1))
 R=s.radius(p[:,2])[:,None]
 w=np.maximum(0.,np.maximum(p[:,:2]+R-L,R-p[:,:2]))
 return np.r_[max(g.max(),w.max()),(g@g+(w*w).sum())]

def candidates(p,L,st):
 n=len(p); C,g,lam,ids,js,u=st
 P=s.grains(p); Cs=old.attach(p,P);print(n,len(Cs),'lanes',flush=True)
 ij=cKDTree(p[:,:2]).query_pairs(2.32,output_type='ndarray'); ii,jj=ij.T
 prec=list()
 dirs=[(0,.24), (0,.55), (0,.88),(0,1.),(1,.24),(1,.55),(1,1.),(2,.55),(2,1.)]
 for t,(dist,r,line,v,a,G) in enumerate(Cs):
  # endpoint degree through constraining normal, not just proximity or void radius
  for op,mix in dirs:
   sub=(np.r_[line,r] if op!=1 else line)
   msk=np.zeros(n,bool);msk[sub]=True
   affected=msk[ids]|msk[js]
   # Both pulling and pushing directions; target current-contact force release.
   R=(affected&(lam.max(0)>np.max(lam)*.022)).sum()
   if not R:continue
   hit=msk[ii]|msk[jj];i,j=ii[hit],jj[hit]
   q=p.copy()
   for delta in (-.11,-.065,-.034,-.015,.015,.034,.065,.11):
    q[sub]=p[sub]
    if op!=1:
     q[r,2]=(1-mix)*p[r,2]+mix*a
     q[r,:2]+=.35*mix*(p[line[0],:2]+v-p[r,:2])
    if op>0:q[line[0 if op==1 else -1],2]*=1-mix
    q[line,:2]+=delta*v
    z=np.r_[q.flatten(),0.,0.,L]
    gp=_eval_g_J_H(z,n,C,0.,0.,False,need_J=False)[0]
    W=s.boundary(q[sub],L)
    ov=s.pair_sat(q,i,j)
    eps=.1
    # Cap each credit and penalise all introduced violation. Force release separated by direction.
    credit=lam@(np.clip(gp-g,-.035,.025)*affected)
    released=lam@(np.clip(gp-g,0.,.025)*affected)
    err=float(ov@ov+W@W)
    cost=credit-.022*err
    if max(ov.max(initial=0.),W.max(initial=0.))>.30: continue
    prec.append(dict(sub=sub.copy(),q=q[sub].copy(),line=line.copy(),r=int(r),u=v,a=float(a),o=op,d=float(delta),mix=mix,site=p[line[0],:2].copy(),grain=G,raw=err,release=released,cost=cost,R=int(R),mask=msk.copy(),load=lam[:,affected].sum(1),tag=f'{t}_{op}_{mix}_{delta}'))
 if not prec:return []
 # Preserve independent terminals, choose broader surface to cover opposite supports.
 out=[]
 for axis in [0,1,2]:
  ranks=sorted(prec,key=lambda d:(d['cost'][axis] if axis<2 else np.sum(d['cost']),-d['raw']),reverse=True)
  used=set()
  for m in ranks:
   k=(m['line'][0],m['grain'])
   if k in used:continue
   used.add(k)
   if all(x['tag']!=m['tag'] for x in out):out.append(m)
   if len(used)>=12:break
 return out

def independent(ds):
 for a,b in itertools.combinations(ds,2):
  if np.any(a['mask']&b['mask']) or np.linalg.norm(a['site']-b['site'])<4.0:return False
 return True
def build(p,L,ds,isolated=False):
 q=p.copy()
 for m in ds:
  if isolated:
   # Same angular pattern, but no lane translations or terminal relocation.
   q[m['sub'],2]=m['q'][:,2]
  else:q[m['sub']]=m['q']
 return q

def prepare(n,p,L,source):
 T=time.perf_counter();st=stress(p,L)
 pool=candidates(p,L,st)
 support=lambda ds: np.array([v['cost'] for v in ds]).sum(axis=0)
 picked=[]
 for k in range(2,5):
  opts=[ds for ds in itertools.combinations(pool,k) if independent(ds)]
  rank=lambda ds: min(support(ds))+.2*max(support(ds))
  if opts:
   ds=max(opts,key=rank)
   if not any([all(any(a['tag']==b['tag'] for b in dy) for a in ds) and len(ds)==len(dy) for dy in picked]): picked.append(ds)
   # Risk-balanced choice ranks actual positive sensitivity across both loads.
   risk=lambda ds: min(np.sum([np.maximum(v['release'],0.) for v in ds],axis=0))-.011*sum(v['raw'] for v in ds)
   dx=max(opts,key=risk)
   if any(a['tag']!=b['tag'] for a,b in zip(ds,dx)):picked.append(dx)
 if not picked:return
 picked=picked[:5];deltas=[];bu=[];mask=[];meta=[];tags=[]
 for k,ds in enumerate(picked):
  for arm in (0,1):
   q=build(p,L,ds,arm==1);en=energy(q,L);tag=f'g4{n}_{k}_{"isolated" if arm else "joint"}'
   info={'tag':tag,'sum_cost':support(ds).tolist(),'energy':en.tolist(),
         'moves':[{'tag':x['tag'],'pressure_edges':x['R'],'load':x['load'].tolist(),'terminal':int(x['line'][0]),'tip_candidate':int(x['r']),'slide':x['d'],'grain':int(x['grain']),'line':x['line'].tolist()} for x in ds]}
   print(tag,[v['tag'] for v in ds],en,'force',np.round(support(ds),6),flush=True)
   tags.append(tag);bu.append(q.copy());meta.append(info);mask.append(np.logical_or.reduce([d['mask'] for d in ds]))
 # Save warm starts before any expensive CPU restoration.
 Q=np.stack(bu);Q[:,:,:2]-=L/2.
 np.savez_compressed(D/f'glide{n}.npz',q=Q,inc=p,L=L,tags=np.array(tags),mask=np.array(mask,dtype=np.uint8))
 print(n,'seeds done',time.perf_counter()-T,flush=True)
 return Q,meta

def pack(n,q):
 return 'id,n,square_id,x,y,angle\n'+''.join(f'{n*(n-1)//2+i},{n},{i},{x!r},{y!r},{a!r}\n' for i,(x,y,a) in enumerate(q.tolist()))
def report(n,p,L,Q,meta,side_ref):
 import sys
 for k in range(len(Q)):
  T=time.perf_counter();x=Q[k].copy()
  outs=[]
  for mode in ['alm','ipm']:
   x=_alm_prepolish(x,L,outer_iters=9,inner_iters=110) if mode=='alm' else ipm_exact_hessian_polish(x,max_iters=28,do_buckling=False)[1]
   qq=x.copy();gap=contacts(qq)[4].min(initial=0.)
   qq[:,:2]*=(1.+9.e-13)/(1.+gap);size=float(extent(qq))
   outs.append([mode,size-L,float(-gap),time.perf_counter()-T])
   if size<L-1e-9:
    pstr=pack(n,qq);a=judge((n,pstr))[1];b=judge((n,transport(pstr)))[1]
    print(n,meta[k]['tag'],'DUAL',a,b,'versus',side_ref,flush=True)
    if a is not None and b is not None and max(a,b)<max(side_ref)-Decimal('1e-9'):
     name=f'candidate_{meta[k]["tag"]}_{mode}.csv'
     (D/name).write_text(pstr,encoding='utf-8')
     print('CERTIFIED',name,flush=True)
  meta[k]['restore']=outs
  print(meta[k]['tag'],outs,flush=True)
  (D/f'result_{meta[k]['tag']}.json').write_text(json.dumps(meta[k],indent=2),encoding='utf-8')

def main():
 pairs=[p for p in Path(ROOT).glob('optimized-*.csv') if p.with_suffix('.json').is_file()]
 f=min(pairs,key=lambda q:max(map(Decimal,json.loads(q.with_suffix('.json').read_text())['scores'])))
 data=f.read_bytes(); assert hashlib.sha256(data).hexdigest()==json.loads(f.with_suffix('.json').read_text())['sha256']
 ls=data.decode('utf-8').splitlines()
 jobs=[]
 for n in [804,853]:
  start=1+n*(n-1)//2
  p=np.asarray([line.split(',')[3:6] for line in ls[start:start+n]],dtype=float)
  p[:,2]=s.wrap(p[:,2]);p[:,:2]-=(p[:,:2]-s.radius(p[:,2])[:,None]).min(0)
  L=extent(p)
  out=prepare(n,p,L,f.name)
  if out is None:continue
  orig=ls[0]+'\n'+'\n'.join(ls[start:start+n])+'\n'
  sides=tuple(judge((n,x))[1] for x in [orig,transport(orig)])
  jobs.append((n,p,L,*out,sides))
 # Finish both case A/B comparisons within bounded time.
 for k in range(0,10,2):
  for n,p,L,Q,meta,sides in jobs:
   if k<len(Q):report(n,p,L,Q[k:k+2],meta[k:k+2],sides)

if __name__=='__main__':main()




