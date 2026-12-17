import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps', rf'{ROOT}\scratch_astra\gen_2\profile']
from pathlib import Path
import numpy as np, math, time, csv, argparse, json
from scipy.spatial import cKDTree
from scipy.optimize import minimize
import sawtooth as s
from merge_contact_opt import contacts,extent,geometry
from long_ipm import _alm_prepolish,_joint_obj_grad
from sqp_ipm_polish import ipm_exact_hessian_polish
from score_union import judge,transport
def rot(a):return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
def data():
 valid=[]
 for p in Path(ROOT).glob('optimized-*.csv'):
    j=p.with_suffix('.json')
    if j.exists() and json.loads(j.read_text(encoding='utf-8')).get('valid')==[1000,1000]:valid.append(p)
 f=min(valid,key=lambda f:float(f.stem[10:]))
 db=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))
 return f.name,db
def case(db,n):
 q=db[n*(n-1)//2:n*(n+1)//2].copy()
 q[:,2]=s.wrap(q[:,2]); L=extent(q); c=q[:,None,:2]+geometry(q)[1]
 q[:,:2]-=.5*(c.min((0,1))+c.max((0,1)))
 return float(L),q

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent.parent/'gen_5/grain')]
from period import metrics,safe,export
from nearest import repair

def relief(q,L,random):
 """Interlock orthogonal shoulder by reassigning every AA site's exact free
 interval where it meets an oblique cut; optimise both independent AA elbows."""
 q=q.copy();q[:,:2]+=L/2
 aa=np.abs(q[:,2])<.055
 i,j=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
 overlaps=s.pair_sat(q,i,j)
 pen=np.bincount(i,overlaps**2,minlength=len(q))+np.bincount(j,overlaps**2,minlength=len(q))
 pen+=np.sum(np.maximum(0,np.maximum(s.radius(q[:,2])[:,None]-q[:,:2],q[:,:2]+s.radius(q[:,2])[:,None]-L))**2,axis=1)
 ids=np.argsort(-pen)
 active=ids[(aa[ids])&(pen[ids]>.016**2)][:65]
 for k in active:
    old=q[k].copy()
    close=(np.linalg.norm(q[:,:2]-old[:2],axis=1)<2.35);close[k]=False
    z=q[close]
    scores=[]
    for y in np.unique(np.clip(old[1]+np.r_[0,np.arange(-.48,.49,.12)],.5,L-.5)):
        f=s.forbidden(z,y,0.)
        x=np.r_[old[0],f.ravel(),[.5,L-.5],old[0]+np.array([-.30,-.15,.15,.30])]
        x=np.unique(np.clip(x,.5,L-.5))
        x=x[abs(x-old[0])<.72]
        vv=np.c_[x,np.repeat(y,len(x)),np.zeros(len(x))]
        dx,dy=np.moveaxis(vv[:,None,:2]-z[None,:,:2],2,0); b=z[:,2]
        c,h=np.cos(b),np.sin(b);R=.5+s.radius(b)
        sep=np.maximum.reduce([abs(dx),abs(dy),abs(c*dx+h*dy),abs(c*dy-h*dx)])
        ov=np.maximum(0,R-sep)
        err=(ov**2).sum(1)+.06*np.sum((vv[:,:2]-old[:2])**2,axis=1)
        j=int(err.argmin());scores.append((err[j],vv[j]))
    if scores:
        q[k]=min(scores,key=lambda x:x[0])[1]
 q[:,:2]-=L/2
 return q

def main():
 st=time.monotonic(); rng=np.random.default_rng(862)
 for n in [804,303]:
    P=np.load(HERE/f'period{n}.npz')
    L=float(P['L']);Li=float(P['inc'])
    options=[]
    for k,Q in enumerate(P['q'][:8]):
        for a in [0,1]:
            q=s.swap(Q) if a else Q.copy()
            q[:,:2]+=L/2;p=q.copy(); 
            # Preserve both staggered AA phases that ended after a one-period removal.
            p[abs(p[:,2])<.01,2]=0.
            q=repair(p,q,L,L,p)
            q[:,:2]-=L/2
            if a:q=s.swap(q)
            z=relief(q,L,rng)
            m=metrics(z,L)
            options.append((m[2]+m[3],z,k,a,m))
    options.sort(key=lambda x:x[0])
    for k,(_,q,h,a,m) in enumerate(options[:7]):
        if time.monotonic()-st>42:break
        def f(x):
            e,g=_joint_obj_grad(np.r_[x,L],1.)
            return e-L,g[:-1]
        z=minimize(f,q.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':55,'maxcor':10,'ftol':1e-13}).x.reshape(-1,3)
        w=_alm_prepolish(z,L,outer_iters=13,inner_iters=130)
        _,v=ipm_exact_hessian_polish(w,max_iters=32,do_buckling=True)
        d,raw,g,best=safe(v)
        print(n,k,'seed',h,a,'prep',m,'delta W',d-Li,flush=True)
        if d<Li-1e-9:export(n,f'refill{k}',best)
    out=np.stack([r[1] for r in options]);tags=np.array([f"cross-refill-{n}-{r[2]}-{r[3]}" for r in options])
    np.savez(HERE/f'period_refill{n}.npz',q=out,tags=tags,L=L,inc=Li)
if __name__=='__main__':main()
