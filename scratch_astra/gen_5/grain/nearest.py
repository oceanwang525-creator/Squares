import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps', rf'{ROOT}\scratch_astra\gen_2\profile']
from pathlib import Path
import numpy as np, math, time, csv, argparse, json
from scipy.spatial import cKDTree
import sawtooth as s
from merge_contact_opt import contacts,extent,geometry
from long_ipm import _alm_prepolish
from sqp_ipm_polish import ipm_exact_hessian_polish
from score_union import judge,transport
HERE=Path(__file__).resolve().parent


sys.path.insert(0,str(HERE))
from grain import center,evalp,edit,persist
from scipy.optimize import minimize
def nearest(iv,old,L,eps):
 # Union exclusions once; greedily test forward and reverse per-row minima/maxima.
 low=np.array(s.fill(iv,L,eps))
 high=np.array(s.fill(iv,L,eps,True))
 k=len(old)
 if len(low)<k or len(high)<k:return None
 high=high[-k:]
 order=iv[np.argsort(iv[:,0])]
 iv=[]
 for l,h in order:
    if h<l:continue
    if iv and iv[-1][1]>l+1e-9:iv[-1][1]=max(iv[-1][1],h)
    else:iv.append([l,h])
 iv=np.array(iv).reshape(-1,2)
 def go(old,cut,iv):
   x=[];a=.5
   for v,h in zip(old,cut):
      bits=iv[(iv[:,0]+1e-9<=a)&(iv[:,1]-1e-9>a)]
      if len(bits):a=bits[0,1]
      if a>h+1e-8:return None
      t=np.clip(v,a,h)
      bits=iv[(iv[:,0]+1e-9<t)&(iv[:,1]-1e-9>t)]
      if len(bits):
        u,w=bits[0]
        t=w if u<a or (w<=h and t-u>w-t) else u
      x.append(t);a=t+1.-eps
   return np.array(x)
 x=go(old,high,iv)
 y=go(L-old[::-1],(L-low[:k])[::-1],L-iv[::-1,::-1])
 if y is not None:y=L-y[::-1]
 return min([z for z in [x,y,low[:k],high] if z is not None],key=lambda z:np.sum((z-old)**2))

def repair(p,q,L,Li,anchor):
 rows=[]
 for ids in s.phase_ids(p):
    yi=p[ids,1].min();b=np.rint(p[ids,1]-yi).astype(int)
    shift=(L-Li) if abs((yi+.5-Li)-round(yi+.5-Li))<1e-6 else 0.
    for k in np.unique(b):
        ii=ids[b==k];ii=ii[np.argsort(p[ii,0])]
        rows.append((ii,float(np.clip(k+yi+shift,.5,L-.5))))
 rows.sort(key=lambda r:(-len(r[0]),r[1]))
 for ids,y0 in rows:
    score=[]
    old=anchor[ids,0]
    for dy in [0.,-.004,+.004,-.009,+.009]:
        y=np.clip(y0+dy,.5,L-.5)
        active=abs(q[:,1]-y)<1.208
        active[ids]=False
        for eps in [0.,.0002,.0005,.001,.002,.004,.008,.016,.032,.064,.128,.256]:
            x=nearest(s.forbidden(q[active],y,eps),old,L,eps)
            if x is None:continue
            score.append((len(x)*3*eps**2+2*len(x)*dy**2+np.sum((x-old)**2),x,y))
            break
    if score:
        _,x,y=min(score,key=lambda v:v[0])
        q[ids,0]=x;q[ids,1]=y;q[ids,2]=0.
 return q

def main():
 n=804;st=time.perf_counter();f=min(Path(ROOT).glob('optimized-*.csv'),key=lambda f:float(f.stem[10:]))
 p=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))[n*(n-1)//2:n*(n+1)//2].copy()
 p[:,2]=s.wrap(p[:,2]);Li=float(extent(p));p[:,:2]-=(p[:,:2]-s.radius(p[:,2])[:,None]).min(0)
 rng=np.random.default_rng(883)
 variants=[
    (0,0,0,0),
    (.3,-.3,.001,.002),(-.3,.3,.001,.002),
    (.3,.3,.001,-.002),(-.3,-.3,.001,-.002),
    (.55,-.55,.001,.003),(.3,0,.002,-.003),(0,-.3,.002,.003),
    (0,0,.001,.004),(0,0,.001,-.004),
 ]
 best=[]
 for ax in [0,1]:
    P=s.swap(p) if ax else p
    dg=s.grains(P)
    ids=np.concatenate([j for j,t in dg])
    origin=P.copy()
    L=Li-.0005
    origin[:,:2]*=L/Li
    for k,(a,b,e,g) in enumerate(variants):
        q,_,_=edit(P,dg,[(np.deg2rad(a),e,g),(np.deg2rad(b),-e,-g)],L,Li,rng,False)
        # Elastic nearest-grain shift, taper into AA zone over two unit cells.
        free=np.ones(n,bool);free[ids]=False
        d,j=cKDTree(P[ids,:2]).query(P[free,:2],k=4)
        weights=np.exp(-d*d*.6);disp=q-origin
        q[free,:2]+=np.sum(disp[ids[j],:2]*weights[:,:,None],axis=1)/np.maximum(1.,weights.sum(axis=1))[:,None]
        h=s.radius(q[free,2])[:,None];q[free,:2]=np.clip(q[free,:2],h,L-h)
        z=repair(P,q.copy(),L,Li,q)
        for tag,w in [('shell',z),('elastic',q)]:
            pen=s.penalty(w,L)
            if ax:w=s.swap(w)
            best.append((pen[1],w,f'ax{ax}-k{k}-{tag}',pen))
 for _,z,tag,pen in sorted(best,key=lambda x:x[0]):
    if time.perf_counter()-st>45:break
    q=center(z)
    w=_alm_prepolish(q,L,outer_iters=10,inner_iters=140)
    _,v=ipm_exact_hessian_polish(w,max_iters=32,do_buckling=True)
    safe,ex,over,z=evalp(v)
    print(tag,pen,safe-Li,flush=True)
    if safe<Li-1e-9:persist(tag,z,n)
if __name__=='__main__':main()
