import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from merge_contact_opt import geometry, extent
import time
from merge_contact_opt import contacts
from long_ipm import _alm_prepolish
from sqp_ipm_polish import ipm_exact_hessian_polish
d=Path(ROOT)/'scratch_astra/gen_2/profile'
sys.path.insert(0,str(d))
import tip_glide as g
f=min(Path(ROOT).glob('optimized-*.csv'),key=lambda f:float(f.stem[10:]))
db=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))
def pose(q):
 q=q.copy()
 c=q[:,None,:2]+geometry(q)[1]
 q[:,:2]-=(c.min((0,1))+c.max((0,1)))/2.
 return q
def check(x,L):
 q=pose(x);raw=float(extent(q))
 err=-float(contacts(q)[4].min(initial=0.))
 q[:,:2]*=(1.+3e-13)/(1.-err)
 return [raw,err,float(extent(q)-L)]
for n in [804,853]:
    p=db[n*(n-1)//2:n*(n+1)//2].copy();p[:,2]=g.s.wrap(p[:,2]);p[:,:2]-=(p[:,:2]-g.s.radius(p[:,2])[:,None]).min(0)
    L=float(extent(p))
    seed=np.load(d/f'lane{n}.npz')['q'][0]
    out=min((g.moves(p,L,c,0) for c in g.attach(p,g.s.grains(p))),key=lambda x:x[0])
    print('n',n,'Linc',L,'seed',check(seed,L),'raw',check(out[1],L),'touched',np.sum(abs(g.s.wrap(seed[:,2]-p[:,2]))>.01),flush=True)
    alt=out[1].copy()
    other=out[2]['other']
    alt[np.arange(n)!=other]=p[np.arange(n)!=other]
    print(n,'tip-only alignment',check(alt,L))
    for k,q in [('reflow',seed),('raw',out[1])]:
      for mode in ['ipm','alm-ipm']:
        z=pose(q)
        st=time.perf_counter()
        if 'alm' in mode:
          z=_alm_prepolish(z,L,outer_iters=9,inner_iters=110)
          print(n,k,'alm',check(z,L),flush=True)
        _,r=ipm_exact_hessian_polish(z,max_iters=38,do_buckling=True)
        print(n,k,mode,check(r,L),'sec',round(time.perf_counter()-st,2),flush=True)
    from scipy.optimize import minimize
    raw=out[1];other=out[2]['other']
    changed=np.where(np.linalg.norm(p-raw,axis=1)>1e-7)[0]
    line=changed[changed!=other]
    a=np.median(p[line,2])
    v=np.array([np.cos(a),np.sin(a)])
    sh=(raw[line[0],:2]-p[line[0],:2])
    if abs(sh@v)<.01:v=np.array([-v[1],v[0]])
    if sh@v<0:v*=-1
    i,j=cKDTree(raw[:,:2]).query_pairs(1.83,output_type='ndarray').T
    mask=np.isin(i,changed)|np.isin(j,changed)
    i,j=i[mask],j[mask]
    def cost(x,ret=False):
        z=raw.copy()
        z[line,:2]=p[line,:2]+x[0]*v+x[1]*np.array([-v[1],v[0]])
        z[other]+=x[2:]
        if ret:return z
        err=g.s.pair_sat(z,i,j)
        w=g.s.boundary(z[changed],L)
        return 1e6*(w@w+err@err)
    xx=minimize(cost,[.02,0.,0.,0.,0.],method='L-BFGS-B',bounds=[(.00001,.12),(-.04,.04),(-.1,.1),(-.1,.1),(-.06,.06)],options={'ftol':1e-15,'maxiter':100})
    z=pose(cost(xx.x,True))
    print(n,xx.x,'fitted',check(z,L))
    for dd in (0.,-.0004):
        t=_alm_prepolish(z,L+dd,outer_iters=19,inner_iters=180)
        _,r=ipm_exact_hessian_polish(t,max_iters=26,do_buckling=True)
        print(n,'dd',dd,'alm',check(t,L),'ipm',check(r,L))
