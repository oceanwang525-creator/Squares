import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import json,inspect,time,math,itertools
from pathlib import Path
import self_learner as sl
from self_learner import *
from run import load_incumbents
root=Path(ROOT)
gs,Ls,tilts=load_incumbents(root/'optimized-22.065097071689993.csv')
s=SelfLearner.__new__(SelfLearner)
s.state=json.loads((root/'.learner_state.json').read_text(encoding='utf8'))
s.elite_dir=root/'.elite_archive'
s._elite_ns={int(f.stem[2:]) for f in s.elite_dir.glob('n_*.npz')}
s.leader_ref={int(n):v for n,v in json.loads((root/'.public-merge-inputs'/'leader_ref.json').read_text(encoding='utf8')).items()}
print('episodes',s.state['episodes'])
src=inspect.getsource(SelfLearner.select_episode)
src=src[src.index('        reg = get_regime(n, Ls[n], tilts[n])'):src.index('        time_w = self._bound_probs')]
exec('def raw(self,n,Ls,tilts):\n'+src+'        return cand_ops,time_w, floors, ceils\n')
def bounded(w, floors, ceils):
    """Proportional capped-simplex projection; preserve legacy infeasible fallback."""
    w,f,c = (np.asarray(x,dtype=float) for x in (w, floors, ceils))
    if not (w.shape == f.shape == c.shape and w.ndim == 1 and w.size):
        raise ValueError('expected nonempty 1-D arrays of matching length')
    if not (np.isfinite(w).all() and np.isfinite(f).all() and np.isfinite(c).all()
            and (w>=0).all() and (f>=0).all() and (c>=f).all() and (c<=1).all()):
        raise ValueError('invalid scheduler inputs')
    if f.sum() >= 1: return f/f.sum()
    if c.sum() <= 1: return c/c.sum() if c.sum()>0 else np.full(w.size,1/w.size)
    # Zero priors obtain residual mass only if positive priors cannot fill the simplex.
    zero = w==0
    if c[~zero].sum()+f[zero].sum() <= 1:
        p = c.copy()
        p[zero] = f[zero] + (1-c[~zero].sum()-f[zero].sum())*(c[zero]-f[zero])/(c[zero]-f[zero]).sum()
        return p
    w=w/w.max()
    lo,hi=0.,1.
    while np.clip(w*hi,f,c).sum()<1:
        hi*=2.
        if not math.isfinite(hi): raise ValueError('extreme scheduler dynamic range')
    for _ in range(55):
        a=(lo+hi)*0.5
        if np.clip(w*a,f,c).sum()<1: lo=a
        else: hi=a
    return np.clip(w*hi,f,c)
stats=[]
for n in range(105,1001):
    ops,w,f,c=raw(s,n,Ls,tilts)
    a=s._bound_probs(w,f,c)
    b=bounded(w,f,c)
    vio=lambda x:max(0.,(f-x).max(),(x-c).max(),abs(x.sum()-1.))
    feasible=f.sum()<=1<=c.sum()
    stats.append((n,feasible,vio(a),vio(b),abs(a-b).sum()/2,s.gap_score(n,Ls[n])>1e-5))
    if n in (449,853,461):print(n,ops,'old',a.round(5),'new',b.round(5),'f',f,'c',c)
for t in [stats,[i for i in stats if i[5]]]:
    print('total, infeas, badA, badB, maxA, maxB, changed',len(t),sum(not i[1] for i in t),*[sum(i[1] and i[h]>1e-10 for i in t) for h in [2,3]],*[max(i[h] for i in t if i[1]) for h in [2,3]],sum(i[4]>1e-10 for i in t))
    print('worst',sorted(t,key=lambda i:-i[2])[:4])

assert all(not feasible or vb<1e-10 for _,feasible,va,vb,shift,lag in stats)
print('worst feasible n (weights/old/new/caps):')
n=max((i for i in stats if i[1]),key=lambda u:u[2])[0]
ops,w,f,c=raw(s,n,Ls,tilts)
print(n,ops,w/w.sum(),s._bound_probs(w,f,c),bounded(w,f,c),c)
rng = np.random.default_rng(2205)
for trial in range(2048):
    k=int(rng.integers(2,11))
    ref=rng.dirichlet(np.ones(k))
    f=ref*rng.uniform(0,1,k)
    c=ref+(1-ref)*rng.uniform(0,1,k)
    w=rng.lognormal(0,3,k)
    w[rng.random(k)<.2]=0
    if trial%50==0: w[:]=0
    p=bounded(w,f,c)
    assert max(abs(p.sum()-1.), (f-p).max(), (p-c).max())<1e-10
    assert np.max(abs(p-bounded(w*1e-14,f,c)))<1e-10
print('2048 random feasibility + scale invariance tests passed; no production writes')

