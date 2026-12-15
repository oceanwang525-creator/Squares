from polish_dec11 import *
import tarfile
import warnings
from scipy.optimize import OptimizeWarning
folder=ROOT/'.public-merge-inputs'
# run_crossover='off' is passed to HiGHS verbatim; silence scipy's per-call "unrecognized option" warning.
warnings.filterwarnings('ignore',message='Unrecognized options detected',category=OptimizeWarning)
# R&D #11: IPM without crossover. Crossover was ~85% of each solve (5000x2400 LP: 3.3s -> 0.5s) and made
# large-n LPs hit the 9s time limit under load (4161 status-1 failures in the live log). A/B on 15 elite
# candidates: 1.5x-9x faster polish_seed, best extent equal or better on every one.
IPM_OPTS={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'time_limit':9.0,'run_crossover':'off'}
DS_OPTS={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'time_limit':6.0}
def step(p, trust, repair=False):
    n = len(p)
    owner, other, rel, normal, gap, offsets = contacts(p)
    cut = min(.060, max(.012, 2.8 * trust))
    rows, corner = np.where(gap < cut)
    o, t = owner[rows], other[rows]
    a = normal[rows]
    perp = a[:,::-1] * [-1,1]
    d_owner = np.sum(rel[rows,corner]*perp, axis=1)
    d_other = -np.sum(offsets[t,corner]*perp, axis=1)
    cols = np.column_stack([3*o,3*o+1,3*t,3*t+1,3*o+2,3*t+2])
    vals = np.column_stack([a,-a,-d_owner,-d_other])
    rr = [np.repeat(np.arange(len(rows)),6)]
    cc = [cols.ravel()]
    vv = [vals.ravel()]
    rhs = [gap[rows,corner]-1e-11]
    count = len(rows)
    corners = p[:,None,:2]+offsets
    lower = corners.min(axis=(0,1))
    length = extent(p)
    for dim in range(2):
        for sign in (-1,1):
            slack = corners[:,:,dim]-lower[dim]
            if sign == 1:
                slack = length-slack
            ids,c = np.where(slack < cut)
            grad = offsets[ids,c,1-dim] * (1 if dim else -1)
            cols = np.column_stack([3*ids+dim,3*ids+2,np.full(len(ids),3*n)])
            vals = np.column_stack([np.full(len(ids),sign),sign*grad,np.full(len(ids),-int(sign==1))])
            rr.append(np.repeat(count+np.arange(len(ids)),3))
            cc.append(cols.ravel()); vv.append(vals.ravel()); rhs.append(slack[ids,c])
            count += len(ids)
    mat = coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(count,3*n+1)).tocsr()
    obj = np.zeros(3*n+1); obj[-1] = 1
    bounds = [(-trust,trust),(-trust,trust),(-trust/3,trust/3)]*n+[(-.1,.1)]
    res = linprog(obj,A_ub=mat,b_ub=np.concatenate(rhs),bounds=bounds,method='highs-ipm',options=IPM_OPTS)
    # Without crossover IPM can also end in status 4 (numerical/unknown); dual simplex covers both cases.
    if not res.success and res.status in (1,4):
        res = linprog(obj,A_ub=mat,b_ub=np.concatenate(rhs),bounds=bounds,method='highs-ds',options=DS_OPTS)

    if not res.success:
        print('solver',len(p),res.status,flush=True)
        return None
    return p+res.x[:-1].reshape(n,3)

def solve(job):
    name,p,L=job
    p=p.copy()
    p[:,:2]-=p[:,:2].mean(0)
    best=L
    saved=None
    for trust in (.012,.005,.002,.0006,.0002,.00006,.00001,.000002):
        q=step(p,trust)
        if q is None:break
        gap=contacts(q)[4].min(initial=0)
        p=q
        if extent(q)>L+.004:break
        test=q.copy()
        test[:,:2]*=(1+3e-12)/(1+gap)
        if extent(test)<best:
            saved=test
            best=extent(test)
        if gap>-1e-9 and extent(q)>L+1e-6:break
    return name,len(p),saved,(L-best)/np.sqrt(len(p))

