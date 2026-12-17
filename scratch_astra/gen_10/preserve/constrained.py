import os,sys
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive',rf'{ROOT}\scratch_astra\gen_10\bridge']
from pathlib import Path
import json,time,warnings
import numpy as np
from scipy.optimize import linprog,linear_sum_assignment,OptimizeWarning
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from decimal import Decimal
from audit import graph,center,signed_sat,judge,split,transport
from prep import incumbent,metrics,wrap
from catalog import d4
from corner_soc import _serialize,_clearance,_select_active_constraints as active,_eval_g_J_H as evalg,_box,_certify
from family_bricks import half_extent,sat_max_overlap
from run import _init_v16_lp
import corner_soc
from functools import lru_cache
_init_v16_lp()
corner_soc.MARGIN=Decimal(0)
D=Path(ROOT)/'scratch_astra/gen_10/preserve';B=D.parent/'bridge';R=D.parent/'rookchildren'
def getq(n):
    with np.load((B/f'post-ab{n}{"A" if n==401 else "B"}.npz') if n!=636 else R/'rook2_636.npz') as z:
        q=z['q'][0].copy()
    return _box(q)[0]
def align(q,p):
    q=center(q)[0];p=center(p)[0]
    delta,dist,j,op=d4(q,p)
    s,a,b=[(s,a,b) for s in (1,-1) for a in (1,-1) for b in (1,-1)][op]
    z=q[:,:2][:,::s]*[a,b]
    if len(np.unique(j))<len(q):_,j=linear_sum_assignment(cdist(z,p[:,:2]))
    ref=p[j].copy();ref[:,:2]=(ref[:,:2]*[a,b])[:,::s];ref[:,2]=wrap(s*a*b*ref[:,2])
    return ref
def solve(q,rad=.001,mode='free',tilt=None,force=None,sw=None):
    n=len(q)
    q,L=_box(q)
    z=np.r_[q.ravel(),0.,0.,L]
    cutoff=max(8*rad,1e-9)
    a=active(q,0.,0.,L,gap_cut=cutoff)
    g,J,_=evalg(z,n,a,0.,0.,False)
    mask=g<cutoff
    cost=np.zeros(len(z));cost[-1]=1
    b=np.tile(np.array([-1.,1.]),(len(z),1))
    if mode=='fixed':b[2:3*n:3]=0
    if tilt is not None:
        b[3*tilt+2]=0
    if force is not None:
        j,f=force;b[3*j+2]=f
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options',OptimizeWarning)
        sol=linprog(cost,-J.tocsr()[mask],g[mask]/rad,bounds=b,method='highs-ipm',options={'threads':1,'time_limit':1.4,'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9,'ipm_optimality_tolerance':1.e-9})
    if not sol.success:return None
    lam=np.zeros(len(g));lam[mask]=-sol.ineqlin.marginals
    w,o=a[:2];m=len(w)
    stress=np.bincount(np.r_[w,o],weights=np.tile(lam[:m],2),minlength=n)
    return sol.x[:-3].reshape(n,3)*rad,(L+sol.fun*rad),stress,lam,a

def exact(q):
    return _clearance(q)
def solver(n,mode,book,get):
    t0=time.monotonic()
    p=get(n);inc=center(p)[1]
    seed=getq(n);ref=align(seed,p);g0=graph(ref);g1=graph(seed)
    dif=g1^g0
    slot=int(abs(wrap(seed[:,2]-ref[:,2])).argmax())
    # Anchor changed bridge, allow the rest to rotate, including stressed arches.
    tilt=np.array([slot]) if mode=='anchor' else None
    q=seed.copy();best,L=exact(q);rad=.0019;trace=[]
    for k in range(15):
        if (D/'STOP.txt').exists() or time.monotonic()>t0+30.:break
        out=solve(q,rad,mode,tilt)
        if out is None:
            rad*=1.65 if k==0 and n==636 else .28
            trace.append({'fail':k});continue
        dp,pred,stress,lam,a=out
        if k==0:
            hottest=np.flatnonzero(stress>1e-4)
            gdist=np.min(np.linalg.norm(q[hottest,:2]-q[slot,:2],axis=1),initial=999.)
            np.savez(D/f'stress_{n}_{mode}.npz',stress=stress,lam=lam,w=a[0],o=a[1],q=q,slot=slot)
        row=dict(it=k,r=rad,pred=pred-inc,slot=float(stress[slot]),smax=float(stress.max()),locked=int((stress>1e-4).sum()))
        trace.append(row)
        if pred>L+1.e-7 and k>0:rad*=.35;continue
        # Exact curved restoration. Preserve only the bridge angle; contact graph tested a posteriori.
        for step in [1.,.25]:
            z=_box(q+step*dp)[0]
            for it in range(4):
                ov=max(0.,sat_max_overlap(z))
                if ov<3e-14:break
                if time.monotonic()-t0>30:break
                r=max(2.e-8,8*ov)
                fix=solve(z,r,mode,tilt)
                if fix is None:break
                z=_box(z+fix[0])[0]
            z,l=exact(z)
            if l<L-1.e-11:
                row.update(gain=L-l,step=step,post=l-inc)
                best=z.copy();L=l;q=z
                rad=min(.007,rad*(1.45 if step==1 else .58));break
        else:
            rad*=.22
        if rad<1e-6:break
    final=graph(best);raw=_serialize(best);R0=judge((n,raw))[1]
    rec=dict(n=n,book=book.name,method=mode,seed_ov=sat_max_overlap(seed),seed_side=center(seed)[1]-inc,final=L-inc,raw=R0,slot=slot,initial_a=float(seed[slot,2]),final_a=float(best[slot,2]),inherited=len((final^g0)&dif),total=len(dif),new_edges=len((final^g0)-dif),d4=d4(center(best)[0],p)[0],seconds=time.monotonic()-t0)
    label=f'{n}_{mode}';np.savez(D/f'final_{label}.npz',q=best[None],deficit=[L-inc],tags=np.array([label]))
    if R0 is not None:
        (D/f'raw_{label}.csv').write_bytes(raw.encode('utf-8'))
    if R0 is not None and L<inc:
        text=book.read_text();pr=_certify((split(text),split(transport(text))),n,best)
        if pr:
            rec['proof']=pr[1]
            (D/f'candidate_{label}.csv').write_bytes(pr[0].encode('utf-8'))
    print(json.dumps(rec),flush=True)
    (D/f'metrics_{label}.json').write_text(json.dumps(dict(rec,trace=trace),indent=2))
if __name__=='__main__':
    book,get=incumbent()
    for n in [401,636,582]:
        if not (D/'STOP.txt').exists():solver(n,sys.argv[1],book,get)

