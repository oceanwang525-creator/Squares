'''v16 opt-in seam reinsertion. CPU only, no file writes or queue access.'''
import math, time, warnings
import numpy as np
from scipy.optimize import minimize, linprog, OptimizeWarning
from scipy.spatial import cKDTree
from corner_soc import _step, _box, _clearance
from family_bricks import sat_max_overlap
from long_ipm import _alm_prepolish
from sqp_ipm_polish import _select_active_constraints, _eval_g_J_H, ipm_exact_hessian_polish

class EndSearch(Exception):
    pass

def _check_guard(remaining):
    blocking = remaining()
    if blocking < .002:
        raise EndSearch
    return blocking

def _dual_loads(p,L,remaining):
    n=len(p);z=np.r_[p.ravel(),0.,0.,L]
    cs=_select_active_constraints(p,0.,0.,L,gap_cut=.01)
    g,J,_=_eval_g_J_H(z,n,cs,0.,0.,False)
    rhs=np.zeros(len(z));rhs[-1]=1.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options',OptimizeWarning)
        opt=linprog(rhs,-J,g/.0002,bounds=(-1.,1.),method='highs-ds',
                    options={'threads':1,'primal_feasibility_tolerance':1e-9,
                             'dual_feasibility_tolerance':1e-9,'time_limit':_check_guard(remaining)})
    if not opt.success:raise RuntimeError('seam LP had no dual solution')
    lam=-opt.ineqlin.marginals
    if not np.isfinite(lam).all():raise RuntimeError('nonfinite seam dual')
    return cs,lam

def _soc(p,L,r,remaining):
    d=_step(p,L,r,time_limit=_check_guard(remaining))
    if d is None:return p,L,False
    for rate in (1.,.375,.125):
        q,Lq=_box(p+rate*d)
        for _ in range(4):
            o=max(0.,sat_max_overlap(q))
            if o<5.e-14:break
            w=_step(q,Lq,max(8.e-9,4.*o),restore=True,time_limit=_check_guard(remaining))
            if w is None:break
            q,Lq=_box(q+w)
        q,Lq=_clearance(q)
        if Lq<L-1.e-12 and sat_max_overlap(q)<0.:return q,Lq,True
    return p,L,False

def wrapped(a):return (a+np.pi/4)%(np.pi/2)-np.pi/4
def angleclass(a):return np.where(a>.15,1,np.where(a<-.15,-1,0))
def _contacts(p,L,remaining):
    cs,lam=_dual_loads(p,L,remaining)
    loads=np.bincount(np.r_[cs[0],cs[1]],weights=np.tile(np.maximum(lam[:len(cs[0])],0),2),minlength=len(p))
    c=angleclass(p[:,2]); tree=cKDTree(p[:,:2]); dd={i:(cKDTree(p[c==i,:2]).query(p[:,:2])[0] if np.any(c==i) else np.full(len(p),9.)) for i in (-1,0,1)}
    tol=2.7
    v=np.maximum(dd[-1],dd[1])
    ranks={}
    for i in range(len(p)):
        zone=v[i]
        if zone>tol or dd[0][i]>1.6:continue
        rank=np.log(max(1e-4,loads[i])+.02)-.6*zone+.25*(c[i]==0)
        ranks[i]=rank
    if not ranks:
        # One-domain seam only (n853); no opposing tilts are implied.
        for i in range(len(p)):
            if dd[0][i]>1.6 or min(dd[-1][i],dd[1][i])>1.7:continue
            ranks[i]=np.log(max(1e-4,loads[i])+.02)-.5*(dd[0][i]+min(dd[-1][i],dd[1][i]))
    ids=sorted(ranks,key=lambda i:-ranks[i])
    ang={i:float(np.median(p[c==i,2])) for i in (-1,1) if np.any(c==i)}
    return c,tree,loads,ids,ang

def overlap(A,B):
    # broadcast A (...,1,3), B (...,k,3)
    d=A[...,:2]-B[...,:2]
    u,v=A[...,2],B[...,2]
    C,S=np.cos(u),np.sin(u); c,s=np.cos(v),np.sin(v)
    r=(1+abs(np.cos(u-v))+abs(np.sin(u-v)))*.5
    sep=np.maximum.reduce(np.broadcast_arrays(abs(d[...,0]*C+d[...,1]*S),abs(d[...,1]*C-d[...,0]*S),abs(d[...,0]*c+d[...,1]*s),abs(d[...,1]*c-d[...,0]*s)))
    return np.maximum(0.,r-sep)

def objective(A,B,L,Q):
    x=A[...,:2];a=A[...,2]
    r=.5*(abs(np.cos(a))+abs(np.sin(a)))
    wall=np.maximum(0., np.maximum(r[...,None]-x,x+r[...,None]-L))
    xy=x-Q[:2]
    rs=overlap(A[...,None,:],B)
    result=(rs**2).sum(axis=-1)+(wall**2).sum(axis=-1)+.008*(xy**2).sum(axis=-1)
    return result

def best_insert(p,L,tree,idx,removed,a,remaining,levels=4):
    A=p[idx]; ids=[i for i in tree.query_ball_point(A[:2],2.3) if i not in removed]; B=p[ids]
    off=np.arange(-.30,.301,.035)
    X,Y=np.meshgrid(off,off)
    pts=np.column_stack((A[0]+X.ravel(),A[1]+Y.ravel(),np.full(X.size,a)))
    E=objective(pts,B,L,A)
    out=[]
    def obj(x):
        _check_guard(remaining)
        return float(objective(np.r_[x,a],B,L,A))
    for j in np.argsort(E)[:38]:
        if out and any(np.linalg.norm(pts[j,:2]-q[:2])<.052 for e,q in out):continue
        opt=minimize(obj,pts[j,:2],method='Powell',bounds=[(A[i]-.34,A[i]+.34) for i in range(2)],options={'maxiter':16,'xtol':2e-6,'ftol':1e-6})
        sol=np.r_[opt.x,a]
        if out and any(np.linalg.norm(sol[:2]-q[:2])<.026 for e,q in out):continue
        out.append((opt.fun,sol))
        if len(out)>=levels:break
    out.append((float(objective(np.r_[A[:2],a],B,L,A)),np.r_[A[:2],a]))
    return sorted(out,key=lambda l:l[0])

def seeds(p,L,remaining):
    c,tree,loads,ids,ang=_contacts(p,L,remaining)
    if not ids:return [],[],0
    pos=p[:,:2]
    motifs=[]
    # choose distinct AA and tilted contacts, near each other across the interface
    for i in ids[:18]:
        if not c[i]:
            cand=[j for j in tree.query_ball_point(pos[i],2.) if c[j] and j in ids]
            cand.sort(key=lambda j: (-loads[j],j))
            motifs.append(((i,), (ang[c[cand[0]]] if cand else min(ang.values(),key=lambda a:abs(a),default=.45),)))
            if cand:
                j=cand[0];motifs.append(((i,j),(ang[c[j]],0.)))
        else:
            motifs.append(((i,),(0.,)))
        if len(motifs)>=16:break
    B=[]; direct=[]
    for ii,aa in motifs:
        try:
            _check_guard(remaining)
            combos=[best_insert(p,L,tree,i,set(ii),a,remaining) for i,a in zip(ii,aa)]
        except EndSearch:
            break
        if len(combos)==1:C=[(e,[u]) for e,u in combos[0]]
        else:C=[(e+f+float(overlap(u,v)**2),[u,v]) for e,u in combos[0] for f,v in combos[1]]
        for err,moves in sorted(C,key=lambda a:a[0])[:2]:
            Q=p.copy(); Q[np.array(ii)]=np.stack(moves)
            v=max(0.,sat_max_overlap(Q));B.append((v,err,Q,ii,aa,moves))
        Q=p.copy();Q[np.array(ii),2]=aa
        direct.append((max(0.,sat_max_overlap(Q)),0.,Q,ii,aa,Q[np.array(ii)].copy()))
    return B,direct,len(motifs)


def run_seam(p,steps=4,cancelled=lambda:False,budget=18.,trace=None):
    '''Optional full-angle CPU operator. Only return strict safe-side improvement.
    Deadline checked inside Powell and at every stage boundary. Bounded native
    ALM/IPM calls are cooperative stage boundaries, not forcibly interruptible.
    The caller must independently certify and check stale baseline before emit.
    '''
    p=np.asarray(p,dtype=np.float64)
    if (p.ndim!=2 or p.shape[1]!=3 or not 1<=len(p)<=1000 or not np.isfinite(p).all()
            or np.max(abs(p),initial=0.)>1e6):
        raise ValueError('expected finite n x 3 pose with n=1..1000')
    if type(steps) is not int or not 1<=steps<=48 or not .1<=budget<=180.:
        raise ValueError('steps 1..48 and seconds .1..180 required')
    if cancelled():return None
    p,L=_box(p)
    if sat_max_overlap(p)>1.e-8 or L<math.sqrt(len(p))-1.e-8:
        raise ValueError('infeasible seam incumbent')
    if len(p)<4 or L<=math.sqrt(len(p))+1.e-9:return None
    start=time.monotonic();deadline=start+budget
    def remain(until=deadline):return 0. if cancelled() else until-time.monotonic()
    try:
        B,C,count=seeds(p,L,lambda:remain(min(deadline,start+3.)))
    except (EndSearch,RuntimeError):
        return None
    if trace is None:trace={}
    trace.update(motifs=count,seed_count=len(B),arms=[])
    matches={(row[3],row[4]):row for row in C}
    tried=set();tries=[]
    for item in sorted(B,key=lambda x:(x[0],x[1])):
        ids=item[3]
        if ids in tried:continue
        tried.add(ids)
        if sum(len(y[0][3])==len(ids) for y in tries)>=2:continue
        tries.append((item,matches[ids,item[4]]))
        if len(tries)>=min(steps,4):break
    n=len(p);best=L-1.e-9;winner=None
    for k,arms in enumerate(tries):
        for name,(ov,err,q,ids,aa,moves) in zip(('reinsert','fixed_center'),arms):
            if remain()<.04:break
            if np.shape(q)!=(n,3) or not np.isfinite(q).all() or not 0.<=ov<.55:continue
            order=list(ids[::(-1 if k%2 else 1)])
            perm=np.array([i for i in range(n) if i not in order]+order)
            arm={'arm':name,'motif':list(ids),'initial_overlap':ov,'stages':[]};trace['arms'].append(arm)
            try:
                a=_alm_prepolish(q[perm],L,outer_iters=6,inner_iters=70)
                if a is None or a.shape!=(n,3) or not np.isfinite(a).all():continue
                a,la=_box(a)
                staged=[(la,a,'ALM')]
                if remain()>=.04 and la<L+.020 and (name=='reinsert' or la<L+.006):
                    _,b=ipm_exact_hessian_polish(a,max_iters=22,do_buckling=False)
                    if b.shape==(n,3) and np.isfinite(b).all():
                        b,lb=_box(b);staged.append((lb,b,'IPM'))
                        while lb<L+.001 and remain()>1. and len(staged)<5:
                            try:b,lb,accepted=_soc(b,lb,.003 if len(staged)==2 else .005,remain)
                            except EndSearch:break
                            if not accepted:break
                            staged.append((lb,b,'SOC'))
                arm['stages']=[(stage,float(v)) for v,_,stage in staged]
                for _,b,stage in staged:
                    if remain()<=0.:break
                    b,value=_clearance(b)
                    if value<best and sat_max_overlap(b)<0.:
                        best=value;winner=b[np.argsort(perm)].copy()
                        arm['selected']=stage
            except (EndSearch,ValueError,RuntimeError,FloatingPointError):
                continue
    trace.update(elapsed=time.monotonic()-start,side_gain=float(L-best) if winner is not None else 0.)
    return winner if remain()>0. else None
