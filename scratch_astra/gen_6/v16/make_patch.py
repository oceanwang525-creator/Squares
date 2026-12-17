import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
from pathlib import Path
from difflib import unified_diff
root=Path(ROOT); dest=root/'scratch_astra/gen_6/v16'
prod=root/'.public-merge-inputs/corner_soc.py'
old=prod.read_text(encoding='utf-8')
def repl(a,b):
 global new
 assert new.count(a)==1, a
 new=new.replace(a,b)
new=old
repl('def _step(p, side, radius, restore=False):','def _step(p, side, radius, restore=False, time_limit=None):')
repl("""        lp = linprog(cost, -J, g / radius, bounds=(-1., 1.), method='highs-ds',
                     options={'threads': 1, 'primal_feasibility_tolerance': 1e-9,
                              'dual_feasibility_tolerance': 1e-9})""", """        options={'threads': 1, 'primal_feasibility_tolerance': 1e-9,
                 'dual_feasibility_tolerance': 1e-9}
        if time_limit is not None:
            options['time_limit'] = time_limit
        lp = linprog(cost, -J, g / radius, bounds=(-1., 1.), method='highs-ds',
                     options=options)""")
repl("choices=('ds','ipm')", "choices=('ds','ipm','seam')")
repl("help='v14 default DS or v15 opt-in guarded sparse IPM (no GPU)'", "help='v14 default DS, v15 opt-in sparse IPM, or v16 opt-in seam reinsertion (CPU only)'")
repl("help='per-group LP search seconds for --solver ipm only (default 18; excludes official cert)'", "help='per-group search seconds for ipm/seam (default 18; excludes official cert)'")
repl("opts.solver != 'ipm' or not 0.1 <= opts.budget <= 180.", "opts.solver == 'ds' or not 0.1 <= opts.budget <= 180.")
repl("parser.error('--budget requires --solver ipm and 0.1..180 seconds')", "parser.error('--budget requires --solver ipm or seam and 0.1..180 seconds')")
repl("    if opts.solver=='ipm':\n        from corner_soc_sparse import run_sparse_soc", "    if opts.solver=='ipm':\n        from corner_soc_sparse import run_sparse_soc\n    elif opts.solver=='seam':\n        from corner_seam import run_seam")
repl("label = 'v15 sparse IPM corner SOC:' if opts.solver=='ipm' else 'v14 corner SOC:'", "label = {'ds':'v14 corner SOC:', 'ipm':'v15 sparse IPM corner SOC:',\n             'seam':'v16 seam reinsertion:'}[opts.solver]")
repl("""        else:
            q=corner_soc(q,steps,halted)
        if metrics:
            print('sparse IPM search',n,json.dumps(metrics),flush=True)
        win = _certify(base, n, q) if q is not None else None""", """        elif opts.solver=='seam':
            q=run_seam(q,steps=steps,cancelled=halted,budget=18. if opts.budget is None else opts.budget,trace=metrics)
        else:
            q=corner_soc(q,steps,halted)
        if metrics:
            print({'ipm':'sparse IPM search','seam':'seam search'}[opts.solver],n,json.dumps(metrics),flush=True)
        if opts.solver=='seam' and halted():
            break
        win = _certify(base, n, q) if q is not None else None""")
repl("algo='soc15ipm' if opts.solver=='ipm' else 'soc14'", "algo={'ds':'soc14','ipm':'soc15ipm','seam':'seam16'}[opts.solver]")
head="""'''v16 opt-in seam reinsertion. CPU only, no file writes or queue access.'''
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

"""
src=(dest.parent/'seam/reinsert.py').read_text(encoding='utf-8')
core=src[src.index('def wrapped'):src.index('def verify')]
core=core.replace('def contacts(p,L):\n    z,cs,g,J,H,lam,*_=soc.dual(p,L,2e-4)','def _contacts(p,L,remaining):\n    cs,lam=_dual_loads(p,L,remaining)')
core=core.replace('def best_insert(p,L,tree,idx,removed,a,levels=4):','def best_insert(p,L,tree,idx,removed,a,remaining,levels=4):')
core=core.replace('        return float(objective(np.r_[x,a],B,L,A))','        _check_guard(remaining)\n        return float(objective(np.r_[x,a],B,L,A))')
core=core.replace('def seeds(p,L,n,limit):','def seeds(p,L,remaining):')
core=core.replace('c,tree,loads,ids,ang=contacts(p,L)','c,tree,loads,ids,ang=_contacts(p,L,remaining)')
core=core.replace('    for ii,aa in motifs:\n        if time.process_time()>limit:break\n        combos=[best_insert(p,L,tree,i,set(ii),a) for i,a in zip(ii,aa)]','    for ii,aa in motifs:\n        try:\n            _check_guard(remaining)\n            combos=[best_insert(p,L,tree,i,set(ii),a,remaining) for i,a in zip(ii,aa)]\n        except EndSearch:\n            break')
core=core.replace('soc.sat_max_overlap','sat_max_overlap')
tail="""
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
"""
module=head+core+tail
assert 'soc.' not in module and 'scratch_astra' not in module
(dest/'corner_soc.py').write_text(new,encoding='utf-8',newline='\n')
(dest/'corner_seam.py').write_text(module,encoding='utf-8',newline='\n')
with (dest/'v16.patch').open('w',encoding='utf-8',newline='\n') as fp:
 fp.writelines(unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/.public-merge-inputs/corner_soc.py',tofile='b/.public-merge-inputs/corner_soc.py'))
 fp.writelines(unified_diff([],module.splitlines(True),fromfile='/dev/null',tofile='b/.public-merge-inputs/corner_seam.py'))
compile(new,'corner_soc.py','exec');compile(module,'corner_seam.py','exec')
print('V16 patch built and compiled',len(module),len(new),flush=True)
