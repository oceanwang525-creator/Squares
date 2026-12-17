import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_11\mincut']
from bench import *
import backbone_mincut as m
from corner_soc import _box, _select_active_constraints, _eval_g_J_H
from scipy.optimize import linprog,OptimizeWarning
import warnings
def lp(q,radius,method):
    s=time.perf_counter()
    p,side=_box(q);n=len(p)
    z=np.r_[p.ravel(),0.,0.,side]
    cutoff=max(7.25*radius,5e-9)
    contacts=_select_active_constraints(p,0.,0.,side,gap_cut=cutoff)
    g,J,_=_eval_g_J_H(z,n,contacts,0.,0.,False)
    mask=g<cutoff;c=np.zeros_like(z);c[-1]=1.
    lhs=-J.tocsr()[mask];rhs=g[mask]/radius
    opts=dict(threads=1,time_limit=4.0,primal_feasibility_tolerance=2e-9,dual_feasibility_tolerance=2e-9)
    if method=='highs-ipm':opts['ipm_optimality_tolerance']=1e-9
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options',OptimizeWarning)
        sol=linprog(c,lhs,rhs,bounds=(-1.,1.),method=method,options=opts)
    if not sol.success:
        print('FAIL',radius,method,time.perf_counter()-s,sol.status,flush=True)
        return
    b=m.from_lp(p,side,contacts,g,J,mask,sol,radius,method=method)
    print('ok',radius,method,round(time.perf_counter()-s,4),b.connected,'nnz',lhs.nnz,'nit',sol.nit,'cuts',b.cut_x,b.cut_y,'trust',b.trust_reaction,'lp_gain',b.lp_gain,flush=True)
    if radius==.00035:
        np.savez(D/'post-989-0B.npz',q=q,stress=b.stress,wall=b.wall,edges=b.edges,loads=b.loads,cut_x=b.cut_x,cut_y=b.cut_y,lam=b.lam,gaps=b.gaps,**{'c'+str(k):v for k,v in enumerate(b.contacts)})
if __name__=='__main__':
    with np.load(G10/'stonesgpu/post-989-0B.npz') as z:q=z['q'][0]
    for radius in [.00035,.00008,.000015]:
        for method in ['highs-ipm','highs-ds']:lp(q,radius,method)

