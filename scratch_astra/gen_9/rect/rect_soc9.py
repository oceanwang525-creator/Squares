import os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
ROOT = r'd:\Square\Squares'
sys.path[:0] = [rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']

import math
import time
import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from family_bricks import rect_bbox
from corner_soc import (_select_active_constraints,
                        _eval_g_J_H, sat_max_overlap, MARGIN)


def run_rect_soc(p, w, h, steps=8, cancelled=lambda: False, budget=18.0, engine='ipm',
                   trace=None, initial_radius=None):
    """Return only shorter, n x 3 results. Caller must enforce the full cert.

    engine='ds-control' is for a matched-method control, not the public CLI.
    No new solve may begin after deadline, each native LP is time limited.
    Preserve the best fully accepted result on budget exhaustion; discard it
    on explicit cancellation/STOP, which is different from a budget.
    """
    w,h=float(w),float(h)
    if min(w,h)<0 or not np.isfinite([w,h]).all():raise ValueError('expected nonnegative dimensions')

    def _box(p):
        q,W,H = rect_bbox(p)
        q[:,2] = (q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
        return q,max(W-w,H-h)

    from fixed_project import fixed_project
    def _clearance(p):
        out=fixed_project(p,w,h)
        if out is None:return p,math.inf
        return out

    p = np.asarray(p, dtype=np.float64)
    if (p.ndim != 2 or p.shape[1] != 3 or not 1 <= len(p) <= 1000 or
            not np.isfinite(p).all() or sat_max_overlap(p) > 1e-8):
        raise ValueError('expected feasible finite n x 3 incumbent')
    if (type(steps) is not int or not 1 <= steps <= 48 or not math.isfinite(budget) or
            not 0.1 <= budget <= 180.0 or engine not in ('ipm', 'ds-control')):
        raise ValueError('invalid steps, budget, or solver')
    t0 = time.monotonic()
    deadline = t0 + budget
    counts = dict(ipm=0, ds=0, failures=0, accepted=0, expired=False, seconds=0.)
    if trace is not None:
        trace.update(counts)
    p, initial = _box(p)
    side = initial
    rad = .0004 if initial_radius is None else initial_radius
    if len(p) <= 1 or (w+side)*(h+side) <= len(p) + 1e-8:
        return None
    n = len(p)
    def still_time():
        return time.monotonic() < deadline and not cancelled()

    def try_lp(J, g, radius, cost, method, is_fallback=False):
        remaining = deadline - time.monotonic()
        if remaining < .025 or cancelled():
            return None
        short = 'ipm' if method == 'highs-ipm' else 'ds'
        counts[short] += 1
        tol = 2e-9 if short == 'ipm' else 1e-9
        opts = dict(threads=1, time_limit=min(1.5 if not is_fallback else 1.0, remaining),
                    primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol)
        if short == 'ipm':
            opts['ipm_optimality_tolerance'] = 1e-9
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
            sol = linprog(cost, -J, g/radius, bounds=(-1., 1.), method=method, options=opts)
        if not sol.success or not np.isfinite(sol.x).all():
            counts['failures'] += 1
            return None
        return sol

    def direction(p, side, radius, restore=False):
        z = np.r_[p.ravel(), 0., 0., side]
        cost = np.zeros_like(z)
        cost[-1] = 1.
        cutoff = max(7.25*radius, 5e-9) if engine == 'ipm' else .01
        contacts = _select_active_constraints(p,0.,0.,side,w,h,gap_cut=cutoff)
        g, J, _ = _eval_g_J_H(z,n,contacts,w,h,False)
        mask = (g < cutoff) if engine == 'ipm' else np.ones(len(g),dtype=bool)
        sol = try_lp(J.tocsr()[mask],g[mask],radius,cost,'highs-ipm' if engine=='ipm' else 'highs-ds')
        if sol is None and engine == 'ipm' and still_time():
            # Bounded legacy recovery; it cannot take over the remaining wall budget.
            contacts = _select_active_constraints(p,0.,0.,side,w,h,gap_cut=.01)
            g, J, _ = _eval_g_J_H(z,n,contacts,w,h,False)
            mask = np.ones(len(g),dtype=bool)
            sol = try_lp(J,g,radius,cost,'highs-ds',is_fallback=True)
        if sol is None:
            return None
        d=sol.x*radius
        if not restore:
            lam=np.zeros(len(g))
            lam[mask]=-sol.ineqlin.marginals
            _,_,H=_eval_g_J_H(z,n,contacts,w,h,False,lam=lam)
            pred=-sol.fun*radius-.5*d@(H.tocsr()@d)
            if not np.isfinite(pred) or pred<1e-12:
                return None
        return d[:-3].reshape(n,3)

    for _ in range(steps):
        if not still_time():break
        d=direction(p,side,rad)
        accepted=0.
        if d is not None:
            for rate in (1.,.375,.125):
                if not still_time():break
                q, L = _box(p+rate*d)
                for _ in range(8):
                    ov=max(0.,sat_max_overlap(q))
                    if ov<1e-15 or not still_time():break
                    if ov>=.1:break
                    corr=direction(q,L,max(8e-9,4.*ov),restore=True)
                    if corr is None:break
                    q,L=_box(q+corr)
                if sat_max_overlap(q)>=.1:continue
                q,L=_clearance(q)
                if L<side-1e-12 and sat_max_overlap(q)<0.:
                    gain=side-L;p,side=q,L;accepted=rate
                    counts['accepted']+=1
                    break
        if accepted:
            if engine == 'ipm':
                rad=min(.007,rad*(2. if accepted>.6 else .85))
            else:
                rad=min(.009,rad*2.2*accepted)
            if gain<(3e-11 if engine=='ipm' else 4e-11):break
        else:
            rad*=.2 if engine=='ipm' else .1
        if rad<(3e-7 if engine=='ipm' else 2e-7):break
    counts['expired']=time.monotonic()>=deadline
    counts['seconds']=time.monotonic()-t0
    if trace is not None:trace.update(counts)
    if cancelled() or side>=initial-3e-12:return None
    q=p
    return q if side<initial-3e-12 and sat_max_overlap(q)<0. else None


