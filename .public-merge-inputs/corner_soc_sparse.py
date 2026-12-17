"""Sparse SOC-IPM, with optional capped trust region and strict final refinement."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import math
import time
import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from corner_soc import (_box, _clearance, _select_active_constraints,
                        _eval_g_J_H, sat_max_overlap, MARGIN)


def _precision_clearance(p):
    """Make a local step strictly feasible with the smallest safe expansion.

    A fixed O(4e-14 * side) expansion at every iteration can erase small gains.
    This geometry-only test is NOT a replacement for either official judge.
    """
    q, side = _box(p)
    ov = sat_max_overlap(q)
    if ov >= .1:
        raise ValueError('SOC candidate outside local restoration regime')
    # Keep exact feasible output; center about board middle to reduce cancellation.
    if ov < -1e-15:
        return q, side
    for pad in (2e-15, 8e-15, 4e-14):
        trial = q.copy()
        trial[:, :2] = (trial[:, :2] - side * .5) * ((1. + pad) / (1. - max(0., ov)))
        trial, L = _box(trial)
        if sat_max_overlap(trial) < -1e-15:
            return trial, L
    return _clearance(q)


def run_sparse_soc(p, steps=8, cancelled=lambda: False, budget=18.0, engine='ipm',
                   trace=None, initial_radius=None, *, max_rad=None,
                   gain_tol=None, min_rad=None, finish=False):
    """Return only shorter, n x 3 results. Caller must enforce the full cert.

    engine='ds-control' is for a matched-method control, not the public CLI.
    No new solve may begin after deadline, each native LP is time limited.
    v17: set max_rad for a capped, failure-adaptive trust region (including
    restoration LPs). finish=True opts into nanometric stopping conditions
    and strict output comparison; callers must still dual-certify the result.
    Without these switches default behavior remains the v16 schedule.
    Preserve the best fully accepted result on budget exhaustion; discard it
    on explicit cancellation/STOP, which is different from a budget.
    """
    p = np.asarray(p, dtype=np.float64)
    if (p.ndim != 2 or p.shape[1] != 3 or not 1 <= len(p) <= 1000 or
            not np.isfinite(p).all() or sat_max_overlap(p) > 1e-8):
        raise ValueError('expected feasible finite n x 3 incumbent')
    if (type(steps) is not int or not 1 <= steps <= 48 or not math.isfinite(budget) or
            not 0.1 <= budget <= 180.0 or engine not in ('ipm', 'ds-control')):
        raise ValueError('invalid steps, budget, or solver')
    if type(finish) is not bool:
        raise ValueError('finish must be boolean')
    ipm = engine == 'ipm'
    cap = max_rad if max_rad is not None else (.007 if ipm else .009)
    eps = gain_tol if gain_tol is not None else (1e-13 if finish else 3e-11 if ipm else 4e-11)
    floor = min_rad if min_rad is not None else (1e-8 if finish else 3e-7 if ipm else 2e-7)
    start_rad = .0004 if initial_radius is None else initial_radius
    if (not all(math.isfinite(v) and v > 0 for v in (cap, eps, floor, start_rad))
            or floor > cap or max_rad is not None and cap > .009):
        raise ValueError('invalid trust region or refinement tolerance')
    step_eps = min(1e-12, eps * .25) if finish or gain_tol is not None else 1e-12
    margin = 0. if finish else float(MARGIN)
    shrink = max_rad is not None
    clear = _precision_clearance if finish else _clearance
    t0 = time.monotonic()
    deadline = t0 + budget
    counts = dict(ipm=0, ds=0, failures=0, accepted=0, expired=False, seconds=0.)
    if shrink or finish:
        counts.update(peak_rad=0., cap=float(cap), contractions=0, restores_failed=0)
    if trace is not None:
        trace.update(counts)
    p, initial = _box(p)
    side = initial
    rad = min(start_rad, cap) if shrink else start_rad
    if len(p) <= 1 or side <= np.sqrt(len(p)) + (step_eps if finish else 1e-9):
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
        tol = 1e-10 if finish and radius < 2e-6 else 2e-9 if short == 'ipm' else 1e-9
        opts = dict(threads=1, time_limit=min(1.5 if not is_fallback else 1.0, remaining),
                    primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol)
        if short == 'ipm':
            opts['ipm_optimality_tolerance'] = min(1e-9, tol)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
            sol = linprog(cost, -J, g/radius, bounds=(-1., 1.), method=method, options=opts)
        if not sol.success or not np.isfinite(sol.x).all():
            counts['failures'] += 1
            return None
        return sol

    def direction(p, side, radius, restore=False):
        if shrink:
            radius = min(cap, radius)
        if shrink or finish:
            counts['peak_rad'] = max(counts['peak_rad'], float(radius))
        z = np.r_[p.ravel(), 0., 0., side]
        cost = np.zeros_like(z)
        cost[-1] = 1.
        cutoff = max(7.25*radius, 5e-9) if engine == 'ipm' else .01
        contacts = _select_active_constraints(p,0.,0.,side,gap_cut=cutoff)
        g, J, _ = _eval_g_J_H(z,n,contacts,0.,0.,False)
        mask = (g < cutoff) if engine == 'ipm' else np.ones(len(g),dtype=bool)
        sol = try_lp(J.tocsr()[mask],g[mask],radius,cost,'highs-ipm' if engine=='ipm' else 'highs-ds')
        if sol is None and engine == 'ipm' and still_time():
            # Bounded legacy recovery; it cannot take over the remaining wall budget.
            if not shrink:
                contacts = _select_active_constraints(p,0.,0.,side,gap_cut=.01)
                g, J, _ = _eval_g_J_H(z,n,contacts,0.,0.,False)
                mask = np.ones(len(g),dtype=bool)
                sol = try_lp(J,g,radius,cost,'highs-ds',is_fallback=True)
            else:
                # Reuse precisely the sparse model; avoid rebuilding a denser DS fallback.
                sol = try_lp(J.tocsr()[mask],g[mask],radius,cost,'highs-ds',is_fallback=True)
        if sol is None:
            return None
        d=sol.x*radius
        if not restore:
            lam=np.zeros(len(g))
            lam[mask]=-sol.ineqlin.marginals
            _,_,H=_eval_g_J_H(z,n,contacts,0.,0.,False,lam=lam)
            pred=-sol.fun*radius-.5*d@(H.tocsr()@d)
            if not np.isfinite(pred) or pred<step_eps:
                return None
        return d[:-3].reshape(n,3)

    def contract(radius, restore=False):
        nonlocal cap
        if shrink:
            if restore:
                counts['restores_failed'] += 1
            new_cap = max(floor, min(.65 * cap, .8 * radius))
            if new_cap < cap:
                cap = new_cap
                counts.update(cap=float(cap), contractions=counts['contractions']+1)

    for _ in range(steps):
        if not still_time():break
        d=direction(p,side,rad)
        accepted=0.
        if d is not None:
            for rate in (1.,.375,.125):
                if not still_time():break
                q, L = _box(p+rate*d)
                for _ in range(6 if finish else 4):
                    ov=max(0.,sat_max_overlap(q))
                    if ov<(2e-15 if finish else 5e-14) or not still_time():break
                    if ov>=.1:break
                    corr=direction(q,L,max(8e-9,4.*ov),restore=True)
                    if corr is None:
                        contract(rad, restore=True)
                        break
                    q,L=_box(q+corr)
                leftover = sat_max_overlap(q)
                if leftover>=.1:
                    contract(rad, restore=True)
                    continue
                if leftover > max(1e-12, .01 * rad):
                    contract(rad, restore=True)
                q,L=clear(q)
                if L<side-step_eps and sat_max_overlap(q)<0.:
                    gain=side-L;p,side=q,L;accepted=rate
                    counts['accepted']+=1
                    break
        if accepted:
            if engine == 'ipm':
                rad=min(cap,rad*(2. if accepted>.6 else .85))
            else:
                rad=min(cap,rad*2.2*accepted)
            if gain < eps:break
        else:
            contract(rad)
            rad*=.2 if engine=='ipm' else .1
        if rad<floor:break
    counts['expired']=time.monotonic()>=deadline
    counts['seconds']=time.monotonic()-t0
    if trace is not None:trace.update(counts)
    if cancelled() or side>=initial-margin:return None
    # Current p is already a clearance-checked accepted iterate on the finish path.
    q,side = (p,side) if finish else _clearance(p)
    return q if side<initial-margin and sat_max_overlap(q)<0. else None
