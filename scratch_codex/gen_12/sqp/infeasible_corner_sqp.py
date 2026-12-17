"""Single-threaded elastic SQP for unit-square seeds with initial overlaps.

Coordinates are center x, y, orientation (radians). No I/O except optional
STOP_CODEX.txt checks. Geometry feasibility is not official certification.
"""
from __future__ import annotations

import os
import sys
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'

from pathlib import Path
import math
import time
import warnings

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'run.py').is_file())
DATA = ROOT / '.public-merge-inputs'
sys.path[:0] = [str(DATA), str(ROOT), str(ROOT / '.cert-runtime'),
                str(ROOT / '.optimization-deps')]

import numpy as np
import scipy.sparse as sp
from scipy.optimize import OptimizeWarning, linprog
from scipy.spatial import cKDTree

from corner_soc import _eval_g_J_H, _select_active_constraints
from corner_soc_sparse import _precision_clearance, run_sparse_soc
from family_bricks import half_extent

_TOL = 1.e-11
_STOP = ROOT / 'STOP_CODEX.txt'


def _center(q):
    a = np.asarray(q, dtype=np.float64).copy()
    h = half_extent(a[:, 2])[:, None]
    lo = (a[:, :2] - h).min(axis=0)
    hi = (a[:, :2] + h).max(axis=0)
    a[:, :2] -= (lo + hi) * .5
    return a, float((hi - lo).max())


def _sat(q, origin, side):
    """Exact SAT L1 loss: one penetration per *pair* or *square-wall*.

    The circumdiameter bounds the KD cutoff. Every trial, including a change
    of separating axis or an unmodeled new contact, is evaluated afresh.
    """
    c = np.cos(q[:, 2])
    s = np.sin(q[:, 2])
    h = .5 * (abs(c) + abs(s))[:, None]
    xy = q[:, :2] - origin
    lo = np.maximum(h - xy, 0.)
    hi = np.maximum(xy + h - side, 0.)
    total = float(lo.sum() + hi.sum())
    peak = float(max(lo.max(), hi.max()))
    pairs = cKDTree(q[:, :2]).query_pairs(1.415, output_type='ndarray')
    if len(pairs):
        i, j = pairs.T
        x, y = (q[j, :2] - q[i, :2]).T
        co = c[i] * c[j] + s[i] * s[j]
        si = s[i] * c[j] - c[i] * s[j]
        r = .5 * (1. + abs(co) + abs(si))
        sep = np.maximum(np.maximum(abs(x*c[i]+y*s[i]), abs(y*c[i]-x*s[i])),
                         np.maximum(abs(x*c[j]+y*s[j]), abs(y*c[j]-x*s[j])))
        v = np.maximum(r - sep, 0.)
        total += float(v.sum())
        peak = max(peak, float(v.max()))
    return total, peak


def _contacts(z, n, rad):
    """Sparse contact model and common slack indices for tied corners."""
    p = z[:-3].reshape(n, 3)
    cut = max(7.25 * rad, 5.e-9)
    con = _select_active_constraints(p, *z[-3:], gap_cut=cut)
    if not len(con[0]) and not len(con[5]):
        return None
    g, J, _ = _eval_g_J_H(z, n, con, 0., 0., False)
    rows = np.flatnonzero(g < cut)
    # One slack for the maximum corner violation, not four copies of it.
    # A pair's selected normal is fixed only during this LP. At a face tie
    # both corners are retained but the face is charged once in the merit.
    pid = con[0] * n + con[1]
    wid = n * n + con[5] * 4 + con[7]
    ids = np.r_[pid, wid][rows]
    _, idx = np.unique(ids, return_inverse=True)
    return con, g, J.tocsr()[rows], rows, idx


def _lp(J, rhs, idx, rad, penalty, deadline, stopped, counts):
    # Nonnegative elastic slacks on violated (including SOC-corrected)
    # constraints. Non-violated groups have a feasible zero predictor and
    # stay hard to discourage creating new overlaps on an undisturbed face.
    m, nv = J.shape
    bad = np.unique(idx[rhs < 0.])
    ns = len(bad)
    if ns:
        sid = np.full(int(idx.max()) + 1, -1, dtype=np.int32)
        sid[bad] = np.arange(ns)
        cols = sid[idx]
        rr = np.flatnonzero(cols >= 0)
        E = sp.coo_matrix((-np.ones(len(rr)), (rr, cols[rr])), shape=(m, ns))
        A = sp.hstack((-J, E), format='csc')
    else:
        A = (-J).tocsc()
    obj = np.zeros(nv + ns)
    obj[nv - 1] = 1.
    obj[nv:] = penalty
    bounds = np.empty((nv + ns, 2))
    bounds[:nv] = (-1., 1.)
    bounds[nv:] = (0., np.inf)
    counts['max_slacks'] = max(counts['max_slacks'], ns)
    counts['max_rows'] = max(counts['max_rows'], m)
    for method in ('highs-ipm', 'highs-ds'):
        remaining = deadline - time.monotonic()
        if remaining < .025 or stopped():
            return None
        opts = dict(threads=1, time_limit=min(2., remaining),
                    primal_feasibility_tolerance=1.e-9,
                    dual_feasibility_tolerance=1.e-9)
        if method == 'highs-ipm':
            opts.update(ipm_optimality_tolerance=1.e-10, run_crossover='off')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
            sol = linprog(obj, A_ub=A, b_ub=rhs/rad, bounds=bounds,
                          method=method, options=opts)
        counts['lp'] += 1
        if sol.success and np.isfinite(sol.x).all() and np.isfinite(sol.ineqlin.marginals).all():
            return (rad * sol.x[:nv], rad * float(sol.x[nv:].sum()),
                    np.maximum(0., -sol.ineqlin.marginals))
        counts['lp_failures'] += 1
    return None


def _direction(z, n, rad, model, loss, M, deadline, stopped, counts):
    con, g, J, rows, idx = model
    sol = _lp(J, g[rows], idx, rad, M, deadline, stopped, counts)
    if sol is None:
        return
    # Exact Lagrangian curvature correction. A negative prediction prevents
    # an ambitious step from claiming progress, never certifies an iterate.
    d, slack, duals = sol
    lam = np.zeros(len(g))
    lam[rows] = duals
    _, _, H = _eval_g_J_H(z, n, con, 0., 0., False, lam=lam)
    def proposal(dt, ss):
        return dt, -dt[-1] + M * (loss - ss), -.5 * float(dt @ (H @ dt))
    # One second-order RHS correction using *exact* four-corner residuals.
    # Solve for a new total step (not an additive step) in the same box.
    if loss < 8.*rad and time.monotonic() < deadline and not stopped():
        trial = _eval_g_J_H(z + d, n, con, 0., 0., False, need_J=False)[0]
        rem = trial[rows] - (g[rows] + J @ d)
        if np.abs(rem).max(initial=0.) > 2.e-13:
            corr = _lp(J, g[rows] + rem, idx, rad, M, deadline, stopped, counts)
            if corr is not None:
                counts['corrections'] += 1
                yield proposal(corr[0], corr[1])
    yield proposal(d, slack)


def solve_infeasible_sqp(q_init, L_target, *, steps=32, budget=25.,
                         max_rad=.002, initial_radius=.001, finish=True,
                         trace=None, cancelled=None, M=8.):
    """Relax an infeasible seed and optionally finish in the v17 sparse SOC.

    L_target is an aspirational *starting* length, not a hard upper bound.
    The chosen length can grow to recover feasibility. Return the best accepted
    merit iterate, centered on (0, 0); callers must check trace['feasible'],
    trace['L'] vs incumbent, and both official judges. No publication here.
    Fixed-step results are deterministic unless a wall budget/STOP interrupts.
    """
    t0 = time.monotonic()
    q = np.asarray(q_init, dtype=np.float64)
    if (q.ndim != 2 or q.shape[1] != 3 or not 1 <= len(q) <= 1000 or
            not np.isfinite(q).all()):
        raise ValueError('expected finite (n,3), 1 <= n <= 1000')
    if (type(steps) is not int or not 1 <= steps <= 256 or
            not all(math.isfinite(x) and x > 0.
                    for x in (L_target, budget, max_rad, initial_radius, M)) or
            not .025 <= budget <= 600. or not 1.e-8 <= max_rad <= .002 or
            M <= 1. or not isinstance(finish, bool)):
        raise ValueError('invalid target/steps/budget/radii/penalty/finish')
    def stopped():
        return _STOP.exists() or bool(cancelled and cancelled())
    n = len(q)
    q, _ = _center(q)
    z = np.r_[q.ravel(), -.5*L_target, -.5*L_target, L_target]
    loss, peak = _sat(q, z[-3:-1], z[-1])
    merit = float(z[-1]) + M * loss
    rad = min(initial_radius, max_rad)
    deadline = t0 + budget
    counts = dict(accepted=0, steps=0, lp=0, lp_failures=0, peak_rad=0.,
                  max_slacks=0, max_rows=0, corrections=0, initial_l1=loss,
                  initial_peak=peak, initial_merit=merit, history=[], soc=None)
    status = 'steps'
    for k in range(steps):
        if stopped():
            status = 'cancelled'
            break
        if peak < _TOL:
            status = 'feasible'
            break
        if time.monotonic() + .025 >= deadline:
            status = 'budget'
            break
        if rad < 1.e-9:
            status = 'stalled'
            break
        # In the terminal regime the O(rad**2) residuals on many previously
        # perfect contacts can swamp a tiny defect. Make the cap local.
        rad = min(rad, max(1.e-8, 4. * peak))
        counts['peak_rad'] = max(counts['peak_rad'], float(rad))
        counts['steps'] = k + 1
        model = _contacts(z, n, rad)
        if model is None:
            status = 'no_contacts'
            break
        accepted = False
        for d, linear, curvature in _direction(z, n, rad, model, loss, M, deadline,
                                               stopped, counts):
            if not np.isfinite(linear + curvature):
                continue
            for alpha in (1., .5, .25, .125, .0625, .03125):
                if stopped() or time.monotonic() >= deadline:
                    break
                nxt = z + alpha*d
                if nxt[-1] <= 0.:
                    continue
                trial = nxt[:-3].reshape(n, 3)
                new_loss, new_peak = _sat(trial, nxt[-3:-1], nxt[-1])
                new_merit = float(nxt[-1]) + M * new_loss
                predicted = float(alpha * (linear + alpha*curvature))
                # Exact L1 descent is mandatory, regardless of the LP status
                # or the accuracy of its local, single-axis curvature model.
                if merit - new_merit <= max(2.e-14, 1.e-4 * predicted):
                    continue
                z, merit, loss, peak = nxt, new_merit, new_loss, new_peak
                counts['history'].append(dict(step=k+1, alpha=alpha, rad=float(rad),
                    L=float(z[-1]), merit=merit, peak=peak, l1=loss,
                    predicted=predicted, curvature=float(curvature)))
                counts['accepted'] += 1
                accepted = True
                rad = min(max_rad, rad * (1.7 if alpha >= .75 else .7))
                break
            if accepted:
                break
        if not accepted:
            rad *= .25
    q, side = _center(z[:-3].reshape(n, 3))
    pre_peak = peak
    if stopped():
        status = 'cancelled'
    elif peak < _TOL:
        status = 'feasible'
        # SOC requires a feasible seed. Only bridge sub-1e-11 numerical
        # residues, never make a macroscopic defect disappear by inflation.
        q, _ = _precision_clearance(q)
        q, side = _center(q)
        remaining = deadline - time.monotonic()
        if finish and remaining >= .11 and not stopped():
            soc = {}
            r = run_sparse_soc(q, steps=min(steps, 48), cancelled=stopped,
                               budget=min(remaining, 180.), initial_radius=.00035,
                               max_rad=min(.0012, max_rad), finish=True, trace=soc)
            counts['soc'] = soc
            if r is not None and not stopped():
                cand, cand_side = _center(r)
                _, cand_peak = _sat(cand, -.5*cand_side, cand_side)
                if cand_peak < _TOL and cand_side < side:
                    q, side = cand, cand_side
    elif time.monotonic() + .025 >= deadline:
        status = 'budget'
    if stopped():
        status = 'cancelled'
    # Keep violations of the working box visible on unfinished runs, even
    # if the resulting squares would fit a larger box without overlap.
    final_loss, final_peak = _sat(q, -.5*side, side)
    peak = max(final_peak, pre_peak if pre_peak >= _TOL else 0.)
    if trace is not None:
        trace.update(counts)
        trace.update(status=status, elapsed=float(time.monotonic()-t0),
                     feasible=bool(peak < _TOL and status != 'cancelled'),
                     peak=peak, L=side, target=float(L_target), working_L=float(z[-1]),
                     l1=final_loss if peak < _TOL else loss, merit=merit,
                     pre_soc_peak=pre_peak, expired=bool(time.monotonic() >= deadline))
    return q

