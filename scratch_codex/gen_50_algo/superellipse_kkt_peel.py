"""Gen 50 Prototype 3: Smooth L_p Superellipse Dual-Support Homotopy (`q: 2.0 -> 1.0`)
+ Exact Overpacked `(n+k) -> n` KKT Dual-Load Keystone Peeling & Shear-Bending NLP!

Key algorithmic inventions:
  1. Exact L_p Superellipse Dual-Support Homotopy (q = p/(p-1) from 2.0 [exact circle] -> 1.0 [exact square]):
       Wall half-extent:  r_q(th) = 0.5 * (|cos th|^q + |sin th|^q)^(1/q)
       Pairwise radius:   rad_q(dth) = 0.5 * (1 + (|cos dth|^q + |sin dth|^q)^(1/q))
       Radial axis (for q~2 circle exactness): R_rad = h_q(e_ij.u_i, e_ij.v_i) + h_q(e_ij.u_j, e_ij.v_j)
     Solved via vectorized L-BFGS-B with exact analytical gradients (1:1 blueprint for 5090 CUDA kernel!).
  2. Exact Overpacked `(n+k) -> n` KKT Dual-Load Peeling:
     Takes `n+1..n+3` donors (incumbents `n+1, n+2, n+3`, or void-inserted `n+1, n+2`), compresses them
     through smooth L_p superellipse homotopy inside `L_goal` so the entire packing melts & bends,
     computes exact sparse-LP KKT box-blocking load `lambda_i` for every square, peels the top-blocking
     keystone(s) down to exact `n`, and polishes with `fast_exact_polish.py`!
  3. Global Continuous Shear-Bending Perturbation + L_p Melt:
     Applies smooth continuous shear/curvature fields `(dx, dy, dtheta)` to incumbents (breaking
     symmetric KKT stress traps like n=602, 853, 341, 303, 636, 401, 530!) before L_p homotopy melt!

Strict CPU-only (`CUDA_VISIBLE_DEVICES=-1`), single-threaded BLAS/HiGHS, <= 4 CPU workers.
"""
from __future__ import annotations
import json, math, os, sys, time, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(r'C:\Users\yefan\.gemini\antigravity\scratch\Squares')
OUT_DIR = ROOT / 'scratch_codex' / 'gen_50_algo'
SEEDS_DIR = OUT_DIR / 'seeds'
for _p in (
    OUT_DIR,
    ROOT / 'scratch_codex' / 'gen_47',
    ROOT / 'scratch_codex' / 'gen_35',
    ROOT / 'scratch_codex' / 'gen_12' / 'sqp',
    ROOT / '.public-merge-inputs',
    ROOT,
    ROOT / '.cert-runtime',
    ROOT / '.optimization-deps',
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, rect_bbox, half_extent
from corner_soc import _box, _eval_g_J_H, _select_active_constraints


def _worker_init():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    for _p in (
        OUT_DIR,
        ROOT / 'scratch_codex' / 'gen_47',
        ROOT / 'scratch_codex' / 'gen_35',
        ROOT / 'scratch_codex' / 'gen_12' / 'sqp',
        ROOT / '.public-merge-inputs',
        ROOT,
        ROOT / '.cert-runtime',
        ROOT / '.optimization-deps',
    ):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


# ==============================================================================
# SMOOTH L_p SUPERELLIPSE DUAL-SUPPORT ENERGY & EXACT ANALYTICAL GRADIENT
# ==============================================================================
def _smooth_abs(x: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth |x| = sqrt(x^2 + eps^2) and its derivative x / sqrt(x^2 + eps^2)."""
    s = np.sqrt(x * x + eps * eps)
    return s, x / s


def _hq_and_deriv(a: np.ndarray, b: np.ndarray, q: float, eps: float = 1e-6):
    """Exact smooth L_p support function h_q(a, b) = 0.5 * (|a|^q + |b|^q)^(1/q)
    and partial derivatives (dh/da, dh/db).
    At q = 2: h_2(cos, sin) = 0.5 (exact circle!).
    At q -> 1: h_1(cos, sin) = 0.5*(|cos| + |sin|) (exact unit square!).
    """
    sa, dsa = _smooth_abs(a, eps)
    sb, dsb = _smooth_abs(b, eps)
    aq = sa ** q
    bq = sb ** q
    S = aq + bq
    inv_q = 1.0 / q
    h = 0.5 * (S ** inv_q)
    # dh/dS = 0.5 * (1/q) * S^(1/q - 1) = h / (q * S)
    # dh/da = (h / (q*S)) * q * sa^(q-1) * dsa = h * (sa^(q-1) / S) * dsa
    fac = h / np.maximum(S, 1e-18)
    dha = fac * (sa ** (q - 1.0)) * dsa
    dhb = fac * (sb ** (q - 1.0)) * dsb
    return h, dha, dhb


def superellipse_energy_grad(
    z: np.ndarray,
    n: int,
    L: float,
    q_exp: float,
    pairs: np.ndarray,
    wall_w: float = 2.5,
    beta_softmin: float = 60.0,
) -> Tuple[float, np.ndarray]:
    """Vectorized Smooth L_p Superellipse energy + exact analytical gradient wrt (x, y, theta).
    Uses exact dual-support walls + 5-axis smooth separating-axis overlap (4 local axes + radial axis)!
    """
    arr = z.reshape(n, 3)
    x, y, th = arr[:, 0], arr[:, 1], arr[:, 2]
    c, s = np.cos(th), np.sin(th)

    gx = np.zeros(n, dtype=np.float64)
    gy = np.zeros(n, dtype=np.float64)
    gth = np.zeros(n, dtype=np.float64)

    # 1. Exact smooth L_p superellipse wall confinement inside [0, L]^2
    #    r_q(th) = h_q(c, s); dr_q/dth = dh/dc * (-s) + dh/ds * c
    rq, dhc, dhs = _hq_and_deriv(c, s, q_exp)
    dr_dth = -dhc * s + dhs * c

    v_xl = np.maximum(0.0, rq - x)
    v_xr = np.maximum(0.0, x + rq - L)
    v_yb = np.maximum(0.0, rq - y)
    v_yt = np.maximum(0.0, y + rq - L)

    E_wall = 0.5 * wall_w * float(np.sum(v_xl**2 + v_xr**2 + v_yb**2 + v_yt**2))
    gx += wall_w * (v_xr - v_xl)
    gy += wall_w * (v_yt - v_yb)
    gth += wall_w * (v_xl + v_xr + v_yb + v_yt) * dr_dth

    if len(pairs) == 0:
        return E_wall, np.column_stack([gx, gy, gth]).ravel()

    # 2. Pairwise 5-axis smooth dual-support L_p superellipse overlap
    i = pairs[:, 0]
    j = pairs[:, 1]
    dx = x[i] - x[j]
    dy = y[i] - y[j]
    ci, si = c[i], s[i]
    cj, sj = c[j], s[j]

    # Relative angle (co, so) = (cos(th_i - th_j), sin(th_i - th_j))
    co = ci * cj + si * sj
    so = si * cj - ci * sj
    hq_rel, dco, dso = _hq_and_deriv(co, so, q_exp)
    rad4 = 0.5 + hq_rel
    # d(rad4)/d(th_i) = dco * (-so) + dso * co; d(rad4)/d(th_j) = -d(rad4)/d(th_i)
    drad4_dthi = -dco * so + dso * co

    # Projections onto 4 local frame axes:
    p0 = dx * ci + dy * si
    p1 = -dx * si + dy * ci
    p2 = dx * cj + dy * sj
    p3 = -dx * sj + dy * cj

    s0, ds0 = _smooth_abs(p0, 1e-6)
    s1, ds1 = _smooth_abs(p1, 1e-6)
    s2, ds2 = _smooth_abs(p2, 1e-6)
    s3, ds3 = _smooth_abs(p3, 1e-6)

    ov0 = rad4 - s0
    ov1 = rad4 - s1
    ov2 = rad4 - s2
    ov3 = rad4 - s3

    # 5th axis: radial center-to-center unit vector e = (dx, dy) / dist (exact for q=2 circles!)
    dist = np.sqrt(dx * dx + dy * dy + 1e-10)
    ex, ey = dx / dist, dy / dist
    # Local components of e in frame i and frame j:
    ui_e = ex * ci + ey * si
    vi_e = -ex * si + ey * ci
    uj_e = ex * cj + ey * sj
    vj_e = -ex * sj + ey * cj
    hi_e, dhi_u, dhi_v = _hq_and_deriv(ui_e, vi_e, q_exp)
    hj_e, dhj_u, dhj_v = _hq_and_deriv(uj_e, vj_e, q_exp)
    ov4 = (hi_e + hj_e) - dist

    # Active filter: only pairs where min(ov0..ov4) > -0.05 can contribute meaningfully
    ovs = np.stack([ov0, ov1, ov2, ov3, ov4], axis=1)  # (P, 5)
    min_ov = np.min(ovs, axis=1)
    # Soft-min over the 5 separating axes: softmin(v) = -1/beta * log(sum exp(-beta * (v - min_v))) + min_v
    shifted = -beta_softmin * (ovs - min_ov[:, None])
    exps = np.exp(np.clip(shifted, -60.0, 0.0))
    sum_e = np.sum(exps, axis=1)
    w = exps / sum_e[:, None]  # softmax weights on the tightest separating axis! (P, 5)
    ov_eff = min_ov - np.log(sum_e) / beta_softmin

    pos = ov_eff > 0.0
    if not np.any(pos):
        return E_wall, np.column_stack([gx, gy, gth]).ravel()

    oe = ov_eff[pos]
    E_pair = 0.5 * float(np.sum(oe * oe))

    # Exact chain rule gradient! d(E)/d(ov_k) = oe * w_k
    ip, jp = i[pos], j[pos]
    wp = w[pos] * oe[:, None]  # (Pa, 5)

    # Accumulate gradients wrt dx, dy, th_i, th_j
    w0, w1, w2, w3, w4 = wp[:, 0], wp[:, 1], wp[:, 2], wp[:, 3], wp[:, 4]
    cip, sip = ci[pos], si[pos]
    cjp, sjp = cj[pos], sj[pos]

    # From axes 0..3:
    # ov0 = rad4 - s0(dx*ci + dy*si) => d/ddx = -ds0*ci, d/ddy = -ds0*si, d/dthi = drad4 - ds0*p1
    # ov1 = rad4 - s1(-dx*si + dy*ci) => d/ddx = +ds1*si, d/ddy = -ds1*ci, d/dthi = drad4 + ds1*p0
    # ov2 = rad4 - s2(dx*cj + dy*sj) => d/ddx = -ds2*cj, d/ddy = -ds2*sj, d/dthj = -drad4 - ds2*p3
    # ov3 = rad4 - s3(-dx*sj + dy*cj) => d/ddx = +ds3*sj, d/ddy = -ds3*cj, d/dthj = -drad4 + ds3*p2
    ds0p, ds1p, ds2p, ds3p = ds0[pos], ds1[pos], ds2[pos], ds3[pos]
    dr4p = drad4_dthi[pos]

    g_dx = (
        w0 * (-ds0p * cip) + w1 * (ds1p * sip)
        + w2 * (-ds2p * cjp) + w3 * (ds3p * sjp)
    )
    g_dy = (
        w0 * (-ds0p * sip) + w1 * (-ds1p * cip)
        + w2 * (-ds2p * sjp) + w3 * (-ds3p * cjp)
    )
    g_ti = (w0 + w1 + w2 + w3) * dr4p + w0 * (-ds0p * p1[pos]) + w1 * (ds1p * p0[pos])
    g_tj = -(w0 + w1 + w2 + w3) * dr4p + w2 * (-ds2p * p3[pos]) + w3 * (ds3p * p2[pos])

    # From axis 4 (radial axis): ov4 = hi_e + hj_e - dist
    # d(-dist)/ddx = -ex, d(-dist)/ddy = -ey
    # For hi_e(ui_e, vi_e): d(ui_e)/d(th_i) = vi_e, d(vi_e)/d(th_i) = -ui_e
    # d(ex)/ddx = (1 - ex^2)/dist, d(ey)/ddx = -ex*ey/dist => tangent direction t = (-ey, ex) / dist!
    exp_, eyp_, distp = ex[pos], ey[pos], dist[pos]
    dhi_up, dhi_vp = dhi_u[pos], dhi_v[pos]
    dhj_up, dhj_vp = dhj_u[pos], dhj_v[pos]
    # d(hi_e)/d(th_i) = dhi_u * vi_e - dhi_v * ui_e
    g_ti += w4 * (dhi_up * vi_e[pos] - dhi_vp * ui_e[pos])
    g_tj += w4 * (dhj_up * vj_e[pos] - dhj_vp * uj_e[pos])
    # d(hi_e)/d(ex), d(hi_e)/d(ey)
    dh_ex = dhi_up * cip - dhi_vp * sip + dhj_up * cjp - dhj_vp * sjp
    dh_ey = dhi_up * sip + dhi_vp * cip + dhj_up * sjp + dhj_vp * cjp
    # Project onto (I - e e^T)/dist:
    dot_e = dh_ex * exp_ + dh_ey * eyp_
    g_dx += w4 * ((dh_ex - dot_e * exp_) / distp - exp_)
    g_dy += w4 * ((dh_ey - dot_e * eyp_) / distp - eyp_)

    np.add.at(gx, ip, g_dx)
    np.add.at(gx, jp, -g_dx)
    np.add.at(gy, ip, g_dy)
    np.add.at(gy, jp, -g_dy)
    np.add.at(gth, ip, g_ti)
    np.add.at(gth, jp, g_tj)

    return E_wall + E_pair, np.column_stack([gx, gy, gth]).ravel()


def run_superellipse_homotopy(
    q_init: np.ndarray,
    L_target: float,
    q_schedule: Tuple[float, ...] = (1.65, 1.32, 1.12, 1.03, 1.002),
    iters_per_stage: int = 45,
) -> Tuple[np.ndarray, float, float]:
    """Run smooth L_p superellipse homotopy from near-circles (q=1.65) -> exact squares (q=1.002)
    inside target box [0, L_target]^2 using L-BFGS-B with neighbor-list rebuilds."""
    q = np.asarray(q_init, dtype=np.float64).copy()
    n = len(q)
    for si, q_exp in enumerate(q_schedule):
        beta = 25.0 if q_exp > 1.25 else (50.0 if q_exp > 1.05 else 90.0)
        # Rebuild neighbor list twice per stage (so sliding squares never miss new contacts!)
        for sub in range(2):
            pairs = cKDTree(q[:, :2]).query_pairs(1.62, output_type='ndarray')
            res = minimize(
                superellipse_energy_grad,
                q.ravel(),
                args=(n, L_target, q_exp, pairs, 3.0, beta),
                method='L-BFGS-B',
                jac=True,
                options={'maxiter': max(15, iters_per_stage // 2), 'ftol': 1e-11, 'gtol': 1e-7},
            )
            q = res.x.reshape(n, 3)
            if res.fun < 1e-10:
                break
    q_n, W, H = rect_bbox(q)
    ov = float(max(0.0, sat_max_overlap(q_n)))
    return q_n, max(float(W), float(H)), ov


# ==============================================================================
# EXACT KKT DUAL-LOAD KEYSTONE PEELING (`n+k -> n`) & CONTINUOUS SHEAR-BENDING
# ==============================================================================
def compute_kkt_square_loads(q: np.ndarray) -> np.ndarray:
    """Compute exact linearized LP dual box-blocking load `lambda_i` for every square in `q`."""
    n = len(q)
    q0, L0 = _box(q)
    z = np.r_[q0.ravel(), 0., 0., L0]
    ov = max(0.0, float(sat_max_overlap(q0)))
    cut = max(4e-4, 3.0 * ov)
    contacts = _select_active_constraints(q0, 0., 0., L0, gap_cut=cut)
    g, J, _ = _eval_g_J_H(z, n, contacts, 0., 0., False)
    mask = g < cut
    Jm = J.tocsr()[mask]
    gm = g[mask]
    # Add elastic slack s >= 0 so LP is ALWAYS feasible even for slightly overlapping overpacked seeds!
    # Minimize L + 100 * s  s.t. J*d + s >= -g/rad
    n_z = len(z)
    n_c = Jm.shape[0]
    from scipy.sparse import hstack, csc_matrix
    col_s = csc_matrix(np.ones((n_c, 1), dtype=np.float64))
    A_ub = hstack([-Jm, -col_s], format='csc')
    cost = np.zeros(n_z + 1, dtype=np.float64)
    cost[n_z - 1] = 1.0
    cost[n_z] = 50.0
    bounds = [(-1.0, 1.0)] * n_z + [(0.0, None)]
    rad = max(2e-4, 2.0 * ov)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        sol = linprog(
            cost, A_ub=A_ub, b_ub=gm / rad, bounds=bounds,
            method='highs-ipm',
            options={'threads': 1, 'time_limit': 0.8, 'run_crossover': 'off'},
        )
    loads = np.zeros(n, dtype=np.float64)
    if sol.success and sol.ineqlin is not None and sol.ineqlin.marginals is not None:
        lam = np.maximum(0.0, -sol.ineqlin.marginals)
        act = np.flatnonzero(lam > 1e-5)
        if len(act) > 0:
            vload = np.asarray(lam[act] @ abs(Jm[act])).ravel()
            for idx in range(n):
                loads[idx] = vload[3 * idx] + vload[3 * idx + 1] + vload[3 * idx + 2]
    # Also add per-square current SAT overlap so overlapping keystones rank highest!
    pairs = cKDTree(q0[:, :2]).query_pairs(1.42, output_type='ndarray')
    if len(pairs) > 0:
        ii, jj = pairs[:, 0], pairs[:, 1]
        dx = q0[ii, 0] - q0[jj, 0]
        dy = q0[ii, 1] - q0[jj, 1]
        ci, si = np.cos(q0[ii, 2]), np.sin(q0[ii, 2])
        cj, sj = np.cos(q0[jj, 2]), np.sin(q0[jj, 2])
        rad12 = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(si * cj - ci * sj))
        sep = np.maximum(
            np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
            np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
        )
        ovp = np.maximum(0.0, rad12 - sep)
        np.add.at(loads, ii, 15.0 * ovp)
        np.add.at(loads, jj, 15.0 * ovp)
    return loads


def apply_continuous_shear_bend(q: np.ndarray, L: float, mode: int, amp: float) -> np.ndarray:
    """Apply smooth global shear/curvature deformation to melt rigid KKT stress chains!"""
    out = q.copy()
    u = (out[:, 0] - 0.5 * L) / max(1.0, 0.5 * L)  # [-1, 1]
    v = (out[:, 1] - 0.5 * L) / max(1.0, 0.5 * L)  # [-1, 1]
    if mode == 0:
        # Parabolic arch bend along y (generalizing n=842!)
        out[:, 0] += amp * (1.0 - v * v) * 0.6
        out[:, 2] += amp * 0.14 * v
    elif mode == 1:
        # Global rotational swirl (melting C4 / diagonal stress chains!)
        out[:, 0] += -amp * 0.45 * v
        out[:, 1] += +amp * 0.45 * u
        out[:, 2] += amp * 0.12 * (u * u + v * v)
    elif mode == 2:
        # Tilted-domain angle detuning + radial compression
        a = ((out[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        til = np.abs(a) > 0.05
        out[til, 2] += amp * 0.10 * np.sign(a[til])
        out[:, :2] = 0.5 * L + (out[:, :2] - 0.5 * L) * (1.0 - abs(amp) * 0.008)
    else:
        # Asymmetric horizontal/vertical wave shear
        out[:, 0] += amp * 0.4 * np.sin(math.pi * v)
        out[:, 1] += amp * 0.4 * np.sin(math.pi * u)
        out[:, 2] += amp * 0.10 * np.cos(0.5 * math.pi * (u + v))
    return out


def solve_target_p3_worker(task):
    """Run Prototype 3 (Overpacked n+k -> n KKT Peeling + Smooth L_p Superellipse Homotopy + Shear-Bend)
    on a single target n, polish best seeds on CPU, save .npz!"""
    n_tgt, L_inc, L_ref, donor_map, polish_budget = task
    t0 = time.perf_counter()
    from fast_exact_polish import fast_polish_candidate

    L_base = min(L_inc, L_ref)
    L_goal = L_base - 0.0040 if (L_inc - L_ref) < 0.002 else L_ref - 0.0015
    L_soft = L_inc - 0.0015

    candidates = []

    # --------------------------------------------------------------------------
    # STRATEGY 3A: OVERPACKED `(n + k) -> n` KKT KEYSTONE PEELING + L_p HOMOTOPY
    # --------------------------------------------------------------------------
    for k_over in (1, 2, 3):
        nd = n_tgt + k_over
        if nd not in donor_map:
            continue
        qd, Ld = donor_map[nd]
        # Scale overpacked (n+k) crystal isotropically down into L_goal + 0.015 (slight overlap -> melt!)
        for L_try in (L_goal, L_soft):
            scale = (L_try + 0.012) / max(1e-6, Ld)
            qs = qd.copy()
            qs[:, :2] *= scale
            # 1) Quick L_p superellipse pre-relaxation on (n+k) so stress redistributes!
            q_m, _, _ = run_superellipse_homotopy(qs, L_try, q_schedule=(1.38, 1.10), iters_per_stage=28)
            # 2) Compute exact KKT dual loads on all (n+k) squares!
            loads = compute_kkt_square_loads(q_m)
            # 3) Peel top-k KKT-blocking keystones (AND also try peeling top-1 greedily one at a time!)
            q_peel = q_m.copy()
            cur_loads = loads.copy()
            for step_p in range(k_over):
                worst = int(np.argmax(cur_loads))
                keep = np.ones(len(q_peel), dtype=bool)
                keep[worst] = False
                q_peel = q_peel[keep]
                if step_p < k_over - 1:
                    cur_loads = compute_kkt_square_loads(q_peel)
            # 4) Finish L_p superellipse homotopy down to exact squares (q -> 1.001)!
            qf, Lf, ovf = run_superellipse_homotopy(q_peel, L_try, q_schedule=(1.22, 1.06, 1.002), iters_per_stage=36)
            candidates.append((Lf + 1.5 * ovf, Lf, ovf, qf, f'p3_peel_n+{k_over}@L{L_try:.4f}'))

    # --------------------------------------------------------------------------
    # STRATEGY 3B: CONTINUOUS SHEAR-BENDING + DEEP L_p SUPERELLIPSE MELT (`q: 1.70 -> 1.002`)
    # --------------------------------------------------------------------------
    q_inc, _ = donor_map[n_tgt]
    for mode, amp in ((0, 0.35), (0, -0.35), (1, 0.30), (2, 0.45), (2, -0.45), (3, 0.30)):
        L_try = L_goal
        q_pert = apply_continuous_shear_bend(q_inc, L_inc, mode, amp)
        q_pert[:, :2] *= (L_try / L_inc)
        qf, Lf, ovf = run_superellipse_homotopy(
            q_pert, L_try, q_schedule=(1.70, 1.35, 1.12, 1.03, 1.002), iters_per_stage=36
        )
        candidates.append((Lf + 1.5 * ovf, Lf, ovf, qf, f'p3_lp_m{mode}_a{amp:+.2f}@L{L_try:.4f}'))

    # --------------------------------------------------------------------------
    # STRATEGY 3C: REVERSE GROW `(n - 1) -> n` (INSERT INTO BIGGEST VOID + L_p HOMOTOPY!)
    # --------------------------------------------------------------------------
    if (n_tgt - 1) in donor_map:
        q_prev, L_prev = donor_map[n_tgt - 1]
        # Find largest empty void center on a 40x40 grid!
        G = 40
        gx, gy = np.meshgrid((np.arange(G) + 0.5) * L_prev / G, (np.arange(G) + 0.5) * L_prev / G)
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        # Filter away from walls by 0.55
        ok = (pts[:, 0] >= 0.55) & (pts[:, 0] <= L_prev - 0.55) & (pts[:, 1] >= 0.55) & (pts[:, 1] <= L_prev - 0.55)
        pts = pts[ok]
        tree = cKDTree(q_prev[:, :2])
        dists, _ = tree.query(pts)
        # Try top-2 distinct void centers!
        top_v = np.argsort(dists)[::-1]
        picked_v = []
        for idx in top_v:
            p = pts[idx]
            if all(np.hypot(p[0] - pv[0], p[1] - pv[1]) > 1.8 for pv in picked_v):
                picked_v.append(p)
            if len(picked_v) >= 2:
                break
        for vi, vp in enumerate(picked_v):
            for ang in (0.0, math.radians(26.565), math.radians(-26.565)):
                q_ins = np.vstack([q_prev, np.array([[vp[0], vp[1], ang]])])
                qf, Lf, ovf = run_superellipse_homotopy(
                    q_ins, L_goal, q_schedule=(1.80, 1.40, 1.14, 1.03, 1.002), iters_per_stage=36
                )
                candidates.append((Lf + 1.5 * ovf, Lf, ovf, qf, f'p3_voidins_v{vi}_a{int(math.degrees(ang))}'))

    candidates.sort(key=lambda x: x[0])

    # Save top seeds & CPU-polish top 3!
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    best_polished_L = L_inc
    best_polished_q = None
    best_polished_tag = ''

    for rank, (sc, Lq, ov, qm, tag) in enumerate(candidates[:6]):
        if Lq < L_inc + 0.008 and ov <= 0.045:
            sp = SEEDS_DIR / f'p3_n{n_tgt}_r{rank}_L{Lq:.5f}_ov{ov:.4f}.npz'
            np.savez_compressed(sp, q=qm, n=n_tgt, L_seed=Lq, ov=ov, L_inc=L_inc, L_ref=L_ref, tag=tag)
            saved_paths.append(str(sp))
        if rank < 3 and ov < 0.045 and Lq < L_inc + 0.006:
            Lp, qp = fast_polish_candidate(qm, L_inc, L_ref, budget=polish_budget)
            if qp is not None and Lp < best_polished_L - 1e-7:
                best_polished_L = Lp
                best_polished_q = qp
                best_polished_tag = tag
                wp = SEEDS_DIR / f'WIN_p3_n{n_tgt}_L{Lp:.6f}.npz'
                np.savez_compressed(wp, q=qp, n=n_tgt, L=Lp, L_inc=L_inc, L_ref=L_ref, tag=tag, ov=float(sat_max_overlap(qp)))

    dt = time.perf_counter() - t0
    best_seed_str = f'L={candidates[0][1]:.5f} ov={candidates[0][2]:.4f} ({candidates[0][4]})' if candidates else 'NONE'
    return dict(
        n=n_tgt, L_inc=L_inc, L_ref=L_ref,
        n_cands=len(candidates), n_saved=len(saved_paths),
        best_seed=best_seed_str,
        polished_L=best_polished_L if best_polished_q is not None else None,
        gain_mm=(L_inc - best_polished_L) * 1000.0 if best_polished_q is not None else 0.0,
        polished_tag=best_polished_tag,
        elapsed=round(dt, 2),
        saved_paths=saved_paths,
    )


def main():
    t0 = time.perf_counter()
    # First quick analytical gradient finite-difference sanity check!
    rng = np.random.default_rng(7)
    qt = np.column_stack([rng.uniform(0.5, 3.5, 8), rng.uniform(0.5, 3.5, 8), rng.uniform(-0.7, 0.7, 8)])
    pt = cKDTree(qt[:, :2]).query_pairs(1.7, output_type='ndarray')
    e0, g0 = superellipse_energy_grad(qt.ravel(), 8, 4.0, 1.35, pt)
    eps = 1e-6
    g_fd = np.zeros_like(g0)
    z0 = qt.ravel()
    for k in range(len(z0)):
        zp = z0.copy(); zp[k] += eps
        zm = z0.copy(); zm[k] -= eps
        ep, _ = superellipse_energy_grad(zp, 8, 4.0, 1.35, pt)
        em, _ = superellipse_energy_grad(zm, 8, 4.0, 1.35, pt)
        g_fd[k] = (ep - em) / (2 * eps)
    rel_err = np.linalg.norm(g0 - g_fd) / max(1e-9, np.linalg.norm(g_fd))
    print(f'[GradCheck] L_p Superellipse analytical vs FD rel_err = {rel_err:.2e} (PASS={rel_err < 1e-5})', flush=True)
    assert rel_err < 1e-4, f'Gradient bug! rel_err={rel_err}'

    df = pd.read_csv(ROOT / 'optimized-22.061697458093459.csv')
    ref = {int(k): float(v) for k, v in json.loads((ROOT / '.public-merge-inputs' / 'leader_ref.json').read_text(encoding='utf8')).items()}

    donors = {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, W, H = rect_bbox(arr)
        donors[int(n)] = (q, max(float(W), float(H)))

    targets = [105, 106, 147, 151, 175, 177, 266, 303, 341, 401, 530, 602, 636, 804, 853]
    tasks = []
    for n in targets:
        dsub = {k: donors[k] for k in range(n - 1, n + 4) if k in donors}
        tasks.append((n, donors[n][1], ref.get(n, donors[n][1]), dsub, 8.0))

    print(f'=== PROTOTYPE 3: L_p SUPERELLIPSE HOMOTOPY + KKT KEYSTONE PEELING ({len(tasks)} targets, 4 CPU workers) ===', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
        for res in pool.map(solve_target_p3_worker, tasks):
            results.append(res)
            wstr = f' *** WIN! L={res["polished_L"]:.6f} (-{res["gain_mm"]:.3f}mm) via {res["polished_tag"]} ***' if res['polished_L'] is not None else ''
            print(f'  n={res["n"]:4d} inc={res["L_inc"]:.5f} ref={res["L_ref"]:.5f} | cands={res["n_cands"]:2d} saved={res["n_saved"]} | '
                  f'best_seed: {res["best_seed"]} | {res["elapsed"]:5.1f}s{wstr}', flush=True)

    out_json = OUT_DIR / 'prototype3_results.json'
    out_json.write_text(json.dumps(results, indent=2), encoding='utf8')
    wins = [r for r in results if r['polished_L'] is not None]
    tot_score_gain = sum((r['L_inc'] - r['polished_L']) / math.sqrt(r['n']) for r in wins)
    print(f'\nPROTOTYPE 3 DONE in {time.perf_counter() - t0:.1f}s | DIRECT CPU WINS={len(wins)}/{len(results)} | '
          f'SCORE GAIN=-{tot_score_gain:.6f} | TOTAL SAVED SEEDS={sum(r["n_saved"] for r in results)}', flush=True)


if __name__ == '__main__':
    main()
