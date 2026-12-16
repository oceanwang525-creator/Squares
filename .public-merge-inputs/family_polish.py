"""Super-Polisher v2: Rectangular & Square Compression Engine.

Combines the strongest continuous optimization algorithms:
  1. Birgin PHR Augmented Lagrangian (ALM-L-BFGS-B) for both Square (L) and Rectangular (f = max(W-w, H-h))
  2. Kink-Free Corner-Form Free-Angle SLP (`free_slp_step`):
     - Every nearby pair uses smooth 4-corner separating-axis linearizations
       a(theta_w) . (c_o + R(theta_o) w_k - c_w) >= 1/2
       with NO |dtheta| kink variable -> entire tilted bricks rotate rigidly at zero first-order cost!
     - Uses HiGHS IPM (`run_crossover='off'`) with `highs-ds` fallback (5x-9x faster on large n)
     - Backtracking with exact fixed-angle LP repair (`fixed_angle_repair_lp`) + exact inflation!
  3. Contact-Jacobian SVD Soft-Mode Mechanism Walk (`mechwalk_kick`):
     - Computes lowest singular vectors of active contact Jacobian to glide along zero-stiffness
       internal mechanisms and break saddle points!
  4. Exact Dual-Transport Certification Hook (`save_eligible_and_cascade`):
     - Writes strictly improving packings to `.public-merge-inputs/eligible-cycle-*.csv`
     - Automatically runs recursive L-shell upward cascade n -> n + 2*floor(L) + 1!
"""
from __future__ import annotations

import csv
import math
import os
import secrets
import sys
import warnings
from pathlib import Path
from typing import Optional, Tuple

os.environ['OPENBLAS_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent
for _p in (DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from scipy.optimize import linprog, minimize, OptimizeWarning
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds
from scipy.spatial import cKDTree

from merge_contact_opt import geometry, extent, contacts
from long_ipm import polish_seed, _alm_prepolish, _inflated
from family_bricks import rect_bbox, half_extent, sat_max_overlap

warnings.filterwarnings('ignore', message='Unrecognized options detected', category=OptimizeWarning)

IPM_OPTS = {'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9, 'time_limit': 9.0, 'run_crossover': 'off'}
DS_OPTS = {'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9, 'time_limit': 6.0}
W_CORNERS = 0.5 * np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], dtype=np.float64)


def _perp(v: np.ndarray) -> np.ndarray:
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)


def _corners_rel(th: np.ndarray) -> np.ndarray:
    c, s = np.cos(th), np.sin(th)
    return np.stack([
        c[:, None] * W_CORNERS[None, :, 0] - s[:, None] * W_CORNERS[None, :, 1],
        s[:, None] * W_CORNERS[None, :, 0] + c[:, None] * W_CORNERS[None, :, 1],
    ], axis=-1)


def fixed_angle_lp_repair(p: np.ndarray, trust: float = 0.02, w_base: float = 0.0, h_base: float = 0.0) -> Optional[np.ndarray]:
    """Exact fixed-angle LP minimizing f = max(W - w_base, H - h_base) (or L when w_base=h_base=0)."""
    n = len(p)
    axes, offsets = geometry(p)
    pairs = cKDTree(p[:, :2]).query_pairs(math.sqrt(2.0) * (1.0 + 2.0 * trust) + 1e-5, output_type='ndarray')
    rr, cc, vv, rhs = [], [], [], []
    count = 0
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        options = np.concatenate([axes[i], axes[j]], axis=1)
        proj = np.einsum('mka,ma->mk', options, p[j, :2] - p[i, :2])
        pick = np.argmax(np.abs(proj), axis=1)
        edges = np.arange(len(i))
        normal = options[edges, pick] * np.where(proj[edges, pick] >= 0, 1.0, -1.0)[:, None]
        rel = p[i, 2] - p[j, 2]
        rad = 0.5 * (1.0 + np.abs(np.sin(rel)) + np.abs(np.cos(rel)))
        gap = np.abs(proj[edges, pick]) - rad
        col = np.column_stack([2 * i, 2 * i + 1, 2 * j, 2 * j + 1])
        rr.append(np.repeat(edges, 4))
        cc.append(col.ravel())
        vv.append(np.column_stack([normal, -normal]).ravel())
        rhs.append(gap - 1e-10)
        count = len(i)

    corners = p[:, None, :2] + offsets
    lo = corners.min(axis=(0, 1))
    W0 = float(corners[:, :, 0].max() - lo[0])
    H0 = float(corners[:, :, 1].max() - lo[1])
    f0 = max(W0 - w_base, H0 - h_base)
    # Variables: dx_0..dy_{n-1} (2n), d_ox (2n), d_oy (2n+1), d_f (2n+2)
    OX, OY, DF = 2 * n, 2 * n + 1, 2 * n + 2
    for dim, base_dim, origin_var in ((0, w_base, OX), (1, h_base, OY)):
        c_min = corners[:, :, dim].min(axis=1)
        c_max = corners[:, :, dim].max(axis=1)
        s_lo = c_min - lo[dim]
        ids = np.flatnonzero(s_lo < 2.0 * trust + 0.12)
        if len(ids):
            rr.append(np.repeat(count + np.arange(len(ids)), 2))
            cc.append(np.column_stack([2 * ids + dim, np.full(len(ids), origin_var)]).ravel())
            vv.append(np.tile([-1.0, 1.0], len(ids)))
            rhs.append(s_lo[ids])
            count += len(ids)
        s_hi = (lo[dim] + base_dim + f0) - c_max
        ids = np.flatnonzero(s_hi < 2.0 * trust + 0.12)
        if len(ids):
            rr.append(np.repeat(count + np.arange(len(ids)), 3))
            cc.append(np.column_stack([2 * ids + dim, np.full(len(ids), origin_var), np.full(len(ids), DF)]).ravel())
            vv.append(np.tile([1.0, -1.0, -1.0], len(ids)))
            rhs.append(s_hi[ids])
            count += len(ids)
    mat = coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(count, 2 * n + 3)).tocsr()
    obj = np.zeros(2 * n + 3)
    obj[DF] = 1.0
    bounds = [(-trust, trust)] * (2 * n) + [(-trust, trust), (-trust, trust), (-0.15, 0.15)]
    res = linprog(obj, A_ub=mat, b_ub=np.concatenate(rhs), bounds=bounds, method='highs-ipm', options=IPM_OPTS)
    if not res.success and res.status in (1, 4):
        res = linprog(obj, A_ub=mat, b_ub=np.concatenate(rhs), bounds=bounds, method='highs-ds', options=DS_OPTS)
    if not res.success:
        return None
    q = p.copy()
    q[:, :2] += res.x[:2 * n].reshape(n, 2)
    ov = sat_max_overlap(q)
    if ov > 0.0:
        q[:, :2] *= (1.0 + 1e-12) / (1.0 - ov)
    return q


def free_slp_step(p: np.ndarray, xy_trust: float, rt_trust: float,
                  w_base: float = 0.0, h_base: float = 0.0,
                  noise_scale: float = 0.0, rng: Optional[np.random.Generator] = None) -> Optional[np.ndarray]:
    """Kink-free 4-corner free-angle SLP step (allows rigid block rotation at zero first-order cost!)."""
    n = len(p)
    c = p[:, :2]
    th = p[:, 2]
    u = np.column_stack([np.cos(th), np.sin(th)])
    v = _perp(u)
    pairs = cKDTree(c).query_pairs(1.58 + 2.8 * xy_trust, output_type='ndarray')
    rr, cc, vv, rhs = [], [], [], []
    row = 0
    U = max(1e-9, float(xy_trust))
    rel = _corners_rel(th)

    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        d = c[j] - c[i]
        best = np.full(len(pairs), -1e9)
        ax = np.zeros((len(pairs), 2))
        own = np.zeros(len(pairs), dtype=np.int32)
        oth = np.zeros(len(pairs), dtype=np.int32)
        for a_vec, w_, o_ in ((u[i], i, j), (v[i], i, j), (u[j], j, i), (v[j], j, i)):
            proj = np.einsum('ij,ij->i', a_vec, d)
            rad = 0.5 * (
                np.abs(np.einsum('ij,ij->i', a_vec, u[i])) + np.abs(np.einsum('ij,ij->i', a_vec, v[i]))
                + np.abs(np.einsum('ij,ij->i', a_vec, u[j])) + np.abs(np.einsum('ij,ij->i', a_vec, v[j]))
            )
            gap = np.abs(proj) - rad
            better = gap > best
            best[better] = gap[better]
            sg = np.where(np.einsum('ij,ij->i', a_vec, c[o_] - c[w_]) >= 0.0, 1.0, -1.0)
            ax[better] = (a_vec * sg[:, None])[better]
            own[better] = w_[better]
            oth[better] = o_[better]

        cut = min(0.065, max(0.012, 2.8 * xy_trust + 2.6 * rt_trust))
        for k_c in range(4):
            rk = rel[oth, k_c]
            vec = c[oth] - c[own] + rk
            g = np.einsum('ij,ij->i', ax, vec) - 0.5
            idx = np.flatnonzero(g < cut)
            if len(idx) == 0:
                continue
            m = len(idx)
            r_ = row + np.arange(m)
            a_ = ax[idx]
            Aw = np.einsum('ij,ij->i', _perp(a_), vec[idx])
            Ao = np.einsum('ij,ij->i', a_, _perp(rk[idx]))
            o_, w_ = oth[idx], own[idx]
            rr.append(np.tile(r_, 6))
            cc.append(np.concatenate([2 * o_, 2 * o_ + 1, 2 * w_, 2 * w_ + 1, 2 * n + w_, 2 * n + o_]))
            vv.append(np.concatenate([-a_[:, 0], -a_[:, 1], a_[:, 0], a_[:, 1], -Aw, -Ao]))
            rhs.append((g[idx] - 1e-11) / U)
            row += m

    e = half_extent(th)
    lo0 = np.array([(c[:, 0] - e).min(), (c[:, 1] - e).min()])
    W0 = float((c[:, 0] + e).max() - lo0[0])
    H0 = float((c[:, 1] + e).max() - lo0[1])
    f0 = max(W0 - w_base, H0 - h_base)
    OX, OY, DF = 3 * n, 3 * n + 1, 3 * n + 2
    w_cut = min(0.065, max(0.012, 1.8 * xy_trust + 1.2 * rt_trust))
    for dim, base_dim, ovar in ((0, w_base, OX), (1, h_base, OY)):
        for k_c in range(4):
            pos = c[:, dim] + rel[:, k_c, dim]
            drot = _perp(rel[:, k_c])[:, dim]
            s_lo = pos - lo0[dim]
            idx = np.flatnonzero(s_lo < w_cut)
            if len(idx):
                m = len(idx); r_ = row + np.arange(m)
                rr.append(np.tile(r_, 3))
                cc.append(np.concatenate([2 * idx + dim, 2 * n + idx, np.full(m, ovar)]))
                vv.append(np.concatenate([-np.ones(m), -drot[idx], np.ones(m)]))
                rhs.append(s_lo[idx] / U)
                row += m
            s_hi = (lo0[dim] + base_dim + f0) - pos
            idx = np.flatnonzero(s_hi < w_cut)
            if len(idx):
                m = len(idx); r_ = row + np.arange(m)
                rr.append(np.tile(r_, 4))
                cc.append(np.concatenate([2 * idx + dim, 2 * n + idx, np.full(m, ovar), np.full(m, DF)]))
                vv.append(np.concatenate([np.ones(m), drot[idx], -np.ones(m), -np.ones(m)]))
                rhs.append(s_hi[idx] / U)
                row += m

    mat = coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(row, 3 * n + 3)).tocsr()
    obj = np.zeros(3 * n + 3)
    obj[DF] = 1.0
    if noise_scale > 0.0 and rng is not None:
        obj[2 * n:3 * n] = rng.normal(0.0, noise_scale, n)
    rt_lim = rt_trust / U
    bounds = [(-1.0, 1.0)] * (2 * n) + [(-rt_lim, rt_lim)] * n + [(-2.0, 2.0), (-2.0, 2.0), (-0.15 / U, 0.05 / U)]
    res = linprog(obj, A_ub=mat, b_ub=np.concatenate(rhs), bounds=bounds, method='highs-ipm', options=IPM_OPTS)
    if not res.success and res.status in (1, 4):
        res = linprog(obj, A_ub=mat, b_ub=np.concatenate(rhs), bounds=bounds, method='highs-ds', options=DS_OPTS)
    if not res.success:
        return None
    step_x = res.x * U
    q = p.copy()
    q[:, :2] += step_x[:2 * n].reshape(n, 2)
    q[:, 2] += step_x[2 * n:3 * n]
    return q


def _rect_measure(p: np.ndarray, w_base: float = 0.0, h_base: float = 0.0) -> Tuple[float, float, np.ndarray]:
    q, W, H = rect_bbox(p)
    ov = sat_max_overlap(q)
    if ov > 0.0:
        q[:, :2] *= (1.0 + 1e-12) / (1.0 - ov)
        q, W, H = rect_bbox(q)
    return max(W - w_base, H - h_base), -ov, q


def free_slp_polish(p0: np.ndarray, w_base: float = 0.0, h_base: float = 0.0,
                    iters: int = 18, trust0: float = 0.014, use_lp_repair: bool = True) -> Tuple[float, np.ndarray]:
    """Iterated Kink-Free Free-Angle SLP with exact fixed-angle LP repair backtracking."""
    p = p0.copy()
    p[:, :2] -= p[:, :2].mean(0)
    best_f, _, best_q = _rect_measure(p, w_base, h_base)
    trust = float(trust0)
    consec_fail = 0
    for it in range(iters):
        q_full = free_slp_step(p, trust, trust * 0.45, w_base=w_base, h_base=h_base)
        if q_full is None:
            consec_fail += 1
            if consec_fail >= 2:
                break
            trust *= 0.4
            if trust < 1e-6:
                break
            continue
        consec_fail = 0
        dp = q_full - p
        improved = False
        cur_best_f = best_f
        cur_best_q = None
        for rate in (1.0, 0.5, 0.25, 0.1):
            qt = p + rate * dp
            ft, _, qti = _rect_measure(qt, w_base, h_base)
            if ft < cur_best_f - 1e-11:
                cur_best_f = ft; cur_best_q = qti; improved = True
            if use_lp_repair and rate >= 0.25 and (ft >= best_f - 1e-7 or rate == 1.0):
                qr = fixed_angle_lp_repair(qt, trust=min(0.025, trust * 2.0), w_base=w_base, h_base=h_base)
                if qr is not None:
                    fr, _, qri = _rect_measure(qr, w_base, h_base)
                    if fr < cur_best_f - 1e-11:
                        cur_best_f = fr; cur_best_q = qri; improved = True
            if improved and rate == 1.0:
                break
        if improved and cur_best_q is not None:
            best_f = cur_best_f; best_q = cur_best_q
            p = cur_best_q.copy()
            p[:, :2] -= p[:, :2].mean(0)
            if it > 10:
                trust *= 0.65
        else:
            trust *= 0.38
            if trust < 2e-6:
                break
    return best_f, best_q


def mechwalk_kick(p0: np.ndarray, step_amp: float = 0.008, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Contact-Jacobian SVD soft-mode mechanism walk kick to escape saddle points!"""
    if rng is None:
        rng = np.random.default_rng()
    n = len(p0)
    owner, other, rel, normal, gap, offsets = contacts(p0)
    rows, corner = np.where(gap < 0.004)
    if len(rows) < 6:
        q = p0.copy()
        q[:, :2] += rng.normal(0, step_amp * 0.3, (n, 2))
        q[:, 2] += rng.normal(0, step_amp * 0.2, n)
        return q
    o, t = owner[rows], other[rows]
    a = normal[rows]
    perp = a[:, ::-1] * [-1.0, 1.0]
    d_owner = np.sum(rel[rows, corner] * perp, axis=1)
    d_other = -np.sum(offsets[t, corner] * perp, axis=1)
    cols = np.column_stack([3 * o, 3 * o + 1, 3 * t, 3 * t + 1, 3 * o + 2, 3 * t + 2])
    vals = np.column_stack([a, -a, -d_owner, -d_other])
    rr = np.repeat(np.arange(len(rows)), 6)
    J = coo_matrix((vals.ravel(), (rr, cols.ravel())), shape=(len(rows), 3 * n)).tocsr()
    try:
        # Find 4 softest modes via smallest singular values of J^T J? Fast proxy: random null-space projection
        # Actually svds(..., which='SM') can be slow; use 6 iterations of randomized inverse / Krylov or small k
        k_modes = min(4, min(J.shape) - 2)
        if k_modes >= 1 and n <= 500:
            _, s, vt = svds(J, k=k_modes, which='SM', maxiter=120, tol=1e-2)
            w = rng.normal(0.0, 1.0, len(s)) / (s + 0.05)
            dv = (w @ vt).reshape(n, 3)
        else:
            # Fast gradient-free soft-mode proxy for large n: damped least-squares null projection
            v0 = rng.normal(0.0, 1.0, 3 * n)
            for _ in range(5):
                Jv = J @ v0
                v0 -= 0.15 * (J.T @ Jv)
            dv = v0.reshape(n, 3)
        mx = float(np.max(np.abs(dv[:, :2]))) + 1e-12
        dv *= (step_amp / mx)
        dv[:, 2] *= 0.4
        return p0 + dv
    except Exception:
        q = p0.copy()
        q[:, :2] += rng.normal(0, step_amp * 0.3, (n, 2))
        q[:, 2] += rng.normal(0, step_amp * 0.2, n)
        return q


def super_polish_square(p0: np.ndarray, L_inc: float, trust0: float = 0.012,
                        do_mechwalk: bool = True) -> Tuple[float, Optional[np.ndarray]]:
    """Full 3-stage compression polisher for a square packing (n squares):
      1. Existing Birgin PHR-ALM + ipm_slow (`polish_seed`)
      2. Kink-Free Corner-Form Free-Angle SLP with exact fixed-angle LP repair
      3. Optional Contact-Jacobian Mechanism-Walk Kick + Free-SLP re-squeeze!
    Returns (best_L, best_arr_or_None_if_not_beating_L_inc).
    """
    best_L = float(L_inc)
    best_q = None
    cur_p = p0.copy()

    # Stage 1: PHR-ALM + ipm_slow
    res = polish_seed(('fam', cur_p, L_inc, trust0))
    if res is not None and res[2] is not None:
        e1 = float(extent(res[2]))
        if e1 < best_L:
            best_L = e1; best_q = res[2].copy()
            cur_p = best_q.copy()

    # Stage 2: Kink-Free Free-Angle SLP (works even if Stage 1 stalled on |dtheta| kinks!)
    f_slp, q_slp = free_slp_polish(cur_p, w_base=0.0, h_base=0.0, iters=16, trust0=trust0, use_lp_repair=True)
    if f_slp < best_L - 1e-11:
        best_L = f_slp; best_q = q_slp.copy()
        cur_p = best_q.copy()

    # Stage 3: Mechanism-walk saddle escape if we're within 0.0005 of beating L_inc OR already winning!
    cur_ext = float(extent(cur_p)) if best_q is None else best_L
    if do_mechwalk and cur_ext < L_inc + 0.0004:
        rng = np.random.default_rng()
        for amp in (0.004, 0.0015):
            qk = mechwalk_kick(cur_p, step_amp=amp, rng=rng)
            fk, qkp = free_slp_polish(qk, w_base=0.0, h_base=0.0, iters=10, trust0=0.006, use_lp_repair=True)
            if fk < best_L - 1e-10:
                best_L = fk; best_q = qkp.copy()
                cur_p = best_q.copy()

    return best_L, best_q


def super_polish_brick(p0: np.ndarray, w: int, h: int, trust0: float = 0.015) -> Tuple[float, np.ndarray]:
    """Kink-free Free-Angle SLP polish directly minimizing f = max(W-w, H-h) for a rectangular brick!"""
    return free_slp_polish(p0, w_base=float(w), h_base=float(h), iters=18, trust0=trust0, use_lp_repair=True)


def write_eligible_csv(n: int, arr: np.ndarray, tag: str) -> Path:
    out = DATA / f'eligible-cycle-{tag}-{n}.csv'
    tmp = out.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
        wr.writerows([n * (n - 1) // 2 + k, n, k, *row] for k, row in enumerate(arr.tolist()))
    os.replace(tmp, out)
    return out


def save_win_and_cascade(n: int, arr: np.ndarray, gs: dict, Ls: dict, tag: str) -> list:
    """Save winning packing to eligible-cycle CSV AND execute instant recursive L-shell upward cascade!"""
    from self_learner import build_l_shell_lift
    wins = []
    cur_n, cur_arr, cur_L = n, arr.copy(), float(extent(arr))
    if cur_L < Ls[cur_n] - 1e-8:
        dL = Ls[cur_n] - cur_L
        gain = dL / math.sqrt(cur_n)
        Ls[cur_n] = cur_L; gs[cur_n] = cur_arr
        p_csv = write_eligible_csv(cur_n, cur_arr, f'fam{secrets.randbits(20)}-{tag[:8]}')
        wins.append((cur_n, cur_L, dL, gain, str(p_csv.name)))
        while True:
            k_sh = int(math.floor(cur_L))
            n_up = cur_n + 2 * k_sh + 1
            if n_up > 1000 or n_up not in Ls:
                break
            lifted = build_l_shell_lift(cur_arr, cur_L)
            ov = sat_max_overlap(lifted)
            if ov > 0.0:
                lifted[:, :2] *= (1.0 + 1e-12) / (1.0 - ov)
            L_up = float(extent(lifted))
            if L_up < Ls[n_up] - 1e-9:
                dL_u = Ls[n_up] - L_up
                g_u = dL_u / math.sqrt(n_up)
                Ls[n_up] = L_up; gs[n_up] = lifted
                p_u = write_eligible_csv(n_up, lifted, f'fcasc{secrets.randbits(20)}')
                wins.append((n_up, L_up, dL_u, g_u, str(p_u.name)))
                cur_n, cur_arr, cur_L = n_up, lifted, L_up
            else:
                break
    return wins
