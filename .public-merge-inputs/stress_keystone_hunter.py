"""Contact-Force Dual-Stress Keystone Corridor GPU Melt & Multi-Gen Elite Evolution.

Implements two SOTA structural-mechanics breakthroughs:
  1. Exact Free-Angle SLP Dual Shadow-Price ("Stone-in-an-Arch") Stress Analysis:
     Solves one HiGHS simplex/IPM step of our kink-free 4-corner Free-Angle SLP to
     extract exact dual contact forces |lambda_e| on every square-square and square-wall
     constraint. Squares carrying non-zero dual stress form the EXACT rigid load-bearing
     force chain ("keystone arch") preventing L from shrinking!
  2. Surgical Stress-Corridor GPU Melt & Stress-Guided Keystone DEL1 (n+1 -> n):
     - Freezes unstressed crystal bulk via GPU `move_mask` and melts ONLY the r-hop
       corridor around the load-bearing stress skeleton (with local angle-sign flips &
       nematic steering!) — breaking jams without wrecking good crystals!
     - Deletes the top-K highest-stress keystones from gs[n+1] (shattering the exact
       force chain holding L(n+1) up!) and feeds them + all `.elite_archive/n_{n}.npz`
       elites into a 3-Generation Memetic GPU Evolution (B=256 -> Top-16 survivors +
       Konig crossover -> Gen 2 -> Gen 3 -> Two-Stage Exact FP64 varL -> Free-SLP)!
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ['OPENBLAS_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent
for _p in (DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from long_ipm import extent, _alm_prepolish
from periodic_grow import _konig_mis_merge
from family_bricks import (
    BrickCatalog, extract_subbricks_from_packing, load_best_csv,
    rect_bbox, sat_max_overlap, sat_total_penalty,
)
from family_gpu import FamilyGPUEngine, RATIONAL_ANGLES, _center_rect, _inflated_rect_f
from family_polish import (
    W_CORNERS, _corners_rel, _perp,
    free_slp_polish, mechwalk_kick, save_win_and_cascade, super_polish_square,
)
from brick_sniper import extract_extended_bricks
import merge_cycle


def compute_dual_stress(p: np.ndarray, free_angle: bool = True, trust: float = 0.012) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact per-square dual contact stress s[i] >= 0 via HiGHS LP marginals!
    Returns (stress_per_square (n,), wall_stress (n,))."""
    n = len(p)
    q, W, H = rect_bbox(p)
    L0 = max(W, H)
    th = q[:, 2]
    c_th, s_th = np.cos(th), np.sin(th)
    axes = np.stack([
        np.stack([c_th, s_th], axis=-1),
        np.stack([-s_th, c_th], axis=-1),
    ], axis=1)  # (n, 2, 2)
    offsets = _corners_rel(th)  # (n, 4, 2)

    pairs = cKDTree(q[:, :2]).query_pairs(1.425, output_type='ndarray')
    rr, cc, vv, rhs = [], [], [], []
    edge_owners = []  # (i, j) for pairwise, (i, -1) for wall
    row = 0

    if free_angle:
        # Variables: dx_0, dy_0, dth_0, ..., ox, oy, dL (3n + 3)
        nvars = 3 * n + 3
        OX, OY, DL = 3 * n, 3 * n + 1, 3 * n + 2
        if len(pairs):
            i_arr, j_arr = pairs[:, 0], pairs[:, 1]
            # For each pair, find separating axis with maximum gap (face of w, closest corner of o)
            options = np.concatenate([axes[i_arr], axes[j_arr]], axis=1)  # (m, 4, 2)
            diff = q[j_arr, :2] - q[i_arr, :2]
            proj = np.einsum('mka,ma->mk', options, diff)
            pick = np.argmax(np.abs(proj), axis=1)
            for idx_e in range(len(pairs)):
                ii, jj = int(i_arr[idx_e]), int(j_arr[idx_e])
                pk = int(pick[idx_e])
                if pk < 2:
                    w, o = ii, jj
                    a = axes[w, pk]
                    sgn = 1.0 if proj[idx_e, pk] >= 0 else -1.0
                else:
                    w, o = jj, ii
                    a = axes[w, pk - 2]
                    sgn = -1.0 if proj[idx_e, pk] >= 0 else 1.0
                nvec = sgn * a  # points from w to o
                ap = np.array([-nvec[1], nvec[0]])  # d(nvec)/d(th_w)
                # Closest corner of o along nvec
                c_o = offsets[o]  # (4, 2)
                dots = c_o @ nvec
                k_min = int(np.argmin(dots))
                wk = c_o[k_min]
                wkp = np.array([-wk[1], wk[0]])  # d(wk)/d(th_o)
                rel = (q[o, :2] + wk) - q[w, :2]
                g = float(nvec @ rel) - 0.5
                if g > 0.08:
                    continue
                # Constraint: nvec . (dx_o - dx_w) + (ap . rel) dth_w + (nvec . wkp) dth_o >= 0.5 - nvec.rel
                # => -nvec.dx_o + nvec.dx_w - (ap.rel) dth_w - (nvec.wkp) dth_o <= g
                rr.extend([row] * 6)
                cc.extend([3 * w, 3 * w + 1, 3 * w + 2, 3 * o, 3 * o + 1, 3 * o + 2])
                vv.extend([nvec[0], nvec[1], -float(ap @ rel), -nvec[0], -nvec[1], -float(nvec @ wkp)])
                rhs.append(g)
                edge_owners.append((w, o))
                row += 1

        # Wall constraints for 4 corners
        corners = q[:, None, :2] + offsets
        for dim, ovar in ((0, OX), (1, OY)):
            for i in range(n):
                c_vals = corners[i, :, dim]
                k_lo = int(np.argmin(c_vals))
                if c_vals[k_lo] < 0.08:
                    wk = offsets[i, k_lo]
                    wkp_d = -wk[1] if dim == 0 else wk[0]
                    # (q_i + wk)_d + dx_i + wkp_d dth_i >= ox => -dx_i - wkp_d dth_i + ox <= c_vals[k_lo]
                    rr.extend([row, row, row])
                    cc.extend([3 * i + dim, 3 * i + 2, ovar])
                    vv.extend([-1.0, -wkp_d, 1.0])
                    rhs.append(float(c_vals[k_lo]))
                    edge_owners.append((i, -1))
                    row += 1
                k_hi = int(np.argmax(c_vals))
                s_hi = L0 - c_vals[k_hi]
                if s_hi < 0.08:
                    wk = offsets[i, k_hi]
                    wkp_d = -wk[1] if dim == 0 else wk[0]
                    # c_hi + dx_i + wkp_d dth_i <= ox + L0 + dL => dx_i + wkp_d dth_i - ox - dL <= s_hi
                    rr.extend([row, row, row, row])
                    cc.extend([3 * i + dim, 3 * i + 2, ovar, DL])
                    vv.extend([1.0, wkp_d, -1.0, -1.0])
                    rhs.append(float(s_hi))
                    edge_owners.append((i, -1))
                    row += 1

        c_obj = np.zeros(nvars, dtype=np.float64)
        c_obj[DL] = 1.0
        bounds = [(-trust, trust)] * (3 * n) + [(-trust, trust), (-trust, trust), (-0.05, 0.05)]
    else:
        nvars = 2 * n + 3
        OX, OY, DL = 2 * n, 2 * n + 1, 2 * n + 2
        if len(pairs):
            i_arr, j_arr = pairs[:, 0], pairs[:, 1]
            options = np.concatenate([axes[i_arr], axes[j_arr]], axis=1)
            proj = np.einsum('mka,ma->mk', options, q[j_arr, :2] - q[i_arr, :2])
            pick = np.argmax(np.abs(proj), axis=1)
            edges = np.arange(len(i_arr))
            normal = options[edges, pick] * np.where(proj[edges, pick] >= 0, 1.0, -1.0)[:, None]
            rel = q[i_arr, 2] - q[j_arr, 2]
            rad = 0.5 * (1.0 + np.abs(np.sin(rel)) + np.abs(np.cos(rel)))
            gap = np.abs(proj[edges, pick]) - rad
            for e in range(len(i_arr)):
                if gap[e] > 0.08:
                    continue
                ii, jj = int(i_arr[e]), int(j_arr[e])
                rr.extend([row] * 4)
                cc.extend([2 * ii, 2 * ii + 1, 2 * jj, 2 * jj + 1])
                vv.extend([normal[e, 0], normal[e, 1], -normal[e, 0], -normal[e, 1]])
                rhs.append(float(gap[e]))
                edge_owners.append((ii, jj))
                row += 1
        corners = q[:, None, :2] + offsets
        for dim, ovar in ((0, OX), (1, OY)):
            c_min = corners[:, :, dim].min(axis=1)
            c_max = corners[:, :, dim].max(axis=1)
            for i in range(n):
                if c_min[i] < 0.08:
                    rr.extend([row, row]); cc.extend([2 * i + dim, ovar]); vv.extend([-1.0, 1.0])
                    rhs.append(float(c_min[i])); edge_owners.append((i, -1)); row += 1
                if L0 - c_max[i] < 0.08:
                    rr.extend([row, row, row]); cc.extend([2 * i + dim, ovar, DL]); vv.extend([1.0, -1.0, -1.0])
                    rhs.append(float(L0 - c_max[i])); edge_owners.append((i, -1)); row += 1
        c_obj = np.zeros(nvars, dtype=np.float64)
        c_obj[DL] = 1.0
        bounds = [(-trust, trust)] * (2 * n + 2) + [(-0.05, 0.05)]

    stress = np.zeros(n, dtype=np.float64)
    w_stress = np.zeros(n, dtype=np.float64)
    if row == 0:
        return stress, w_stress

    A = coo_matrix((vv, (rr, cc)), shape=(row, nvars)).tocsc()
    b_vec = np.asarray(rhs, dtype=np.float64)
    # Clamp slightly negative gaps so LP is always feasible for dual extraction!
    b_vec = np.maximum(b_vec, -1e-4)
    res = linprog(c_obj, A_ub=A, b_ub=b_vec, bounds=bounds, method='highs-ds', options={'time_limit': 2.0})
    if not res.success or res.ineqlin is None or res.ineqlin.marginals is None:
        res = linprog(c_obj, A_ub=A, b_ub=b_vec, bounds=bounds, method='highs-ipm', options={'time_limit': 2.5})
    if res.success and res.ineqlin is not None and res.ineqlin.marginals is not None:
        margs = np.abs(np.asarray(res.ineqlin.marginals, dtype=np.float64))
        for e_idx, (u, v) in enumerate(edge_owners):
            val = float(margs[e_idx])
            if val > 1e-9:
                stress[u] += val
                if v >= 0:
                    stress[v] += val
                else:
                    w_stress[u] += val
    # Fallback: if all zero (not jammed at current trust), measure tightest contact density
    if stress.max() < 1e-8:
        tree = cKDTree(q[:, :2])
        deg = np.abs(((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
        stress = np.where(deg > 0.05, 1.0, 0.1) + 0.01 * np.array([len(tree.query_ball_point(q[i, :2], 1.15)) for i in range(n)])
    return stress, w_stress


def _build_stress_corridor_mask(arr: np.ndarray, stress: np.ndarray, top_k: int, hop_rad: float) -> np.ndarray:
    """Return int32 mask (n,) with 1 on top_k stressed keystones + all squares within hop_rad."""
    n = len(arr)
    order = np.argsort(stress)[::-1]
    nz = order[stress[order] > 1e-7]
    if len(nz) >= 4:
        seeds = nz[:min(top_k, len(nz))]
    else:
        seeds = order[:min(top_k, n)]
    tree = cKDTree(arr[seeds, :2])
    d = tree.query(arr[:, :2], k=1)[0]
    mask = (d <= hop_rad).astype(np.int32)
    if int(mask.sum()) < 12:
        mask[order[:min(24, n)]] = 1
    return mask


def _keystone_del1_seeds(n_up: int, arr_up: np.ndarray, k_max: int = 16) -> List[Tuple[np.ndarray, str]]:
    """Delete each of the top-k_max highest dual-stress keystone squares from gs[n+1]!"""
    stress, _ = compute_dual_stress(arr_up, free_angle=True)
    order = np.argsort(stress)[::-1]
    out = []
    seen_pos = []
    for idx in order:
        if len(out) >= k_max:
            break
        pt = arr_up[idx, :2]
        # Ensure spatially diverse keystone deletions (at least 0.8 apart unless top 6)
        if len(out) >= 6 and any(float(np.hypot(pt[0] - p[0], pt[1] - p[1])) < 0.8 for p in seen_pos):
            continue
        seen_pos.append(pt)
        sub = np.delete(arr_up, int(idx), axis=0)
        out.append((sub, f'KDEL1_{n_up}_s{len(out)}'))
    return out


def _void_ins1_seeds(n_dn: int, arr_dn: np.ndarray, L_dn: float, k_max: int = 8) -> List[Tuple[np.ndarray, str]]:
    """Insert 1 square into the top-k_max largest voids / tilted-interface pockets of gs[n-1]!"""
    q, W, H = rect_bbox(arr_dn)
    L = max(W, H)
    xs = np.linspace(0.55, L - 0.55, 32)
    ys = np.linspace(0.55, L - 0.55, 32)
    XX, YY = np.meshgrid(xs, ys)
    cand = np.column_stack([XX.ravel(), YY.ravel()])
    tree = cKDTree(q[:, :2])
    d, idx = tree.query(cand, k=1)
    ord_v = np.argsort(d)[::-1]
    out = []
    picked = []
    for ci in ord_v:
        if len(out) >= k_max:
            break
        pt = cand[ci]
        if any(float(np.hypot(pt[0] - p[0], pt[1] - p[1])) < 1.5 for p in picked):
            continue
        picked.append(pt)
        th = float(q[idx[ci], 2])
        sub = np.vstack([q, np.array([[pt[0], pt[1], th]])])
        out.append((sub, f'VINS1_{n_dn}_v{len(out)}'))
    return out


def _d4_transform(arr: np.ndarray, op: int) -> np.ndarray:
    """Apply one of 8 D4 symmetries to centered packing (N, 3)."""
    q = arr.copy()
    rot = op % 4
    flip = op // 4
    if flip:
        q[:, 0] = -q[:, 0]
        q[:, 2] = -q[:, 2]
    for _ in range(rot):
        x_old = q[:, 0].copy()
        q[:, 0] = -q[:, 1]
        q[:, 1] = x_old
        q[:, 2] += math.pi / 2.0
    return q


def _konig_crossover(p1: np.ndarray, p2: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Combine tilted/half-plane domains of two centered survivors via Konig MIS -> exact n squares!"""
    q1, _, _ = _center_rect(p1)
    q2, _, _ = _center_rect(_d4_transform(p2, int(rng.integers(0, 8))))
    mode = int(rng.integers(0, 4))
    if mode == 0:
        # Diagonal split x < y vs x >= y
        a = q1[q1[:, 0] <= q1[:, 1] + 0.3]
        b = q2[q2[:, 0] > q2[:, 1] - 0.3]
    elif mode == 1:
        # Anti-diagonal split x + y <= 0 vs > 0
        a = q1[q1[:, 0] + q1[:, 1] <= 0.3]
        b = q2[q2[:, 0] + q2[:, 1] > -0.3]
    elif mode == 2:
        # Left/Right split
        a = q1[q1[:, 0] <= 0.3]
        b = q2[q2[:, 0] > -0.3]
    else:
        # Tilted from q1 + AA from q2!
        ang1 = np.abs(((q1[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
        ang2 = np.abs(((q2[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
        a = q1[ang1 > 0.04]
        b = q2[ang2 <= 0.04]
    if len(a) == 0 or len(b) == 0:
        return q1
    mis = _konig_mis_merge(a, b, tol=0.045)
    if len(mis) == n:
        return mis
    if len(mis) > n:
        return mis[:n]
    # Pad missing squares from unused points of q1 farthest from mis
    need = n - len(mis)
    tree = cKDTree(mis[:, :2])
    d = tree.query(q1[:, :2], k=1)[0]
    add_idx = np.argsort(d)[::-1][:need]
    return np.vstack([mis, q1[add_idx]])


def _pol_worker(job):
    n, arr, L_inc, tg, gp = job
    q = arr.copy()
    if gp < -1e-6:
        qh = _alm_prepolish(q, L_inc, outer_iters=11, inner_iters=170)
        if qh is not None:
            q = qh
    bL, bq = super_polish_square(q, L_inc, trust0=0.015, do_mechwalk=True)
    return n, bL, bq, float(extent(q)), tg


def _cpu_del1_worker(job):
    """Pure-CPU fast keystone DEL1 check (n+1 -> n) across top-4 stressed squares!"""
    n, arr_up, L_inc = job
    seeds = _keystone_del1_seeds(n + 1, arr_up, k_max=4)
    best_L, best_q, best_tg = L_inc, None, ''
    for sub, tg in seeds:
        f1, q1 = free_slp_polish(sub, w_base=0.0, h_base=0.0, iters=7, trust0=0.015, use_lp_repair=True)
        if f1 < best_L - 5e-7:
            best_L, best_q, best_tg = f1, q1, tg
            f2, q2 = super_polish_square(q1, best_L, trust0=0.010, do_mechwalk=True)
            if q2 is not None and f2 < best_L - 1e-8:
                best_L, best_q = f2, q2
    return n, best_L, best_q, best_tg


def run_target_memetic(
    n: int,
    eng: FamilyGPUEngine,
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    pool: futures.ProcessPoolExecutor,
    B: int = 256,
    gens: int = 3,
    sa_steps: int = 1_100_000,
) -> List[futures.Future]:
    ts = time.monotonic()
    L_inc = Ls[n]
    ref_L = ref.get(n, L_inc)
    rng = np.random.default_rng(n * 1993 + 41)

    # ---- Assemble Diverse Gen-0 Donor Bank ----
    # Bank A: Incumbent stress-corridor surgical attacks
    inc_stress, _ = compute_dual_stress(gs[n], free_angle=True)
    inc_c, _, _ = _center_rect(gs[n])

    # Bank B: Pure-Elite-Bypass donors (.elite_archive + Keystone DEL1(n+1) + Void INS1(n-1)!)
    bypass_donors: List[Tuple[np.ndarray, str]] = []
    ep = ROOT / '.elite_archive' / f'n_{n}.npz'
    if ep.exists():
        try:
            d = np.load(ep)
            arrs = d['arrs'] if 'arrs' in d.files else []
            for ie, ea in enumerate(arrs):
                if len(ea) == n:
                    ec, _, _ = _center_rect(ea.astype(np.float64))
                    bypass_donors.append((ec, f'EL_{ie}'))
        except Exception:
            pass
    if (n + 1) in gs:
        for sub, tg in _keystone_del1_seeds(n + 1, gs[n + 1], k_max=16):
            sc, _, _ = _center_rect(sub)
            bypass_donors.append((sc, tg))
    if (n - 1) in gs:
        for sub, tg in _void_ins1_seeds(n - 1, gs[n - 1], Ls[n - 1], k_max=8):
            sc, _, _ = _center_rect(sub)
            bypass_donors.append((sc, tg))
    if not bypass_donors:
        bypass_donors.append((inc_c.copy(), 'INC_FB'))

    # Precompute incumbent stress corridors of varying radii (surgical -> medium -> wide)
    corridor_specs = [
        (8, 1.8), (12, 2.2), (16, 2.6), (22, 3.2), (30, 3.8), (45, 4.5), (n, 99.0)
    ]
    inc_masks = [_build_stress_corridor_mask(inc_c, inc_stress, tk, hr) for tk, hr in corridor_specs]
    ang_inc = ((inc_c[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    t_inc = np.abs(ang_inc) > 0.04
    med_th_inc = float(np.median(np.abs(ang_inc[t_inc]))) if int(t_inc.sum()) > 6 else math.atan2(2, 5)

    survivors: List[Tuple[float, float, np.ndarray, str]] = []  # (L_inf, gap, arr, tag)
    all_candidates: List[Tuple[float, float, np.ndarray, str]] = []

    for gen in range(gens):
        pos_list = []
        masks = np.ones((B, n), dtype=np.uint8)
        nem_mode = np.zeros(B, dtype=np.int32)
        nem_th = np.zeros(B, dtype=np.float32)
        seam_p = np.ones(B, dtype=np.float32)
        tags = []

        if gen == 0:
            # Half batch (0..B//2): Surgical Stress-Corridor Melt on incumbent (+ angle-sign flip kicks!)
            # Half batch (B//2..B): Pure-Elite-Bypass & Keystone-DEL1/INS1 Bank!
            half = B // 2
            for b in range(half):
                q = inc_c.copy()
                cm = inc_masks[b % len(inc_masks)].astype(np.uint8).copy()
                if b % 3 == 1:
                    idx_m = np.flatnonzero(cm > 0)
                    q[idx_m, 2] = -q[idx_m, 2] + rng.normal(0.0, 0.08, len(idx_m))
                elif b % 3 == 2:
                    idx_m = np.flatnonzero(cm > 0)
                    q[idx_m, 0] += rng.normal(0.0, 0.14, len(idx_m))
                    q[idx_m, 1] += rng.normal(0.0, 0.14, len(idx_m))
                    q[idx_m, 2] += rng.normal(0.0, 0.20, len(idx_m))
                pos_list.append(q)
                masks[b] = cm
                seam_p[b] = 0.88 if int(cm.sum()) < n else 1.0
                nem_mode[b] = 2 if (b % 2 == 0) else 1
                nem_th[b] = RATIONAL_ANGLES[b % len(RATIONAL_ANGLES)] if (b % 4 == 0) else med_th_inc
                tags.append(f'STRESS_r{b % len(inc_masks)}')

            for b in range(half, B):
                di = (b - half) % len(bypass_donors)
                d_arr, d_tg = bypass_donors[di]
                q = d_arr.copy()
                if (b - half) >= len(bypass_donors):
                    q[:, :2] += rng.normal(0.0, 0.05, (n, 2))
                    q[:, 2] += rng.normal(0.0, 0.06, n)
                pos_list.append(q)
                masks[b] = np.ones(n, dtype=np.uint8)
                seam_p[b] = 1.0
                nem_mode[b] = 2 if (b % 3 != 2) else 1
                nem_th[b] = RATIONAL_ANGLES[b % len(RATIONAL_ANGLES)]
                tags.append(d_tg)

            t0_log_lo, t0_log_hi = -3.4, -1.7
            steps_g = sa_steps
        else:
            top_s = survivors[:16]
            s_stresses = []
            for _, _, s_arr, _ in top_s[:8]:
                st_s, _ = compute_dual_stress(s_arr, free_angle=False, trust=0.015)
                s_stresses.append(st_s)

            n_cross = int(0.40 * B)
            for b in range(B):
                if b < B - n_cross:
                    si = b % len(top_s)
                    _, _, s_arr, s_tg = top_s[si]
                    q, _, _ = _center_rect(s_arr)
                    if si < len(s_stresses) and (b % 2 == 0):
                        tk, hr = corridor_specs[b % 5]
                        cm = _build_stress_corridor_mask(q, s_stresses[si], tk, hr).astype(np.uint8)
                        idx_m = np.flatnonzero(cm > 0)
                        q[idx_m, :2] += rng.normal(0.0, 0.08 / gen, (len(idx_m), 2))
                        q[idx_m, 2] += rng.normal(0.0, 0.12 / gen, len(idx_m))
                        masks[b] = cm
                        seam_p[b] = 0.88
                        tags.append(f'G{gen}S_{s_tg}')
                    else:
                        q[:, :2] += rng.normal(0.0, 0.035 / gen, (n, 2))
                        q[:, 2] += rng.normal(0.0, 0.045 / gen, n)
                        masks[b] = np.ones(n, dtype=np.uint8)
                        seam_p[b] = 1.0
                        tags.append(f'G{gen}M_{s_tg}')
                    pos_list.append(q)
                    nem_mode[b] = 2 if (b % 3 != 0) else 0
                    nem_th[b] = RATIONAL_ANGLES[b % len(RATIONAL_ANGLES)]
                else:
                    i1 = int(rng.integers(0, min(8, len(top_s))))
                    i2 = int(rng.integers(0, len(top_s)))
                    xc = _konig_crossover(top_s[i1][2], top_s[i2][2], n, rng)
                    pos_list.append(xc)
                    masks[b] = np.ones(n, dtype=np.uint8)
                    seam_p[b] = 1.0
                    nem_mode[b] = 2
                    nem_th[b] = RATIONAL_ANGLES[b % len(RATIONAL_ANGLES)]
                    tags.append(f'G{gen}X_{top_s[i1][3][:8]}')

            t0_log_lo, t0_log_hi = -3.9, -2.2
            steps_g = int(sa_steps * 0.75)

        wx0 = np.array([float(L_inc + (0.015 + 0.095 * ((b % 8) / 7.0)) / (1.0 + 0.35 * gen)) for b in range(B)], dtype=np.float32)
        L_lo = min(L_inc - 0.002, ref_L - 0.003)
        L_hi = L_inc - 0.0005
        wx1 = np.linspace(L_lo, L_hi, B, dtype=np.float32)
        rng.shuffle(wx1)
        t0_a = np.array([10.0 ** (t0_log_lo + (t0_log_hi - t0_log_lo) * ((b % 6) / 5.0)) for b in range(B)], dtype=np.float32)
        t1_a = np.full(B, 1e-8, dtype=np.float32)
        nem_w = np.full(B, 0.0025 if gen == 0 else 0.0012, dtype=np.float32)

        # Stage 1: Masked-Corridor Warp-SA
        p_sa, e_sa = eng.run_sa_rect(
            pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a,
            nem_th, nem_w, nem_mode, masks, seam_p, steps_g,
        )
        # Stage 2: Stratified Top-32 (16 from each half in gen 0, or 16 mutate + 16 crossover in gen>=1)
        # so neither incumbent stress-corridor nor pure-elite bypass can drown out the other!
        split_pt = (B // 2) if gen == 0 else (B - int(0.40 * B))
        o_a = np.argsort(e_sa[:split_pt])[:16]
        o_b = split_pt + np.argsort(e_sa[split_pt:])[:16]
        ord32 = np.concatenate([o_a, o_b])
        p_cr = p_sa[ord32]
        le32 = np.full(32, float(L_inc - 0.002), dtype=np.float32)
        for rd in range(7):
            sh = rng.uniform(-0.022, 0.022, 32).astype(np.float32) if (rd % 2 == 1) else np.zeros(32, np.float32)
            cr = rng.uniform(0.005, 0.020, 32).astype(np.float32)
            p_cr, _ = eng.run_f32_rect_crush(p_cr, le32 - cr + sh, le32 - cr - sh, le32, le32, 280, 180, 900)
        p_hl, _ = eng.run_f32_rect_crush(p_cr, le32, le32, le32, le32, 0, 0, 1200)
        # Stage 4a: Exact FP64 varF from feasible L_inf
        L_inf32 = np.array([min(L_inc + 0.15, _inflated_rect_f(p_hl[i], 0, 0)[0]) for i in range(32)], dtype=np.float64)
        p64, _, _ = eng.run_f64_rect_varF(p_hl, np.zeros(32), np.zeros(32), L_inf32, steps=3500, gamma_start=2e-4, gamma_end=2e-6)

        gen_sc = []
        for i in range(32):
            li, gp, _ = _inflated_rect_f(p64[i], 0, 0)
            gen_sc.append((li, gp, p64[i], tags[ord32[i]]))
        gen_sc.sort(key=lambda x: x[0])

        # Stage 4b: Deep FP64 varF on Top-8 of this generation!
        top8_arr = np.stack([x[2] for x in gen_sc[:8]], axis=0)
        top8_L = np.array([min(L_inc + 0.12, x[0]) for x in gen_sc[:8]], dtype=np.float64)
        p_dp, _, _ = eng.run_f64_rect_varF(top8_arr, np.zeros(8), np.zeros(8), top8_L, steps=7000, gamma_start=1e-4, gamma_end=2e-7)

        for i in range(8):
            li, gp, _ = _inflated_rect_f(p_dp[i], 0, 0)
            all_candidates.append((li, gp, p_dp[i], gen_sc[i][3]))

        # Select diverse top-16 survivors for next generation
        pool_next = gen_sc[:16] + [(li, gp, p_dp[i], gen_sc[i][3]) for i in range(8) for li, gp, _ in [_inflated_rect_f(p_dp[i], 0, 0)]]
        pool_next.sort(key=lambda x: x[0])
        # Keep diversity by deduplicating near-identical L_inf within 1e-4 unless different tag prefix
        survivors = []
        for cand in pool_next:
            if len(survivors) >= 16:
                break
            if any(abs(cand[0] - s[0]) < 8e-5 and cand[3][:5] == s[3][:5] for s in survivors):
                continue
            survivors.append(cand)
        if not survivors:
            survivors = pool_next[:16]

    all_candidates.sort(key=lambda x: x[0])
    # Deduplicate and submit top-5 distinct candidates for Free-SLP + MechWalk polish!
    picked = []
    for cand in all_candidates:
        if len(picked) >= 5:
            break
        if any(abs(cand[0] - p[0]) < 1e-4 and cand[3][:6] == p[3][:6] for p in picked):
            continue
        picked.append(cand)

    futs = []
    for li, gp, arr_d, tg_d in picked:
        if li < L_inc + 0.012:
            futs.append(pool.submit(_pol_worker, (n, arr_d, L_inc, tg_d, gp)))
    best_Li, best_gp, _, best_tg = picked[0]
    dt = time.monotonic() - ts
    print(f'  STRESS-MEM({gens}g) n={n:4d} (inc={L_inc:.5f} ref={ref_L:.5f}) | GPU {dt:.1f}s -> L_inf={best_Li:.6f} (dL={L_inc-best_Li:+.6f}) gap={best_gp:.1e} LP:{len(futs)} | {best_tg}', flush=True)
    return futs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cpu-del1', action='store_true', help='Run 20-core fast CPU dual-stress keystone DEL1 sweep across all n=50..999')
    ap.add_argument('--top-k', type=int, default=35)
    ap.add_argument('--targets', type=str, default='')
    ap.add_argument('--B', type=int, default=256)
    ap.add_argument('--gens', type=int, default=3)
    ap.add_argument('--steps', type=int, default=1_100_000)
    ap.add_argument('--workers', type=int, default=18)
    args = ap.parse_args()

    t0 = time.monotonic()
    best_p = load_best_csv()
    df = pd.read_csv(best_p)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
    Ls = {n: float(extent(arr)) for n, arr in gs.items()}
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text()).items()}
    cat = BrickCatalog()
    cat.load()

    wins_all = []
    if args.cpu_del1:
        print(f'=== PHASE 1: 20-CORE DUAL-STRESS KEYSTONE DEL1 (n+1 -> n) TOP-90 SWEEP ===', flush=True)
        # Prioritize n where L(n+1) - L(n) is super tight (< 0.024) OR top-60 laggers!
        cand_del = []
        for n in range(50, 1000):
            if n == int(math.isqrt(n)) ** 2 or (n + 1) not in gs:
                continue
            step_L = Ls[n + 1] - Ls[n]
            gap_n = max(0.0, Ls[n] - ref.get(n, Ls[n])) / math.sqrt(n)
            if step_L < 0.025 or gap_n > 8e-5:
                cand_del.append((gap_n - 0.002 * step_L, n))
        cand_del.sort(reverse=True)
        del_jobs = [(n, gs[n + 1], Ls[n]) for _, n in cand_del[:90]]
        print(f'  Scanning top {len(del_jobs)} (n+1 -> n) stress-keystone deletions on {args.workers} CPU cores...', flush=True)
        with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for n_r, bL, bq, tg in pool.map(_cpu_del1_worker, del_jobs, chunksize=2):
                if bq is not None and bL < Ls[n_r] - 5e-7:
                    old_L = Ls[n_r]
                    ws = save_win_and_cascade(n_r, bq, gs, Ls, tg)
                    for wn, wL, wdL, wg, _ in ws:
                        wins_all.append((wn, wL, wdL, wg, tg))
                        print(f'  >>> KDEL1-CPU WIN n={wn:4d} ({tg}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                        for b in extract_subbricks_from_packing(gs[wn], f'kd{wn}') + extract_extended_bricks(gs[wn], f'ekd{wn}'):
                            cat.add(b)
        if wins_all:
            cat.save()
            merge_cycle.main()
            print('CERTIFIED BEST AFTER KDEL1-CPU:', load_best_csv().name, flush=True)

    if args.targets:
        target_ns = [int(x.strip()) for x in args.targets.split(',') if x.strip()]
    else:
        ranked = sorted(
            [(max(0.0, Ls[n] - ref[n]) / math.sqrt(n), n) for n in range(100, 1001) if n != int(math.isqrt(n)) ** 2],
            reverse=True,
        )
        target_ns = [n for _, n in ranked[:args.top_k]]

    if target_ns and args.gens > 0:
        print(f'\n=== PHASE 2: {args.gens}-GEN STRESS-CORRIDOR & PURE-ELITE MEMETIC GPU ({len(target_ns)} targets, B={args.B}) ===', flush=True)
        eng = FamilyGPUEngine()
        unmerged = 0
        with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            inflight = []

            def drain(wait_all: bool = False):
                nonlocal inflight, unmerged
                keep = []
                for fut in inflight:
                    if wait_all or fut.done():
                        try:
                            n_r, bL, bq, curL, tg_r = fut.result()
                        except Exception as exc:
                            print(f'  [pol err] {exc}', flush=True)
                            continue
                        if bq is not None and bL < Ls[n_r] - 5e-7:
                            old_L = Ls[n_r]
                            ws = save_win_and_cascade(n_r, bq, gs, Ls, tg_r)
                            for wn, wL, wdL, wg, _ in ws:
                                wins_all.append((wn, wL, wdL, wg, tg_r))
                                unmerged += 1
                                print(f'  >>> STRESS-MEM WIN n={wn:4d} ({tg_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                                for b in extract_subbricks_from_packing(gs[wn], f'sm{wn}') + extract_extended_bricks(gs[wn], f'esm{wn}'):
                                    cat.add(b)
                        elif curL < Ls[n_r] + 0.002:
                            print(f'    near-miss n={n_r:4d} ({tg_r}) cur_L={curL:.6f} (dL={Ls[n_r]-curL:+.6f})', flush=True)
                    else:
                        keep.append(fut)
                inflight = keep
                if unmerged >= 4:
                    cat.save()
                    merge_cycle.main()
                    print(f'  [CHECKPOINT CERTIFIED BEST]: {load_best_csv().name}', flush=True)
                    unmerged = 0

            for n in target_ns:
                drain(wait_all=False)
                futs = run_target_memetic(n, eng, gs, Ls, ref, pool, B=args.B, gens=args.gens, sa_steps=args.steps)
                inflight.extend(futs)
            drain(wait_all=True)

        if unmerged > 0 or wins_all:
            cat.save()
            merge_cycle.main()
            print('FINAL CERTIFIED BEST:', load_best_csv().name, flush=True)

    print(f'\nSTRESS KEYSTONE HUNTER DONE in {time.monotonic()-t0:.1f}s | total_wins={len(wins_all)} | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
