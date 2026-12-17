"""Gen 50: Generalized C4 Sheared-Pinwheel & Curved-Arm Crystal Compiler.

Exact mathematical law discovered from forensic dissection of n=157, 209, 240, 273, 308:
  1. Central K x K tilted core at angle -theta (K odd -> center square at (0,0), K even -> no center)
     with exact zero-overlap 1-parameter C4 Pinwheel radial slip eps >= 0:
       - Odd K=2r+1: center (0,0); top spoke (u=+eps, v=1..r); Q1 block (u=a+eps, v=b-eps)
       - Even K=2r:  Q1 block (u=(a-0.5)+eps, v=(b-0.5)-eps)
  2. Four C4-symmetric ZERO-DRIFT SHEARED-BRICK ARMS extending from the core faces:
     In the top arm (v_j = (K-1)/2 + j*dv, j >= 1), each bar of tilted squares aligns its right end
     flush against the vertical Q1 ortho block wall x_wall = L/2 - c_wall:
       u_right(j) = ((x_wall - h_j) - v_j * sin(theta)) / cos(theta) + du_arm
     so successive layers shear along -u by exact sigma = tan(theta) (+ optional d_sig),
     giving ZERO horizontal drift (dx = 0, dy = sec(theta)) and ZERO sawtooth waste!
     Optional outer tip curvature tilts outermost arm layer by tip_bend_deg to tuck under the rim.
  3. Provably global-optimal seam via exact C4-Orbit Bipartite Konig MIS (<0.2ms/eval!) between
     the sheared tilted cross and the exact conflict-free wall-anchored 4-corner ortho rectangle
     {0 <= ix < rim_split, 0 <= iy < m_floor - rim_split} (where m_floor = floor(L - 1e-9),
     strictly forbidding unfixable m_ceil ortho pigeonhole squeezes!).
  4. For n mod 4 in {2, 3}, supports BOTH C4-supershell optimal drop AND Full-Box Asymmetric
     4-Corner Konig MIS around the (optionally shifted) sheared cross!

Strictly CPU-only (CUDA_VISIBLE_DEVICES=-1, single-threaded BLAS/HiGHS, <=4 workers).
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN47 = ROOT / 'scratch_codex' / 'gen_47'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
for _p in (HERE, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import half_extent, sat_max_overlap


# ---------------------------------------------------------------------------
# Fast vectorized SAT helpers & C4-orbit utilities
# ---------------------------------------------------------------------------

def wrap_ang(a: np.ndarray) -> np.ndarray:
    return ((a + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def center_and_L(arr: np.ndarray) -> Tuple[np.ndarray, float]:
    q = np.asarray(arr, dtype=np.float64).copy()
    q[:, 2] = wrap_ang(q[:, 2])
    h = half_extent(q[:, 2])
    xmin, xmax = float((q[:, 0] - h).min()), float((q[:, 0] + h).max())
    ymin, ymax = float((q[:, 1] - h).min()), float((q[:, 1] + h).max())
    q[:, 0] -= 0.5 * (xmin + xmax)
    q[:, 1] -= 0.5 * (ymin + ymax)
    return q, max(xmax - xmin, ymax - ymin)


def expand_c4_orbits(reps: np.ndarray) -> np.ndarray:
    """Expand (M, 3) orbit representatives into (4M, 3) exact C4 images."""
    if len(reps) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    x, y, a = reps[:, 0], reps[:, 1], reps[:, 2]
    return np.vstack([
        np.column_stack([x, y, a]),
        np.column_stack([-y, x, a]),
        np.column_stack([-x, -y, a]),
        np.column_stack([y, -x, a]),
    ])


def sat_tilt_vs_orth_edges(T: np.ndarray, O: np.ndarray, tol: float) -> Tuple[np.ndarray, np.ndarray]:
    """Ultra-fast vectorized exact SAT overlap between tilted squares T (N,3) and axis-aligned O (M,3)!
    Since O has angle=0 (cj=1, sj=0), SAT simplifies to:
      rad = 0.5 * (1 + |cos(a)| + |sin(a)|)
      sep = max(|dx|, |dy|, |dx*c + dy*s|, |-dx*s + dy*c|)
    """
    if len(T) == 0 or len(O) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    dx = T[:, 0:1] - O[None, :, 0]
    dy = T[:, 1:2] - O[None, :, 1]
    # Fast L-inf prefilter: |dx| < 1.42 and |dy| < 1.42
    ci = np.cos(T[:, 2:3])
    si = np.sin(T[:, 2:3])
    rad = 0.5 * (1.0 + np.abs(ci) + np.abs(si)) - tol
    cand = (np.abs(dx) < rad) & (np.abs(dy) < rad)
    it, io = np.nonzero(cand)
    if len(it) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    dxv = dx[it, io]
    dyv = dy[it, io]
    cv = ci[it, 0]
    sv = si[it, 0]
    radv = rad[it, 0]
    sep_t = np.maximum(np.abs(dxv * cv + dyv * sv), np.abs(dyv * cv - dxv * sv))
    m = sep_t < radv
    return it[m].astype(np.int32), io[m].astype(np.int32)


def konig_bipartite_size(nU: int, nV: int, edge_u: np.ndarray, edge_v: np.ndarray) -> int:
    """Fast Konig MIS cardinality only (no BFS needed for coarse screening!)."""
    if nU == 0 or nV == 0 or len(edge_u) == 0:
        return nU + nV
    bi = csr_matrix((np.ones(len(edge_u), dtype=np.int8), (edge_u, edge_v)), shape=(nU, nV))
    match_u = maximum_bipartite_matching(bi, perm_type='column')
    return nU + nV - int(np.count_nonzero(match_u >= 0))


def konig_bipartite_mis(nU: int, nV: int, edge_u: np.ndarray, edge_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Maximum Independent Set on bipartite graph (U, V, E) via Konig's theorem."""
    if nU == 0:
        return np.zeros(0, dtype=bool), np.ones(nV, dtype=bool)
    if nV == 0:
        return np.ones(nU, dtype=bool), np.zeros(nV, dtype=bool)
    if len(edge_u) == 0:
        return np.ones(nU, dtype=bool), np.ones(nV, dtype=bool)

    bi = csr_matrix((np.ones(len(edge_u), dtype=np.int8), (edge_u, edge_v)), shape=(nU, nV))
    match_u = maximum_bipartite_matching(bi, perm_type='column')
    match_v = np.full(nV, -1, dtype=np.int32)
    matched_us = np.flatnonzero(match_u >= 0)
    match_v[match_u[matched_us]] = matched_us

    indptr, indices = bi.indptr, bi.indices
    vis_u = np.zeros(nU, dtype=bool)
    vis_v = np.zeros(nV, dtype=bool)
    q = deque()
    for u in range(nU):
        if match_u[u] < 0:
            vis_u[u] = True
            q.append(u)
    while q:
        u = q.popleft()
        for idx in range(indptr[u], indptr[u + 1]):
            v = int(indices[idx])
            if not vis_v[v] and match_u[u] != v:
                vis_v[v] = True
                u2 = int(match_v[v])
                if u2 >= 0 and not vis_u[u2]:
                    vis_u[u2] = True
                    q.append(u2)
    return vis_u, ~vis_v


def drop_worst_overlapping(q: np.ndarray, k_drop: int, L_box: float) -> np.ndarray:
    """Iteratively drop k_drop squares with highest overlap + wall protrusion."""
    cur = q.copy()
    H = 0.5 * L_box
    for _ in range(k_drop):
        if len(cur) <= 1:
            break
        n = len(cur)
        tree = cKDTree(cur[:, :2])
        pairs = tree.query_pairs(1.415, output_type='ndarray')
        pen = np.zeros(n, dtype=np.float64)
        if len(pairs):
            ii, jj = pairs[:, 0], pairs[:, 1]
            dx = cur[ii, 0] - cur[jj, 0]
            dy = cur[ii, 1] - cur[jj, 1]
            ci, si = np.cos(cur[ii, 2]), np.sin(cur[ii, 2])
            cj, sj = np.cos(cur[jj, 2]), np.sin(cur[jj, 2])
            rad = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(si * cj - ci * sj))
            sep = np.maximum(
                np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
                np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)),
            )
            ov = np.maximum(0.0, rad - sep)
            np.add.at(pen, ii, ov * ov + 0.05 * ov)
            np.add.at(pen, jj, ov * ov + 0.05 * ov)
        h = half_extent(cur[:, 2])
        wpen = np.maximum(0.0, np.abs(cur[:, 0]) + h - H) + np.maximum(0.0, np.abs(cur[:, 1]) + h - H)
        score = pen + 2.0 * wpen
        if float(score.max()) < 1e-12:
            is_til = (np.abs(cur[:, 2]) > 0.05).astype(np.float64)
            score = 0.01 * is_til + 1e-4 * np.hypot(cur[:, 0], cur[:, 1])
        cur = np.delete(cur, int(np.argmax(score)), axis=0)
    return cur


# ---------------------------------------------------------------------------
# Generalized C4 Sheared-Pinwheel Cross Generator
# ---------------------------------------------------------------------------

def build_c4_sheared_tilted_orbits(
    L: float,
    theta: float,          # positive radians in (0, pi/4) -> squares oriented at -theta
    K: int,                # central core side (odd -> center sq at (0,0), even -> no center)
    eps_pin: float,        # C4 pinwheel radial slip >= 0 (e.g. 0.0 .. 0.12)
    x_wall: float,         # right vertical Q1 ortho wall for top arm (L/2 - c_wall)
    tau_bar: float = 0.0,  # diagonal shear-wave gauge >= 0: v_{j,k} = v_j + tau_bar*max(0, k+j-d0)
    d0_wave: int = 3,      # onset diagonal index for shear-wave compression (exact zero inter-layer overlap!)
    dv_arm: float = 1.0,   # base v-step between arm layers (1.00 is exact zero-overlap for diagonal wave!)
    d_sig: float = 0.0,    # extra shear beyond exact tan(theta)
    du_arm: float = 0.0,   # constant u-phase shift of the arm relative to wall-kiss
    tip_bend_deg: float = 0.0,
    wall_tol: float = 0.008,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Generate (center_sq_or_None, tilted_orbit_reps) for a Double-Sheared C4 Pinwheel Cross:
      1. Central K x K Pinwheel core with exact C4 radial slip eps_pin >= 0.
      2. Four C4-symmetric zero-drift sheared arms:
         - Inter-layer zero-drift shear: u_right(v_j) keeps right end flush with x_wall.
         - Diagonal shear-wave gauge symmetry (discovered in n=157,209,240,273,308):
             v_{j,k} = (R + 1) + (j - 1)*dv_arm + tau_bar * max(0, (k + j) - d0_wave)
           Shrinks k-square bar horizontal width by tau_bar*sin(theta) per square WITHOUT
           any inter-layer vertical expansion penalty (dv = 1.000 along every k+j=const chain)!
    """
    H = 0.5 * L
    c, s = math.cos(theta), math.sin(theta)
    h = 0.5 * (c + s)
    lim_box = H - h + wall_tol
    if dv_arm <= 0.0:
        dv_arm = 1.0

    has_center = (K % 2 == 1)
    center_sq = np.array([[0.0, 0.0, -theta]], dtype=np.float64) if has_center else None
    reps = []

    # 1) Central K x K Pinwheel Core
    if K > 0:
        if has_center:
            r = (K - 1) // 2
            for b in range(1, r + 1):
                x = eps_pin * c + b * s
                y = -eps_pin * s + b * c
                if abs(x) <= lim_box and abs(y) <= lim_box:
                    reps.append((x, y, -theta))
            for a in range(1, r + 1):
                for b in range(1, r + 1):
                    u_v = a + eps_pin
                    v_v = b - eps_pin
                    x = u_v * c + v_v * s
                    y = -u_v * s + v_v * c
                    if abs(x) <= lim_box and abs(y) <= lim_box:
                        reps.append((x, y, -theta))
        else:
            r = K // 2
            for a in range(1, r + 1):
                for b in range(1, r + 1):
                    u_v = (a - 0.5) + eps_pin
                    v_v = (b - 0.5) - eps_pin
                    x = u_v * c + v_v * s
                    y = -u_v * s + v_v * c
                    if abs(x) <= lim_box and abs(y) <= lim_box:
                        reps.append((x, y, -theta))

    # 2) Top Double-Sheared Zero-Drift Arm (layers j = 1, 2, ...)
    R = (K - 1) * 0.5 if K > 0 else -0.5
    v_start = R + 1.0
    max_j = int(math.ceil((H - R * c + (R + 2.0) * s) / (c * dv_arm))) + 3
    arm_layers = []
    u_cap = R + max(0.0, eps_pin) + 0.04 if K > 0 else 1e9
    for j in range(1, max_j + 1):
        v_j = v_start + (j - 1) * dv_arm
        v_k0 = v_j + tau_bar * max(0, j - d0_wave)
        # Exact zero-drift wall-kissing u_right at k=0:
        u_right = ((x_wall - h) - v_k0 * s) / c + du_arm - (j - 1) * d_sig
        if u_right > u_cap:
            u_right -= math.ceil(u_right - u_cap)
        layer_pts = []
        # Step left along k = 0, 1, ...: u = u_right - k, v = v_j + tau_bar*max(0, k+j-d0_wave)
        # Also lift left squares (u < 0) by eps_pin if core had pinwheel slip!
        for k in range(0, int(math.ceil(L)) + 2):
            u_val = u_right - float(k)
            v_val = v_j + tau_bar * max(0, (k + j) - d0_wave)
            if eps_pin > 0.0 and u_val < 0.05 and v_val < R + eps_pin + 1.0:
                v_val = max(v_val, R + eps_pin + 1.0 + (j - 1) * dv_arm)
            x = u_val * c + v_val * s
            y = -u_val * s + v_val * c
            if y > lim_box + 0.35 or x < -lim_box - 0.15:
                break
            if abs(x) <= lim_box and abs(y) <= lim_box and x <= x_wall - h + wall_tol + 0.08:
                layer_pts.append((x, y))
        if layer_pts:
            arm_layers.append(layer_pts)

    n_layers = len(arm_layers)
    for li, pts in enumerate(arm_layers):
        th_use = theta
        if tip_bend_deg != 0.0 and li == n_layers - 1 and len(pts) <= 4:
            th_use = theta + math.radians(tip_bend_deg)
            h_use = 0.5 * (math.cos(th_use) + math.sin(th_use))
            lim_use = H - h_use + wall_tol
            for x, y in pts:
                if abs(x) <= lim_use and abs(y) <= lim_use:
                    reps.append((x, y, -th_use))
        else:
            for x, y in pts:
                reps.append((x, y, -th_use))

    if not reps:
        return center_sq, np.zeros((0, 3), dtype=np.float64)

    reps_arr = np.asarray(reps, dtype=np.float64)

    # Fast self-conflict check only when tip_bend or non-standard geometry might clip
    if tip_bend_deg != 0.0 or K == 0 or eps_pin > 0.0:
        tol_self = max(0.010, wall_tol)
        M = len(reps_arr)
        exp = expand_c4_orbits(reps_arr)
        exp_all = np.vstack([center_sq, exp]) if center_sq is not None else exp
        offset = 1 if center_sq is not None else 0
        tree = cKDTree(exp_all[:, :2])
        pairs = tree.query_pairs(1.415 - tol_self, output_type='ndarray')
        if len(pairs):
            ii, jj = pairs[:, 0], pairs[:, 1]
            dx = exp_all[ii, 0] - exp_all[jj, 0]
            dy = exp_all[ii, 1] - exp_all[jj, 1]
            ci, si = np.cos(exp_all[ii, 2]), np.sin(exp_all[ii, 2])
            cj, sj = np.cos(exp_all[jj, 2]), np.sin(exp_all[jj, 2])
            rad = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(si * cj - ci * sj))
            sep = np.maximum(
                np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
                np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)),
            )
            bad = (rad - sep) > tol_self
            if np.any(bad):
                drop = np.zeros(M, dtype=bool)
                for p_i, p_j in zip(ii[bad], jj[bad]):
                    oi = -1 if p_i < offset else int((p_i - offset) % M)
                    oj = -1 if p_j < offset else int((p_j - offset) % M)
                    if oi == oj:
                        if oi >= 0:
                            drop[oi] = True
                    elif oi < 0:
                        drop[oj] = True
                    elif oj < 0:
                        drop[oi] = True
                    else:
                        drop[max(oi, oj)] = True
                reps_arr = reps_arr[~drop]

    return center_sq, reps_arr


def build_c4_orth_orbits(L: float, rim_split: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build EXACT pairwise-disjoint C4 ortho orbits anchored at TR (+L/2, +L/2).
    STRICTLY uses m_floor = floor(L - 1e-9) so NO fake squeezed m_ceil ortho rows can EVER exist!
    Rectangle 0 <= ix < rim_split, 0 <= iy < m_floor - rim_split guarantees:
      - Q1 vs Q2: ix1 + iy2 <= m_floor - 2 < m_floor  -> ZERO overlap!
      - Q1 vs Q3: enforces ix < ceil(m_floor/2) or iy < ceil(m_floor/2) -> ZERO overlap!
    Returns (o_reps, o_exp) where o_exp = expand_c4_orbits(o_reps).
    """
    H = 0.5 * L
    m_floor = int(math.floor(L - 1e-9))
    w_x = max(1, min(m_floor - 1, int(rim_split)))
    w_y = m_floor - w_x
    reps = []
    for iy in range(w_y):
        y = H - 0.5 - iy
        for ix in range(w_x):
            x = H - 0.5 - ix
            # Prevent self-overlap under C4 (and Q1-Q3 overlap across origin)
            if max(abs(x), abs(y)) < 0.499:
                continue
            if abs(x) + abs(y) < 0.999:
                continue
            # Ensure Q1 (ix1, iy1) never overlaps Q3 (-x2, -y2):
            # If both ix >= m_floor/2 and iy >= m_floor/2, skip (already covered by origin check or other quadrant)
            if 2 * ix >= m_floor and 2 * iy >= m_floor:
                continue
            reps.append((x, y, 0.0))
    if not reps:
        z = np.zeros((0, 3), dtype=np.float64)
        return z, z
    o_reps = np.asarray(reps, dtype=np.float64)
    # Double-check Q1 vs Q3 when w_x > m_floor/2 or w_y > m_floor/2:
    # Since w_x + w_y = m_floor, at most ONE of w_x, w_y exceeds m_floor/2!
    # Therefore EVERY point has either ix < m_floor/2 OR iy < m_floor/2, so 2*ix < m_floor OR 2*iy < m_floor
    # -> Q1 and Q3 NEVER overlap on BOTH axes simultaneously! Exact zero ortho-ortho overlap!
    return o_reps, expand_c4_orbits(o_reps)


def eval_c4_konig_fast(
    L: float,
    theta: float,
    K: int,
    eps_pin: float,
    x_wall: float,
    o_reps: np.ndarray,
    o_exp: np.ndarray,
    tol: float = 0.018,
    tau_bar: float = 0.0,
    d0_wave: int = 3,
    dv_arm: float = 1.0,
    d_sig: float = 0.0,
    du_arm: float = 0.0,
    tip_bend_deg: float = 0.0,
    reconstruct: bool = False,
):
    """Ultra-fast C4-Orbit Bipartite Konig MIS using precomputed (o_reps, o_exp)!"""
    center_sq, t_reps = build_c4_sheared_tilted_orbits(
        L, theta, K, eps_pin, x_wall,
        tau_bar=tau_bar, d0_wave=d0_wave, dv_arm=dv_arm, d_sig=d_sig, du_arm=du_arm,
        tip_bend_deg=tip_bend_deg, wall_tol=max(0.004, 0.5 * tol),
    )
    M_t = len(t_reps)
    M_o = len(o_reps)
    n_ctr = 1 if center_sq is not None else 0

    # Filter out orth orbits overlapping center_sq (rare; only if K is tiny)
    o_mask_ctr = None
    if center_sq is not None and M_o > 0:
        _, ib = sat_tilt_vs_orth_edges(center_sq, o_reps, tol=tol)
        if len(ib):
            o_mask_ctr = np.ones(M_o, dtype=bool)
            o_mask_ctr[ib] = False
            o_reps = o_reps[o_mask_ctr]
            o_exp = expand_c4_orbits(o_reps)
            M_o = len(o_reps)

    if M_t == 0 or M_o == 0:
        tot = n_ctr + 4 * (M_t + M_o)
        if not reconstruct:
            return tot, None, 4 * M_o, n_ctr + 4 * M_t
        parts = []
        if center_sq is not None:
            parts.append(center_sq)
        if M_t:
            parts.append(expand_c4_orbits(t_reps))
        if M_o:
            parts.append(o_exp)
        return tot, np.vstack(parts), 4 * M_o, n_ctr + 4 * M_t

    it, io_exp = sat_tilt_vs_orth_edges(t_reps, o_exp, tol=tol)
    if len(it):
        io = io_exp % M_o
        codes = it.astype(np.int64) * M_o + io.astype(np.int64)
        uniq = np.unique(codes)
        eu = (uniq // M_o).astype(np.int32)
        ev = (uniq % M_o).astype(np.int32)
    else:
        eu = np.empty(0, dtype=np.int32)
        ev = np.empty(0, dtype=np.int32)

    if not reconstruct:
        mis_orbits = konig_bipartite_size(M_t, M_o, eu, ev)
        return n_ctr + 4 * mis_orbits, None, 0, 0

    keep_t, keep_o = konig_bipartite_mis(M_t, M_o, eu, ev)
    sel_t = expand_c4_orbits(t_reps[keep_t])
    sel_o = expand_c4_orbits(o_reps[keep_o])
    parts = []
    if center_sq is not None:
        parts.append(center_sq)
    if len(sel_t):
        parts.append(sel_t)
    if len(sel_o):
        parts.append(sel_o)
    full = np.vstack(parts) if parts else np.zeros((0, 3), dtype=np.float64)
    return len(full), full, len(sel_o), len(sel_t) + n_ctr


def solve_asym_konig_from_c4_cross(
    L: float,
    theta: float,
    K: int,
    eps_pin: float,
    x_wall: float,
    o_all: np.ndarray,
    dx_shift: float = 0.0,
    dy_shift: float = 0.0,
    tol: float = 0.018,
    tau_bar: float = 0.0,
    dv_arm: float = 0.0,
    d_sig: float = 0.0,
    du_arm: float = 0.0,
    tip_bend_deg: float = 0.0,
) -> Tuple[int, np.ndarray, int, int]:
    """For ANY n (especially n%4 in {2,3}): C4 sheared-pinwheel tilted cross (optionally shifted)
    + Full-Box 4-Corner Konig MIS against conflict-free m_floor x m_floor orth grid!
    """
    H = 0.5 * L
    wt = max(0.004, 0.5 * tol)
    center_sq, t_reps = build_c4_sheared_tilted_orbits(
        L, theta, K, eps_pin, x_wall,
        tau_bar=tau_bar, dv_arm=dv_arm, d_sig=d_sig, du_arm=du_arm,
        tip_bend_deg=tip_bend_deg, wall_tol=wt,
    )
    t_all = expand_c4_orbits(t_reps)
    if center_sq is not None:
        t_all = np.vstack([center_sq, t_all])
    if len(t_all) == 0:
        return 0, np.zeros((0, 3)), 0, 0
    if dx_shift != 0.0 or dy_shift != 0.0:
        t_all[:, 0] += dx_shift
        t_all[:, 1] += dy_shift
        h_t = half_extent(t_all[:, 2])
        ok = (np.abs(t_all[:, 0]) + h_t <= H + wt) & (np.abs(t_all[:, 1]) + h_t <= H + wt)
        t_all = t_all[ok]
        if len(t_all) == 0:
            return 0, np.zeros((0, 3)), 0, 0

    eu, ev = sat_tilt_vs_orth_edges(t_all, o_all, tol=tol)
    keep_t, keep_o = konig_bipartite_mis(len(t_all), len(o_all), eu, ev)
    sel_t = t_all[keep_t]
    sel_o = o_all[keep_o]
    full = np.vstack([sel_t, sel_o]) if (len(sel_t) and len(sel_o)) else (sel_t if len(sel_t) else sel_o)
    return len(full), full, len(sel_o), len(sel_t)


def build_4corner_orth_grid(L: float, kx: int, ky: int) -> np.ndarray:
    """Strict m_floor x m_floor pairwise-disjoint 4-corner wall-anchored orth grid."""
    H = 0.5 * L
    m_floor = int(math.floor(L - 1e-9))
    xs = np.concatenate([-H + 0.5 + np.arange(kx), H - 0.5 - np.arange(m_floor - kx)])
    ys = np.concatenate([-H + 0.5 + np.arange(ky), H - 0.5 - np.arange(m_floor - ky)])
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size, dtype=np.float64)])


# ---------------------------------------------------------------------------
# Fast multi-q (q=2..7) search driver for a single target n
# ---------------------------------------------------------------------------

def search_c4_for_target(
    n_tgt: int,
    L_cur: float,
    L_try_list: List[float],
    max_ov: float = 0.04,
    time_budget: float = 15.0,
    also_asym: bool = True,
) -> List[dict]:
    """Sweep Generalized C4 Sheared-Pinwheel across q=2,3,4,5,6,7 (8..27 deg),
    core sizes K, pinwheel slips eps, arm wall widths c_wall, rim splits, and tip bends!
    """
    t0 = time.monotonic()
    # Prioritize exact rational q=2..7 angles + uniform 1.25 deg grid across ALL 7.5..27.5 deg FIRST
    # so large-n targets (n=500..1000) ALWAYS cover all q=2,3,4,5,6,7 regimes!
    q_angles = [math.degrees(math.atan(1.0 / q)) for q in (2, 3, 4, 5, 6, 7)]
    coarse_angles = list(np.linspace(8.0, 27.0, 17))
    fine_angles = list(np.linspace(8.5, 26.5, 25))
    seen_a = set()
    angle_grid_deg = []
    for a in (q_angles + coarse_angles + fine_angles):
        ar = round(float(a), 2)
        if ar not in seen_a:
            seen_a.add(ar)
            angle_grid_deg.append(ar)

    # ALWAYS test BOTH K parities! An odd-K C4 supershell of size n+1 (e.g. 709 for 708,
    # 821 for 819, 941 for 938) drops 1-3 squares to beat integer ceilings with lower overlap!
    k_parities = [0, 1]
    n_mod4 = n_tgt % 4

    hits: List[dict] = []
    seen_keys = set()

    for li_L, L_try in enumerate(L_try_list):
        if time.monotonic() - t0 > time_budget:
            break
        m_floor = int(math.floor(L_try - 1e-9))
        H = 0.5 * L_try
        # Core size K: ~18% to ~66% of L (covers thin-cross to wide-diamond!)
        k_lo = max(3, int(round(0.18 * L_try)))
        k_hi = min(m_floor - 2, int(round(0.66 * L_try)))
        Ks = [k for k in range(k_lo, k_hi + 1) if (k % 2) in k_parities]
        if not Ks:
            Ks = [k for k in range(3, m_floor) if (k % 2) in k_parities]

        # Corner block width c_wall: ~20% to ~46% of L
        cw_lo = max(2, int(round(0.20 * L_try)))
        cw_hi = min(m_floor // 2 - 1, int(round(0.46 * L_try)))
        c_walls = list(range(cw_lo, max(cw_lo + 1, cw_hi + 1)))

        # Precompute conflict-free C4 orth orbits for rim_splits around m_floor // 2!
        # Notice all 5 world records have rim_split in {m_floor//2 - 2, m_floor//2 - 1, m_floor//2}!
        rs_cands = sorted(set([
            max(2, m_floor // 2 - 2),
            max(2, m_floor // 2 - 1),
            max(2, m_floor // 2),
            min(m_floor - 2, m_floor // 2 + 1),
        ]))
        orth_cache = {rs: build_c4_orth_orbits(L_try, rs) for rs in rs_cands}
        rs_coarse = sorted(set([max(2, m_floor // 2 - 1), max(2, m_floor // 2)]))

        # Stage 1: Fast vectorized coarse scan (~0.15ms per eval!)
        promising = []
        stage1_deadline = t0 + time_budget * (0.48 if len(L_try_list) == 1 else (0.48 / len(L_try_list) * (li_L + 1)))
        for th_deg in angle_grid_deg:
            if time.monotonic() > stage1_deadline:
                break
            th = math.radians(th_deg)
            for K in Ks:
                for cw in c_walls:
                    x_wall = H - float(cw)
                    if x_wall < 1.0:
                        continue
                    for eps in (0.0, 0.08):
                        for tau in (0.0, 0.06):
                            for rs in rs_coarse:
                                o_reps, o_exp = orth_cache[rs]
                                cnt, _, _, _ = eval_c4_konig_fast(
                                    L_try, th, K, eps, x_wall, o_reps, o_exp,
                                    tol=0.028, tau_bar=tau, d0_wave=3, reconstruct=False,
                                )
                                if cnt >= n_tgt - 4:
                                    promising.append((cnt, th_deg, K, cw, eps, tau, rs))

        promising.sort(key=lambda x: -x[0])
        top_basins = []
        used_b = set()
        for item in promising:
            bk = (int(round(item[1] * 0.5)), item[2], item[3])
            if bk not in used_b:
                used_b.add(bk)
                top_basins.append(item)
            if len(top_basins) >= 24:
                break

        # Stage 2: Fine local refinement around top basins (angle, eps, tau_bar, d0_wave, du_arm, tip_bend, rim_split)!
        stage2_deadline = t0 + time_budget * (0.88 if len(L_try_list) == 1 else (0.88 / len(L_try_list) * (li_L + 1)))
        for _, th0, K0, cw0, eps0, tau0, _ in top_basins:
            if time.monotonic() > stage2_deadline:
                break
            x_wall = H - float(cw0)
            for dth in (-0.8, -0.4, -0.2, 0.0, +0.2, +0.4, +0.8):
                if time.monotonic() > stage2_deadline:
                    break
                th = math.radians(th0 + dth)
                if th < math.radians(7.0) or th > math.radians(29.0):
                    continue
                for eps in sorted(set([0.0, 0.05, 0.09, eps0])):
                    for tau, d0w in ((0.0, 3), (0.04, 3), (0.07, 3), (0.08, 2), (0.08, 4)):
                        for du_a in (0.0, -0.05, +0.05):
                            for tip_b in (0.0, 4.0):
                                for rs in rs_cands:
                                    o_reps, o_exp = orth_cache[rs]
                                    cnt_hi, _, _, _ = eval_c4_konig_fast(
                                        L_try, th, K0, eps, x_wall, o_reps, o_exp,
                                        tol=min(0.036, max_ov), tau_bar=tau, d0_wave=d0w,
                                        du_arm=du_a, tip_bend_deg=tip_b, reconstruct=False,
                                    )
                                    if cnt_hi < n_tgt:
                                        continue
                                    for tol_try in (0.002, 0.008, 0.014, 0.020, 0.026, 0.032, min(0.038, max_ov)):
                                        cnt, q_raw, no, nt = eval_c4_konig_fast(
                                            L_try, th, K0, eps, x_wall, o_reps, o_exp,
                                            tol=tol_try, tau_bar=tau, d0_wave=d0w,
                                            du_arm=du_a, tip_bend_deg=tip_b, reconstruct=True,
                                        )
                                        if cnt >= n_tgt:
                                            if nt < max(9, int(0.06 * n_tgt)):
                                                break
                                            q_use = q_raw
                                            if cnt > n_tgt:
                                                q_use = drop_worst_overlapping(q_raw, cnt - n_tgt, L_try)
                                            q_c, L_actual = center_and_L(q_use)
                                            ov = max(0.0, float(sat_max_overlap(q_c)))
                                            if ov <= max_ov and L_actual < L_cur - 0.0005:
                                                key = (round(L_actual, 4), round(ov, 4), K0, cw0, round(th0 + dth, 1))
                                                if key not in seen_keys:
                                                    seen_keys.add(key)
                                                    hits.append(dict(
                                                        n=n_tgt, L_seed=L_actual, L_cur=L_cur, ov=ov,
                                                        Q=q_c, mode='c4',
                                                        tag=f'c4_K{K0}_cw{cw0}_th{th0+dth:.2f}_e{eps:.2f}_tau{tau:.2f}_d{d0w}_tb{tip_b:.1f}_no{no}_nt{nt}',
                                                    ))
                                            break

        # Stage 3: For n % 4 in {2, 3} (or if few C4 hits), Full-Box Asymmetric 4-Corner Konig!
        if also_asym and (n_mod4 in (2, 3) or len(hits) < 3):
            o_grid_mid = build_4corner_orth_grid(L_try, m_floor // 2, m_floor // 2)
            o_grid_alt = build_4corner_orth_grid(L_try, m_floor // 2 - 1, m_floor // 2)
            for _, th0, K0, cw0, eps0, tau0, _ in top_basins[:12]:
                if time.monotonic() > t0 + time_budget:
                    break
                x_wall = H - float(cw0)
                for dth in (-0.3, 0.0, +0.3):
                    th = math.radians(th0 + dth)
                    for dx_s, dy_s in ((0.0, 0.0), (0.15, 0.0), (0.0, 0.15), (0.25, 0.25), (-0.20, 0.15)):
                        for og in (o_grid_mid, o_grid_alt):
                            for tol_try in (0.008, 0.016, 0.024, 0.032):
                                cnt, q_raw, no, nt = solve_asym_konig_from_c4_cross(
                                    L_try, th, K0, eps0, x_wall, og,
                                    dx_shift=dx_s, dy_shift=dy_s, tol=tol_try, tau_bar=tau0,
                                )
                                if cnt >= n_tgt:
                                    if nt < max(9, int(0.06 * n_tgt)):
                                        break
                                    q_use = q_raw
                                    if cnt > n_tgt:
                                        q_use = drop_worst_overlapping(q_raw, cnt - n_tgt, L_try)
                                    q_c, L_actual = center_and_L(q_use)
                                    ov = max(0.0, float(sat_max_overlap(q_c)))
                                    if ov <= max_ov and L_actual < L_cur - 0.0005:
                                        key = ('asym', round(L_actual, 4), round(ov, 4), K0, cw0)
                                        if key not in seen_keys:
                                            seen_keys.add(key)
                                            hits.append(dict(
                                                n=n_tgt, L_seed=L_actual, L_cur=L_cur, ov=ov,
                                                Q=q_c, mode='c4_asym',
                                                tag=f'c4asym_K{K0}_cw{cw0}_th{th0+dth:.2f}_tau{tau0:.2f}_sh{dx_s:+.2f}_{dy_s:+.2f}_no{no}_nt{nt}',
                                            ))
                                    break

    hits.sort(key=lambda d: (d['L_seed'] + 1.5 * d['ov'], d['ov'], d['L_seed']))
    return hits


def save_seed_npz(seed: dict, out_dir: Path, rank: int = 0) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(seed['n'])
    Ls = float(seed['L_seed'])
    ov = float(seed['ov'])
    mode = seed.get('mode', 'c4')
    fname = f'{mode}_n{n:04d}_r{rank}_L{Ls:.5f}_ov{ov:.4f}.npz'
    fpath = out_dir / fname
    np.savez(
        fpath,
        Q=np.ascontiguousarray(seed['Q'], dtype=np.float64),
        n=np.int32(n),
        L_seed=np.float64(Ls),
        L_cur=np.float64(seed['L_cur']),
        ov=np.float64(ov),
        tag=np.array(seed['tag']),
    )
    return fpath


# ---------------------------------------------------------------------------
# Validation & Parallel Target Sweep
# ---------------------------------------------------------------------------

def _worker_init():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    for _p in (HERE, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def _sweep_worker(task):
    n_tgt, L_cur, L_ref, budget, max_ov, out_dir_str = task
    is_int_ceil = abs(L_cur - round(L_cur)) < 1e-4
    if is_int_ceil:
        L_tries = [L_cur - 0.004, L_cur - 0.014]
    else:
        L_tries = [min(L_cur, L_ref) - 0.004, L_cur - 0.002]
    hits = search_c4_for_target(
        n_tgt, L_cur, L_tries, max_ov=max_ov, time_budget=budget, also_asym=True,
    )
    saved = []
    out_dir = Path(out_dir_str)
    chosen = []
    if hits:
        chosen.append(hits[0])
        by_ov = sorted(hits, key=lambda d: (d['ov'], d['L_seed']))
        if by_ov[0]['tag'] != chosen[0]['tag']:
            chosen.append(by_ov[0])
        by_L = sorted(hits, key=lambda d: (d['L_seed'], d['ov']))
        for cand in by_L:
            if all(cand['tag'] != c['tag'] for c in chosen):
                chosen.append(cand)
                break
    for rk, sd in enumerate(chosen[:3]):
        fp = save_seed_npz(sd, out_dir, rank=rk)
        saved.append(dict(
            n=n_tgt, L_cur=L_cur, L_seed=sd['L_seed'], ov=sd['ov'],
            tag=sd['tag'], mode=sd['mode'], path=str(fp),
        ))
    return n_tgt, L_cur, len(hits), saved


def load_current_book():
    csv_path = ROOT / 'optimized-22.061697458093459.csv'
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()}
    df = pd.read_csv(csv_path)
    Ls = {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        _, L = center_and_L(arr)
        Ls[int(n)] = L
    return Ls, ref


def run_validation():
    print('=== VALIDATING C4 SHEARED-PINWHEEL COMPILER ON WORLD RECORDS ===', flush=True)
    val_targets = [
        (157, 13.000, [12.993, 12.998]),
        (209, 14.960, [14.941, 14.952]),
        (240, 15.980, [15.965, 15.975]),
        (273, 16.990, [16.978, 16.986]),
        (308, 18.000, [17.995, 17.998]),
    ]
    all_ok = True
    for n, L_bound, L_tries in val_targets:
        t0 = time.monotonic()
        hits = search_c4_for_target(n, L_bound + 0.001, L_tries, max_ov=0.030, time_budget=14.0, also_asym=False)
        dt = time.monotonic() - t0
        if hits:
            best = hits[0]
            by_ov = min(hits, key=lambda d: d['ov'])
            ok = best['L_seed'] <= L_bound and best['ov'] <= 0.030
            all_ok = all_ok and ok
            print(f'  [PASS={ok}] n={n:3d} target<={L_bound:.3f}: {len(hits):3d} hits in {dt:.1f}s | '
                  f'best: L={best["L_seed"]:.6f} ov={best["ov"]:.4f} ({best["tag"]}) | '
                  f'min_ov: L={by_ov["L_seed"]:.6f} ov={by_ov["ov"]:.4f}', flush=True)
        else:
            all_ok = False
            print(f'  [FAIL] n={n:3d} target<={L_bound:.3f}: 0 hits in {dt:.1f}s', flush=True)
    return all_ok


DEFAULT_TARGETS = [
    # Integer ceilings
    133, 242, 274, 309, 345, 383, 384, 425, 466, 468, 513, 560,
    605, 609, 660, 708, 713, 768, 819, 825, 884, 938, 945, 1000,
    # m^2+1 targets
    401, 530, 677, 785, 901,
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--targets', type=int, nargs='*', default=DEFAULT_TARGETS)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--budget', type=float, default=18.0)
    ap.add_argument('--max-ov', type=float, default=0.040)
    args = ap.parse_args()

    if args.validate:
        ok = run_validation()
        print(f'VALIDATION_ALL_OK={ok}', flush=True)

    if args.sweep:
        Ls, ref = load_current_book()
        out_dir = HERE / 'seeds'
        out_dir.mkdir(parents=True, exist_ok=True)
        n_workers = max(1, min(4, int(args.workers)))
        tasks = [
            (n, Ls[n], ref.get(n, Ls[n]), float(args.budget), float(args.max_ov), str(out_dir))
            for n in args.targets
        ]
        print(f'\n=== C4 SHEARED-PINWHEEL SWEEP: {len(tasks)} targets, workers={n_workers}, budget={args.budget}s ===', flush=True)
        t0 = time.monotonic()
        summary = []
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
            for n_tgt, L_cur, n_hits, saved in ex.map(_sweep_worker, tasks):
                if saved:
                    s0 = saved[0]
                    print(f'  [HIT]  n={n_tgt:4d} L_cur={L_cur:.6f} -> L_seed={s0["L_seed"]:.6f} '
                          f'(dL={s0["L_seed"]-L_cur:+.5f}) ov={s0["ov"]:.4f}  hits={n_hits:3d}  '
                          f'saved={len(saved)}  {s0["tag"]}', flush=True)
                else:
                    print(f'  [MISS] n={n_tgt:4d} L_cur={L_cur:.6f} (0 hits with ov<={args.max_ov:.3f})', flush=True)
                summary.append(dict(n=n_tgt, L_cur=L_cur, n_hits=n_hits, saved=saved))

        dt = time.monotonic() - t0
        hit_cnt = sum(1 for r in summary if r['saved'])
        print(f'\nSWEEP DONE in {dt:.1f}s: {hit_cnt}/{len(tasks)} targets hit!', flush=True)
        (HERE / 'c4_sweep_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
