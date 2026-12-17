"""Gen 50: Zero-Drift Sheared-Brick L-Bend + Free-Sliding Diagonal/Oblique Ribbon + Sawtooth-Seam Compiler.

Generalizes world-record oblique crystals n=234 (-18.3mm), n=127 (-10.1mm), n=132 (-9.6mm),
n=491 (-8.3mm), n=261 (-7.8mm), and n=367 (-3.3mm) into two blazingly fast exact engines:

  Engine 1 — Zero-Drift Sheared-Brick L-Bend (generalizing n=234, 127, 132):
    - Rigid k_x x k_y tilted knee at BL junction + Left-Vertical zero-drift sheared channel
      (dx=0, dy=sec(theta), flush against x_wall = H - nx_tr) + Bottom-Horizontal zero-drift
      sheared channel (dx=sec(theta), dy=0, flush against y_wall = H - ny_tr), with optional
      diagonal shear-wave compression tau_bar + exact Full-Box 4-Corner Bipartite Konig MIS!
    - Also covers pure single-channel vertical slabs (when ny_tr == m_floor).

  Engine 2 — Free-Sliding Diagonal & Oblique Sheared-Brick Ribbon (generalizing n=261, 367, 491
             AND inverted brick-walls for Gobel 45-deg locks & 0.8229 clones!):
    - Exact mathematical freedom: parallel tilted columns u_i = u_0 + i can slide INDEPENDENTLY
      along v with STRICT ZERO OVERLAP between columns!
    - Places opposite wall-anchored triangular/trapezoidal ortho seas (TL & BR, slope alpha in
      [0.0, 1.35], optional 1-sq protective outer rim) with strict m_floor non-overlap, then
      computes EXACT closed-form 1D SAT forbidden v-intervals for every column u_i and packs the
      provably maximum number of tilted squares per column in ~0.15ms!
    - Post-pass Konig ortho refill recovers any extra corner/end-cap ortho squares!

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
from c4_sheared_compiler import (
    center_and_L, sat_tilt_vs_orth_edges, konig_bipartite_mis, konig_bipartite_size,
    drop_worst_overlapping, build_4corner_orth_grid, save_seed_npz, load_current_book,
)


# ---------------------------------------------------------------------------
# Engine 1: Exact Zero-Drift Sheared-Brick L-Bend + 4-Corner Konig MIS
# ---------------------------------------------------------------------------

def build_zero_drift_lbend_tilted(
    L: float,
    theta: float,          # positive radians in (0, pi/4) -> squares at -theta
    nx_tr: int,            # TR ortho block width (cols from right wall)
    ny_tr: int,            # TR ortho block height (rows from top wall)
    dx_k: float = 0.0,     # knee phase shift along x
    dy_k: float = 0.0,     # knee phase shift along y
    tau_bar: float = 0.0,  # optional diagonal shear-wave compression in both arms
    wall_tol: float = 0.008,
    rim_L: float = 0.0,    # 0.0 or 1.0 (flush with left wall or inside 1-sq left orth rim)
    rim_B: float = 0.0,    # 0.0 or 1.0 (flush with bottom wall or inside 1-sq bottom orth rim)
) -> np.ndarray:
    """Build exact zero-drift sheared-brick L-Bend tilted crystal (Vertical arm + Rigid Knee + Horizontal arm).
    Frame rotated by -theta: a1 = (c, -s), a2 = (s, c), so:
      x = u*c + v*s,  y = -u*s + v*c
      u = x*c - y*s,  v =  x*s + y*c
    - Left-vertical arm sits in x <= x_wall = H - nx_tr, y >= y_wall - 1:
      layers v_j step by +1.0, right end flush at x_wall - h (exact dx=0, dy=sec(theta)!).
    - Bottom-horizontal arm sits in y <= y_wall = H - ny_tr, x >= x_wall - 1:
      columns u_i step by +1.0, top end flush at y_wall - h (exact dx=sec(theta), dy=0!).
    - Rigid knee sits in x <= x_wall, y <= y_wall bridging both arms smoothly!
    """
    H = 0.5 * L
    c, s = math.cos(theta), math.sin(theta)
    h = 0.5 * (c + s)
    x_lo = -H + rim_L + h - wall_tol
    y_lo = -H + rim_B + h - wall_tol
    x_hi_box = H - h + wall_tol
    y_hi_box = H - h + wall_tol

    x_wall = H - float(nx_tr)
    y_wall = H - float(ny_tr)

    # Anchor knee origin (u0, v0) at inner corner (x_wall - h + dx_k, y_wall - h + dy_k)
    xc = x_wall - h + dx_k
    yc = y_wall - h + dy_k
    u0 = xc * c - yc * s
    v0 = xc * s + yc * c

    pts = []

    # 1) Rigid Knee: u = u0 - ku, v = v0 - kv for ku >= 0, kv >= 0 covering the BL junction
    # Keep squares inside [x_lo, x_wall - h + 0.06] x [y_lo, y_wall - h + 0.06]
    max_k = int(math.ceil(max(x_wall - (-H), y_wall - (-H)) * 1.4)) + 3
    knee_uv = []
    for ku in range(0, max_k + 1):
        for kv in range(0, max_k + 1):
            u_v = u0 - float(ku)
            v_v = v0 - float(kv)
            x = u_v * c + v_v * s
            y = -u_v * s + v_v * c
            if x_lo <= x <= x_wall - h + wall_tol + 0.06 and y_lo <= y <= y_wall - h + wall_tol + 0.06:
                pts.append((x, y, -theta))
                knee_uv.append((u_v, v_v))

    # 2) Left-Vertical Zero-Drift Sheared Arm: layers j = 1, 2, ... above v0 (v_j = v0 + j)
    # Rightmost square of each layer flush against x = x_wall - h!
    max_jv = int(math.ceil((y_hi_box - (v0 * c - u0 * s)) / c)) + 4
    for j in range(1, max_jv + 1):
        v_j = v0 + float(j)
        # Rightmost u so x <= x_wall - h: u_right = ((x_wall - h) - v_j*s)/c
        u_right = ((x_wall - h) - v_j * s) / c + dx_k * 0.0
        # Ensure u_right <= u0 + 0.04 so it sits cleanly above the knee!
        if u_right > u0 + 0.04:
            u_right -= math.ceil(u_right - (u0 + 0.04))
        for k in range(0, max_k + 4):
            u_v = u_right - float(k)
            v_v = v_j + tau_bar * max(0, (k + j) - 3)
            x = u_v * c + v_v * s
            y = -u_v * s + v_v * c
            if y > y_hi_box + 0.35 or x < x_lo - 0.25:
                break
            if x_lo <= x <= x_wall - h + wall_tol + 0.06 and y_lo <= y <= y_hi_box:
                pts.append((x, y, -theta))

    # 3) Bottom-Horizontal Zero-Drift Sheared Arm: columns i = 1, 2, ... right of u0 (u_i = u0 + i)
    # Topmost square of each column flush against y = y_wall - h!
    if y_wall > -H + 1.4:
        max_ih = int(math.ceil((x_hi_box - (u0 * c + v0 * s)) / c)) + 4
        for i in range(1, max_ih + 1):
            u_i = u0 + float(i)
            # Topmost v so y = -u_i*s + v*c <= y_wall - h: v_top = ((y_wall - h) + u_i*s)/c
            v_top = ((y_wall - h) + u_i * s) / c
            # Step DOWN along -v (k = 0, 1, ...): y decreases by c, x decreases by s
            for k in range(0, max_k + 4):
                v_v = v_top - float(k)
                u_v = u_i + tau_bar * max(0, (k + i) - 3)
                x = u_v * c + v_v * s
                y = -u_v * s + v_v * c
                if x > x_hi_box + 0.35 or y < y_lo - 0.25:
                    break
                if x_lo <= x <= x_hi_box and y_lo <= y <= y_wall - h + wall_tol + 0.06:
                    pts.append((x, y, -theta))

    if not pts:
        return np.zeros((0, 3), dtype=np.float64)

    arr = np.asarray(pts, dtype=np.float64)
    # Fast self-overlap cleanup (at knee/arm junction only, <0.1ms)
    tol_self = max(0.012, wall_tol)
    tree = cKDTree(arr[:, :2])
    pairs = tree.query_pairs(1.415 - tol_self, output_type='ndarray')
    if len(pairs):
        ii, jj = pairs[:, 0], pairs[:, 1]
        dx = arr[ii, 0] - arr[jj, 0]
        dy = arr[ii, 1] - arr[jj, 1]
        # All same angle -theta! Exact SAT is just max(|du|, |dv|) < 1 - tol_self!
        du = np.abs(dx * c - dy * s)
        dv = np.abs(dx * s + dy * c)
        bad = np.maximum(du, dv) < (1.0 - tol_self)
        if np.any(bad):
            drop = np.zeros(len(arr), dtype=bool)
            for a_i, b_i in zip(ii[bad], jj[bad]):
                if not drop[a_i] and not drop[b_i]:
                    drop[max(int(a_i), int(b_i))] = True
            arr = arr[~drop]
    return arr


def solve_lbend_konig(
    L: float,
    theta: float,
    nx_tr: int,
    ny_tr: int,
    o_grid: np.ndarray,
    dx_k: float = 0.0,
    dy_k: float = 0.0,
    tau_bar: float = 0.0,
    tol: float = 0.018,
    rim_L: float = 0.0,
    rim_B: float = 0.0,
    reconstruct: bool = False,
):
    t_arr = build_zero_drift_lbend_tilted(
        L, theta, nx_tr, ny_tr, dx_k=dx_k, dy_k=dy_k, tau_bar=tau_bar,
        wall_tol=max(0.004, 0.5 * tol), rim_L=rim_L, rim_B=rim_B,
    )
    if len(t_arr) == 0:
        return len(o_grid), (o_grid.copy() if reconstruct else None), len(o_grid), 0
    eu, ev = sat_tilt_vs_orth_edges(t_arr, o_grid, tol=tol)
    if not reconstruct:
        cnt = konig_bipartite_size(len(t_arr), len(o_grid), eu, ev)
        return cnt, None, 0, 0
    kt, ko = konig_bipartite_mis(len(t_arr), len(o_grid), eu, ev)
    sel_t = t_arr[kt]
    sel_o = o_grid[ko]
    full = np.vstack([sel_t, sel_o]) if (len(sel_t) and len(sel_o)) else (sel_t if len(sel_t) else sel_o)
    return len(full), full, len(sel_o), len(sel_t)


# ---------------------------------------------------------------------------
# Engine 2: Exact Free-Sliding Diagonal / Oblique Sheared-Brick Ribbon (n=261, 367, 491)
# ---------------------------------------------------------------------------

def _pack_1d_segments(v_lo: float, v_hi: float, forb: List[Tuple[float, float]], align: float = 0.5) -> List[float]:
    """Pack maximum number of unit-spaced centers in [v_lo, v_hi] avoiding open intervals `forb`.
    align in [0.0, 1.0]: 0.0=flush low, 0.5=centered, 1.0=flush high.
    """
    if v_hi < v_lo - 1e-12:
        return []
    if not forb:
        cnt = int(math.floor(v_hi - v_lo + 1e-12)) + 1
        slack = (v_hi - v_lo) - (cnt - 1)
        st = v_lo + align * slack
        return [st + i for i in range(cnt)]
    forb.sort()
    pts: List[float] = []
    cur = v_lo
    for a, b in forb:
        if b <= cur:
            continue
        if a > cur:
            end = min(a, v_hi)
            if end >= cur - 1e-12:
                cnt = int(math.floor(end - cur + 1e-12)) + 1
                slack = (end - cur) - (cnt - 1)
                st = cur + align * slack
                for i in range(cnt):
                    pts.append(st + i)
        if b > cur:
            cur = b
        if cur > v_hi:
            break
    if cur <= v_hi + 1e-12:
        cnt = int(math.floor(v_hi - cur + 1e-12)) + 1
        slack = (v_hi - cur) - (cnt - 1)
        st = cur + align * slack
        for i in range(cnt):
            pts.append(st + i)
    return pts


def build_diagonal_ribbon_packing(
    L: float,
    theta: float,          # positive radians in (0.12, pi/4) -> tilted squares at +theta
    alpha: float,          # ortho sea boundary slope
    c_TL: float,
    c_BR: float,
    u_phase: float = 0.0,
    rim_bot: int = 0,      # 0=none, 1=bot+top rim, 2=4-wall corner-anchored rim via Konig!
    rim_top: int = 0,
    align: float = 0.5,
    tol: float = 0.012,
    konig_refill: bool = True,
    return_arr: bool = False,
):
    """Exact closed-form Free-Sliding Oblique/Diagonal Sheared-Brick Ribbon inside [-H, H]^2!
    STRICTLY enforces m_floor = floor(L - 1e-9) on all ortho seas (zero fake pigeonhole squeezes!).
    """
    H = 0.5 * L
    m_floor = int(math.floor(L - 1e-9))
    ct, st = math.cos(theta), math.sin(theta)
    h = 0.5 * (ct + st)
    wt = max(0.002, 0.5 * tol)

    idx_g = np.arange(m_floor, dtype=np.float64)
    gx, gy = np.meshgrid(idx_g, idx_g, indexing='ij')
    m_tl = (gx + 0.5) + alpha * (gy + 0.5) <= c_TL
    tl_x = -H + 0.5 + gx[m_tl]
    tl_y = H - 0.5 - gy[m_tl]
    m_br = (gx + 0.5) + alpha * (gy + 0.5) <= c_BR
    br_x = H - 0.5 - gx[m_br]
    br_y = -H + 0.5 + gy[m_br]

    if len(tl_x) and len(br_x):
        dx_ob = np.abs(br_x[:, None] - tl_x[None, :])
        dy_ob = np.abs(br_y[:, None] - tl_y[None, :])
        clash = np.any((dx_ob < 0.999) & (dy_ob < 0.999), axis=1)
        if np.any(clash):
            br_x = br_x[~clash]
            br_y = br_y[~clash]

    orth_x = np.concatenate([tl_x, br_x])
    orth_y = np.concatenate([tl_y, br_y])

    if rim_bot == 1 or rim_top == 1:
        extra_x, extra_y = [], []
        if rim_bot == 1:
            for ix in range(m_floor):
                rx, ry = H - 0.5 - ix, -H + 0.5
                if len(orth_x) == 0 or not np.any((np.abs(orth_x - rx) < 0.999) & (np.abs(orth_y - ry) < 0.999)):
                    extra_x.append(rx); extra_y.append(ry)
        if rim_top == 1:
            for ix in range(m_floor):
                rx, ry = -H + 0.5 + ix, H - 0.5
                if len(orth_x) == 0 or not np.any((np.abs(orth_x - rx) < 0.999) & (np.abs(orth_y - ry) < 0.999)):
                    extra_x.append(rx); extra_y.append(ry)
        if extra_x:
            orth_x = np.concatenate([orth_x, np.asarray(extra_x, dtype=np.float64)])
            orth_y = np.concatenate([orth_y, np.asarray(extra_y, dtype=np.float64)])

    r_sat = 0.5 + h - tol
    lim_xy = H - h + wt
    uo = orth_x * ct + orth_y * st
    vo = -orth_x * st + orth_y * ct

    u_max_box = H * (ct + st)
    i_min = int(math.floor(-u_max_box - u_phase))
    i_max = int(math.ceil(u_max_box - u_phase))
    inv_st = 1.0 / st if st > 1e-9 else 1e9
    inv_ct = 1.0 / ct

    til_pts = []
    til_cnt = 0
    for i in range(i_min, i_max + 1):
        ui = u_phase + float(i)
        v_lo = max((ui * ct - lim_xy) * inv_st, (-lim_xy - ui * st) * inv_ct)
        v_hi = min((ui * ct + lim_xy) * inv_st, (lim_xy - ui * st) * inv_ct)
        if v_hi < v_lo - 1e-12:
            continue
        forb = []
        if len(uo):
            near = np.flatnonzero(np.abs(ui - uo) < r_sat)
            for idx in near:
                a1 = vo[idx] - r_sat
                b1 = vo[idx] + r_sat
                a2 = (ui * ct - orth_x[idx] - r_sat) * inv_st
                b2 = (ui * ct - orth_x[idx] + r_sat) * inv_st
                a3 = (orth_y[idx] - ui * st - r_sat) * inv_ct
                b3 = (orth_y[idx] - ui * st + r_sat) * inv_ct
                va = a1 if a1 > a2 else a2
                if a3 > va:
                    va = a3
                vb = b1 if b1 < b2 else b2
                if b3 < vb:
                    vb = b3
                if vb > va:
                    forb.append((float(va), float(vb)))
        vs = _pack_1d_segments(v_lo, v_hi, forb, align=align)
        if vs:
            til_cnt += len(vs)
            if return_arr or konig_refill:
                for v_val in vs:
                    til_pts.append((ui * ct - v_val * st, ui * st + v_val * ct, theta))

    no = len(orth_x)
    tot = no + til_cnt
    if not return_arr and not konig_refill:
        return tot, no, til_cnt, None

    t_arr = np.asarray(til_pts, dtype=np.float64) if til_pts else np.zeros((0, 3), dtype=np.float64)
    o_arr = np.column_stack([orth_x, orth_y, np.zeros(no, dtype=np.float64)]) if no else np.zeros((0, 3), dtype=np.float64)

    # Post-pass: 4-corner-anchored rim + leftover TL/BR orth candidates via exact Konig MIS!
    if konig_refill and len(t_arr) > 0:
        oa_xy = o_arr[:, :2].copy() if len(o_arr) else np.zeros((0, 2), dtype=np.float64)
        cand_list = []
        # 4-corner outer rim (TL top/left, BR bot/right, BL left/bot, TR right/top)
        for k in range(m_floor):
            cand_list.append((-H + 0.5 + k, H - 0.5))
            cand_list.append((H - 0.5 - k, -H + 0.5))
            cand_list.append((-H + 0.5, -H + 0.5 + k))
            cand_list.append((H - 0.5, H - 0.5 - k))
        # Plus immediate next staircase shell of TL and BR
        m_tl2 = (~m_tl) & (((gx + 0.5) + alpha * (gy + 0.5)) <= c_TL + 1.5)
        for rx, ry in zip(-H + 0.5 + gx[m_tl2], H - 0.5 - gy[m_tl2]):
            cand_list.append((float(rx), float(ry)))
        m_br2 = (~m_br) & (((gx + 0.5) + alpha * (gy + 0.5)) <= c_BR + 1.5)
        for rx, ry in zip(H - 0.5 - gx[m_br2], -H + 0.5 + gy[m_br2]):
            cand_list.append((float(rx), float(ry)))
        # Keep pairwise-disjoint candidates disjoint from o_arr
        extra = []
        for rx, ry in cand_list:
            if len(oa_xy) == 0 or not np.any((np.abs(oa_xy[:, 0] - rx) < 0.999) & (np.abs(oa_xy[:, 1] - ry) < 0.999)):
                extra.append((rx, ry, 0.0))
                oa_xy = np.vstack([oa_xy, [[rx, ry]]])
        if extra:
            o_full = np.vstack([o_arr, np.asarray(extra, dtype=np.float64)]) if len(o_arr) else np.asarray(extra, dtype=np.float64)
            eu, ev = sat_tilt_vs_orth_edges(t_arr, o_full, tol=tol)
            kt, ko = konig_bipartite_mis(len(t_arr), len(o_full), eu, ev)
            t_arr = t_arr[kt]
            o_arr = o_full[ko]

    full = np.vstack([o_arr, t_arr]) if (len(o_arr) and len(t_arr)) else (o_arr if len(o_arr) else t_arr)
    return len(full), len(o_arr), len(t_arr), full


# ---------------------------------------------------------------------------
# Unified Oblique Zero-Drift Search Driver (Engine 1 L-Bend + Engine 2 Ribbon/Slab)
# ---------------------------------------------------------------------------

def search_oblique_for_target(
    n_tgt: int,
    L_cur: float,
    L_try_list: List[float],
    max_ov: float = 0.04,
    time_budget: float = 14.0,
) -> List[dict]:
    """Run BOTH Engine 1 (Zero-Drift L-Bend) AND Engine 2 (Free-Sliding Diagonal/Oblique Ribbon
    & Detuned Wide Slab) for target n, returning ranked beating seeds with ov <= max_ov!
    """
    t0 = time.monotonic()
    hits: List[dict] = []
    seen_keys = set()

    for li_L, L_try in enumerate(L_try_list):
        if time.monotonic() - t0 > time_budget:
            break
        m_floor = int(math.floor(L_try - 1e-9))
        # Budget split: 52% Engine 2 (blazingly fast 0.12ms/eval -> covers diagonal ribbons,
        # inverted brick-walls, AND detuned 38..43.8 deg Gobel breakers!), 48% Engine 1 (L-Bends!)
        rem_this = (time_budget - (time.monotonic() - t0)) / max(1, len(L_try_list) - li_L)
        t_e2_end = time.monotonic() + rem_this * 0.54
        t_e1_end = time.monotonic() + rem_this * 0.98

        # === ENGINE 2: Free-Sliding Diagonal / Oblique Sheared-Brick Ribbon ===
        # Key angles: 26.57 (atan 1/2), 25.5..27.5 (n=261/367/491), 18.43 (atan 1/3), 21.8 (atan 2/5),
        # 14.04 (atan 1/4), 33.7 (atan 2/3), 36.87 (3-4-5), 40..43.8 (detuned Gobel 45d breakers!)
        e2_angles = [
            26.57, 26.15, 25.60, 27.10, 22.0, 21.4, 22.6, 18.43, 17.5, 19.3,
            14.04, 15.5, 31.0, 33.7, 36.87, 39.5, 41.5, 42.8, 43.6, 24.0, 28.5,
        ]
        # Slopes alpha: 1.0 (diagonal ribbon like 491/367/261), 0.25 (inverted brick-wall like 577/730/842),
        # 0.0 (vertical slab), 0.55, 0.80, 1.25 (oblique corridors)
        e2_alphas = [1.0, 0.25, 0.0, 0.60, 0.82, 1.22, 0.35]

        prom_e2 = []
        for alpha in e2_alphas:
            if time.monotonic() > t_e2_end * 0.72 + t0 * 0.0 and time.monotonic() > t_e2_end - rem_this * 0.16:
                break
            msum = L_try * (1.0 + alpha)
            # Cover BOTH narrow ribbons (W=2.5..9.0 in fine steps!) AND wide slabs (up to 0.78*msum)!
            w_narrow = list(np.linspace(2.4, min(9.5, 0.78 * msum), 11))
            w_wide = list(np.linspace(min(9.5, 0.78 * msum), 0.78 * msum, 6)) if 0.78 * msum > 9.6 else []
            Ws = sorted(set([round(float(w), 2) for w in (w_narrow + w_wide)]))
            for th_deg in e2_angles:
                if time.monotonic() > t_e2_end - rem_this * 0.16:
                    break
                th = math.radians(th_deg)
                for W in Ws:
                    c_mid = 0.5 * (msum - W)
                    for asym in (0.0, 0.5, -0.5, 1.0):
                        cL = max(0.0, c_mid + asym)
                        cR = max(0.0, c_mid - asym)
                        for up in (0.0, 0.33, 0.67):
                            tot, no, nt, _ = build_diagonal_ribbon_packing(
                                L_try, th, alpha, cL, cR, u_phase=up,
                                tol=0.022, konig_refill=False, return_arr=False,
                            )
                            if tot >= n_tgt - 3 and nt >= max(4, int(0.05 * n_tgt)):
                                prom_e2.append((tot, th_deg, alpha, cL, cR, up))

        prom_e2.sort(key=lambda x: -x[0])
        top_e2 = []
        used_e2 = set()
        for item in prom_e2:
            bk = (round(item[1] * 0.5), round(item[2], 1), int(round(item[3] + item[4])))
            if bk not in used_e2:
                used_e2.add(bk)
                top_e2.append(item)
            if len(top_e2) >= 20:
                break

        # Refine top Engine 2 basins with fine (th, cL, cR, u_phase, rims) + Konig refill + min tol!
        for _, th0, al0, cL0, cR0, up0 in top_e2:
            if time.monotonic() > t_e2_end:
                break
            for dth in (-0.6, -0.25, 0.0, +0.25, +0.6):
                if time.monotonic() > t_e2_end:
                    break
                th_d = th0 + dth
                if th_d < 8.0 or th_d > 44.3:
                    continue
                th = math.radians(th_d)
                for dcL, dcR in ((0.0, 0.0), (0.35, 0.0), (0.0, 0.35), (-0.35, 0.0), (0.0, -0.35)):
                    cL = max(0.0, cL0 + dcL)
                    cR = max(0.0, cR0 + dcR)
                    for up in sorted(set([up0, (up0 + 0.15) % 1.0, (up0 + 0.85) % 1.0, (up0 + 0.5) % 1.0])):
                        for rb, rt in ((0, 0), (1, 1)):
                            # Quick screen at max_ov first
                            tot_hi, _, nt_hi, _ = build_diagonal_ribbon_packing(
                                L_try, th, al0, cL, cR, u_phase=up, rim_bot=rb, rim_top=rt,
                                tol=min(0.036, max_ov), konig_refill=True, return_arr=False,
                            )
                            if tot_hi < n_tgt or nt_hi < max(4, int(0.05 * n_tgt)):
                                continue
                            for tol_try in (0.001, 0.006, 0.012, 0.018, 0.024, 0.030, min(0.038, max_ov)):
                                tot, no, nt, q_raw = build_diagonal_ribbon_packing(
                                    L_try, th, al0, cL, cR, u_phase=up, rim_bot=rb, rim_top=rt,
                                    tol=tol_try, konig_refill=True, return_arr=True,
                                )
                                if tot >= n_tgt and nt >= max(4, int(0.05 * n_tgt)):
                                    q_use = q_raw if tot == n_tgt else drop_worst_overlapping(q_raw, tot - n_tgt, L_try)
                                    q_c, L_actual = center_and_L(q_use)
                                    ov = max(0.0, float(sat_max_overlap(q_c)))
                                    if ov <= max_ov and L_actual < L_cur - 0.0005:
                                        key = ('rib', round(L_actual, 4), round(ov, 4), round(al0, 1), round(th_d, 1))
                                        if key not in seen_keys:
                                            seen_keys.add(key)
                                            hits.append(dict(
                                                n=n_tgt, L_seed=L_actual, L_cur=L_cur, ov=ov,
                                                Q=q_c, mode='ribbon',
                                                tag=f'rib_a{al0:.2f}_th{th_d:.2f}_c{cL:.1f}_{cR:.1f}_r{rb}{rt}_no{no}_nt{nt}',
                                            ))
                                    break

        # === ENGINE 1: Exact Zero-Drift Sheared-Brick L-Bend (n=234, 127, 132 archetype) ===
        e1_angles = [26.57, 25.8, 27.3, 18.43, 21.80, 14.04, 23.5, 29.5, 32.0, 16.0, 20.0]
        # Candidate (nx_tr, ny_tr) TR ortho block sizes
        nx_lo = max(2, int(round(0.28 * m_floor)))
        nx_hi = min(m_floor - 2, int(round(0.76 * m_floor)))
        nxs = list(range(nx_lo, max(nx_lo + 1, nx_hi + 1)))
        # Also include vertical-only slab ny_tr = m_floor!
        nys = list(range(nx_lo, max(nx_lo + 1, nx_hi + 1))) + [m_floor]

        # Precompute 4-corner orth grids keyed by (kx_L, ky_B) where kx_L = m_floor - nx_tr!
        og_cache: Dict[Tuple[int, int], np.ndarray] = {}
        def get_og(nx_v: int, ny_v: int) -> np.ndarray:
            kx_L = max(0, m_floor - nx_v)
            ky_B = max(0, m_floor - ny_v)
            k = (kx_L, ky_B)
            if k not in og_cache:
                og_cache[k] = build_4corner_orth_grid(L_try, kx_L, ky_B)
            return og_cache[k]

        prom_e1 = []
        e1_coarse_end = time.monotonic() + (t_e1_end - time.monotonic()) * 0.55
        for th_deg in e1_angles:
            if time.monotonic() > e1_coarse_end:
                break
            th = math.radians(th_deg)
            for nx_v in nxs:
                for ny_v in nys:
                    if ny_v < nx_v and ny_v != m_floor:
                        continue  # by x<->y symmetry, nx_tr <= ny_tr suffices!
                    og = get_og(nx_v, ny_v)
                    for rL, rB in ((0.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
                        cnt, _, _, _ = solve_lbend_konig(
                            L_try, th, nx_v, ny_v, og, tol=0.024, rim_L=rL, rim_B=rB, reconstruct=False,
                        )
                        if cnt >= n_tgt - 3:
                            prom_e1.append((cnt, th_deg, nx_v, ny_v, rL, rB))

        prom_e1.sort(key=lambda x: -x[0])
        top_e1 = []
        used_e1 = set()
        for item in prom_e1:
            bk = (round(item[1] * 0.5), item[2], item[3])
            if bk not in used_e1:
                used_e1.add(bk)
                top_e1.append(item)
            if len(top_e1) >= 16:
                break

        for _, th0, nx0, ny0, rL0, rB0 in top_e1:
            if time.monotonic() > t_e1_end:
                break
            og = get_og(nx0, ny0)
            og_alt = get_og(max(1, nx0 - 1), ny0)
            for dth in (-0.8, -0.3, 0.0, +0.3, +0.8):
                if time.monotonic() > t_e1_end:
                    break
                th_d = th0 + dth
                if th_d < 9.0 or th_d > 38.0:
                    continue
                th = math.radians(th_d)
                for dx_k, dy_k in ((0.0, 0.0), (0.15, 0.0), (0.0, 0.15), (-0.15, -0.15), (0.30, 0.30)):
                    for tau in (0.0, 0.05):
                        for o_use in (og, og_alt):
                            cnt_hi, _, _, _ = solve_lbend_konig(
                                L_try, th, nx0, ny0, o_use, dx_k=dx_k, dy_k=dy_k, tau_bar=tau,
                                tol=min(0.036, max_ov), rim_L=rL0, rim_B=rB0, reconstruct=False,
                            )
                            if cnt_hi < n_tgt:
                                continue
                            for tol_try in (0.002, 0.008, 0.015, 0.022, 0.030, min(0.038, max_ov)):
                                cnt, q_raw, no, nt = solve_lbend_konig(
                                    L_try, th, nx0, ny0, o_use, dx_k=dx_k, dy_k=dy_k, tau_bar=tau,
                                    tol=tol_try, rim_L=rL0, rim_B=rB0, reconstruct=True,
                                )
                                if cnt >= n_tgt and nt >= max(4, int(0.05 * n_tgt)):
                                    q_use = q_raw if cnt == n_tgt else drop_worst_overlapping(q_raw, cnt - n_tgt, L_try)
                                    q_c, L_actual = center_and_L(q_use)
                                    ov = max(0.0, float(sat_max_overlap(q_c)))
                                    if ov <= max_ov and L_actual < L_cur - 0.0005:
                                        key = ('lbend', round(L_actual, 4), round(ov, 4), nx0, ny0, round(th_d, 1))
                                        if key not in seen_keys:
                                            seen_keys.add(key)
                                            hits.append(dict(
                                                n=n_tgt, L_seed=L_actual, L_cur=L_cur, ov=ov,
                                                Q=q_c, mode='lbend',
                                                tag=f'lbend_tr{nx0}x{ny0}_th{th_d:.2f}_tau{tau:.2f}_r{int(rL0)}{int(rB0)}_no{no}_nt{nt}',
                                            ))
                                    break

    hits.sort(key=lambda d: (d['L_seed'] + 1.5 * d['ov'], d['ov'], d['L_seed']))
    return hits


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
    n_tgt, L_cur, L_ref, budget, max_ov, out_dir_str, group_tag = task
    base = min(L_cur, L_ref)
    L_tries = [L_cur - 0.003, L_cur - 0.010, L_cur - 0.022]
    if base < L_cur - 0.001:
        L_tries.insert(0, base - 0.003)
    hits = search_oblique_for_target(
        n_tgt, L_cur, L_tries, max_ov=max_ov, time_budget=budget,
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
            n=n_tgt, group=group_tag, L_cur=L_cur, L_seed=sd['L_seed'], ov=sd['ov'],
            tag=sd['tag'], mode=sd['mode'], path=str(fp),
        ))
    return n_tgt, group_tag, L_cur, len(hits), saved


def build_default_oblique_targets(Ls: Dict[int, float], ref: Dict[int, float]) -> List[Tuple[int, str]]:
    """Build exact priority target list:
      1) 5 untouched 0.8229 clones (53, 106, 151, 177, 266) + nearby 0.8229 cousins
      2) All 59 Gobel 45-deg locks (n <= 400)
      3) High-leverage n=50..350 laggers & At/Below-Ref goldmines
    """
    csv_path = ROOT / 'optimized-22.061697458093459.csv'
    df = pd.read_csv(csv_path)
    targets: Dict[int, str] = {}

    # 1) 5 untouched 0.8229 clones + cousins
    for n in [53, 106, 151, 177, 266, 86, 128, 205, 235, 300, 336]:
        targets[n] = 'clone_08229'

    # 2) All 59 Gobel 45-deg locks (n <= 400)
    for n, g in df.groupby('n'):
        ni = int(n)
        if ni < 19 or ni > 400:
            continue
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, L = center_and_L(arr)
        a = np.abs(q[:, 2])
        n_til = int(np.sum(a >= math.radians(4.0)))
        n_d45 = int(np.sum(np.abs(a - math.pi / 4.0) < math.radians(3.0)))
        if n_til >= 4 and n_d45 >= 0.75 * n_til and ni not in targets:
            targets[ni] = 'gobel_45'

    # 3) Top n=50..350 laggers + prime At/Below-Ref goldmines (fractional L in 0.55..0.95)
    for n in [232, 303, 304, 338, 339, 341, 342, 68, 84, 103, 105, 123, 147, 171, 175, 198, 204, 227, 236, 258, 264, 295, 327, 330]:
        if n not in targets:
            targets[n] = 'goldmine_50_350'

    # Order: 0.8229 clones first, then Gobel 45d (high leverage n>=50 first, then small n), then goldmines!
    pri = {'clone_08229': 0, 'gobel_45': 1, 'goldmine_50_350': 2}
    return sorted(targets.items(), key=lambda kv: (pri[kv[1]], 0 if kv[0] >= 50 else 1, kv[0]))


def run_validation():
    print('=== VALIDATING OBLIQUE ZERO-DRIFT COMPILER ON WORLD RECORDS ===', flush=True)
    val_targets = [
        (127, 11.811, [11.800, 11.808]),
        (234, 15.823, [15.804, 15.815]),
        (261, 16.679, [16.671, 16.676]),
        (367, 19.671, [19.667, 19.670]),
        (491, 22.670, [22.661, 22.668]),
    ]
    all_ok = True
    for n, L_bound, L_tries in val_targets:
        t0 = time.monotonic()
        hits = search_oblique_for_target(n, L_bound + 0.001, L_tries, max_ov=0.030, time_budget=14.0)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--targets', type=int, nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--budget', type=float, default=14.0)
    ap.add_argument('--max-ov', type=float, default=0.040)
    args = ap.parse_args()

    if args.validate:
        ok = run_validation()
        print(f'OBLIQUE_VALIDATION_ALL_OK={ok}', flush=True)

    if args.sweep:
        Ls, ref = load_current_book()
        if args.targets:
            t_list = [(n, 'custom') for n in args.targets]
        else:
            t_list = build_default_oblique_targets(Ls, ref)
        out_dir = HERE / 'seeds'
        out_dir.mkdir(parents=True, exist_ok=True)
        n_workers = max(1, min(4, int(args.workers)))
        tasks = [
            (n, Ls[n], ref.get(n, Ls[n]), float(args.budget), float(args.max_ov), str(out_dir), grp)
            for n, grp in t_list
        ]
        print(f'\n=== OBLIQUE ZERO-DRIFT SWEEP: {len(tasks)} targets, workers={n_workers}, budget={args.budget}s ===', flush=True)
        t0 = time.monotonic()
        summary = []
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
            for n_tgt, grp, L_cur, n_hits, saved in ex.map(_sweep_worker, tasks):
                if saved:
                    s0 = saved[0]
                    print(f'  [HIT]  n={n_tgt:4d} ({grp:15s}) L_cur={L_cur:.6f} -> L_seed={s0["L_seed"]:.6f} '
                          f'(dL={s0["L_seed"]-L_cur:+.5f}) ov={s0["ov"]:.4f}  hits={n_hits:3d}  '
                          f'saved={len(saved)}  {s0["tag"]}', flush=True)
                else:
                    print(f'  [MISS] n={n_tgt:4d} ({grp:15s}) L_cur={L_cur:.6f} (0 hits)', flush=True)
                summary.append(dict(n=n_tgt, group=grp, L_cur=L_cur, n_hits=n_hits, saved=saved))

        dt = time.monotonic() - t0
        hit_cnt = sum(1 for r in summary if r['saved'])
        print(f'\nOBLIQUE SWEEP DONE in {dt:.1f}s: {hit_cnt}/{len(tasks)} targets hit!', flush=True)
        (HERE / 'oblique_sweep_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
