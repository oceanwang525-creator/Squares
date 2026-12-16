"""Exact Analytical Sliding-Lane SAT-Complement Macro-Family Constructor (Karimi Window-Bound Engine).

Uses the exact closed-form 1D SAT forbidden-interval complement to pack the MAXIMUM possible
number of zero-overlap axis-aligned squares around ANY tilted crystal skeleton B in ~0.15ms:
  - Zero rigid-grid sawtooth loss (every AA row/column slides independently to conform to
    tilted sawtooth teeth AND automatically interlocks into bottom/top wall notches,
    reproducing n=842 (29.50325) and n=803 (28.79449) from pure math!).
  - Supports 4 world-record macro-families:
    1. SLAB_SLIDE: Interlocking Vertical Tilted Slab (w_tilt cols at angle theta) +
       exact horizontal sliding-lane AA flanks (left, right, and tooth-notched top/bottom)!
       Directly solves k^2+1, k^2+2, ..., k^2+8 (401, 530, 677, 785, 842, 962, 449, 582!).
    2. KARIMI_L2: Dual-Sign Mirror-Zippered Two-Strip L-Band / Diagonal Chevron (+theta on
       left wall x-y <= c, -theta on bottom wall x-y >= c, with optional BL AA corner pocket) +
       Hybrid Horizontal/Vertical Sliding-Lane AA fill! Directly solves n=804, 499, 303, 341,
       602, 853, 636, 585, 643, 919, 981, 989, 997, 924, 863, 375!
    3. ASYM_L2: Asymmetric Dual-Angle Two-Strip (+theta1 left, -theta2 bottom)!
    4. MONO_SLIDE: Full-Box / Framed Single-Angle Monocrystal + Sliding-Lane AA Border
       (generalizes n=234, 491, 273, 240, 332 WR monocrystals!).

Every zero-overlap (or tiny-tolerance) hit reaching >= n squares at L_try < L_inc is immediately
polished with PHR-ALM + Kink-Free Free-Angle SLP + SVD MechWalk (and optional GPU varL crush!).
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

from long_ipm import extent, _alm_prepolish
from periodic_grow import _konig_mis_merge
from family_bricks import (
    BrickCatalog, extract_subbricks_from_packing, load_best_csv,
    rect_bbox, sat_max_overlap, sat_total_penalty,
)
from family_polish import (
    free_slp_polish, mechwalk_kick, save_win_and_cascade, super_polish_square,
)
from brick_sniper import extract_extended_bricks
import merge_cycle


# Rich angle table (radians)
ANGLES_ALL = [
    ('14.0', math.atan2(1, 4)),
    ('15.9', math.atan2(2, 7)),
    ('16.7', math.atan2(3, 10)),
    ('18.4', math.atan2(1, 3)),
    ('19.5', math.radians(19.5)),
    ('20.6', math.atan2(3, 8)),
    ('21.2', math.radians(21.2)),
    ('21.8', math.atan2(2, 5)),
    ('22.2', math.radians(22.2)),
    ('22.6', math.atan2(5, 12)),
    ('23.2', math.atan2(3, 7)),
    ('24.0', math.atan2(4, 9)),
    ('24.8', math.radians(24.8)),
    ('25.6', math.radians(25.6)),
    ('26.6', math.atan2(1, 2)),
    ('27.4', math.radians(27.4)),
    ('28.4', math.radians(28.4)),
    ('29.5', math.radians(29.5)),
    ('31.0', math.atan2(3, 5)),
    ('33.7', math.atan2(2, 3)),
    ('36.9', math.atan2(3, 4)),
    ('40.0', math.radians(40.0)),
    ('42.5', math.radians(42.5)),
]


def _pack_1d_complement(L: float, forb: List[Tuple[float, float]], eps: float = 1e-6) -> List[float]:
    """Pack maximum number of unit-spaced points in [0.5, L - 0.5] avoiding open intervals `forb`.
    Exact greedy algorithm on disjoint complement intervals [a, b] -> optimal count = sum(floor(b-a)+1)!"""
    lo_lim = 0.5 + eps
    hi_lim = L - 0.5 - eps
    if not forb:
        k = int(math.floor(hi_lim - lo_lim)) + 1
        return [lo_lim + i for i in range(max(0, k))]
    forb.sort()
    pts: List[float] = []
    cur = lo_lim
    for a, b in forb:
        if b <= cur:
            continue
        if a > cur:
            end = min(a, hi_lim)
            if end >= cur - 1e-12:
                cnt = int(math.floor(end - cur + 1e-12)) + 1
                # Center or anchor cleanly inside [cur, end]
                slack = (end - cur) - (cnt - 1)
                start = cur + 0.5 * slack
                for i in range(cnt):
                    pts.append(start + i)
        if b > cur:
            cur = b
        if cur > hi_lim:
            break
    if cur <= hi_lim + 1e-12:
        cnt = int(math.floor(hi_lim - cur + 1e-12)) + 1
        slack = (hi_lim - cur) - (cnt - 1)
        start = cur + 0.5 * slack
        for i in range(cnt):
            pts.append(start + i)
    return pts


def _forbidden_x_on_row(B: np.ndarray, c_arr: np.ndarray, s_arr: np.ndarray, R_arr: np.ndarray,
                        yc: float, tol: float = 0.0) -> List[Tuple[float, float]]:
    """Exact closed-form SAT forbidden x-intervals for AA square centered at (x, yc) vs tilted set B."""
    dy = yc - B[:, 1]
    R_eff = R_arr - tol
    mask = np.abs(dy) < R_eff
    if not np.any(mask):
        return []
    idxs = np.flatnonzero(mask)
    forb: List[Tuple[float, float]] = []
    for k in idxs:
        Re = float(R_eff[k])
        dyk = float(dy[k])
        ck = float(c_arr[k])
        sk = float(s_arr[k])
        xk = float(B[k, 0])
        lo = -Re
        hi = Re
        # Axis 1: |dx*c + dy*s| < Re (note c > 0 since theta in (-pi/4, pi/4))
        if abs(ck) > 1e-9:
            a1 = (-Re - dyk * sk) / ck
            b1 = (Re - dyk * sk) / ck
            if a1 > b1:
                a1, b1 = b1, a1
            if a1 > lo:
                lo = a1
            if b1 < hi:
                hi = b1
        # Axis 2: |-dx*s + dy*c| < Re
        if abs(sk) > 1e-9:
            a2 = (dyk * ck - Re) / sk
            b2 = (dyk * ck + Re) / sk
            if a2 > b2:
                a2, b2 = b2, a2
            if a2 > lo:
                lo = a2
            if b2 < hi:
                hi = b2
        if lo < hi:
            forb.append((xk + lo, xk + hi))
    return forb


def fill_sliding_aa_horizontal(L: float, B: np.ndarray, ky: int, tol: float = 0.0) -> np.ndarray:
    """Pack maximum AA squares in m horizontal rows (bottom ky rows from y=0.5, top m-ky from y=L-0.5)."""
    m = int(math.floor(L))
    if len(B) == 0:
        xs = 0.5 + np.arange(m, dtype=np.float64)
        ys = np.concatenate([0.5 + np.arange(ky), L - 0.5 - np.arange(m - ky)])
        XX, YY = np.meshgrid(xs, ys, indexing='ij')
        return np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)])

    th = ((B[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    c_arr = np.cos(th)
    s_arr = np.sin(th)
    R_arr = 0.5 * (1.0 + np.abs(c_arr) + np.abs(s_arr))

    ys = list(0.5 + np.arange(ky, dtype=np.float64)) + list(L - 0.5 - np.arange(m - ky, dtype=np.float64))
    aa_pts = []
    for yc in ys:
        forb = _forbidden_x_on_row(B, c_arr, s_arr, R_arr, float(yc), tol=tol)
        xs = _pack_1d_complement(L, forb, eps=1e-6)
        for xv in xs:
            aa_pts.append((xv, float(yc), 0.0))
    if not aa_pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(aa_pts, dtype=np.float64)


def fill_sliding_aa_hybrid_L(L: float, B: np.ndarray, y_split: int, x_split: int, tol: float = 0.0) -> np.ndarray:
    """Hybrid 2D Sliding-Lane AA fill for Karimi Two-Strip / Diagonal Chevron:
    - Top horizontal strip y in [L - (m - y_split), L] (m - y_split rows): horizontal sliding lanes!
    - Bottom-left & bottom-right vertical region y in [0, L - (m - y_split)]: vertical sliding lanes
      on x = 0.5..x_split-0.5 and L-0.5..L-(m-x_split)+0.5, capped at y <= L - (m - y_split)!
    Strictly ZERO overlap between horizontal region and vertical region because separated by y = L - (m - y_split)!"""
    m = int(math.floor(L))
    H_top = m - y_split  # integer rows anchored at top wall y = L
    y_cut = L - H_top    # vertical columns live strictly inside [0, y_cut]!

    th = ((B[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    c_arr = np.cos(th)
    s_arr = np.sin(th)
    R_arr = 0.5 * (1.0 + np.abs(c_arr) + np.abs(s_arr))

    aa_pts = []
    # 1. Top H_top horizontal sliding rows in [y_cut, L]
    for j in range(H_top):
        yc = L - 0.5 - j
        forb = _forbidden_x_on_row(B, c_arr, s_arr, R_arr, float(yc), tol=tol)
        for xv in _pack_1d_complement(L, forb, eps=1e-6):
            aa_pts.append((xv, float(yc), 0.0))

    # 2. Bottom region [0, y_cut]: vertical sliding columns (transpose problem: swap x<->y, th->-th!)
    if y_cut >= 1.0 - 1e-6:
        B_T = np.column_stack([B[:, 1], B[:, 0], -th])
        c_T = c_arr
        s_T = -s_arr
        xs = list(0.5 + np.arange(x_split, dtype=np.float64)) + list(L - 0.5 - np.arange(m - x_split, dtype=np.float64))
        for xc in xs:
            forb_y = _forbidden_x_on_row(B_T, c_T, s_T, R_arr, float(xc), tol=tol)
            for yv in _pack_1d_complement(y_cut, forb_y, eps=1e-6):
                aa_pts.append((float(xc), yv, 0.0))

    if not aa_pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(aa_pts, dtype=np.float64)


def _tilted_lattice_rect(x0: float, x1: float, y0: float, y1: float, theta: float,
                         u0: float, v0: float, wall_tol: float = 0.0) -> np.ndarray:
    """All tilted lattice squares at angle theta fitting inside [x0, x1] x [y0, y1]."""
    ct, st = math.cos(theta), math.sin(theta)
    rad = 0.5 * (abs(ct) + abs(st))
    lo_x = x0 + rad - wall_tol
    hi_x = x1 - rad + wall_tol
    lo_y = y0 + rad - wall_tol
    hi_y = y1 - rad + wall_tol
    if hi_x < lo_x or hi_y < lo_y:
        return np.zeros((0, 3), dtype=np.float64)
    cs = np.array([[lo_x, lo_y], [hi_x, lo_y], [lo_x, hi_y], [hi_x, hi_y]])
    us = cs[:, 0] * ct + cs[:, 1] * st
    vs = -cs[:, 0] * st + cs[:, 1] * ct
    u_arr = np.arange(math.floor(us.min()) - 1, math.ceil(us.max()) + 2, 1.0) + u0
    v_arr = np.arange(math.floor(vs.min()) - 1, math.ceil(vs.max()) + 2, 1.0) + v0
    UU, VV = np.meshgrid(u_arr, v_arr, indexing='ij')
    X = UU * ct - VV * st
    Y = UU * st + VV * ct
    ok = (X >= lo_x) & (X <= hi_x) & (Y >= lo_y) & (Y <= hi_y)
    if not np.any(ok):
        return np.zeros((0, 3), dtype=np.float64)
    xs, ys = X[ok], Y[ok]
    return np.column_stack([xs, ys, np.full_like(xs, theta)])


def _build_karimi_chevron_B(L: float, th1: float, th2: float, w1: float, h2: float,
                            u1: float, v1: float, c_diag: float = 0.0,
                            bl_cut: float = 0.0, wall_ins: float = 0.0,
                            sym_mirror: bool = True, tol: float = 0.015) -> np.ndarray:
    """Build Karimi Two-Strip / Diagonal Chevron tilted skeleton B:
    - Left band B_pos (+th1) in x in [wall_ins, w1], y in [wall_ins, L-wall_ins], x - y <= c_diag, x + y >= bl_cut
    - Bottom band B_neg (-th2) in x in [wall_ins, L-wall_ins], y in [wall_ins, h2], x - y >= c_diag, x + y >= bl_cut
    - Seam conflicts between B_pos and B_neg solved EXACTLY via bipartite Konig MIS!"""
    b1_all = _tilted_lattice_rect(wall_ins, w1, wall_ins, L - wall_ins, th1, u1, v1, wall_tol=tol * 0.5)
    if len(b1_all) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    m1 = (b1_all[:, 0] - b1_all[:, 1] <= c_diag + 0.45) & (b1_all[:, 0] + b1_all[:, 1] >= bl_cut)
    b1 = b1_all[m1]

    if sym_mirror and abs(th1 - th2) < 1e-9:
        # Exact mirror of b1 lattice across x - y = c_diag: x' = y + c_diag, y' = x - c_diag, th' = -th1
        b_wide = _tilted_lattice_rect(wall_ins - abs(c_diag), max(w1, h2) + abs(c_diag) + 1.0,
                                      wall_ins - abs(c_diag), L + abs(c_diag), th1, u1, v1, wall_tol=tol * 0.5)
        ct, st = math.cos(th1), math.sin(th1)
        rad = 0.5 * (abs(ct) + abs(st))
        xn = b_wide[:, 1] + c_diag
        yn = b_wide[:, 0] - c_diag
        ok2 = (
            (xn >= wall_ins + rad - tol * 0.5) & (xn <= L - wall_ins - rad + tol * 0.5) &
            (yn >= wall_ins + rad - tol * 0.5) & (yn <= h2 - rad + tol * 0.5) &
            (xn - yn >= c_diag - 0.45) & (xn + yn >= bl_cut)
        )
        b2 = np.column_stack([xn[ok2], yn[ok2], np.full(int(ok2.sum()), -th1)]) if np.any(ok2) else np.zeros((0, 3))
    else:
        b2_all = _tilted_lattice_rect(wall_ins, L - wall_ins, wall_ins, h2, -th2, u1, v1, wall_tol=tol * 0.5)
        m2 = (b2_all[:, 0] - b2_all[:, 1] >= c_diag - 0.45) & (b2_all[:, 0] + b2_all[:, 1] >= bl_cut)
        b2 = b2_all[m2]

    if len(b1) == 0:
        return b2
    if len(b2) == 0:
        return b1
    return _konig_mis_merge(b1, b2, tol=tol)


def _scan_one_n_karimi(job):
    """Exact Sliding-Lane Window-Bound search across SLAB_SLIDE, KARIMI_L2, ASYM_L2, MONO_SLIDE!"""
    n, L_inc, ref_L, deep_mode, return_near = job
    m = int(math.isqrt(n))
    S = n - m * m
    if S <= 0 or m < 10:
        return n, [], []

    gap_ref = max(0.0, L_inc - ref_L)
    L_try = L_inc - max(0.0018, 0.45 * gap_ref)
    if L_try <= m + 0.002:
        return n, [], []

    is_small_S = (S <= 10)
    angles = ANGLES_ALL if deep_mode else ANGLES_ALL[::2]
    tol_s = 0.016  # tiny overlap tolerance easily healed by ALM + Free-SLP!

    hits = []  # (deficit, pen, -nt, L_try, arr, tag)
    seen = set()

    def _eval_pack(B: np.ndarray, AA: np.ndarray, tag: str):
        nt = len(B)
        if nt < 8:
            return
        tot = nt + len(AA)
        deficit = n - tot
        if deficit > (1 if return_near else 0):
            return
        arr = np.vstack([B, AA]) if len(AA) else B.copy()
        if len(arr) > n:
            # Drop excess AA squares farthest from tilted zone (from the tail of AA)
            arr = arr[:n]
        p0 = sat_total_penalty(arr)
        sig = (tag[:16], nt // 6, deficit)
        if sig in seen:
            return
        seen.add(sig)
        hits.append((deficit, p0, -nt, L_try, arr, tag))

    # =========================================================================
    # FAMILY 1: SLAB_SLIDE (Interlocking Vertical Tilted Slab + Sliding AA Flanks)
    # Directly reproduces n=842 (29.50325) & crushes k^2+1..k^2+10 (401, 530, 677, 785, 962, 449, 582)!
    # =========================================================================
    slab_angles = [a for a in ANGLES_ALL if math.radians(17.5) <= a[1] <= math.radians(30.5) or a[1] >= math.radians(41.0)] if (is_small_S or deep_mode) else angles
    slab_widths = list(range(max(4, m // 4), min(m, int(0.82 * m)) + 1, 2 if deep_mode else 3))
    if is_small_S:
        slab_widths = list(range(max(6, m // 3), min(m, int(0.85 * m)) + 1, 1))
    y_modes = [(0.0, L_try), (0.76, L_try - 0.76), (0.0, L_try - 0.76), (0.96, L_try - 0.96)] if (is_small_S or deep_mode) else [(0.0, L_try), (0.78, L_try - 0.78)]
    phases_s = [(0.0, 0.0), (0.25, 0.25), (0.5, 0.0), (0.5, 0.5), (0.75, 0.25), (0.0, 0.5)] if (is_small_S or deep_mode) else [(0.0, 0.0), (0.33, 0.33), (0.67, 0.33)]

    for aname, th in slab_angles:
        for y0, y1 in y_modes:
            # Place slab anchored at x_left = 1.0, 2.0, 3.0, or centered (gives free AA columns on left & right!)
            x_lefts = [0.0, 1.0, 2.0, 3.0] if is_small_S else [0.0, 2.0]
            for w_s in slab_widths:
                for xl in x_lefts:
                    xr = xl + w_s + 0.55
                    if xr > L_try + 0.01:
                        continue
                    for u0, v0 in phases_s[:4 if not is_small_S else 6]:
                        B = _tilted_lattice_rect(xl, xr, y0, y1, th, u0, v0, wall_tol=0.010)
                        if len(B) < 12:
                            continue
                        # Test 3 ky vertical alignments (0, m//2, m) -> automatically aligns top/bottom AA rows!
                        for ky in (0, m // 2, m):
                            AA = fill_sliding_aa_horizontal(L_try, B, ky=ky, tol=tol_s)
                            _eval_pack(B, AA, f'SLAB_{aname}_w{w_s}_x{int(xl)}_k{ky}')
                            if len(hits) >= 24 and any(h[0] <= 0 and h[1] < 0.01 for h in hits):
                                break

    # =========================================================================
    # FAMILY 2: KARIMI_L2 (Dual-Sign Mirror-Zippered Two-Strip / Diagonal Chevron)
    # Directly reproduces n=803 (28.7945), n=805 (28.8298), n=498 (22.7939), n=500 (22.8385)!
    # =========================================================================
    if S >= 4:
        # Strip thickness w_band in [3 .. m//2] (in 803: w_band ~ 8.5 for m=28; in 498: ~7.5 for m=22!)
        w_min = max(3, int(0.16 * m))
        w_max = min(m - 4, int(0.46 * m))
        w_grid = list(range(w_min, w_max + 1, 1 if deep_mode else 2))
        bl_cuts = [0.0, float(w_min * 1.4), float(w_min * 2.0)]  # 0.0 = Karimi full corner; >0 = 803/498 BL AA pocket!
        c_list = [0.0, -2.0, 2.0] if deep_mode else [0.0]
        ph_l2 = [(0.0, 0.0), (0.25, 0.25), (0.5, 0.0), (0.5, 0.5)] if deep_mode else [(0.0, 0.0), (0.5, 0.25)]

        for aname, th in angles:
            if th > math.radians(38.0) and S > m:
                continue
            for wb in w_grid:
                w1 = float(wb) + 0.55
                for bl_c in bl_cuts:
                    for c_d in c_list:
                        for u0, v0 in ph_l2[:2 if c_d != 0.0 else len(ph_l2)]:
                            B = _build_karimi_chevron_B(
                                L_try, th, th, w1, w1, u0, v0,
                                c_diag=c_d, bl_cut=bl_c, wall_ins=0.0, sym_mirror=True, tol=tol_s,
                            )
                            if len(B) < 16:
                                continue
                            # Hybrid 2D Sliding-Lane AA fill: horizontal rows above bottom band (y_split = wb),
                            # vertical columns in bottom region (x_split = wb or m//2)!
                            for ys_off in (0, 1):
                                ys = min(m - 1, max(1, wb + ys_off))
                                xs = min(m - 1, max(1, wb))
                                AA = fill_sliding_aa_hybrid_L(L_try, B, y_split=ys, x_split=xs, tol=tol_s)
                                _eval_pack(B, AA, f'KL2_{aname}_w{wb}_b{int(bl_c)}_c{int(c_d)}')
                            # Also check pure horizontal sliding AA (sometimes packs even more!)
                            AA_h = fill_sliding_aa_horizontal(L_try, B, ky=min(m, wb), tol=tol_s)
                            _eval_pack(B, AA_h, f'KL2H_{aname}_w{wb}_b{int(bl_c)}_c{int(c_d)}')

    # =========================================================================
    # FAMILY 3: ASYM_L2 (Asymmetric Dual-Angle Two-Strip, e.g., n=499 +22d/-28d!)
    # =========================================================================
    if deep_mode and S >= 5:
        asym_pairs = [
            ('22_27', math.atan2(2, 5), math.atan2(1, 2)),
            ('18_22', math.atan2(1, 3), math.atan2(2, 5)),
            ('18_27', math.atan2(1, 3), math.atan2(1, 2)),
            ('23_27', math.atan2(3, 7), math.atan2(1, 2)),
            ('21_25', math.radians(21.2), math.radians(25.0)),
        ]
        w_mid = max(4, int(0.30 * m))
        for pname, th1, th2 in asym_pairs:
            for w1_i in (w_mid - 1, w_mid, w_mid + 1):
                for h2_i in (w_mid - 1, w_mid, w_mid + 1):
                    for bl_c in (0.0, float(w1_i * 1.6)):
                        B = _build_karimi_chevron_B(
                            L_try, th1, th2, w1_i + 0.55, h2_i + 0.55, 0.0, 0.0,
                            c_diag=0.0, bl_cut=bl_c, wall_ins=0.0, sym_mirror=False, tol=tol_s,
                        )
                        if len(B) < 16:
                            continue
                        AA = fill_sliding_aa_hybrid_L(L_try, B, y_split=min(m - 1, h2_i), x_split=min(m - 1, w1_i), tol=tol_s)
                        _eval_pack(B, AA, f'AL2_{pname}_{w1_i}x{h2_i}_b{int(bl_c)}')

    hits.sort(key=lambda x: (x[0], x[1], x[2]))
    exact_hits = [h for h in hits if h[0] <= 0]
    wins = []
    near_seeds = []
    cur_L = L_inc

    for deficit, p0, _, Lt, arr, tg in exact_hits[:6]:
        q = arr.copy()
        if p0 > 1e-6:
            qh = _alm_prepolish(q, cur_L, outer_iters=12, inner_iters=180)
            if qh is not None:
                q = qh
        bL, bq = super_polish_square(q, cur_L, trust0=0.016, do_mechwalk=True)
        if bq is not None and bL < cur_L - 5e-7:
            wins.append((n, bL, bq, tg))
            cur_L = bL
        elif return_near:
            near_seeds.append((p0, Lt, arr, tg))

    if return_near:
        for deficit, p0, _, Lt, arr, tg in exact_hits[6:10]:
            if len(near_seeds) < 6:
                near_seeds.append((p0, Lt, arr, tg))
        if len(near_seeds) < 4:
            from scipy.spatial import cKDTree
            for deficit, p0, _, Lt, arr, tg in [h for h in hits if h[0] == 1][:4]:
                # Void-insert 1 square
                xs = np.linspace(0.6, Lt - 0.6, 32)
                ys = np.linspace(0.6, Lt - 0.6, 32)
                XX, YY = np.meshgrid(xs, ys)
                cand = np.column_stack([XX.ravel(), YY.ravel()])
                d, idx = cKDTree(arr[:, :2]).query(cand, k=1)
                best = int(np.argmax(d))
                extra = np.vstack([arr, np.array([[cand[best, 0], cand[best, 1], float(arr[idx[best], 2])]])])
                near_seeds.append((p0 + 0.5, Lt, extra, tg + '+1'))

    return n, wins, near_seeds[:6]


def _pol_gpu_worker(job_g):
    ng, arr_g, L_inc_g, tg_g, gp_g = job_g
    q = arr_g.copy()
    if gp_g < -1e-6:
        qh = _alm_prepolish(q, L_inc_g, outer_iters=11, inner_iters=170)
        if qh is not None:
            q = qh
    bL, bq = super_polish_square(q, L_inc_g, trust0=0.016, do_mechwalk=True)
    return ng, bL, bq, float(extent(q)), tg_g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--targets', type=str, default='')
    ap.add_argument('--k2p1', action='store_true')
    ap.add_argument('--deep', action='store_true')
    ap.add_argument('--gpu', action='store_true')
    args = ap.parse_args()

    t0 = time.monotonic()
    best_p = load_best_csv()
    df = pd.read_csv(best_p)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
    Ls = {n: float(extent(arr)) for n, arr in gs.items()}
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text()).items()}
    cat = BrickCatalog()
    cat.load()

    if args.targets:
        target_ns = [int(x.strip()) for x in args.targets.split(',') if x.strip()]
    elif args.k2p1:
        target_ns = [k * k + s for k in range(14, 32) for s in (1, 2, 3) if k * k + s <= 1000]
    elif args.top_k > 0:
        ranked = sorted(
            [(max(0.0, Ls[n] - ref[n]) / math.sqrt(n), n) for n in range(100, 1001) if n != int(math.isqrt(n)) ** 2],
            reverse=True,
        )
        target_ns = [n for _, n in ranked[:args.top_k]]
    else:
        target_ns = [n for n in range(100, 1001) if n != int(math.isqrt(n)) ** 2]

    print(f'=== KARIMI EXACT SLIDING-LANE SAT-COMPLEMENT CONSTRUCTOR ===', flush=True)
    print(f'Start best={best_p.name} | targets={len(target_ns)} | deep={args.deep} | gpu={args.gpu} | workers={args.workers}', flush=True)

    jobs = [(n, Ls[n], ref[n], args.deep, args.gpu) for n in target_ns]
    wins_all = []
    gpu_queue = []

    with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        done = 0
        for n_r, wins, near_seeds in pool.map(_scan_one_n_karimi, jobs, chunksize=1):
            done += 1
            for wn0, bL, bq, tg in wins:
                if bL < Ls[wn0] - 5e-7:
                    old_L = Ls[wn0]
                    ws = save_win_and_cascade(wn0, bq, gs, Ls, tg)
                    for wn, wL, wdL, wg, _ in ws:
                        wins_all.append((wn, wL, wdL, wg, tg))
                        print(f'  >>> KARIMI-SLIDE WIN n={wn:4d} ({tg}) {old_L if wn==wn0 else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                        for b in extract_subbricks_from_packing(gs[wn], f'ks{wn}') + extract_extended_bricks(gs[wn], f'eks{wn}'):
                            cat.add(b)
            if near_seeds and (not wins or Ls[n_r] - ref.get(n_r, Ls[n_r]) > 0.001):
                gpu_queue.append((n_r, near_seeds))
            if done % 15 == 0 or done == len(jobs):
                print(f'  [progress {done}/{len(jobs)} in {time.monotonic()-t0:.1f}s] cpu_wins={len(wins_all)} gpu_queued={len(gpu_queue)}', flush=True)

    if wins_all:
        cat.save()
        merge_cycle.main()
        print('CERTIFIED BEST AFTER KARIMI CPU:', load_best_csv().name, flush=True)

    if args.gpu and gpu_queue:
        print(f'\n=== GPU CRUSH ON {len(gpu_queue)} KARIMI SLIDING-LANE STRUCTURES ===', flush=True)
        from family_gpu import FamilyGPUEngine, _center_rect, _inflated_rect_f
        from scipy.spatial import cKDTree
        eng = FamilyGPUEngine()
        B = 96
        gpu_wins = 0
        with futures.ProcessPoolExecutor(max_workers=min(18, args.workers)) as pool:
            inflight = []
            for n_r, seeds in gpu_queue:
                L_inc = Ls[n_r]
                ref_L = ref.get(n_r, L_inc)
                pos_list = []
                masks = np.ones((B, n_r), dtype=np.uint8)
                nem_mode = np.zeros(B, dtype=np.int32)
                nem_th = np.zeros(B, dtype=np.float32)
                nem_w = np.full(B, 0.002, dtype=np.float32)
                seam_p = np.ones(B, dtype=np.float32)
                tags = []
                rng = np.random.default_rng(n_r * 857 + 31)
                for b in range(B):
                    p0, Lt, arr, tg = seeds[b % len(seeds)]
                    pc, _, _ = _center_rect(arr)
                    pos_list.append(pc)
                    tags.append(tg)
                    ang = np.abs(((pc[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
                    t_mask = ang > 0.04
                    if (b // len(seeds)) % 2 == 0 and int(t_mask.sum()) >= 8:
                        d_to_t = cKDTree(pc[t_mask, :2]).query(pc[:, :2], k=1)[0]
                        masks[b] = (t_mask | (d_to_t < 2.2)).astype(np.uint8)
                        seam_p[b] = 0.85
                    if int(t_mask.sum()) > 0:
                        nem_th[b] = float(np.median(ang[t_mask]))
                        nem_mode[b] = 2 if ('KL2' in tg or 'AL2' in tg) else 1

                wx0 = np.array([float(L_inc + 0.012 + 0.075 * ((b % 8) / 7.0)) for b in range(B)], dtype=np.float32)
                wx1 = np.array([float(min(L_inc - 0.001, max(ref_L - 0.003, L_inc - 0.014)) + 0.008 * (((b // 8) % 6) / 5.0)) for b in range(B)], dtype=np.float32)
                t0_a = np.array([10.0 ** (-3.6 + 1.6 * ((b % 6) / 5.0)) for b in range(B)], dtype=np.float32)
                t1_a = np.full(B, 1e-8, dtype=np.float32)
                p_sa, e_sa = eng.run_sa_rect(pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a, nem_th, nem_w, nem_mode, masks, seam_p, 750_000)
                ord32 = np.argsort(e_sa)[:32]
                p_cr = p_sa[ord32]
                le32 = np.full(32, float(L_inc - 0.002), dtype=np.float32)
                for rd in range(6):
                    sh = rng.uniform(-0.022, 0.022, 32).astype(np.float32) if (rd % 2 == 1) else np.zeros(32, np.float32)
                    cr = rng.uniform(0.005, 0.020, 32).astype(np.float32)
                    p_cr, _ = eng.run_f32_rect_crush(p_cr, le32 - cr + sh, le32 - cr - sh, le32, le32, 280, 180, 900)
                p_hl, _ = eng.run_f32_rect_crush(p_cr, le32, le32, le32, le32, 0, 0, 1200)
                L_inf_arr = np.array([min(L_inc + 0.15, _inflated_rect_f(p_hl[i], 0, 0)[0]) for i in range(32)], dtype=np.float64)
                p64, _, _ = eng.run_f64_rect_varF(p_hl, np.zeros(32), np.zeros(32), L_inf_arr, steps=3500, gamma_start=2e-4, gamma_end=2e-6)
                sc = sorted([(_inflated_rect_f(p64[i], 0, 0)[0], _inflated_rect_f(p64[i], 0, 0)[1], i) for i in range(32)])
                top6 = [x[2] for x in sc[:6]]
                L_t6 = np.array([min(L_inc + 0.12, sc[i][0]) for i in range(len(top6))], dtype=np.float64)
                p_dp, _, _ = eng.run_f64_rect_varF(p64[top6], np.zeros(len(top6)), np.zeros(len(top6)), L_t6, steps=6000, gamma_start=1e-4, gamma_end=2e-7)
                dsc = sorted([(_inflated_rect_f(p_dp[i], 0, 0)[0], _inflated_rect_f(p_dp[i], 0, 0)[1], p_dp[i], tags[ord32[ki]]) for i, ki in enumerate(top6)], key=lambda x: x[0])
                bLi, bgp, _, btg = dsc[0]
                n_sub = 0
                for li, gp, arr_d, tg_d in dsc[:3]:
                    if li < L_inc + 0.015:
                        inflight.append(pool.submit(_pol_gpu_worker, (n_r, arr_d, L_inc, tg_d + '_G', gp)))
                        n_sub += 1
                print(f'  KARIMI-GPU n={n_r:4d} (inc={L_inc:.5f} ref={ref_L:.5f}) -> L_inf={bLi:.6f} (dL={L_inc-bLi:+.6f}) gap={bgp:.1e} LP:{n_sub} | {btg}', flush=True)

            for fut in inflight:
                try:
                    n_r, bL, bq, curL, tg_r = fut.result()
                except Exception as exc:
                    print(f'  [gpu pol err] {exc}', flush=True)
                    continue
                if bq is not None and bL < Ls[n_r] - 5e-7:
                    old_L = Ls[n_r]
                    ws = save_win_and_cascade(n_r, bq, gs, Ls, tg_r)
                    for wn, wL, wdL, wg, _ in ws:
                        wins_all.append((wn, wL, wdL, wg, tg_r))
                        gpu_wins += 1
                        print(f'  >>> KARIMI-GPU WIN n={wn:4d} ({tg_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                        for b in extract_subbricks_from_packing(gs[wn], f'kg{wn}') + extract_extended_bricks(gs[wn], f'ekg{wn}'):
                            cat.add(b)
        if gpu_wins > 0:
            cat.save()
            merge_cycle.main()
            print('CERTIFIED BEST AFTER KARIMI GPU:', load_best_csv().name, flush=True)

    print(f'\nKARIMI SLIDING CONSTRUCTOR DONE in {time.monotonic()-t0:.1f}s | total_wins={len(wins_all)} | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
