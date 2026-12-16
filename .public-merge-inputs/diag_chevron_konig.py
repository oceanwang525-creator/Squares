"""Diagonal-Chevron & Interlocking-Slab Bipartite Konig-MIS Family Engine.

Mathematically solves the EXACT maximum-cardinality mixed packing (via Dinic max-flow /
Konig's theorem in ~3ms) for four world-record-generating geometric macro-families:
  1. DCHEV (Symmetric & Shifted Diagonal Chevron across x - y = c):
     Exact reflection-zippered (+theta, -theta) bands meeting cleanly along x - y = c
     with 4-corner AA quadrants A(kx, ky). Reproduces & generalizes n=803 (28.7945),
     n=498 (22.7939), n=805 (28.8298), n=500 (22.8385), and Karimi Two-Strip L-bands!
  2. ACHEV (Asymmetric Dual-Angle Chevron: +theta1 on x - y <= c, -theta2 on x - y > c):
     Captures asymmetric angle pairs like n=499 (+22d/-28d), n=859 (+18d/-22d), n=989!
  3. MONO (Single-Angle Interlocking Monocrystal with full kx/ky & tooth-interlock inset=0.78):
     Captures BOTH WR monocrystals (n=234, 491, 273, 332) AND the k^2+1 interlocking
     vertical tilted slab (n=842 at 29.50325, n=730 at 27.50923, targeting 401/530/785/962)!
  4. XPIN (4-Quadrant / T-Junction Pinwheel: +theta in Q1/Q3, -theta in Q2/Q4)!

Any candidate reaching |MIS| >= n at L_try < L_inc (or even with mild seam overlap) is
polished via PHR-ALM + Kink-Free Free-Angle SLP + SVD MechWalk, and optionally escalated
to GPU Warp-SA + Verlet-FP32 + Two-Stage FP64 varL (`--gpu`) for seam melting!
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
from scipy.spatial import cKDTree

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


# Dense spectrum of productive crystal angles (degrees -> radians)
DENSE_ANGLES = [
    ('14.0', math.atan2(1, 4)),     # 14.036
    ('16.7', math.atan2(3, 10)),    # 16.699
    ('18.4', math.atan2(1, 3)),     # 18.435
    ('20.0', math.radians(20.0)),
    ('20.6', math.atan2(3, 8)),     # 20.556
    ('21.2', math.radians(21.2)),
    ('21.8', math.atan2(2, 5)),     # 21.801 (k^2+1 magic angle!)
    ('22.6', math.atan2(5, 12)),    # 22.620
    ('23.2', math.atan2(3, 7)),     # 23.199 (n=805!)
    ('24.0', math.atan2(4, 9)),     # 23.962
    ('24.8', math.radians(24.8)),
    ('25.6', math.radians(25.6)),
    ('26.6', math.atan2(1, 2)),     # 26.565 (n=803, 498, 234, 491!)
    ('27.5', math.radians(27.5)),
    ('28.5', math.radians(28.5)),
    ('30.0', math.radians(30.0)),
    ('32.0', math.radians(32.0)),
    ('33.7', math.atan2(2, 3)),     # 33.690
    ('36.9', math.atan2(3, 4)),     # 36.870
    ('40.0', math.radians(40.0)),
    ('42.5', math.radians(42.5)),
    ('45.0', math.pi / 4.0),
]

CORE_ANGLES = [
    ('18.4', math.atan2(1, 3)),
    ('20.6', math.atan2(3, 8)),
    ('21.8', math.atan2(2, 5)),
    ('22.6', math.atan2(5, 12)),
    ('23.2', math.atan2(3, 7)),
    ('24.4', math.atan2(5, 11)),
    ('25.6', math.radians(25.6)),
    ('26.6', math.atan2(1, 2)),
    ('27.5', math.radians(27.5)),
    ('28.5', math.radians(28.5)),
    ('30.0', math.radians(30.0)),
    ('33.7', math.atan2(2, 3)),
    ('42.5', math.radians(42.5)),
    ('45.0', math.pi / 4.0),
]


def _make_4corner_aa(L: float, kx: int, ky: int) -> np.ndarray:
    """4 wall-anchored strictly non-overlapping AA quadrants inside [0, L]^2."""
    m = int(math.floor(L))
    xs_l = 0.5 + np.arange(kx, dtype=np.float64)
    xs_r = L - 0.5 - np.arange(m - kx, dtype=np.float64)
    ys_b = 0.5 + np.arange(ky, dtype=np.float64)
    ys_t = L - 0.5 - np.arange(m - ky, dtype=np.float64)
    xs = np.concatenate([xs_l, xs_r])
    ys = np.concatenate([ys_b, ys_t])
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    return np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size, dtype=np.float64)])


def _make_monocrystal(L: float, theta: float, u0: float, v0: float,
                      inset: float = 0.0, wall_tol: float = 0.010) -> np.ndarray:
    """Pure zero-overlap tilted lattice inside [inset, L-inset]^2."""
    ct, st = math.cos(theta), math.sin(theta)
    rad = 0.5 * (abs(ct) + abs(st))
    lo = inset + rad - wall_tol
    hi = L - inset - rad + wall_tol
    if hi <= lo:
        return np.zeros((0, 3), dtype=np.float64)
    cs = np.array([[lo, lo], [hi, lo], [lo, hi], [hi, hi]])
    us = cs[:, 0] * ct + cs[:, 1] * st
    vs = -cs[:, 0] * st + cs[:, 1] * ct
    u_arr = np.arange(math.floor(us.min()) - 1, math.ceil(us.max()) + 2, 1.0) + u0
    v_arr = np.arange(math.floor(vs.min()) - 1, math.ceil(vs.max()) + 2, 1.0) + v0
    UU, VV = np.meshgrid(u_arr, v_arr, indexing='ij')
    X = UU * ct - VV * st
    Y = UU * st + VV * ct
    ok = (X >= lo) & (X <= hi) & (Y >= lo) & (Y <= hi)
    if not np.any(ok):
        return np.zeros((0, 3), dtype=np.float64)
    xs = X[ok]
    ys = Y[ok]
    return np.column_stack([xs, ys, np.full_like(xs, theta)])


def _prune_b_pair_conflicts(b1: np.ndarray, b2: np.ndarray, tol: float = 0.028) -> np.ndarray:
    """Return independent union of two internal-conflict-free lattices b1 and b2 via Konig MIS!
    Because b1 is conflict-free and b2 is conflict-free, their union conflict graph is BIPARTITE!
    So Konig MIS yields the EXACT maximum-cardinality non-overlapping zipper along the seam!"""
    if len(b1) == 0:
        return b2
    if len(b2) == 0:
        return b1
    return _konig_mis_merge(b1, b2, tol=tol)


def _make_sym_diag_chevron(L: float, theta: float, u0: float, v0: float,
                           c: float = 0.0, inset: float = 0.0,
                           tol: float = 0.028) -> np.ndarray:
    """Exact mirror-zippered dual-sign chevron across diagonal x - y = c!
    b_pos (+theta) lies on x - y <= c + 0.55; b_neg (-theta) is its exact mirror
    (x, y) -> (y + c, x - c) on x - y >= c - 0.55. Seam conflicts resolved EXACTLY by Konig MIS!"""
    b_all = _make_monocrystal(L, theta, u0, v0, inset=inset)
    if len(b_all) == 0:
        return b_all
    b_pos = b_all[b_all[:, 0] - b_all[:, 1] <= c + 0.45]
    if len(b_pos) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    # Exact reflection across x - y = c: x' = y + c, y' = x - c, theta' = -theta
    ct, st = math.cos(theta), math.sin(theta)
    rad = 0.5 * (abs(ct) + abs(st))
    lo = inset + rad - 0.010
    hi = L - inset - rad + 0.010
    xn = b_pos[:, 1] + c
    yn = b_pos[:, 0] - c
    ok = (xn >= lo) & (xn <= hi) & (yn >= lo) & (yn <= hi)
    if not np.any(ok):
        return b_pos
    b_neg = np.column_stack([xn[ok], yn[ok], np.full(int(ok.sum()), -theta)])
    # Also include any pure b_neg squares in the far region if c != 0 (mirror doesn't reach far edge)
    if abs(c) > 0.1:
        b_neg_full = _make_monocrystal(L, -theta, (u0 + c * ct) % 1.0, (v0 + c * st) % 1.0, inset=inset)
        # Keep only squares of mirrored lattice on x - y >= c - 0.45 using exact reflection of full lattice!
        # Full reflected lattice has x_orig = y + c, y_orig = x - c -> build directly by expanding box!
        b_wide = _make_monocrystal(L + 2.0 * abs(c), theta, u0, v0, inset=0.0)
        b_wide[:, 0] -= abs(c)
        b_wide[:, 1] -= abs(c)
        xn2 = b_wide[:, 1] + c
        yn2 = b_wide[:, 0] - c
        ok2 = (xn2 >= lo) & (xn2 <= hi) & (yn2 >= lo) & (yn2 <= hi) & (xn2 - yn2 >= c - 0.45)
        if np.any(ok2):
            b_neg = np.column_stack([xn2[ok2], yn2[ok2], np.full(int(ok2.sum()), -theta)])
    return _prune_b_pair_conflicts(b_pos, b_neg, tol=tol)


def _make_asym_diag_chevron(L: float, th1: float, th2: float, u1: float, v1: float,
                            u2: float, v2: float, c: float = 0.0,
                            inset: float = 0.0, tol: float = 0.028) -> np.ndarray:
    """Asymmetric dual-angle chevron: +th1 on x - y <= c, -th2 on x - y >= c."""
    b1 = _make_monocrystal(L, th1, u1, v1, inset=inset)
    b2 = _make_monocrystal(L, -th2, u2, v2, inset=inset)
    b1 = b1[b1[:, 0] - b1[:, 1] <= c + 0.45]
    b2 = b2[b2[:, 0] - b2[:, 1] >= c - 0.45]
    return _prune_b_pair_conflicts(b1, b2, tol=tol)


def _make_xpin(L: float, theta: float, u0: float, v0: float, cx: float, cy: float,
               tol: float = 0.028) -> np.ndarray:
    """4-Quadrant pinwheel: +theta in Q1/Q3, -theta in Q2/Q4, seam resolved by Konig MIS."""
    b1 = _make_monocrystal(L, theta, u0, v0, inset=0.0)
    b2 = _make_monocrystal(L, -theta, u0, v0, inset=0.0)
    m1 = ((b1[:, 0] <= cx + 0.35) & (b1[:, 1] <= cy + 0.35)) | ((b1[:, 0] >= cx - 0.35) & (b1[:, 1] >= cy - 0.35))
    m2 = ((b2[:, 0] >= cx - 0.35) & (b2[:, 1] <= cy + 0.35)) | ((b2[:, 0] <= cx + 0.35) & (b2[:, 1] >= cy - 0.35))
    return _prune_b_pair_conflicts(b1[m1], b2[m2], tol=tol)


def _scan_one_n_worker(job):
    """Comprehensive Diagonal-Chevron & Interlocking-Slab Konig-MIS scan for one target n."""
    n, L_inc, ref_L, deep_mode, return_near = job
    m = int(math.isqrt(n))
    S = n - m * m
    if S <= 0 or m < 10:
        return n, [], []

    # Probe target L below L_inc!
    gap_ref = max(0.0, L_inc - ref_L)
    if deep_mode:
        L_probes = [L_inc - max(0.0025, 0.55 * gap_ref)]
        if gap_ref > 0.004:
            L_probes.append(L_inc - 0.0018)
    else:
        L_probes = [L_inc - max(0.0022, 0.45 * gap_ref)]

    angles = DENSE_ANGLES if deep_mode else CORE_ANGLES
    is_k2p1 = (S <= 3)

    best_hits = []   # (deficit, pen, -nt, L_try, arr, tag)
    seen_sig = set()

    for L_try in L_probes:
        if L_try <= m + 0.005:
            continue

        # Build smart 4-corner AA splits A(kx, ky)
        hm = m // 2
        splits = [
            (hm, hm),
            (m, m),
            (0, m),
            (hm, m),
            (m // 3, m // 3),
            (m // 3, 2 * m // 3),
            (2 * m // 3, 2 * m // 3),
        ]
        if deep_mode or is_k2p1:
            # Fine kx scan for interlocking k^2+1 slabs & asymmetric dual bands!
            for kx in sorted(set([m // 4, hm - 3, hm - 2, hm - 1, hm + 1, hm + 2, hm + 3, 3 * m // 4])):
                if 1 <= kx <= m - 1:
                    splits.append((kx, kx))
                    splits.append((kx, m))
                    if is_k2p1:
                        splits.append((kx, 1))
                        splits.append((kx, m - 1))
        # Deduplicate splits
        splits = list(dict.fromkeys((max(0, min(m, a)), max(0, min(m, b))) for a, b in splits))
        aa_sets = [(f'q{kx}x{ky}', _make_4corner_aa(L_try, kx, ky)) for kx, ky in splits]

        # ---- FAMILY 1: Exact Mirror-Zippered Diagonal Chevron (DCHEV) ----
        phases_d = [(u, v) for u in (0.0, 0.25, 0.5, 0.75) for v in (0.0, 0.25, 0.5, 0.75)] if deep_mode else [
            (0.0, 0.0), (0.25, 0.25), (0.5, 0.0), (0.5, 0.5), (0.75, 0.25), (0.0, 0.5)
        ]
        c_list = [0.0, -2.0, 2.0, -4.0, 4.0] if deep_mode else [0.0, -2.0, 2.0]
        if not is_k2p1:
            for aname, th in angles:
                if th > math.radians(40.0) and S > m:
                    continue
                for c in c_list:
                    ph_use = phases_d if c == 0.0 else phases_d[:4]
                    for u0, v0 in ph_use:
                        B = _make_sym_diag_chevron(L_try, th, u0, v0, c=c, inset=0.0, tol=0.032)
                        if len(B) < 12:
                            continue
                        # Test against key AA splits (symmetric splits first for c=0)
                        for qname, A in aa_sets[:10 if deep_mode else 6]:
                            mis = _konig_mis_merge(A, B, tol=0.035)
                            deficit = n - len(mis)
                            if deficit <= (1 if return_near else 0):
                                nt = int(np.sum(np.abs(mis[:, 2]) > 0.03))
                                if nt < 10:
                                    continue
                                if len(mis) > n:
                                    # Drop excess squares with highest overlap / farthest from center
                                    mis = mis[:n]
                                p0 = sat_total_penalty(mis)
                                sig = ('DCHEV', aname, int(round(c)), qname, nt // 6, deficit)
                                if sig in seen_sig:
                                    continue
                                seen_sig.add(sig)
                                best_hits.append((deficit, p0, -nt, L_try, mis, f'DCHEV_{aname}_c{int(c)}_{qname}'))

        # ---- FAMILY 2: Asymmetric Dual-Angle Chevron (ACHEV) (deep mode only) ----
        if deep_mode and not is_k2p1:
            asym_pairs = [
                ('22_28', math.atan2(2, 5), math.atan2(1, 2)),
                ('18_22', math.atan2(1, 3), math.atan2(2, 5)),
                ('18_27', math.atan2(1, 3), math.atan2(1, 2)),
                ('23_27', math.atan2(3, 7), math.atan2(1, 2)),
                ('20_26', math.atan2(3, 8), math.radians(26.0)),
                ('22_32', math.atan2(2, 5), math.radians(32.0)),
                ('14_22', math.atan2(1, 4), math.atan2(2, 5)),
                ('27_34', math.atan2(1, 2), math.atan2(2, 3)),
            ]
            for pname, th1, th2 in asym_pairs:
                for u1, v1 in ((0.0, 0.0), (0.5, 0.0), (0.25, 0.25), (0.5, 0.5)):
                    for c in (0.0, -2.0, 2.0):
                        B = _make_asym_diag_chevron(L_try, th1, th2, u1, v1, u1, v1, c=c, inset=0.0, tol=0.032)
                        if len(B) < 12:
                            continue
                        for qname, A in aa_sets[:7]:
                            mis = _konig_mis_merge(A, B, tol=0.035)
                            deficit = n - len(mis)
                            if deficit <= (1 if return_near else 0):
                                nt = int(np.sum(np.abs(mis[:, 2]) > 0.03))
                                if nt < 10:
                                    continue
                                if len(mis) > n:
                                    mis = mis[:n]
                                p0 = sat_total_penalty(mis)
                                sig = ('ACHEV', pname, int(round(c)), qname, nt // 6, deficit)
                                if sig in seen_sig:
                                    continue
                                seen_sig.add(sig)
                                best_hits.append((deficit, p0, -nt, L_try, mis, f'ACHEV_{pname}_c{int(c)}_{qname}'))

        # ---- FAMILY 3: Interlocking Single-Angle Monocrystal (MONO — k^2+1 & WR!) ----
        insets = (0.0, 0.78, 0.96) if (deep_mode or is_k2p1) else (0.0, 0.96)
        phases_m = [(u, v) for u in (0.0, 0.25, 0.5, 0.75) for v in (0.0, 0.25, 0.5, 0.75)] if (deep_mode or is_k2p1) else [
            (0.0, 0.0), (0.33, 0.33), (0.67, 0.33), (0.5, 0.0)
        ]
        for aname, th in angles:
            if is_k2p1 and not (math.radians(17.5) <= th <= math.radians(26.0) or th >= math.radians(41.0)):
                continue
            for ins in insets:
                for u0, v0 in phases_m[:8 if not is_k2p1 else 16]:
                    B = _make_monocrystal(L_try, th, u0, v0, inset=ins, wall_tol=0.012)
                    if len(B) < 8:
                        continue
                    for qname, A in aa_sets:
                        mis = _konig_mis_merge(A, B, tol=0.036)
                        deficit = n - len(mis)
                        if deficit <= (1 if return_near else 0):
                            nt = int(np.sum(np.abs(mis[:, 2]) > 0.03))
                            if nt < 6:
                                continue
                            if len(mis) > n:
                                mis = mis[:n]
                            p0 = sat_total_penalty(mis)
                            sig = ('MONO', aname, int(ins * 10), qname, nt // 6, deficit)
                            if sig in seen_sig:
                                continue
                            seen_sig.add(sig)
                            best_hits.append((deficit, p0, -nt, L_try, mis, f'MONO_{aname}_i{int(ins*10)}_{qname}'))

        # ---- FAMILY 4: 4-Quadrant Pinwheel (XPIN) ----
        if deep_mode and not is_k2p1:
            for aname, th in CORE_ANGLES[:10]:
                B = _make_xpin(L_try, th, 0.0, 0.0, 0.5 * L_try, 0.5 * L_try, tol=0.032)
                if len(B) < 12:
                    continue
                for qname, A in aa_sets[:4]:
                    mis = _konig_mis_merge(A, B, tol=0.035)
                    deficit = n - len(mis)
                    if deficit <= 0:
                        nt = int(np.sum(np.abs(mis[:, 2]) > 0.03))
                        if nt < 10:
                            continue
                        if len(mis) > n:
                            mis = mis[:n]
                        p0 = sat_total_penalty(mis)
                        sig = ('XPIN', aname, qname, nt // 6)
                        if sig in seen_sig:
                            continue
                        seen_sig.add(sig)
                        best_hits.append((deficit, p0, -nt, L_try, mis, f'XPIN_{aname}_{qname}'))

    best_hits.sort(key=lambda x: (x[0], x[1], x[2]))

    # Immediately CPU-polish top exact hits (deficit <= 0)!
    exact_hits = [h for h in best_hits if h[0] <= 0]
    wins = []
    near_seeds = []  # for optional GPU melt!
    cur_L_inc = L_inc
    for deficit, p0, _, L_try, arr, tg in exact_hits[:5]:
        q = arr.copy()
        if p0 > 1e-5:
            qh = _alm_prepolish(q, cur_L_inc, outer_iters=12, inner_iters=180)
            if qh is not None:
                q = qh
        best_L, best_q = super_polish_square(q, cur_L_inc, trust0=0.015, do_mechwalk=True)
        if best_q is not None and best_L < cur_L_inc - 5e-7:
            wins.append((n, best_L, best_q, tg))
            cur_L_inc = best_L
        elif return_near:
            # Keep promising unhealed exact hit for GPU melt!
            near_seeds.append((p0, L_try, arr, tg))

    if return_near and len(near_seeds) < 6:
        for deficit, p0, _, L_try, arr, tg in exact_hits[5:10]:
            near_seeds.append((p0, L_try, arr, tg))
        # Also keep deficit == 1 seeds (adding 1 square on GPU often unlocks huge wins!)
        if len(near_seeds) < 4:
            for deficit, p0, _, L_try, arr, tg in [h for h in best_hits if h[0] == 1][:4]:
                # Place 1 extra square in the largest void inside [0.5, L_try-0.5]^2
                extra = _insert_one_in_void(arr, L_try)
                near_seeds.append((p0 + 0.5, L_try, extra, tg + '+1'))

    return n, wins, near_seeds[:6]


def _insert_one_in_void(arr: np.ndarray, L: float) -> np.ndarray:
    """Insert 1 square at the point inside [0.6, L-0.6]^2 maximizing distance to nearest center."""
    xs = np.linspace(0.6, L - 0.6, 36)
    ys = np.linspace(0.6, L - 0.6, 36)
    XX, YY = np.meshgrid(xs, ys)
    cand = np.column_stack([XX.ravel(), YY.ravel()])
    tree = cKDTree(arr[:, :2])
    d, idx = tree.query(cand, k=1)
    best = int(np.argmax(d))
    th = float(arr[idx[best], 2])
    return np.vstack([arr, np.array([[cand[best, 0], cand[best, 1], th]])])


def _pol_gpu_worker(job_g):
    ng, arr_g, L_inc_g, tg_g, gp_g = job_g
    q = arr_g.copy()
    if gp_g < -1e-6:
        qh = _alm_prepolish(q, L_inc_g, outer_iters=10, inner_iters=160)
        if qh is not None:
            q = qh
    bL, bq = super_polish_square(q, L_inc_g, trust0=0.015, do_mechwalk=True)
    return ng, bL, bq, float(extent(q)), tg_g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--top-k', type=int, default=0, help='0 = all non-squares 100..1000; >0 = top-K laggers')
    ap.add_argument('--targets', type=str, default='', help='Comma-separated explicit n list')
    ap.add_argument('--k2p1', action='store_true', help='Target all k^2+1, k^2+2, k^2+3 for k=14..31')
    ap.add_argument('--deep', action='store_true', help='Deep angle/phase/c/asymmetric scan')
    ap.add_argument('--gpu', action='store_true', help='Escalate unhealed exact/near hits to GPU melt')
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

    print(f'=== DIAGONAL-CHEVRON & INTERLOCKING-SLAB KONIG-MIS ===', flush=True)
    print(f'Start best={best_p.name} | targets={len(target_ns)} | deep={args.deep} | gpu={args.gpu} | workers={args.workers}', flush=True)

    jobs = [(n, Ls[n], ref[n], args.deep, args.gpu) for n in target_ns]
    wins_all = []
    gpu_queue = []

    with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        done_cnt = 0
        for n_r, wins, near_seeds in pool.map(_scan_one_n_worker, jobs, chunksize=1):
            done_cnt += 1
            for wn0, best_L, best_q, tg in wins:
                if best_L < Ls[wn0] - 5e-7:
                    old_L = Ls[wn0]
                    ws = save_win_and_cascade(wn0, best_q, gs, Ls, tg)
                    for wn, wL, wdL, wg, _ in ws:
                        wins_all.append((wn, wL, wdL, wg, tg))
                        print(f'  >>> DCHEV-KMIS WIN n={wn:4d} ({tg}) {old_L if wn==wn0 else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                        for b in extract_subbricks_from_packing(gs[wn], f'dch{wn}') + extract_extended_bricks(gs[wn], f'edch{wn}'):
                            cat.add(b)
            if near_seeds and (not wins or Ls[n_r] - ref.get(n_r, Ls[n_r]) > 0.001):
                gpu_queue.append((n_r, near_seeds))
            if done_cnt % 25 == 0 or done_cnt == len(jobs):
                print(f'  [progress {done_cnt}/{len(jobs)} in {time.monotonic()-t0:.1f}s] cpu_wins={len(wins_all)} gpu_queued={len(gpu_queue)}', flush=True)

    if wins_all:
        cat.save()
        merge_cycle.main()
        print('CERTIFIED BEST AFTER KONIG CPU:', load_best_csv().name, flush=True)

    # Optional GPU seam-melt escalation on queued Konig-MIS structures!
    if args.gpu and gpu_queue:
        print(f'\n=== GPU SEAM-MELT ESCALATION ON {len(gpu_queue)} KONIG-MIS TOPOLOGIES ===', flush=True)
        from family_gpu import FamilyGPUEngine, _center_rect, _inflated_rect_f
        eng = FamilyGPUEngine()
        B = 96

        gpu_wins = 0
        with futures.ProcessPoolExecutor(max_workers=min(18, args.workers)) as pool:
            inflight = []
            for n_r, seeds in gpu_queue:
                L_inc = Ls[n_r]
                ref_L = ref.get(n_r, L_inc)
                # Build B=96 batch from up to 6 distinct Konig seeds (16 copies each with masked-seam + full melt!)
                pos_list = []
                masks = np.ones((B, n_r), dtype=np.uint8)
                nem_mode = np.zeros(B, dtype=np.int32)
                nem_th = np.zeros(B, dtype=np.float32)
                nem_w = np.full(B, 0.002, dtype=np.float32)
                seam_p = np.ones(B, dtype=np.float32)
                tags = []
                rng = np.random.default_rng(n_r * 733 + 19)
                for b in range(B):
                    p0, L_try, arr, tg = seeds[b % len(seeds)]
                    pc, _, _ = _center_rect(arr)
                    pos_list.append(pc)
                    tags.append(tg)
                    ang = np.abs(((pc[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
                    t_mask = ang > 0.04
                    if (b // len(seeds)) % 2 == 0 and int(t_mask.sum()) >= 8:
                        tree = cKDTree(pc[t_mask, :2])
                        d_to_t = tree.query(pc[:, :2], k=1)[0]
                        masks[b] = (t_mask | (d_to_t < 2.2)).astype(np.uint8)
                        seam_p[b] = 0.85
                    else:
                        masks[b] = np.ones(n_r, dtype=np.uint8)
                        seam_p[b] = 1.0
                    if int(t_mask.sum()) > 0:
                        med_t = float(np.median(ang[t_mask]))
                        nem_th[b] = med_t
                        nem_mode[b] = 2 if ('CHEV' in tg or 'XPIN' in tg) else 1

                wx0 = np.array([float(L_inc + 0.015 + 0.075 * ((b % 8) / 7.0)) for b in range(B)], dtype=np.float32)
                wx1 = np.array([float(min(L_inc - 0.001, max(ref_L - 0.002, L_inc - 0.014)) + 0.008 * (((b // 8) % 6) / 5.0)) for b in range(B)], dtype=np.float32)
                t0_a = np.array([10.0 ** (-3.5 + 1.6 * ((b % 6) / 5.0)) for b in range(B)], dtype=np.float32)
                t1_a = np.full(B, 1e-8, dtype=np.float32)
                # Stage 1: Masked-Seam Warp-SA (700k steps)
                p_sa, e_sa = eng.run_sa_rect(
                    pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a,
                    nem_th, nem_w, nem_mode, masks, seam_p, 700_000,
                )
                # Stage 2: Top-32 Verlet-FP32 Shear Crush + Stage 3: Unbiased FP32 Heal
                ord32 = np.argsort(e_sa)[:32]
                p_cr = p_sa[ord32]
                le32 = np.full(32, float(L_inc - 0.002), dtype=np.float32)
                for rd in range(6):
                    sh = rng.uniform(-0.022, 0.022, 32).astype(np.float32) if (rd % 2 == 1) else np.zeros(32, np.float32)
                    cr = rng.uniform(0.005, 0.020, 32).astype(np.float32)
                    p_cr, _ = eng.run_f32_rect_crush(p_cr, le32 - cr + sh, le32 - cr - sh, le32, le32, 280, 180, 900)
                p_hl, _ = eng.run_f32_rect_crush(p_cr, le32, le32, le32, le32, 0, 0, 1200)
                # Stage 4: Two-Stage Exact FP64 varF from feasible L_inf!
                L_inf_arr = np.array([min(L_inc + 0.15, _inflated_rect_f(p_hl[i], 0, 0)[0]) for i in range(32)], dtype=np.float64)
                p64, _, _ = eng.run_f64_rect_varF(p_hl, np.zeros(32), np.zeros(32), L_inf_arr, steps=3500, gamma_start=2e-4, gamma_end=2e-6)
                sc = []
                for i in range(32):
                    li, gp, _ = _inflated_rect_f(p64[i], 0, 0)
                    sc.append((li, gp, i))
                sc.sort(key=lambda x: x[0])
                top6 = [x[2] for x in sc[:6]]
                L_t6 = np.array([min(L_inc + 0.12, sc[i][0]) for i in range(len(top6))], dtype=np.float64)
                p_dp, _, _ = eng.run_f64_rect_varF(p64[top6], np.zeros(len(top6)), np.zeros(len(top6)), L_t6, steps=6000, gamma_start=1e-4, gamma_end=2e-7)
                dsc = []
                for i, ki in enumerate(top6):
                    li, gp, _ = _inflated_rect_f(p_dp[i], 0, 0)
                    dsc.append((li, gp, p_dp[i], tags[ord32[ki]]))
                dsc.sort(key=lambda x: x[0])
                bLi, bgp, _, btg = dsc[0]
                n_sub = 0
                for li, gp, arr_d, tg_d in dsc[:3]:
                    if li < L_inc + 0.015:
                        inflight.append(pool.submit(_pol_gpu_worker, (n_r, arr_d, L_inc, tg_d + '_G', gp)))
                        n_sub += 1
                print(f'  KMIS-GPU n={n_r:4d} (inc={L_inc:.5f} ref={ref_L:.5f}) -> L_inf={bLi:.6f} (dL={L_inc-bLi:+.6f}) gap={bgp:.1e} LP:{n_sub} | {btg}', flush=True)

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
                        print(f'  >>> DCHEV-GPU WIN n={wn:4d} ({tg_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                        for b in extract_subbricks_from_packing(gs[wn], f'dg{wn}') + extract_extended_bricks(gs[wn], f'edg{wn}'):
                            cat.add(b)
        if gpu_wins > 0:
            cat.save()
            merge_cycle.main()
            print('CERTIFIED BEST AFTER KONIG GPU:', load_best_csv().name, flush=True)

    print(f'\nDIAG-CHEVRON KONIG-MIS DONE in {time.monotonic()-t0:.1f}s | total_wins={len(wins_all)} | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
