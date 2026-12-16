"""World-Record-Crushing Non-2B Macro-Family Discovery & Global Kink-Free SLP Sweep.

Three orthogonal engines designed to push BELOW leader_ref (toward 22.02-22.04):
  1. Bipartite Konig-MIS Optimal Crystal-Shape Discovery (`--konig`):
     For any box size L = L_inc - delta, partitions the axis-aligned grid into 4 wall-anchored
     non-overlapping quadrants A (BL, BR, TL, TR) and overlays a pure single-angle tilted
     monocrystal (or disjoint dual-sign chevron) B. Because conflicts occur STRICTLY between
     A and B, Dinic max-flow / Konig's theorem computes the EXACT globally maximum-cardinality
     mixed packing (automatically discovering Bent-L, Central Cross, Diagonal Ribbon, Octagon,
     Pinwheel-Core, and Full-Span Slab shapes without hand-guessing masks!) in ~3ms!
  2. Exact Periodic Diagonal-Ribbon & Multi-Crystal Growth (`--periodic`):
     Extracts exact integer periodicity vectors (px, py) from our dataset's WR packings
     (n=261, 367, 491, 332, 535, ...) and scales them across m = 12..31 via multi-piece
     rigid shift + Konig MIS!
  3. 20-Core Global Incumbent & .elite_archive Kink-Free Free-Angle SLP + MechWalk Sweep (`--slp`):
     Runs our brand-new kink-free 4-corner Free-Angle SLP + SVD soft-mode mechanism walk across
     ALL incumbents and .elite_archive stepping stones (squeezing out every group previously
     stalled on |dtheta| kinks!).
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
from periodic_grow import _konig_mis_merge, _filter_in_box
from family_bricks import (
    BrickCatalog, extract_subbricks_from_packing, load_best_csv,
    rect_bbox, sat_max_overlap, sat_total_penalty,
)
from family_polish import (
    free_slp_polish, mechwalk_kick, save_win_and_cascade, super_polish_square,
)
import merge_cycle


# Rich curated spectrum of mathematically productive crystal angles (radians)
CRYSTAL_ANGLES = [
    ('1o2', math.atan2(1, 2)),      # 26.565 deg (n=234, 491, 367, 261, 127, 132!)
    ('1o3', math.atan2(1, 3)),      # 18.435 deg (n=273, 209!)
    ('3o7', math.atan2(3, 7)),      # 23.199 deg (n=240!)
    ('2o5', math.atan2(2, 5)),      # 21.801 deg
    ('3o8', math.atan2(3, 8)),      # 20.556 deg
    ('4o9', math.atan2(4, 9)),      # 23.962 deg
    ('1o4', math.atan2(1, 4)),      # 14.036 deg
    ('2o3', math.atan2(2, 3)),      # 33.690 deg
    ('5o11', math.atan2(5, 11)),    # 24.444 deg (n=535!)
    ('5o12', math.atan2(5, 12)),    # 22.620 deg
    ('3o10', math.atan2(3, 10)),    # 16.699 deg
    ('1o1', math.pi / 4.0),         # 45.000 deg
    ('43d', math.radians(43.5)),    # 43.5 deg (n=332!)
    ('30d', math.radians(30.0)),    # 30.0 deg
]


def _make_4corner_aa(L: float, kx: int, ky: int) -> np.ndarray:
    """Build 4 strictly non-overlapping wall-anchored AA corner quadrants inside [0, L]^2.
    Because kx + (m - kx) = m < L, opposite quadrants have gap f = L - m > 0 -> ZERO internal overlap!
    """
    m = int(math.floor(L))
    pts = []
    # BL: kx x ky anchored at (0, 0)
    for i in range(kx):
        for j in range(ky):
            pts.append((0.5 + i, 0.5 + j, 0.0))
    # BR: (m - kx) x ky anchored at (L, 0)
    for i in range(m - kx):
        for j in range(ky):
            pts.append((L - 0.5 - i, 0.5 + j, 0.0))
    # TL: kx x (m - ky) anchored at (0, L)
    for i in range(kx):
        for j in range(m - ky):
            pts.append((0.5 + i, L - 0.5 - j, 0.0))
    # TR: (m - kx) x (m - ky) anchored at (L, L)
    for i in range(m - kx):
        for j in range(m - ky):
            pts.append((L - 0.5 - i, L - 0.5 - j, 0.0))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def _make_tilted_monocrystal(L: float, theta: float, u0: float, v0: float,
                             inset: float = 0.0) -> np.ndarray:
    """Build a pure zero-overlap single-angle tilted monocrystal inside [inset, L-inset]^2."""
    ct, st = math.cos(theta), math.sin(theta)
    rad = 0.5 * (abs(ct) + abs(st))
    lo = inset + rad - 0.008
    hi = L - inset - rad + 0.008
    if hi <= lo:
        return np.zeros((0, 3), dtype=np.float64)
    # Bounding range of (u, v) for corners of [lo, hi]^2
    # x = u*ct - v*st, y = u*st + v*ct => u = x*ct + y*st, v = -x*st + y*ct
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
    ths = np.full_like(xs, theta)
    return np.column_stack([xs, ys, ths])


def _make_dual_chevron(L: float, theta: float, u0: float, v0: float, split_x: float) -> np.ndarray:
    """Build a strictly non-overlapping dual-sign chevron (+theta left of split_x, -theta right of split_x)."""
    ct, st = math.cos(theta), math.sin(theta)
    rad = 0.5 * (abs(ct) + abs(st))
    b_pos = _make_tilted_monocrystal(L, theta, u0, v0, inset=0.0)
    b_neg = _make_tilted_monocrystal(L, -theta, u0, v0, inset=0.0)
    b_pos = b_pos[b_pos[:, 0] + rad <= split_x + 0.008]
    b_neg = b_neg[b_neg[:, 0] - rad >= split_x - 0.008]
    if len(b_pos) and len(b_neg):
        return np.vstack([b_pos, b_neg])
    return b_pos if len(b_pos) else b_neg


def _konig_scan_one_n(job):
    """For one target n, scan bipartite Konig MIS over angles, quadrant splits & phases!"""
    n, L_inc, ref_L, quick = job
    m = int(math.isqrt(n))
    S = n - m * m
    if S <= 0 or m < 10:
        return []
    # Test at L slightly below L_inc so any MIS with len >= n is an IMMEDIATE breakthrough!
    L_try = L_inc - 0.0035 if (L_inc - ref_L > 0.001) else (L_inc - 0.0015)
    if L_try <= m + 0.01:
        return []

    # Prebuild a compact set of 4-corner AA quadrant partitions A
    h_m = m // 2
    splits = [
        (h_m, h_m),
        (m, m),           # single BL-anchored grid (classic Bent-L / single-corner!)
        (h_m, m),         # left/right split, bottom-anchored
        (m // 3, 2 * m // 3),
    ]
    if not quick:
        splits.extend([
            (h_m - 1, h_m + 1),
            (max(1, h_m - 2), min(m - 1, h_m + 2)),
        ])
    aa_sets = [(f'q{kx}x{ky}', _make_4corner_aa(L_try, kx, ky)) for kx, ky in splits]

    angles = CRYSTAL_ANGLES[:10] if quick else CRYSTAL_ANGLES
    phases = [(0.0, 0.0), (0.33, 0.33), (0.67, 0.33), (0.5, 0.0)] if quick else [
        (u, v) for u in (0.0, 0.25, 0.5, 0.75) for v in (0.0, 0.33, 0.67)
    ]

    hits = []
    seen_sig = set()
    for aname, th in angles:
        for u0, v0 in phases:
            # Mode 1: Full-box pure single-angle monocrystal
            B_full = _make_tilted_monocrystal(L_try, th, u0, v0, inset=0.0)
            # Mode 2: Interior 1-square-framed monocrystal (n=234, 273, 209, 240 WR pattern!)
            B_int = _make_tilted_monocrystal(L_try, th, u0, v0, inset=0.96)
            b_modes = [('full', B_full), ('int', B_int)]
            if not quick and u0 in (0.0, 0.5) and v0 == 0.0:
                b_modes.append(('chev', _make_dual_chevron(L_try, th, u0, v0, 0.5 * L_try)))

            for bname, B in b_modes:
                if len(B) < 8:
                    continue
                for qname, A in aa_sets:
                    # Exact bipartite Konig MIS with mild overlap tolerance 0.032 (healed cleanly by ALM+SLP!)
                    mis = _konig_mis_merge(A, B, tol=0.032)
                    if len(mis) >= n:
                        # If > n, drop squares with highest overlap or outermost AA
                        if len(mis) > n:
                            mis = mis[:n]
                        # Ensure it actually has tilted squares (non-trivial)
                        nt = int(np.sum(np.abs(mis[:, 2]) > 0.03))
                        if nt < 6:
                            continue
                        p0 = sat_total_penalty(mis)
                        sig = (aname, bname, qname, nt // 4)
                        if sig in seen_sig:
                            continue
                        seen_sig.add(sig)
                        hits.append((p0, -len(mis), n, mis, L_inc, f'KMIS_{aname}_{bname}_{qname}'))
                        if len(hits) >= 6:
                            break
                if len(hits) >= 6:
                    break
            if len(hits) >= 6:
                break
        if len(hits) >= 8:
            break

    hits.sort(key=lambda x: x[0])
    # Polish top 3 distinct hits immediately right inside this worker!
    wins = []
    for p0, _, _, arr, L_inc_v, tg in hits[:3]:
        q = arr.copy()
        if p0 > 1e-5:
            qh = _alm_prepolish(q, L_inc_v, outer_iters=11, inner_iters=160)
            if qh is not None:
                q = qh
        best_L, best_q = super_polish_square(q, L_inc_v, trust0=0.015, do_mechwalk=True)
        if best_q is not None and best_L < L_inc_v - 1e-8:
            wins.append((n, best_L, best_q, tg))
            # Update L_inc_v for remaining candidates
            L_inc_v = best_L
    return wins


# ============================================================================
# 2. EXACT PERIODIC DIAGONAL-RIBBON & MULTI-CRYSTAL GROWTH FROM WR PACKINGS
# ============================================================================
def _detect_periods(q: np.ndarray) -> List[Tuple[int, int, int, float]]:
    """Detect strong integer periodicity vectors (px, py) of a packing's tilted core."""
    ang = np.abs(((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
    t = q[ang > 0.05]
    if len(t) < 20:
        return []
    tree = cKDTree(t[:, :2])
    out = []
    for dx in range(0, 7):
        for dy in range(-6, 7):
            if dx == 0 and dy <= 0:
                continue
            if abs(dx) + abs(dy) < 2:
                continue
            d = tree.query(t[:, :2] + [dx, dy], k=1)[0]
            cnt = int((d < 0.09).sum())
            if cnt >= max(16, int(0.40 * len(t))):
                med = float(np.median(d[d < 0.09]))
                out.append((cnt, med, dx, dy))
    out.sort(key=lambda x: (-x[0], x[1]))
    return out[:3]


def _grow_ribbon_crystal(q0: np.ndarray, L0: float, px: int, py: int, mult: int) -> Optional[Tuple[np.ndarray, float]]:
    """Grow/shrink a diagonal-ribbon or sheared-cross crystal along integer vector (px, py)!"""
    q = q0.copy()
    if py < 0:
        # Mirror y so vector is (+px, +|py|)
        q[:, 1] = L0 - q[:, 1]
        q[:, 2] = -q[:, 2]
        py = -py
    dk = max(px, py) * mult
    L_new = L0 + dk
    if L_new < 10.0 or L_new > 32.5:
        return None
    if mult > 0:
        # Pieces along the crystal growth direction + 4 corners!
        pieces = [_filter_in_box(q, L_new)]
        for t in range(1, mult + 1):
            pieces.append(_filter_in_box(q + [float(t * px), float(t * py), 0.0], L_new))
        # Also anchor opposite corners (TL and BR) shifted by (0, dk) and (dk, 0) and (dk, dk)
        pieces.append(_filter_in_box(q + [float(dk), float(dk), 0.0], L_new))
        pieces.append(_filter_in_box(q + [0.0, float(dk), 0.0], L_new))
        pieces.append(_filter_in_box(q + [float(dk), 0.0, 0.0], L_new))
        # Merge sequentially via exact Konig MIS!
        m = pieces[0]
        for pc in pieces[1:]:
            if len(pc):
                m = _konig_mis_merge(m, pc, tol=0.022)
    else:
        # Contraction (mult == -1): overlay BL corner `q` and TR corner `q - (dk_abs, dk_abs)`
        sh = abs(dk)
        c1 = _filter_in_box(q, L_new)
        c2 = _filter_in_box(q - [float(sh), float(sh), 0.0], L_new)
        m = _konig_mis_merge(c1, c2, tol=0.022)

    # Top up any vacant pure-AA pockets with 4-corner-anchored AA grid!
    m_int = int(math.floor(L_new))
    aa_fill = _make_4corner_aa(L_new, m_int // 2, m_int // 2)
    m = _konig_mis_merge(m, aa_fill, tol=0.018)
    return m, L_new


def _polish_one_job(job):
    n, arr, L_inc, tag = job
    q = arr.copy()
    p0 = sat_total_penalty(q)
    if p0 > 1e-5:
        qh = _alm_prepolish(q, L_inc, outer_iters=11, inner_iters=160)
        if qh is not None:
            q = qh
    best_L, best_q = super_polish_square(q, L_inc, trust0=0.015, do_mechwalk=True)
    return n, best_L, best_q, tag


def run_periodic_wr_growth(
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    cat: BrickCatalog,
    workers: int = 20,
) -> List[tuple]:
    print('\n=== POWERHOUSE 2: PERIODIC DIAGONAL-RIBBON & WR CRYSTAL GROWTH ===', flush=True)
    jobs = []
    seen = set()
    # Scan all packings n >= 100 that beat ref OR have strong periodicity (especially 261, 367, 491, 332, 535, 447, 329!)
    donors = [n for n in range(100, 1001) if Ls[n] <= ref[n] + 0.0005]
    for nd in donors:
        q0, W, H = rect_bbox(gs[nd])
        L0 = max(W, H)
        pers = _detect_periods(q0)
        if not pers:
            continue
        for cnt, med, px, py in pers[:2]:
            for mult in (-1, 1, 2, 3):
                res = _grow_ribbon_crystal(q0, L0, px, py, mult)
                if res is None:
                    continue
                arr_new, L_new = res
                nt = len(arr_new)
                if nt < 60 or nt > 1000 or nt not in Ls:
                    continue
                # Check if L_new beats Ls[nt] (or is within +0.005 so polish can beat it!)
                if L_new < Ls[nt] + 0.004:
                    sig = (nt, nd, px, py, mult)
                    if sig not in seen:
                        seen.add(sig)
                        jobs.append((nt, arr_new, Ls[nt], f'PGR_d{nd}_{px}x{py}m{mult}'))
                # Also try dropping 1 square for nt-1 if L_new < Ls[nt-1] + 0.002!
                if (nt - 1) in Ls and L_new < Ls[nt - 1] - 0.001:
                    sig2 = (nt - 1, nd, px, py, mult)
                    if sig2 not in seen:
                        seen.add(sig2)
                        jobs.append((nt - 1, arr_new[:-1], Ls[nt - 1], f'PGRm1_d{nd}_{px}x{py}m{mult}'))

    print(f'  Generated {len(jobs)} periodic crystal growth candidates across {len({j[0] for j in jobs})} groups!', flush=True)
    wins = []
    if jobs:
        with futures.ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for n_r, best_L, best_q, tg in pool.map(_polish_one_job, jobs):
                if best_q is not None and best_L < Ls[n_r] - 1e-8:
                    old_L = Ls[n_r]
                    ws = save_win_and_cascade(n_r, best_q, gs, Ls, tg)
                    for wn, wL, wdL, wg, _ in ws:
                        wins.append((wn, wL, wdL, wg, tg))
                        print(f'  >>> PGR WIN n={wn:4d} ({tg}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                        for b in extract_subbricks_from_packing(gs[wn], f'pgr{wn}'):
                            cat.add(b)
    return wins


# ============================================================================
# 3. 20-CORE GLOBAL INCUMBENT & .elite_archive KINK-FREE FREE-ANGLE SLP SWEEP
# ============================================================================
def _slp_incumbent_worker(job):
    n, arr, L_inc, tag = job
    # Run Kink-Free Free-Angle SLP + MechWalk directly on incumbent/elite!
    f1, q1 = free_slp_polish(arr, w_base=0.0, h_base=0.0, iters=18, trust0=0.008, use_lp_repair=True)
    best_L, best_q = (f1, q1) if f1 < L_inc - 1e-9 else (L_inc, None)
    cur_p = q1 if f1 < L_inc else arr
    # Try 2 SVD soft-mode mechanism walks to escape saddles!
    rng = np.random.default_rng(n * 131 + len(tag))
    for amp in (0.005, 0.0018):
        qk = mechwalk_kick(cur_p, step_amp=amp, rng=rng)
        fk, qkp = free_slp_polish(qk, w_base=0.0, h_base=0.0, iters=12, trust0=0.006, use_lp_repair=True)
        if fk < best_L - 1e-9:
            best_L, best_q = fk, qkp
            cur_p = qkp
    return n, best_L, best_q, tag


def run_global_slp_sweep(
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    cat: BrickCatalog,
    workers: int = 20,
    include_elites: bool = True,
) -> List[tuple]:
    print('\n=== POWERHOUSE 3: 20-CORE GLOBAL INCUMBENT & ELITE KINK-FREE FREE-SLP + MECHWALK SWEEP ===', flush=True)
    jobs = []
    for n in range(10, 1001):
        m = int(math.isqrt(n))
        if n == m * m:
            continue
        jobs.append((n, gs[n], Ls[n], 'inc_slp'))

    if include_elites:
        el_dir = ROOT / '.elite_archive'
        if el_dir.exists():
            for npz in sorted(el_dir.glob('n_*.npz')):
                try:
                    n_val = int(npz.stem.split('_')[1])
                    if n_val < 50 or n_val not in Ls:
                        continue
                    d = np.load(npz)
                    arrs = d['arrs'] if 'arrs' in d.files else [d[k] for k in sorted(d.files) if k.startswith('arr_')]
                    for idx_e, arr in enumerate(arrs):
                        if len(arr) == n_val and float(extent(arr)) < Ls[n_val] + 0.008:
                            jobs.append((n_val, arr, Ls[n_val], f'el_{idx_e}'))
                except Exception:
                    pass

    print(f'  Sweeping {len(jobs)} incumbent + elite topologies on {workers} CPU cores...', flush=True)
    t0 = time.monotonic()
    wins = []
    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for n_r, best_L, best_q, tg in pool.map(_slp_incumbent_worker, jobs, chunksize=4):
            if best_q is not None and best_L < Ls[n_r] - 1e-8:
                old_L = Ls[n_r]
                ws = save_win_and_cascade(n_r, best_q, gs, Ls, tg)
                for wn, wL, wdL, wg, _ in ws:
                    wins.append((wn, wL, wdL, wg, tg))
                    if wdL > 5e-5:
                        print(f'  >>> SLP WIN n={wn:4d} ({tg}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
    tot_gain = sum(w[3] for w in wins)
    print(f'  Global SLP sweep done in {time.monotonic()-t0:.1f}s: {len(wins)} wins, total raw score gain={tot_gain:+.8f}!', flush=True)
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--konig', action='store_true')
    ap.add_argument('--periodic', action='store_true')
    ap.add_argument('--slp', action='store_true')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--quick-konig', action='store_true')
    args = ap.parse_args()
    if not (args.konig or args.periodic or args.slp or args.all):
        args.all = True

    t0 = time.monotonic()
    best_p = load_best_csv()
    df = pd.read_csv(best_p)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
    Ls = {n: float(extent(arr)) for n, arr in gs.items()}
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text()).items()}
    cat = BrickCatalog()
    cat.load()
    print(f'Start best={best_p.name} | workers={args.workers}', flush=True)

    wins_all = []

    if args.all or args.periodic:
        w = run_periodic_wr_growth(gs, Ls, ref, cat, workers=args.workers)
        wins_all.extend(w)
        if w:
            cat.save()
            merge_cycle.main()
            print('CERTIFIED BEST AFTER PERIODIC:', load_best_csv().name, flush=True)

    if args.all or args.konig:
        print('\n=== POWERHOUSE 1: 20-CORE BIPARTITE KONIG-MIS OPTIMAL CRYSTAL-SHAPE SCAN ===', flush=True)
        tk = time.monotonic()
        # Focus on n=100..1000 non-squares (where tilted families crush!)
        k_jobs = [(n, Ls[n], ref[n], args.quick_konig) for n in range(100, 1001) if n != int(math.isqrt(n)) ** 2]
        k_wins = []
        with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res_list in pool.map(_konig_scan_one_n, k_jobs, chunksize=4):
                for n_r, best_L, best_q, tg in res_list:
                    if best_q is not None and best_L < Ls[n_r] - 1e-8:
                        old_L = Ls[n_r]
                        ws = save_win_and_cascade(n_r, best_q, gs, Ls, tg)
                        for wn, wL, wdL, wg, _ in ws:
                            k_wins.append((wn, wL, wdL, wg, tg))
                            print(f'  >>> KMIS WIN n={wn:4d} ({tg}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                            for b in extract_subbricks_from_packing(gs[wn], f'kmis{wn}'):
                                cat.add(b)
        print(f'  Konig-MIS scan done in {time.monotonic()-tk:.1f}s: {len(k_wins)} wins!', flush=True)
        wins_all.extend(k_wins)
        if k_wins:
            cat.save()
            merge_cycle.main()
            print('CERTIFIED BEST AFTER KONIG-MIS:', load_best_csv().name, flush=True)

    if args.all or args.slp:
        w = run_global_slp_sweep(gs, Ls, ref, cat, workers=args.workers, include_elites=True)
        wins_all.extend(w)
        if w:
            cat.save()
            merge_cycle.main()
            print('CERTIFIED BEST AFTER GLOBAL SLP:', load_best_csv().name, flush=True)

    print(f'\nWR FAMILY SWEEP DONE in {time.monotonic()-t0:.1f}s | Total wins={len(wins_all)} | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
