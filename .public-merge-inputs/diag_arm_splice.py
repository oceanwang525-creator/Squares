"""Diagonal Half-Band L-Junction Crossover ((n-a) (+) (n+b) -> n) + Band-Targeted Delete-1 / Insert-1 GPU+CPU Engine.

Cracks convexity-dip and wrong-basin lagging groups (n=804, 499, 582, 853, 303, 341, 602, 636,
919, 643, 859, 981, 997, 703, 989, 585, 461, ...) by exploiting the exact L-band architecture
of neighboring packings:
  1. Canonicalized Diagonal Half-Band Splice ((n-a) (+) (n+b) along y - x = d with exact Dinic
     Konig MIS!): takes Left arm of (n-a) + Bottom arm of (n+b) (all 4 chiralities!), zero overlap
     in the giant TR AA sea & both arms, melting ONLY the BL diagonal junction on GPU!
  2. Band-Targeted Delete-1 from (n+1) (and Delete-2 from (n+2)): removes a tilted/junction square
     to create a vacancy inside the neighbor's winning L-band, then GPU-crushes the band shut!
  3. Cavity Insert-1 into (n-1): inserts 1 square into the largest band/junction/seam cavity of
     the tighter (n-1) L-band (e.g. n=803 at 28.7945 -> n=804!), then GPU-melts & polishes!
  4. Instant 16-Core PHR-ALM + Kink-Free Free-Angle SLP + MechWalk + L-Shell Cascade + Dual Certification!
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
from periodic_grow import _canon_tr, _konig_mis_merge
from family_bricks import (
    BrickCatalog, extract_subbricks_from_packing, half_extent, load_best_csv,
    rect_bbox, sat_max_overlap, sat_total_penalty,
)
from family_gpu import FamilyGPUEngine, _center_rect, _inflated_rect_f
from family_polish import save_win_and_cascade, super_polish_square
from brick_sniper import extract_extended_bricks
import merge_cycle


def _swap_xy(q: np.ndarray) -> np.ndarray:
    t = q[:, [1, 0, 2]].copy()
    t[:, 2] = -t[:, 2]
    return t


def _insert_one_cavity(q: np.ndarray, L: float, focus_mask: Optional[np.ndarray] = None,
                       k_top: int = 12) -> List[Tuple[np.ndarray, Tuple[float, float]]]:
    """Find top-k highest-clearance cavities in [0, L]^2 (preferring near tilted bands/junction)."""
    # Sample dense grid inside [0.55, L - 0.55]^2
    g_n = min(64, max(24, int(L * 2.2)))
    xs = np.linspace(0.55, L - 0.55, g_n)
    ys = np.linspace(0.55, L - 0.55, g_n)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    tree = cKDTree(q[:, :2])
    dists, nn_idx = tree.query(pts, k=1)

    # Filter out cavities deep inside pure TR AA corner unless nothing else exists
    ang = np.abs(((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
    near_tilt = ang[nn_idx] > 0.03
    if focus_mask is not None and np.any(focus_mask):
        near_focus = focus_mask[nn_idx]
        score = dists + 0.12 * near_focus.astype(float) + 0.08 * near_tilt.astype(float)
    else:
        score = dists + 0.10 * near_tilt.astype(float)

    ord_i = np.argsort(-score)
    picked_xy = []
    out = []
    for idx in ord_i:
        x, y = float(pts[idx, 0]), float(pts[idx, 1])
        # Spatially separate candidate cavities by at least 1.4 units
        if any(math.hypot(x - px, y - py) < 1.4 for px, py in picked_xy):
            continue
        picked_xy.append((x, y))
        # Pick best local angle among neighbor's angle, -neighbor's angle, 0, pi/4
        a_nn = float(q[nn_idx[idx], 2])
        best_th, best_p = a_nn, 1e18
        for th in (a_nn, -a_nn, 0.0, math.pi / 4.0):
            cand = np.vstack([q, [[x, y, th]]])
            pv = sat_total_penalty(cand)
            if pv < best_p:
                best_p = pv
                best_th = th
        out.append((np.vstack([q, [[x, y, best_th]]]), (x, y)))
        if len(out) >= k_top:
            break
    return out


def build_splice_and_neighbor_seeds(
    n: int,
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    max_seeds: int = 48,
) -> List[Tuple[float, np.ndarray, np.ndarray, float, str]]:
    """Build up to max_seeds diverse high-potential macro seeds for target n:
      - Stream A: Diagonal Half-Band Crossover (n-a) (+) (n+b) with exact Dinic Konig MIS
      - Stream B: Band/Junction Delete-1 from (n+1) (and Delete-2 from (n+2))
      - Stream C: Cavity Insert-1 into (n-1)
    Returns list of `(rank_score, arr (n,3), melt_mask (n,) uint8, dom_ang, tag)`.
    """
    L_inc = Ls[n]
    seeds: List[Tuple[float, np.ndarray, np.ndarray, float, str]] = []

    def _dom_ang(arr: np.ndarray) -> float:
        a = ((arr[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        t = np.abs(a[np.abs(a) > 0.03])
        return float(np.median(t)) if len(t) >= 4 else math.atan(0.5)

    # --- STREAM A: Canonicalized Diagonal Half-Band Crossover ((n-a) (+) (n+b) -> n) ---
    canon_cache: Dict[int, Tuple[np.ndarray, float]] = {}
    for dn in (-3, -2, -1, 1, 2, 3):
        m_n = n + dn
        if m_n in gs:
            canon_cache[m_n] = _canon_tr(gs[m_n])

    splice_cands = []
    for a in (1, 2, 3):
        for b in (1, 2, 3):
            if a + b > 4:
                continue
            n_lo, n_hi = n - a, n + b
            if n_lo not in canon_cache or n_hi not in canon_cache:
                continue
            q_lo, L_lo = canon_cache[n_lo]
            q_hi, L_hi = canon_cache[n_hi]
            L_mid = 0.5 * (L_lo + L_hi)
            if L_mid > L_inc + 0.025:
                continue
            # Scale both gently to L_mid (tiny < 0.05% adjustment for clean TR AA alignment!)
            s_lo = q_lo.copy(); s_lo[:, :2] *= (L_mid / L_lo)
            s_hi = q_hi.copy(); s_hi[:, :2] *= (L_mid / L_hi)

            # Test both normal and transposed orientations of s_hi (preserving TR AA sea!)
            for hi_name, hi_arr in (('N', s_hi), ('T', _swap_xy(s_hi))):
                for lo_name, lo_arr in (('N', s_lo), ('T', _swap_xy(s_lo))):
                    if lo_name == 'T' and hi_name == 'T':
                        continue
                    for d_off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                        # Upper-left of lo_arr (y - x >= d_off) + Lower-right of hi_arr (y - x < d_off)
                        ul = lo_arr[(lo_arr[:, 1] - lo_arr[:, 0]) >= d_off - 0.35]
                        lr = hi_arr[(hi_arr[:, 1] - hi_arr[:, 0]) < d_off + 0.35]
                        mis = _konig_mis_merge(ul, lr, tol=0.032)
                        diff = len(mis) - n
                        if diff < -1 or diff > 2:
                            continue
                        if diff > 0:
                            # Delete `diff` squares closest to the BL diagonal splice seam
                            seam_d = np.abs((mis[:, 1] - mis[:, 0]) - d_off) + 0.15 * (mis[:, 0] + mis[:, 1])
                            drop = np.argsort(seam_d)[:diff]
                            keep = np.ones(len(mis), dtype=bool)
                            keep[drop] = False
                            arr = mis[keep]
                        elif diff == -1:
                            # Insert 1 square in the best cavity near the diagonal seam
                            seam_m = np.abs((mis[:, 1] - mis[:, 0]) - d_off) < 3.5
                            ins_list = _insert_one_cavity(mis, L_mid, focus_mask=seam_m, k_top=1)
                            if not ins_list:
                                continue
                            arr = ins_list[0][0]
                        else:
                            arr = mis
                        if len(arr) != n:
                            continue
                        p0 = sat_total_penalty(arr)
                        if p0 > 0.85:
                            continue
                        # Seam melt mask: diagonal strip |y - x - d_off| < 3.8 + BL junction!
                        seam_mask = ((np.abs((arr[:, 1] - arr[:, 0]) - d_off) < 3.8)
                                     | ((arr[:, 0] < 0.45 * L_mid) & (arr[:, 1] < 0.45 * L_mid))).astype(np.uint8)
                        sc = p0 + 12.0 * (L_mid - L_inc) + 0.08 * abs(diff)
                        splice_cands.append((sc, arr, seam_mask, _dom_ang(arr), f'DSPL_{n_lo}{lo_name}+{n_hi}{hi_name}_d{d_off:+.0f}'))

    splice_cands.sort(key=lambda x: x[0])
    # Take up to 16 best diverse diagonal-splice seeds!
    seen_s = set()
    for item in splice_cands:
        key = (item[4][:16], round(item[0], 3))
        if key in seen_s:
            continue
        seen_s.add(key)
        seeds.append(item)
        if len(seeds) >= 16:
            break

    # --- STREAM B: Band/Junction-Targeted Delete-1 from (n+1) (ZERO INITIAL OVERLAP!) ---
    if (n + 1) in canon_cache:
        q_p1, L_p1 = canon_cache[n + 1]
        ang1 = np.abs(((q_p1[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
        tilt_idx = np.flatnonzero(ang1 > 0.03)
        # Prioritize tilted squares spread across Left band, Bottom band, BL junction, and seam!
        if len(tilt_idx) > 0:
            # Sort by position along the L-band perimeter (y - x) and sample 16 evenly spaced!
            coord = q_p1[tilt_idx, 1] - q_p1[tilt_idx, 0]
            ord_t = tilt_idx[np.argsort(coord)]
            n_pick = min(16, len(ord_t))
            picks = [int(ord_t[int(round(i * (len(ord_t) - 1) / max(1, n_pick - 1)))]) for i in range(n_pick)]
            for idx_d in sorted(set(picks)):
                dx, dy = float(q_p1[idx_d, 0]), float(q_p1[idx_d, 1])
                arr = np.delete(q_p1, idx_d, axis=0)
                # Melt mask: band around the deleted square + entire arm containing it!
                dist = np.hypot(arr[:, 0] - dx, arr[:, 1] - dy)
                same_arm = (arr[:, 0] < 0.48 * L_p1) if (dy >= dx) else (arr[:, 1] < 0.48 * L_p1)
                msk = ((dist < 5.5) | same_arm).astype(np.uint8)
                seeds.append((0.05 + 5.0 * (L_p1 - L_inc), arr, msk, _dom_ang(arr), f'DEL1_n{n+1}_i{idx_d}'))

    # --- STREAM C: Cavity Insert-1 into (n-1) (e.g. n=803 at 28.7945 -> n=804!) ---
    if (n - 1) in canon_cache:
        q_m1, L_m1 = canon_cache[n - 1]
        # Focus on BL junction and tilted arms (away from TR pure AA sea)
        focus = (q_m1[:, 0] < 0.55 * L_m1) | (q_m1[:, 1] < 0.55 * L_m1)
        ins_cands = _insert_one_cavity(q_m1, L_m1, focus_mask=focus, k_top=14)
        for k_i, (arr, (ix, iy)) in enumerate(ins_cands):
            p0 = sat_total_penalty(arr)
            dist = np.hypot(arr[:, 0] - ix, arr[:, 1] - iy)
            same_arm = (arr[:, 0] < 0.48 * L_m1) if (iy >= ix) else (arr[:, 1] < 0.48 * L_m1)
            msk = ((dist < 5.5) | same_arm).astype(np.uint8)
            seeds.append((0.10 + p0 + 8.0 * (L_m1 - L_inc), arr, msk, _dom_ang(arr), f'INS1_n{n-1}_c{k_i}'))

    # --- STREAM D: Delete-2 from (n+2) if (n+2) is surprisingly tight! ---
    if (n + 2) in canon_cache and Ls[n + 2] < L_inc + 0.032:
        q_p2, L_p2 = canon_cache[n + 2]
        ang2 = np.abs(((q_p2[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
        t2 = np.flatnonzero(ang2 > 0.03)
        if len(t2) >= 6:
            # Pick 1 from Left arm (y > x) and 1 from Bottom arm (x > y)
            l_arm = t2[q_p2[t2, 1] > q_p2[t2, 0]]
            b_arm = t2[q_p2[t2, 1] <= q_p2[t2, 0]]
            if len(l_arm) and len(b_arm):
                for r_i in range(4):
                    i1 = int(l_arm[int(r_i * len(l_arm) / 4)])
                    i2 = int(b_arm[int(r_i * len(b_arm) / 4)])
                    arr = np.delete(q_p2, [i1, i2], axis=0)
                    msk = ((q_p2[np.arange(len(q_p2)) != i1][:len(arr), 0] < 0.55 * L_p2)
                           | (arr[:, 1] < 0.55 * L_p2)).astype(np.uint8)
                    seeds.append((0.15, arr, msk, _dom_ang(arr), f'DEL2_n{n+2}_r{r_i}'))

    return seeds[:max_seeds]


def _polish_sq_worker(job):
    n, arr, L_inc, tag, gap = job
    q = arr.copy()
    if abs(gap) > 1e-6 or sat_max_overlap(q) > 1e-6:
        qh = _alm_prepolish(q, L_inc, outer_iters=14, inner_iters=200)
        if qh is not None:
            q = qh
    best_L, best_q = super_polish_square(q, L_inc, trust0=0.016, do_mechwalk=True)
    cur_L = best_L if best_q is not None else float(extent(q))
    return n, best_L, best_q, cur_L, tag


def attack_one_n(
    n: int,
    eng: FamilyGPUEngine,
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    pool: futures.ProcessPoolExecutor,
    B: int = 128,
) -> list:
    L_inc = Ls[n]
    ref_L = ref[n]
    ts = time.monotonic()
    seeds = build_splice_and_neighbor_seeds(n, gs, Ls, max_seeds=48)
    if not seeds:
        return []

    n_sd = len(seeds)
    pos_list = []
    masks = np.zeros((B, n), dtype=np.uint8)
    dom_a = np.zeros(B, dtype=np.float32)
    wx0 = np.zeros(B, dtype=np.float32)
    wx1 = np.zeros(B, dtype=np.float32)
    t0_s1 = np.zeros(B, dtype=np.float32)
    t0_s2 = np.zeros(B, dtype=np.float32)
    s_tags = []

    for b in range(B):
        si = b % n_sd
        _, arr_s, msk_s, da_s, tg_s = seeds[si]
        q0, W0, H0 = _center_rect(arr_s)
        pos_list.append(q0)
        masks[b] = msk_s
        dom_a[b] = float(da_s)
        # Breathing-room start box tailored to seed type!
        L0_s = max(W0, H0)
        if tg_s.startswith('DEL'):
            wx0[b] = float(max(L0_s, L_inc) + 0.008 + 0.040 * ((b // n_sd) % 4) / 3.0)
        elif tg_s.startswith('INS'):
            wx0[b] = float(L_inc + 0.035 + 0.180 * ((b // n_sd) % 4) / 3.0)
        else:
            wx0[b] = float(L_inc + 0.025 + 0.140 * ((b // n_sd) % 4) / 3.0)
        # Target sweeps from L_inc - 0.002 down to min(ref_L - 0.004, L_inc - 0.018)!
        tgt_lo = min(ref_L - 0.004, L_inc - 0.018)
        tf = ((b % 8) / 7.0)
        wx1[b] = float((L_inc - 0.002) * (1.0 - tf) + tgt_lo * tf)
        # Stage 1: hotter for INS/DSPL seam melt, gentler for DEL vacancy collapse!
        if tg_s.startswith('DEL'):
            t0_s1[b] = float(10.0 ** (-3.8 + 1.4 * ((b % 4) / 3.0)))
        else:
            t0_s1[b] = float(10.0 ** (-3.2 + 1.8 * ((b % 4) / 3.0)))
        t0_s2[b] = float(10.0 ** (-3.9 + 1.4 * ((b % 4) / 3.0)))
        s_tags.append(tg_s)

    t1_a = np.full(B, 1e-9, dtype=np.float32)
    nw = np.zeros(B, dtype=np.float32)
    nm = np.zeros(B, dtype=np.int32)

    # Stage 1: Strict Masked Seam/Arm Melt (550k steps — heals junction / collapses vacancy while protecting TR AA & far arm!)
    p_m, _ = eng.run_sa_rect(
        pos_list, wx0, wx0, 0.4 * wx0 + 0.6 * wx1, 0.4 * wx0 + 0.6 * wx1,
        t0_s1, t1_a, dom_a, nw, nm, masks, np.ones(B, dtype=np.float32), 550_000,
    )
    # Stage 2: Full-Box Epitaxial Release (950k steps — entire dual-band equilibrates into tightest global crystal!)
    sprob = np.array([0.70 if (b % 2 == 0) else 0.35 for b in range(B)], dtype=np.float32)
    p_sa, e_sa = eng.run_sa_rect(
        [p_m[b] for b in range(B)],
        0.4 * wx0 + 0.6 * wx1, 0.4 * wx0 + 0.6 * wx1,
        wx1, wx1, t0_s2, t1_a, dom_a, nw, nm, masks, sprob, 950_000,
    )

    # Stage 3: Top-24 Verlet-FP32 Anisotropic-Shear Crush (9 rounds!)
    K = min(24, B)
    top_k = np.argsort(e_sa)[:K]
    p_cr = p_sa[top_k]
    le = np.array([min(L_inc - 0.002, float(wx1[k])) for k in top_k], dtype=np.float32)
    for rd in range(9):
        sh = eng.rng.uniform(-0.024, 0.024, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
        cr = eng.rng.uniform(0.004, 0.022, K).astype(np.float32)
        p_cr, _ = eng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 300, 180, 900)

    # Stage 3b: Unbiased FP32 overlap-heal at L_inc (prevents Stage-4 varL jamming!)
    l_heal = np.full(K, float(L_inc), dtype=np.float32)
    p_cr, _ = eng.run_f32_rect_crush(p_cr, l_heal, l_heal, l_heal, l_heal, 0, 0, 1200)

    # Stage 4a: Exact FP64 varL (3600 steps)
    L_in = np.array([min(L_inc + 0.14, max(L_inc, _inflated_rect_f(p_cr[k], 0, 0)[0])) for k in range(K)])
    p64, _, _ = eng.run_f64_rect_varF(p_cr, np.zeros(K), np.zeros(K), L_in, steps=3600, gamma_start=0.0012, gamma_end=1e-7)

    sc_g = []
    for k in range(K):
        li, gp, _ = _inflated_rect_f(p64[k], 0, 0)
        _, W_raw, H_raw = rect_bbox(p64[k])
        l_raw = max(W_raw, H_raw)
        sc_g.append((min(li, l_raw + 5.0 * abs(min(0.0, gp))), li, l_raw, gp, k))
    sc_g.sort(key=lambda x: x[0])

    # Stage 4b: Laser 8000-step FP64 varL starting from FEASIBLE L_inf!
    top6 = [x[4] for x in sc_g[:6]]
    p_t6 = p64[top6]
    L_t6 = np.array([min(L_inc + 0.12, sc_g[i][1]) for i in range(len(top6))], dtype=np.float64)
    p_deep, _, _ = eng.run_f64_rect_varF(p_t6, np.zeros(len(top6)), np.zeros(len(top6)), L_t6, steps=8000, gamma_start=1.0e-4, gamma_end=2.0e-7)

    deep_sc = []
    for i, ki in enumerate(top6):
        li, gp, _ = _inflated_rect_f(p_deep[i], 0, 0)
        _, W_raw, H_raw = rect_bbox(p_deep[i])
        l_raw = max(W_raw, H_raw)
        deep_sc.append((min(li, l_raw + 5.0 * abs(min(0.0, gp))), li, l_raw, gp, p_deep[i], s_tags[int(top_k[ki])]))
    deep_sc.sort(key=lambda x: x[0])
    _, best_Li, best_Lr, best_gp, _, best_tg = deep_sc[0]
    dt = time.monotonic() - ts

    futs = []
    for _, li, l_raw, gp, arr_d, tg_d in deep_sc[:3]:
        if li < L_inc + 0.015 or (l_raw < L_inc + 0.008 and gp > -0.0025):
            futs.append(pool.submit(_polish_sq_worker, (n, arr_d, L_inc, tg_d, gp)))
    print(f'  SPLICE n={n:4d} (inc={L_inc:.5f} ref={ref_L:.5f} | {n_sd:2d} seeds) | GPU {dt:.1f}s -> L_inf={best_Li:.6f} L_raw={best_Lr:.6f} gap={best_gp:.1e} -> LP:{len(futs)} | {best_tg}', flush=True)
    return futs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top-k', type=int, default=60)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--B', type=int, default=128)
    ap.add_argument('--targets', type=str, default='')
    args = ap.parse_args()

    t0 = time.monotonic()
    best_p = load_best_csv()
    df = pd.read_csv(best_p)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
    Ls = {n: float(extent(arr)) for n, arr in gs.items()}
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text()).items()}
    cat = BrickCatalog()
    cat.load()
    eng = FamilyGPUEngine()

    if args.targets:
        target_ns = [int(x.strip()) for x in args.targets.split(',') if x.strip()]
    else:
        # Rank ALL non-square groups: strictly prioritize lagging groups (Ls > ref) first,
        # then genuine interior convexity dips (excluding S=1 jumps right after m^2)!
        ranked = []
        for n in range(100, 1000):
            m = int(math.isqrt(n))
            S = n - m * m
            if S <= 0:
                continue
            gap_ref = max(0.0, Ls[n] - ref[n])
            dip = 0.0
            if S >= 2 and (n - 1) in Ls and (n + 1) in Ls and int(math.isqrt(n + 1)) == m:
                dip = max(0.0, Ls[n] - 0.5 * (Ls[n - 1] + Ls[n + 1]))
            score = (gap_ref + 0.35 * dip) / math.sqrt(n)
            if score > 2e-5:
                ranked.append((gap_ref > 0.0004, score, n))
        ranked.sort(reverse=True)
        target_ns = [n for _, _, n in ranked[:args.top_k]]

    print(f'Start best={best_p.name} | targets={len(target_ns)} | B={args.B} | workers={args.workers}', flush=True)
    wins_all = []
    unmerged = 0
    with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        inflight = []

        def drain(wait_all: bool = False):
            nonlocal inflight, unmerged
            keep = []
            for fut in inflight:
                if wait_all or fut.done():
                    try:
                        n_r, best_L, best_q, cur_L, tg_r = fut.result()
                    except Exception as exc:
                        print(f'  [polish err] {exc}', flush=True)
                        continue
                    if best_q is not None and best_L < Ls[n_r] - 1e-8:
                        old_L = Ls[n_r]
                        ws = save_win_and_cascade(n_r, best_q, gs, Ls, tg_r)
                        for wn, wL, wdL, wg, _ in ws:
                            wins_all.append((wn, wL, wdL, wg, tg_r))
                            unmerged += 1
                            print(f'  >>> SPLICE WIN n={wn:4d} ({tg_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                            for b in extract_subbricks_from_packing(gs[wn], f'swin{wn}') + extract_extended_bricks(gs[wn], f'eswin{wn}'):
                                cat.add(b)
                    elif cur_L < Ls[n_r] + 0.003:
                        print(f'    near-miss n={n_r:4d} ({tg_r}) cur_L={cur_L:.6f} (dL={Ls[n_r]-cur_L:+.6f})', flush=True)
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
            futs = attack_one_n(n, eng, gs, Ls, ref, pool, B=args.B)
            inflight.extend(futs)

        drain(wait_all=True)

    if unmerged > 0 or wins_all:
        cat.save()
        print(f'\n=== FINAL DUAL-CERTIFICATION ({len(wins_all)} SPLICE WINS) ===', flush=True)
        merge_cycle.main()
        print('NEW CERTIFIED BEST:', load_best_csv().name, flush=True)
    print(f'\nDIAG-ARM SPLICE DONE in {time.monotonic()-t0:.1f}s | wins={len(wins_all)} | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
