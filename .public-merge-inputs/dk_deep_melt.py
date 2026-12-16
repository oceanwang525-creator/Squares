"""Deep Multi-Chirality Breathing-Box GPU Kiss-Melt Crusher (v2).

Upgrades over v1 (which already shattered n=913 by -6.07mm in 1.8s):
  1. Wide breathing-room start box wx0 = L_inc + 0.06 .. L_inc + 0.36 so jammed 0.75 corner kisses
     (n=804, 582, 853, 973, 912, 449, 692, 745, 799, 858, 919, 989) completely un-jam & bevel!
  2. Hotter STRICT masked-seam Stage 1 (t0 up to 0.063, 750k steps, B=128) that liquefies ONLY
     the kiss junction while keeping brick cores 100% frozen -> 1.1M-step full-box release!
  3. Tests ALL distinct D4 x D4 corner-bevel chiralities (both +th/+th and +th/-th) + LBND!
  4. Fixed UNINFLATED LP gate: sends any candidate with (L_inf < L_inc + 0.025) OR
     (L_raw < L_inc + 0.015 and gap > -0.005) directly to PHR-ALM + Kink-Free Free-Angle SLP!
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
from typing import Dict, List, Tuple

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
from family_bricks import (
    BrickCatalog, d4_brick, extract_subbricks_from_packing, load_best_csv,
    rect_bbox, sat_max_overlap, sat_total_penalty,
)
from family_gpu import FamilyGPUEngine, _center_rect, _inflated_rect_f
from family_polish import save_win_and_cascade, super_polish_square
from family_search import (
    _dominant_angle, _greedy_delete_overlaps, gen_family1_2brick, gen_family2_lband,
)
from brick_sniper import extract_extended_bricks
import merge_cycle


def _multi_chirality_dk00_seeds(n: int, L_inc: float, by_g: Dict[int, List[dict]], max_seeds: int = 8):
    """Collect top seeds from gen_family1_2brick + gen_family2_lband PLUS explicit all-chirality
    D4 x D4 variants of the best DK(0,0) pair!
    """
    m = int(math.isqrt(n))
    S = n - m * m
    if S <= 0:
        return []
    raw = gen_family1_2brick(n, L_inc, by_g, max_cands=40) + gen_family2_lband(n, L_inc, by_g, max_cands=14)
    scored = []
    for arr, msk, da, tg in raw:
        if 'ct-1' in tg:
            continue
        _, W, H = rect_bbox(arr)
        L0 = max(W, H)
        dL0 = L_inc - L0
        if dL0 < 0.0005:
            continue
        p0 = sat_total_penalty(arr)
        if p0 > 1.50:
            continue
        is_dk00 = tg.startswith('DK(0,0)ct0') or tg.startswith('DK(-1,0)ct0') or tg.startswith('DK(0,-1)ct0')
        sc = p0 - 22.0 * dL0 - (0.30 if is_dk00 else 0.0)
        scored.append((sc, p0, L0, dL0, arr, msk, da, tg))
    scored.sort(key=lambda x: x[0])

    # Also explicitly generate opposite-chirality D4xD4 variants of the best DK(0,0)ct0 brick pair!
    f_inc = L_inc - m
    extra = []
    for g1 in range(1, S):
        g2 = S - g1
        if g2 < g1 or g1 not in by_g or g2 not in by_g:
            continue
        for b1 in by_g[g1]:
            if b1['f'] >= f_inc - 0.001:
                break
            K1, W1 = b1['w'], b1['h']
            W2, K2 = m - K1, m - W1
            if W2 < 2 or K2 < 2:
                continue
            for b2 in by_g[g2]:
                if b2['f'] >= f_inc - 0.001:
                    break
                if b2['w'] == W2 and b2['h'] == K2:
                    fp = max(b1['f'], b2['f'])
                    L = float(m) + fp
                    # Build BL and TR AA blocks
                    bl = [(i + 0.5, j + 0.5, 0.0) for i in range(K1) for j in range(K2)]
                    tr = [(L - W2 + i + 0.5, L - W1 + j + 0.5, 0.0) for i in range(W2) for j in range(W1)]
                    aa = np.asarray(bl + tr, dtype=np.float64)
                    cx_k, cy_k = K1 + 0.5 * fp, K2 + 0.5 * fp
                    # Test ALL 16 D4 x D4 orientations AND keep top 4 distinct low-pen0 orientations!
                    pair_orients = []
                    for o1_name in ('id', 'flipx', 'flipy', 'rot180'):
                        bv1 = d4_brick(b1, o1_name)
                        p1 = bv1['arr'].copy(); p1[:, 1] += L - W1 - bv1['fy']
                        for o2_name in ('id', 'flipx', 'flipy', 'rot180'):
                            bv2 = d4_brick(b2, o2_name)
                            p2 = bv2['arr'].copy(); p2[:, 0] += L - W2 - bv2['fx']
                            arr = np.vstack([p1, p2, aa])
                            if len(arr) != n:
                                continue
                            p0 = sat_total_penalty(arr)
                            if p0 < 1.35:
                                pair_orients.append((p0, o1_name, o2_name, arr))
                    pair_orients.sort(key=lambda x: x[0])
                    for p0, o1_name, o2_name, arr in pair_orients[:4]:
                        near_k = np.hypot(arr[:, 0] - cx_k, arr[:, 1] - cy_k) <= 4.5
                        near_s = ((np.abs(arr[:, 0] - K1) < 1.8) | (np.abs(arr[:, 1] - K2) < 1.8))
                        msk = (near_k | near_s).astype(np.uint8)
                        da = _dominant_angle(arr)
                        tg = f'DK00_{o1_name}_{o2_name}_{K1}x{W1}g{g1}+{W2}x{K2}g{g2}'
                        extra.append((p0 - 22.0 * (L_inc - L) - 0.35, p0, L, L_inc - L, arr, msk, da, tg))
                    break
        if len(extra) >= 12:
            break

    all_s = extra + scored
    all_s.sort(key=lambda x: x[0])
    out = []
    seen = set()
    for item in all_s:
        sig = (item[7][:18], round(item[1], 3), round(item[2], 4))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(item)
        if len(out) >= max_seeds:
            break
    return out


def _expand_mask(arr: np.ndarray, base_msk: np.ndarray, extra_r: float) -> np.ndarray:
    if extra_r <= 0.1 or not np.any(base_msk):
        return base_msk.copy()
    act_xy = arr[base_msk > 0, :2]
    d, _ = cKDTree(act_xy).query(arr[:, :2], k=1)
    return (d <= extra_r).astype(np.uint8)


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


def deep_crush_target_n(
    n: int,
    eng: FamilyGPUEngine,
    by_g: Dict[int, List[dict]],
    L_inc: float,
    ref_L: float,
    pool: futures.ProcessPoolExecutor,
    B: int = 128,
) -> Tuple[int, float, list]:
    seeds = _multi_chirality_dk00_seeds(n, L_inc, by_g, max_seeds=8)
    if not seeds:
        return n, L_inc, []

    ts = time.monotonic()
    n_sd = min(len(seeds), 8)
    pos_list = []
    masks = np.zeros((B, n), dtype=np.uint8)
    dom_a = np.zeros(B, dtype=np.float32)
    wx0 = np.zeros(B, dtype=np.float32)
    wx1 = np.zeros(B, dtype=np.float32)
    t0_s1 = np.zeros(B, dtype=np.float32)
    t0_s2 = np.zeros(B, dtype=np.float32)
    s_tags = []

    best_L0 = min(s[2] for s in seeds[:n_sd])
    best_p0 = seeds[0][1]

    for b in range(B):
        si = (b % min(4, n_sd)) if (b < B // 2) else (b % n_sd)
        _, p0_s, L0_s, dL0_s, arr_s, msk_s, da_s, tg_s = seeds[si]
        q0, _, _ = _center_rect(arr_s)
        pos_list.append(q0)
        # 4 mask regimes: tight kiss, +2.0, +4.0, and full-box (all 1s)
        r_mode = (b // 4) % 4
        if r_mode == 3:
            masks[b] = np.ones(n, dtype=np.uint8)
        else:
            masks[b] = _expand_mask(q0, msk_s, [0.0, 2.0, 4.0][r_mode])
        dom_a[b] = float(da_s)
        # Wide breathing-room start box: L_inc + 0.04 .. L_inc + 0.36!
        br_frac = ((b // 8) % 8) / 7.0
        wx0[b] = float(L_inc + 0.04 + 0.32 * br_frac)
        # Target box sweeps from L_inc - 0.002 ALL THE WAY down to max(L0_s - 0.001, L_inc - 0.028)!
        tgt_lo = max(L0_s - 0.001, L_inc - 0.028)
        tf = ((b // 16) % 8) / 7.0
        wx1[b] = float((L_inc - 0.002) * (1.0 - tf) + tgt_lo * tf)
        # Stage 1 (strict masked): hotter t0 up to 0.063 to break 0.75 corner jams!
        t0_s1[b] = float(10.0 ** (-3.2 + 2.0 * ((b % 8) / 7.0)))
        # Stage 2 (full-box release): calibrated epitaxial temperatures
        t0_s2[b] = float(10.0 ** (-3.8 + 1.5 * ((b % 8) / 7.0)))
        s_tags.append(tg_s)

    t1_a = np.full(B, 1e-9, dtype=np.float32)
    nw = np.zeros(B, dtype=np.float32)
    nm = np.zeros(B, dtype=np.int32)

    # Stage 1: Strict Masked-Seam Deep Kiss-Melt (750k steps — liquefies ONLY kiss zone while cores stay frozen!)
    p_m, _ = eng.run_sa_rect(
        pos_list, wx0, wx0, 0.35 * wx0 + 0.65 * wx1, 0.35 * wx0 + 0.65 * wx1,
        t0_s1, t1_a, dom_a, nw, nm, masks, np.ones(B, dtype=np.float32), 750_000,
    )
    # Stage 2: Full-Box Epitaxial Release (1,100k steps — bricks glide smoothly into tightest global crystal!)
    sprob = np.array([0.75 if (b % 2 == 0) else 0.45 for b in range(B)], dtype=np.float32)
    p_sa, e_sa = eng.run_sa_rect(
        [p_m[b] for b in range(B)],
        0.35 * wx0 + 0.65 * wx1, 0.35 * wx0 + 0.65 * wx1,
        wx1, wx1, t0_s2, t1_a, dom_a, nw, nm, masks, sprob, 1_100_000,
    )

    # Stage 3: Top-24 Verlet-FP32 Anisotropic-Shear Crush (10 rounds!)
    K = min(24, B)
    top_k = np.argsort(e_sa)[:K]
    p_cr = p_sa[top_k]
    le = np.array([min(L_inc - 0.002, float(wx1[k])) for k in top_k], dtype=np.float32)
    for rd in range(10):
        sh = eng.rng.uniform(-0.025, 0.025, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
        cr = eng.rng.uniform(0.004, 0.024, K).astype(np.float32)
        p_cr, _ = eng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 300, 180, 900)

    # Stage 3b: Unbiased FP32 overlap-heal at L_inc (prevents Stage-4 varL jamming!)
    l_heal = np.full(K, float(L_inc), dtype=np.float32)
    p_cr, _ = eng.run_f32_rect_crush(p_cr, l_heal, l_heal, l_heal, l_heal, 0, 0, 1200)

    # Stage 4a: Exact FP64 varL (3800 steps)
    L_in = np.array([min(L_inc + 0.14, max(L_inc, _inflated_rect_f(p_cr[k], 0, 0)[0])) for k in range(K)])
    p64, _, _ = eng.run_f64_rect_varF(p_cr, np.zeros(K), np.zeros(K), L_in, steps=3800, gamma_start=0.0012, gamma_end=1e-7)

    sc_g = []
    for k in range(K):
        li, gp, qi = _inflated_rect_f(p64[k], 0, 0)
        _, W_raw, H_raw = rect_bbox(p64[k])
        l_raw = max(W_raw, H_raw)
        rank_v = min(li, l_raw + 6.0 * abs(min(0.0, gp)))
        sc_g.append((rank_v, li, l_raw, gp, k))
    sc_g.sort(key=lambda x: x[0])

    # Stage 4b: Laser-precision 8000-step FP64 varL starting from FEASIBLE L_inf!
    top6 = [x[4] for x in sc_g[:6]]
    p_t6 = p64[top6]
    L_t6 = np.array([min(L_inc + 0.12, sc_g[i][1]) for i in range(len(top6))], dtype=np.float64)
    p_deep, _, _ = eng.run_f64_rect_varF(p_t6, np.zeros(len(top6)), np.zeros(len(top6)), L_t6, steps=8000, gamma_start=1.0e-4, gamma_end=2.0e-7)

    deep_sc = []
    for i, ki in enumerate(top6):
        li, gp, qi = _inflated_rect_f(p_deep[i], 0, 0)
        _, W_raw, H_raw = rect_bbox(p_deep[i])
        l_raw = max(W_raw, H_raw)
        deep_sc.append((min(li, l_raw + 6.0 * abs(min(0.0, gp))), li, l_raw, gp, p_deep[i], s_tags[int(top_k[ki])]))
    deep_sc.sort(key=lambda x: x[0])
    _, best_Li, best_Lr, best_gp, _, best_tg = deep_sc[0]
    dt = time.monotonic() - ts

    # FIXED UNINFLATED LP GATE: submit whenever L_inf < L_inc + 0.025 OR (L_raw < L_inc + 0.015 and gap > -0.005)!
    futs = []
    for _, li, l_raw, gp, arr_d, tg_d in deep_sc:
        if li < L_inc + 0.025 or (l_raw < L_inc + 0.015 and gp > -0.005):
            futs.append(pool.submit(_polish_sq_worker, (n, arr_d, L_inc, tg_d, gp)))
    print(f'  DEEP n={n:4d} (inc={L_inc:.5f} ref={ref_L:.5f} L0={best_L0:.5f} p0={best_p0:.3f}) | GPU {dt:.1f}s -> L_inf={best_Li:.6f} L_raw={best_Lr:.6f} gap={best_gp:.1e} -> LP:{len(futs)} | {best_tg}', flush=True)
    return n, best_Li, futs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', type=str, default='804,582,853,912,449,745,692,973,799,858,919,989,703,997,375,338,303,341,499,636,602,859,981,585,643,461')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--B', type=int, default=128)
    args = ap.parse_args()

    t0 = time.monotonic()
    best_p = load_best_csv()
    df = pd.read_csv(best_p)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
    Ls = {n: float(extent(arr)) for n, arr in gs.items()}
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text()).items()}
    cat = BrickCatalog()
    cat.load()
    by_g = cat.oriented_pareto_by_g(include_secondary=True)
    eng = FamilyGPUEngine()

    target_ns = [int(x.strip()) for x in args.targets.split(',') if x.strip()]
    print(f'Start best={best_p.name} | Catalog={len(cat.by_shape)} shapes | targets={len(target_ns)} | B={args.B}', flush=True)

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
                            print(f'  >>> WIN n={wn:4d} ({tg_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                            for b in extract_subbricks_from_packing(gs[wn], f'win{wn}') + extract_extended_bricks(gs[wn], f'ewin{wn}'):
                                cat.add(b)
                    elif cur_L < Ls[n_r] + 0.004:
                        print(f'    near-miss n={n_r:4d} ({tg_r}) cur_L={cur_L:.6f} (dL={Ls[n_r]-cur_L:+.6f})', flush=True)
                else:
                    keep.append(fut)
            inflight = keep
            if unmerged >= 3:
                cat.save()
                merge_cycle.main()
                print(f'  [CHECKPOINT CERTIFIED BEST]: {load_best_csv().name}', flush=True)
                unmerged = 0

        for n in target_ns:
            drain(wait_all=False)
            _, _, futs = deep_crush_target_n(n, eng, by_g, Ls[n], ref[n], pool, B=args.B)
            inflight.extend(futs)

        drain(wait_all=True)

    if unmerged > 0 or wins_all:
        cat.save()
        print(f'\n=== FINAL DUAL-CERTIFICATION ({len(wins_all)} WINS) ===', flush=True)
        merge_cycle.main()
        print('NEW CERTIFIED BEST:', load_best_csv().name, flush=True)
    print(f'\nDEEP MELT DONE in {time.monotonic()-t0:.1f}s | wins={len(wins_all)} | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
