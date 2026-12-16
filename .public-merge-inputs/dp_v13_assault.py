"""Wave A (`v13` Breakthrough Assault): Unified Multi-Block Fault-Line DP + Forensic Top-15
Sniper + RTX 4070 Ti SUPER Masked-Seam Melt + Sparse Exact-Hessian IPM & Free-SLP!

Immediately cashes out:
  1. All strict K=0 / soft-seam K=0 / K=1 / K=2 / Overhang Multi-Brick Fault-Line DP hits
     across the Top-60 lagging groups (including #1 804, #2 499, #5 341, #6 582, #8 449,
     #9 853, #10 636, #12 585, #13 461, #14 919, #15 643, #16 859, #19 981, ...)!
  2. Agent 6's exact forensic catalog pairs (582: 9x15g3 x2 @ -13.5mm; 804: 8x20g10 x2 @ -13.9mm;
     449: 7x14g4 x2 @ -2.7mm; 853: 10x19g6 x2 @ +0.3mm; 585: 13x20 45-deg Gobel @ 24.69239)!
  3. Re-harvests every win (standard + extended + interior k^2+1 cores) & dual-certifies live!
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

from long_ipm import extent, _alm_prepolish
from family_bricks import (
    BrickCatalog, extract_subbricks_from_packing, load_best_csv,
    rect_bbox, sat_max_overlap, sat_total_penalty,
)
from family_gpu import FamilyGPUEngine, _center_rect, _inflated_rect_f
from family_polish import (
    free_slp_polish, mechwalk_kick, save_win_and_cascade, super_polish_square,
)
from sqp_ipm_polish import ipm_exact_hessian_polish
from fault_dp_engine import FaultDPEngine
from brick_sniper import extract_extended_bricks
import merge_cycle


def _build_gobel_585_seed() -> Tuple[np.ndarray, np.ndarray, float, str]:
    """Agent 6's exact algebraic 13x20 45-deg Gobel seed for n=585 (L = 15.5 + 13/sqrt(2) = 24.692388)!"""
    L = 15.5 + 13.0 / math.sqrt(2.0)
    pts = []
    # 4 corner staircases: BL(14)=105, TR(15)=120, TL(9)=45, BR(10)=55 -> 325 AA squares
    for i in range(14):
        for j in range(14 - i):
            pts.append((0.5 + i, 0.5 + j, 0.0))
    for i in range(15):
        for j in range(15 - i):
            pts.append((L - 0.5 - i, L - 0.5 - j, 0.0))
    for i in range(9):
        for j in range(9 - i):
            pts.append((0.5 + i, L - 0.5 - j, 0.0))
    for i in range(10):
        for j in range(10 - i):
            pts.append((L - 0.5 - i, 0.5 + j, 0.0))
    # 13x20 45-deg tilted rectangle (260 sq) centered along diagonal:
    # u = (x+y)/sqrt(2), v = (y-x)/sqrt(2)
    # BL staircase ends at x+y = 14 => u >= 14/sqrt(2); TR starts at x+y = 2L - 15
    # TL ends at y-x = L - 9 => v <= (L-9)/sqrt(2); BR starts at x-y = L - 10 => v >= -(L-10)/sqrt(2)
    s2 = math.sqrt(2.0)
    u0 = 14.0 / s2 + 0.5
    v0 = -(L - 10.0) / s2 + 0.5
    for iu in range(20):
        for iv in range(13):
            u = u0 + iu
            v = v0 + iv
            x = (u - v) / s2
            y = (u + v) / s2
            pts.append((x, y, math.pi / 4.0))
    arr = np.asarray(pts[:585], dtype=np.float64)
    msk = np.ones(len(arr), dtype=np.uint8)
    return arr, msk, math.pi / 4.0, 'GOBEL_13x20_585'


def _cpu_polish_worker(job):
    """Combined Sparse Exact-Hessian IPM + Kink-Free Free-SLP + MechWalk polisher."""
    n, arr, L_inc, tg, gp = job
    q = arr.copy()
    if gp < -1e-6 or sat_max_overlap(q) > 1e-6:
        qh = _alm_prepolish(q, L_inc, outer_iters=11, inner_iters=170)
        if qh is not None:
            q = qh

    # Fast Exact-Hessian IPM pass first (quadratic convergence, ~0.3s!)
    f_ipm, q_ipm = ipm_exact_hessian_polish(q, max_iters=26, do_buckling=True)
    best_L, best_q = (f_ipm, q_ipm) if f_ipm < L_inc - 5e-7 else (L_inc, None)
    cur_p = q_ipm if f_ipm < float(extent(q)) else q

    # Follow with super_polish_square (Free-SLP + MechWalk) if close or already winning!
    cur_L = float(extent(cur_p))
    if cur_L < L_inc + 0.008 or best_q is not None:
        bL, bq = super_polish_square(cur_p, min(L_inc, best_L), trust0=0.015, do_mechwalk=True)
        if bq is not None and bL < best_L - 1e-8:
            best_L, best_q = bL, bq
            # Final Exact-Hessian IPM squeeze to machine precision!
            f_fin, q_fin = ipm_exact_hessian_polish(best_q, max_iters=22, do_buckling=True)
            if f_fin < best_L - 1e-9:
                best_L, best_q = f_fin, q_fin
    return n, best_L, best_q, min(cur_L, f_ipm), tg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top-k', type=int, default=65)
    ap.add_argument('--targets', type=str, default='')
    ap.add_argument('--B', type=int, default=128)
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
    dp_eng = FaultDPEngine(cat, K_max=2)
    gpu_eng = FamilyGPUEngine()

    if args.targets:
        target_ns = [int(x.strip()) for x in args.targets.split(',') if x.strip()]
    else:
        ranked = sorted(
            [(max(0.0, Ls[n] - ref[n]) / math.sqrt(n), n) for n in range(100, 1001) if n != int(math.isqrt(n)) ** 2],
            reverse=True,
        )
        target_ns = [n for _, n in ranked[:args.top_k]]

    print(f'=== WAVE A: UNIFIED FAULT-LINE DP + FORENSIC SNIPER + GPU + EXACT-HESSIAN IPM ===', flush=True)
    print(f'Start best={best_p.name} | targets={len(target_ns)} | B={args.B} | bricks={len(dp_eng._oriented_bricks)}', flush=True)

    wins_all = []
    unmerged = 0
    B = args.B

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
                            print(f'  >>> DP-V13 WIN n={wn:4d} ({tg_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                            new_b = 0
                            for b in extract_subbricks_from_packing(gs[wn], f'dp13_{wn}') + extract_extended_bricks(gs[wn], f'edp13_{wn}'):
                                if cat.add(b):
                                    new_b += 1
                            if new_b > 0:
                                dp_eng.refresh_catalog()
                    elif curL < Ls[n_r] + 0.002:
                        print(f'    near-miss n={n_r:4d} ({tg_r}) cur_L={curL:.6f} (dL={Ls[n_r]-curL:+.6f})', flush=True)
                else:
                    keep.append(fut)
            inflight = keep
            if unmerged >= 3:
                cat.save()
                merge_cycle.main()
                print(f'  [CHECKPOINT CERTIFIED BEST]: {load_best_csv().name}', flush=True)
                unmerged = 0

        for idx_t, n in enumerate(target_ns, 1):
            drain(wait_all=False)
            L_inc = Ls[n]
            ref_L = ref.get(n, L_inc)
            ts = time.monotonic()

            # Generate Fault-Line DP candidates spanning deep headroom (-15mm, -5mm, -0.5mm) AND soft-seam (+3.5mm)!
            cands = dp_eng.generate_dp_candidates(
                n, L_inc, soft_slacks=(-0.015, -0.005, -0.0005, 0.0035), max_cands=16
            )
            if n == 585:
                cands.insert(0, _build_gobel_585_seed())
            if not cands:
                continue

            # Immediately CPU-submit any zero-overlap DP0 seed that ALREADY beats or nearly beats L_inc!
            for arr_c, _, _, tg_c in cands[:4]:
                p0_c = sat_total_penalty(arr_c)
                L0_c = max(rect_bbox(arr_c)[1:])
                if p0_c < 1e-6 and L0_c < L_inc + 0.0045:
                    inflight.append(pool.submit(_cpu_polish_worker, (n, arr_c, L_inc, tg_c + '_CPU', 0.0)))

            # GPU Masked-Seam Kiss-Melt on top-8 diverse DP candidates (B=128 stratified!)
            use_c = cands[:8]
            n_sd = len(use_c)
            pos_list = []
            masks = np.zeros((B, n), dtype=np.uint8)
            dom_a = np.zeros(B, dtype=np.float32)
            tags = []
            rng = np.random.default_rng(n * 1009 + 17)
            for b in range(B):
                arr_s, msk_s, da_s, tg_s = use_c[b % n_sd]
                q0, _, _ = _center_rect(arr_s)
                pos_list.append(q0)
                masks[b] = msk_s
                dom_a[b] = float(da_s)
                tags.append(tg_s)

            wx0 = np.array([float(L_inc + 0.012 + 0.075 * ((b % 8) / 7.0)) for b in range(B)], dtype=np.float32)
            wx1 = np.array([float(min(L_inc - 0.001, max(ref_L - 0.003, L_inc - 0.016)) + 0.008 * (((b // 8) % 6) / 5.0)) for b in range(B)], dtype=np.float32)
            t0_a = np.array([10.0 ** (-3.6 + 1.8 * ((b % 6) / 5.0)) for b in range(B)], dtype=np.float32)
            t1_a = np.full(B, 1e-9, dtype=np.float32)
            nw = np.full(B, 0.0015, dtype=np.float32)
            nm = np.full(B, 2, dtype=np.int32)

            # Stage 1a: Strict Masked-Seam Warp-SA (260k steps)
            p_m, _ = gpu_eng.run_sa_rect(pos_list, wx0, wx0, 0.5 * (wx0 + wx1), 0.5 * (wx0 + wx1), t0_a, t1_a, dom_a, nw, nm, masks, np.ones(B, dtype=np.float32), 260_000)
            # Stage 1b: Released Full-Box Epitaxial Warp-SA (520k steps, ALL chains unfrozen with sprob=0.65!)
            p_sa, e_sa = gpu_eng.run_sa_rect([p_m[b] for b in range(B)], 0.5 * (wx0 + wx1), 0.5 * (wx0 + wx1), wx1, wx1, t0_a * 0.5, t1_a, dom_a, nw * 0.5, nm, masks, np.full(B, 0.65, dtype=np.float32), 520_000)

            # Stratified Top-32 across distinct DP seeds!
            picked = []
            per_sd = max(4, 32 // n_sd)
            for si in range(n_sd):
                idxs = np.arange(si, B, n_sd)
                picked.extend(idxs[np.argsort(e_sa[idxs])[:per_sd]].tolist())
            picked = picked[:32]
            K = len(picked)
            p_cr = p_sa[picked]
            le = np.full(K, float(L_inc - 0.002), dtype=np.float32)
            for rd in range(7):
                sh = rng.uniform(-0.022, 0.022, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
                cr = rng.uniform(0.005, 0.022, K).astype(np.float32)
                p_cr, _ = gpu_eng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 280, 180, 900)
            # Stage 2b: Unbiased FP32 Overlap-Heal at L_inc!
            le_h = np.full(K, float(L_inc), dtype=np.float32)
            p_hl, _ = gpu_eng.run_f32_rect_crush(p_cr, le_h, le_h, le_h, le_h, 0, 0, 1200)

            # Stage 3a: Exact FP64 varF from feasible L_inf (K=32, 3500 steps)
            L_inf_k = np.array([min(L_inc + 0.15, _inflated_rect_f(p_hl[i], 0, 0)[0]) for i in range(K)], dtype=np.float64)
            p64, _, _ = gpu_eng.run_f64_rect_varF(p_hl, np.zeros(K), np.zeros(K), L_inf_k, steps=3500, gamma_start=2e-4, gamma_end=2e-6)
            sc = sorted([(_inflated_rect_f(p64[i], 0, 0)[0], _inflated_rect_f(p64[i], 0, 0)[1], i) for i in range(K)], key=lambda x: x[0])

            # Stage 3b: Deep FP64 varF on Top-8 (6500 steps)
            top8 = [x[2] for x in sc[:8]]
            L_t8 = np.array([min(L_inc + 0.12, sc[i][0]) for i in range(len(top8))], dtype=np.float64)
            p_dp, _, _ = gpu_eng.run_f64_rect_varF(p64[top8], np.zeros(len(top8)), np.zeros(len(top8)), L_t8, steps=6500, gamma_start=1e-4, gamma_end=2e-7)
            dsc = sorted([(_inflated_rect_f(p_dp[i], 0, 0)[0], _inflated_rect_f(p_dp[i], 0, 0)[1], p_dp[i], tags[picked[ki]]) for i, ki in enumerate(top8)], key=lambda x: x[0])

            n_sub = 0
            for li, gp, arr_d, tg_d in dsc[:4]:
                if li < L_inc + 0.015:
                    inflight.append(pool.submit(_cpu_polish_worker, (n, arr_d, L_inc, tg_d + '_G', gp)))
                    n_sub += 1
            bLi, bgp, _, btg = dsc[0]
            print(f'  [{idx_t:2d}/{len(target_ns)}] DP-GPU n={n:4d} ({len(cands):2d} dp, {time.monotonic()-ts:.1f}s) inc={L_inc:.5f} ref={ref_L:.5f} -> L_inf={bLi:.6f} (dL={L_inc-bLi:+.6f}) gap={bgp:.1e} LP:{n_sub} | {btg}', flush=True)

        drain(wait_all=True)

    if unmerged > 0 or wins_all:
        cat.save()
        print(f'\n=== FINAL DUAL-CERTIFICATION ({len(wins_all)} DP-V13 WINS) ===', flush=True)
        merge_cycle.main()
        print('NEW CERTIFIED BEST:', load_best_csv().name, flush=True)
    print(f'\nWAVE A DONE in {time.monotonic()-t0:.1f}s | total_wins={len(wins_all)} | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
