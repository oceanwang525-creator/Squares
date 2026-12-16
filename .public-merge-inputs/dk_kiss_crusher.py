"""High-Power Multi-Orientation GPU Kiss-Melt + 20-Core Super-Polish Crusher for DK / LBND Targets.

Specifically engineered to shatter all unlocked macro-family targets (n=804, 499, 582, 853, 913,
973, 912, 692, 745, 799, 858, 449, 303, 341, 375, 338, 636, 602, 859, 981, ...):
  - Tests top-4 distinct D4 x D4 chirality/bevel orientations per brick pair (not just 1!)
  - Tests multiple kiss-melt radii (r=4.5, r=6.5, and full-seam) so 0.75 corner overlaps ripple
    smoothly into a corner bevel in the adjacent BL/TR AA corners
  - Targets wx1 all the way down to max(L0, L_inc - 0.025) instead of capping at L_inc - 0.008!
  - Uses calibrated thermal-safe B=64 Masked-Seam Warp-SA -> Full-Box Release -> 8-Round
    Anisotropic-Shear FP32 Crush -> Two-Stage Exact FP64 varL -> 20-Core PHR-ALM + Kink-Free
    Free-Angle SLP + SVD Mechanism-Walk -> Instant L-Shell Cascade + Dual Certification!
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


def _multi_orient_2b_seeds(n: int, L_inc: float, by_g: Dict[int, List[dict]], max_seeds: int = 8):
    """Build up to max_seeds diverse low-pen0 2B/LBND seeds spanning distinct brick pairs AND chiralities!"""
    m = int(math.isqrt(n))
    S = n - m * m
    if S <= 0:
        return []
    raw = gen_family1_2brick(n, L_inc, by_g, max_cands=36) + gen_family2_lband(n, L_inc, by_g, max_cands=12)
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
        if p0 > 1.35:
            continue
        # Strongly favor DK(0,0) and low-dx/dy with high dL0 and low pen0!
        is_dk00 = tg.startswith('DK(0,0)ct0') or tg.startswith('DK(-1,0)ct0') or tg.startswith('DK(0,-1)ct0')
        sc = p0 - 22.0 * dL0 - (0.25 if is_dk00 else 0.0)
        scored.append((sc, p0, L0, dL0, arr, msk, da, tg))
    scored.sort(key=lambda x: x[0])

    # Deduplicate while preserving up to 2 variants per pair (brick-only vs _aa) and distinct pairs!
    out = []
    seen = set()
    for item in scored:
        sig = (item[7], round(item[1], 3))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(item)
        if len(out) >= max_seeds:
            break
    return out


def _expand_mask(arr: np.ndarray, base_msk: np.ndarray, extra_r: float) -> np.ndarray:
    """Expand kiss-melt mask outward by extra_r units around active seam squares."""
    if extra_r <= 0.1 or not np.any(base_msk):
        return base_msk.copy()
    act_xy = arr[base_msk > 0, :2]
    from scipy.spatial import cKDTree
    d, _ = cKDTree(act_xy).query(arr[:, :2], k=1)
    return (d <= extra_r).astype(np.uint8)


def _polish_sq_worker(job):
    n, arr, L_inc, tag, gap = job
    q = arr.copy()
    if abs(gap) > 1e-5 or sat_max_overlap(q) > 1e-5:
        qh = _alm_prepolish(q, L_inc, outer_iters=12, inner_iters=180)
        if qh is not None:
            q = qh
    best_L, best_q = super_polish_square(q, L_inc, trust0=0.015, do_mechwalk=True)
    cur_L = best_L if best_q is not None else float(extent(q))
    return n, best_L, best_q, cur_L, tag


def crush_target_n(
    n: int,
    eng: FamilyGPUEngine,
    by_g: Dict[int, List[dict]],
    L_inc: float,
    ref_L: float,
    pool: futures.ProcessPoolExecutor,
    B: int = 64,
) -> Tuple[int, float, list]:
    """Run multi-orientation, multi-radius B=64 GPU Kiss-Melt + parallel CPU Super-Polish for one group n."""
    seeds = _multi_orient_2b_seeds(n, L_inc, by_g, max_seeds=8)
    if not seeds:
        return n, L_inc, []

    ts = time.monotonic()
    # Distribute B replicas across top diverse seeds (heavier weight on best 2-4 seeds)
    n_sd = min(len(seeds), 6)
    pos_list = []
    masks = np.zeros((B, n), dtype=np.uint8)
    dom_a = np.zeros(B, dtype=np.float32)
    wx0 = np.zeros(B, dtype=np.float32)
    wx1 = np.zeros(B, dtype=np.float32)
    t0_a = np.zeros(B, dtype=np.float32)
    s_tags = []

    best_L0 = min(s[2] for s in seeds[:n_sd])
    best_p0 = seeds[0][1]
    for b in range(B):
        # First half uses top-2 seeds, second half spans seeds 0..n_sd-1
        si = (b % min(2, n_sd)) if (b < B // 2) else (b % n_sd)
        _, p0_s, L0_s, dL0_s, arr_s, msk_s, da_s, tg_s = seeds[si]
        q0, _, _ = _center_rect(arr_s)
        pos_list.append(q0)
        # 3 kiss-radius regimes: exact base mask, +2.0 expanded, +4.0 wide bevel zone!
        r_mode = (b // 2) % 3
        masks[b] = _expand_mask(q0, msk_s, [0.0, 2.0, 4.0][r_mode])
        dom_a[b] = float(da_s)
        # Start box slightly inflated above L_inc so the kiss corner has room to un-jam cleanly!
        wx0[b] = float(L_inc + 0.015 + 0.075 * ((b % 8) / 7.0))
        # Target box sweeps ALL THE WAY from L_inc - 0.002 down to max(L0_s, L_inc - 0.028)!
        tgt_lo = max(L0_s - 0.001, L_inc - 0.028)
        frac_t = ((b // 8) % 8) / 7.0
        wx1[b] = float((L_inc - 0.002) * (1.0 - frac_t) + tgt_lo * frac_t)
        # Calibrated temperature ladder (slightly hotter for higher pen0!)
        t_lo = -3.7 if p0_s < 0.35 else -3.3
        t_hi = -2.2 if p0_s < 0.35 else -1.8
        t0_a[b] = float(10.0 ** (t_lo + (t_hi - t_lo) * ((b % 4) / 3.0)))
        s_tags.append(tg_s)

    t1_a = np.full(B, 1e-9, dtype=np.float32)
    nw = np.zeros(B, dtype=np.float32)
    nm = np.zeros(B, dtype=np.int32)

    # Stage 1: Strict Masked-Seam Kiss-Melt (freezes brick cores, melts ONLY corner kiss + adjacent AA bevel!)
    p_m, _ = eng.run_sa_rect(
        pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a,
        dom_a, nw, nm, masks, np.ones(B, dtype=np.float32), 200_000,
    )
    # Stage 2: Full-Box Soft-Seam Release (unfreezes whole crystal so bricks glide tightly together!)
    sprob = np.array([0.80 if b < B // 2 else 0.55 for b in range(B)], dtype=np.float32)
    p_sa, e_sa = eng.run_sa_rect(
        [p_m[b] for b in range(B)],
        0.4 * wx0 + 0.6 * wx1, 0.4 * wx0 + 0.6 * wx1,
        wx1, wx1, t0_a * 0.55, t1_a,
        dom_a, nw, nm, masks, sprob, 280_000,
    )

    # Stage 3: Top-16 Verlet-FP32 Anisotropic-Shear Crush (7 rounds!)
    K = min(16, B)
    top_k = np.argsort(e_sa)[:K]
    p_cr = p_sa[top_k]
    le = np.array([min(L_inc - 0.002, float(wx1[k])) for k in top_k], dtype=np.float32)
    for rd in range(7):
        sh = eng.rng.uniform(-0.022, 0.022, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
        cr = eng.rng.uniform(0.004, 0.022, K).astype(np.float32)
        p_cr, _ = eng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 300, 180, 850)

    # Stage 4a: Exact FP64 varL (3200 steps)
    L_in = np.array([min(L_inc + 0.14, max(L_inc, max(_center_rect(p_cr[k])[1], _center_rect(p_cr[k])[2]))) for k in range(K)])
    p64, _, _ = eng.run_f64_rect_varF(p_cr, np.zeros(K), np.zeros(K), L_in, steps=3200, gamma_start=0.0015, gamma_end=2e-7)

    sc_g = []
    for k in range(K):
        li, gp, qi = _inflated_rect_f(p64[k], 0, 0)
        sc_g.append((li, gp, k, qi))
    sc_g.sort(key=lambda x: x[0])

    # Stage 4b: Laser-precision 6000-step FP64 varL on top 4!
    top4 = [x[2] for x in sc_g[:4]]
    p_t4 = p64[top4]
    L_t4 = np.array([sc_g[i][0] for i in range(len(top4))], dtype=np.float64)
    p_deep, _, _ = eng.run_f64_rect_varF(p_t4, np.zeros(len(top4)), np.zeros(len(top4)), L_t4, steps=6000, gamma_start=1.2e-4, gamma_end=1.5e-7)

    deep_sc = []
    for i, ki in enumerate(top4):
        li, gp, qi = _inflated_rect_f(p_deep[i], 0, 0)
        deep_sc.append((li, gp, p_deep[i], s_tags[int(top_k[ki])]))
    deep_sc.sort(key=lambda x: x[0])
    best_Li, best_gp, _, best_tg = deep_sc[0]
    dt = time.monotonic() - ts

    futs = []
    for li, gp, arr_d, tg_d in deep_sc:
        if li < L_inc + 0.022:
            futs.append(pool.submit(_polish_sq_worker, (n, arr_d, L_inc, tg_d, gp)))
    print(f'  CRUSH n={n:4d} (L_inc={L_inc:.5f} ref={ref_L:.5f} L0={best_L0:.5f} p0={best_p0:.3f}) | GPU {dt:.1f}s -> L_inf={best_Li:.6f} (dL={L_inc-best_Li:+.6f}) gap={best_gp:.1e} -> LP:{len(futs)} | {best_tg}', flush=True)
    return n, best_Li, futs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', type=str, default='804,582,853,913,973,912,449,692,745,799,858,499,303,341,375,338,636,602,859,981,919,643,585,461,997,703,989')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--B', type=int, default=64)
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
    with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        inflight = []

        def drain(wait_all: bool = False):
            nonlocal inflight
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
                            print(f'  >>> CERTIFIED-READY WIN n={wn:4d} ({tg_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                            for b in extract_subbricks_from_packing(gs[wn], f'win{wn}') + extract_extended_bricks(gs[wn], f'ewin{wn}'):
                                cat.add(b)
                    elif cur_L < Ls[n_r] + 0.004:
                        print(f'    near-miss n={n_r:4d} ({tg_r}) cur_L={cur_L:.6f} (dL={Ls[n_r]-cur_L:+.6f})', flush=True)
                else:
                    keep.append(fut)
            inflight = keep

        for n in target_ns:
            drain(wait_all=False)
            _, _, futs = crush_target_n(n, eng, by_g, Ls[n], ref[n], pool, B=args.B)
            inflight.extend(futs)

        drain(wait_all=True)

    if wins_all:
        cat.save()
        print(f'\n=== DUAL-CERTIFYING {len(wins_all)} DK KISS-CRUSHER WINS ===', flush=True)
        merge_cycle.main()
        print('NEW CERTIFIED BEST:', load_best_csv().name, flush=True)
    print(f'\nDK KISS-CRUSHER DONE in {time.monotonic()-t0:.1f}s | wins={len(wins_all)} | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
