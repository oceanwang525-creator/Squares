"""4-Regime B=256 Single-Wave GPU Nematic Rational-Crystal & Phase-Transition Family Explorer.

Unleashes the full RTX 4070 Ti SUPER (B=256 single-wave Warp-SA + Top-32 Verlet-FP32 Shear Crush
+ Unbiased FP32 Heal + Two-Stage Exact FP64 varL + 18-Core PHR-ALM & Kink-Free Free-Angle SLP)
to discover brand-new macroscopic families (escaping wrong-basin traps like n=804, 499, 449,
303, 341, 401, 530, 582, 602, 853, 636, 919, 859, 981, 997, 989, ...) in ONE wave (~6-8s/group!):

  Regime 1 (64 blocks): Dual-Sign Rational Nematic From-Scratch (nem_mode=2, 10 rational angles)
                        - Discovers brand-new symmetric & asymmetric dual-sign L-bands / chevrons!
  Regime 2 (64 blocks): Single-Sign Rational Nematic From-Scratch (nem_mode=1, 10 rational angles)
                        - Discovers n=234 / 491 / 273-style Bent-L / Cross / Diagonal Ribbon basins!
  Regime 3 (64 blocks): Multi-Donor Epitaxial Bank (DK/LBND assemblies + Diagonal Half-Band Splices
                        + Band-Targeted DEL1/INS1 + Cross-Shell L-Shell Lifts & Crops!)
  Regime 4 (64 blocks): Incumbent Tilted-Zone Phase-Transition Melt (melts ONLY tilted region +
                        interface of gs[n] with dual-sign nematic steering nem_mode=2 to flip
                        single-sign or 45-degree wrong-basin traps straight into winning L-bands!)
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
from self_learner import build_l_shell_lift
from family_bricks import (
    BrickCatalog, extract_subbricks_from_packing, load_best_csv,
    rect_bbox, sat_max_overlap, sat_total_penalty,
)
from family_gpu import FamilyGPUEngine, RATIONAL_ANGLES, _center_rect, _inflated_rect_f
from family_polish import save_win_and_cascade, super_polish_square
from family_search import gen_family1_2brick, gen_family2_lband
from diag_arm_splice import build_splice_and_neighbor_seeds
from brick_sniper import extract_extended_bricks
import merge_cycle


def _jittered_grid_seed(n: int, L: float, rng: np.random.Generator, theta: float, dual: bool = True) -> np.ndarray:
    """Create a jittered m*m + S initial seed inside [-L/2, L/2]^2 with mild orientational bias."""
    m = int(math.isqrt(n))
    S = n - m * m
    # Build (m+1) x (m+1) lattice scaled to fit [-0.46*L, 0.46*L] and drop outermost (m+1)^2 - n!
    k = m + 1
    xs = np.linspace(-0.46 * L, 0.46 * L, k)
    ys = np.linspace(-0.46 * L, 0.46 * L, k)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    # Keep n points biased toward center + 2 walls (leaves corner/diagonal room to crystallize)
    if len(pts) > n:
        r2 = pts[:, 0] ** 2 + pts[:, 1] ** 2 + rng.uniform(0, 0.5, len(pts))
        pts = pts[np.argsort(r2)[:n]]
    pts += rng.normal(0.0, 0.08, pts.shape)
    ang = np.zeros(n, dtype=np.float64)
    # Assign initial tilted seeds on left/bottom bands vs AA on TR!
    if dual:
        left = (pts[:, 0] < -0.10 * L) & (pts[:, 1] >= pts[:, 0])
        bot = (pts[:, 1] < -0.10 * L) & (pts[:, 1] < pts[:, 0])
        ang[left] = theta
        ang[bot] = -theta
    else:
        diag = np.abs(pts[:, 0] - pts[:, 1]) < 0.30 * L
        ang[diag] = theta
    ang += rng.normal(0.0, 0.06, n)
    return np.column_stack([pts[:, 0], pts[:, 1], ang])


def _cross_shell_donors(n: int, gs: Dict[int, np.ndarray], Ls: Dict[int, float]) -> List[Tuple[np.ndarray, str]]:
    """Build cross-shell L-shell lifts from (k-1) and crops from (k+1) for target n."""
    m = int(math.isqrt(n))
    S = n - m * m
    out = []
    # L-shell lift from m-1: n_down = (m-1)^2 + S -> lifted has (m-1)^2 + S + 2*(m-1) + 1 = m^2 + S = n!
    n_dn = (m - 1) * (m - 1) + S
    if n_dn in gs and Ls[n_dn] + 1.0 < Ls[n] + 0.030:
        lifted = build_l_shell_lift(gs[n_dn], Ls[n_dn])
        if len(lifted) == n:
            out.append((lifted, f'XLIFT_{n_dn}'))
    # Crop 1 L-shell from m+1: n_up = (m+1)^2 + S -> delete outermost 2m+1 AA squares from TR!
    n_up = (m + 1) * (m + 1) + S
    if n_up in gs and Ls[n_up] - 1.0 < Ls[n] + 0.025:
        q_u, W_u, H_u = rect_bbox(gs[n_up])
        L_u = max(W_u, H_u)
        # Drop the 2m+1 squares closest to TR walls (x > L_u - 1.05 or y > L_u - 1.05)
        dist_tr = np.minimum(L_u - q_u[:, 0], L_u - q_u[:, 1])
        keep = np.argsort(dist_tr)[len(q_u) - n:]
        sub = q_u[keep]
        if len(sub) == n:
            out.append((sub, f'XCROP_{n_up}'))
    return out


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


def explore_one_n(
    n: int,
    eng: FamilyGPUEngine,
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    by_g: Dict[int, List[dict]],
    pool: futures.ProcessPoolExecutor,
    B: int = 256,
    sa_steps: int = 1_800_000,
) -> list:
    L_inc = Ls[n]
    ref_L = ref[n]
    ts = time.monotonic()
    rng = eng.rng

    # Gather Regime 3 multi-donor bank (Distinct-Topology .elite_archive stepping stones + Cross-Shell + Splice + DK/LBND!)
    donors: List[Tuple[np.ndarray, np.ndarray, float, str]] = []
    el_path = ROOT / '.elite_archive' / f'n_{n}.npz'
    if el_path.exists():
        try:
            ed = np.load(el_path)
            arrs_e = ed['arrs'] if 'arrs' in ed.files else []
            for idx_e in range(len(arrs_e)):
                ae = arrs_e[idx_e].astype(np.float64)
                if len(ae) == n:
                    ang_e = np.abs(((ae[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
                    t_e = ang_e > 0.025
                    if int(t_e.sum()) >= 6 and int(t_e.sum()) < int(0.85 * n):
                        from scipy.spatial import cKDTree
                        d_te, _ = cKDTree(ae[t_e, :2]).query(ae[:, :2], k=1)
                        mk_e = (d_te <= 2.8).astype(np.uint8)
                    else:
                        mk_e = np.ones(n, dtype=np.uint8)
                    ta_e = ang_e[t_e]
                    da_e = float(np.median(ta_e)) if len(ta_e) >= 4 else math.atan(0.5)
                    donors.append((ae, mk_e, da_e, f'ELITE_{idx_e}'))
        except Exception:
            pass
    # Cross-shell lifts/crops
    for arr_x, tg_x in _cross_shell_donors(n, gs, Ls):
        donors.append((arr_x, np.ones(n, dtype=np.uint8), math.atan(0.5), tg_x))
    # Diagonal half-band splices + DEL1 + INS1
    for _, arr_s, msk_s, da_s, tg_s in build_splice_and_neighbor_seeds(n, gs, Ls, max_seeds=24):
        donors.append((arr_s, msk_s, da_s, tg_s))
    # Best DK / LBND macro-family assemblies
    fam_c = gen_family1_2brick(n, L_inc, by_g, max_cands=16) + gen_family2_lband(n, L_inc, by_g, max_cands=8)
    for arr_f, msk_f, da_f, tg_f in fam_c:
        if 'ct-1' not in tg_f and sat_total_penalty(arr_f) < 0.90:
            donors.append((arr_f, msk_f, da_f, tg_f))
    if not donors:
        donors.append((gs[n].copy(), np.ones(n, dtype=np.uint8), math.atan(0.5), 'INC_COPY'))

    # Build incumbent tilted-zone mask for Regime 4 phase-transition melt!
    q_inc, _, _ = _center_rect(gs[n])
    ang_inc = np.abs(((q_inc[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
    tilt_inc = (ang_inc > 0.025)
    # Expand tilted mask by 2.2 units so interface AA squares can recrystallize too!
    if int(tilt_inc.sum()) >= 6 and int(tilt_inc.sum()) < int(0.85 * n):
        from scipy.spatial import cKDTree
        d_ti, _ = cKDTree(q_inc[tilt_inc, :2]).query(q_inc[:, :2], k=1)
        inc_melt_mask = (d_ti <= 2.4).astype(np.uint8)
    else:
        inc_melt_mask = np.ones(n, dtype=np.uint8)

    pos_list: List[np.ndarray] = []
    masks = np.ones((B, n), dtype=np.uint8)
    sprob = np.zeros(B, dtype=np.float32)
    wx0 = np.zeros(B, dtype=np.float32)
    wx1 = np.zeros(B, dtype=np.float32)
    t0_a = np.zeros(B, dtype=np.float32)
    t1_a = np.full(B, 1e-9, dtype=np.float32)
    dom_a = np.zeros(B, dtype=np.float32)
    nem_w = np.zeros(B, dtype=np.float32)
    nem_m = np.zeros(B, dtype=np.int32)
    tags: List[str] = []

    q_seg = B // 4
    n_ang = len(RATIONAL_ANGLES)
    tgt_lo = min(ref_L - 0.005, L_inc - 0.015)

    for b in range(B):
        reg = b // q_seg
        loc = b % q_seg
        th_r = float(RATIONAL_ANGLES[loc % n_ang])
        tf = ((loc // n_ang) % 6) / 5.0
        w_end = float((L_inc - 0.002) * (1.0 - tf) + tgt_lo * tf)

        if reg == 0:
            # REGIME 1: Dual-Sign Rational Nematic From-Scratch (nem_mode=2!)
            pos_list.append(_jittered_grid_seed(n, L_inc + 0.14, rng, th_r, dual=True))
            wx0[b] = float(L_inc + 0.12 + 0.18 * ((loc % 4) / 3.0))
            wx1[b] = w_end
            t0_a[b] = float(10.0 ** (-2.6 + 1.1 * ((loc % 4) / 3.0)))
            dom_a[b] = th_r
            nem_w[b] = float(0.006 + 0.014 * ((loc % 3) / 2.0))
            nem_m[b] = 2
            tags.append(f'NEM2_{math.degrees(th_r):.0f}d')

        elif reg == 1:
            # REGIME 2: Single-Sign Rational Nematic From-Scratch (nem_mode=1!)
            pos_list.append(_jittered_grid_seed(n, L_inc + 0.14, rng, th_r, dual=False))
            wx0[b] = float(L_inc + 0.12 + 0.18 * ((loc % 4) / 3.0))
            wx1[b] = w_end
            t0_a[b] = float(10.0 ** (-2.6 + 1.1 * ((loc % 4) / 3.0)))
            dom_a[b] = th_r
            nem_w[b] = float(0.006 + 0.014 * ((loc % 3) / 2.0))
            nem_m[b] = 1
            tags.append(f'NEM1_{math.degrees(th_r):.0f}d')

        elif reg == 2:
            # REGIME 3: First 32 blocks dedicated to gentle-to-medium evolution of .elite_archive stepping stones!
            if loc < 32 and any(d[3].startswith('ELITE_') for d in donors):
                el_only = [d for d in donors if d[3].startswith('ELITE_')]
                arr_d, msk_d, da_d, tg_d = el_only[loc % len(el_only)]
                q_d, _, _ = _center_rect(arr_d)
                pos_list.append(q_d)
                masks[b] = msk_d
                sprob[b] = 0.78 if (loc % 2 == 0) else 0.35
                wx0[b] = float(L_inc + 0.005 + 0.045 * ((loc // len(el_only)) % 4) / 3.0)
                wx1[b] = float(L_inc - 0.001 - 0.010 * ((loc % 4) / 3.0))
                t0_a[b] = float(10.0 ** (-4.2 + 1.6 * ((loc % 4) / 3.0)))
                dom_a[b] = float(da_d)
                nem_w[b] = 0.0
                nem_m[b] = 0
                tags.append(tg_d)
            else:
                arr_d, msk_d, da_d, tg_d = donors[loc % len(donors)]
                q_d, _, _ = _center_rect(arr_d)
                pos_list.append(q_d)
                masks[b] = msk_d
                sprob[b] = 0.72 if (loc % 2 == 0) else 0.0
                wx0[b] = float(L_inc + 0.02 + 0.14 * ((loc % 4) / 3.0))
                wx1[b] = w_end
                t0_a[b] = float(10.0 ** (-3.6 + 1.5 * ((loc % 4) / 3.0)))
                dom_a[b] = float(da_d)
                nem_w[b] = 0.0
                nem_m[b] = 0
                tags.append(tg_d)

        else:
            # REGIME 4: Incumbent Tilted-Zone Phase-Transition Melt with Dual-Sign Nematic Steering!
            pos_list.append(q_inc.copy())
            masks[b] = inc_melt_mask
            sprob[b] = 0.85 if (loc < q_seg // 2) else 0.55
            wx0[b] = float(L_inc + 0.04 + 0.18 * ((loc % 4) / 3.0))
            wx1[b] = w_end
            t0_a[b] = float(10.0 ** (-2.4 + 1.2 * ((loc % 4) / 3.0)))
            dom_a[b] = th_r
            nem_w[b] = float(0.008 + 0.016 * ((loc % 3) / 2.0)) if (loc % 3 != 0) else 0.0
            nem_m[b] = 2 if (loc % 3 != 0) else 0
            tags.append(f'PHASE2_{math.degrees(th_r):.0f}d')

    # Single-Wave B=256 GPU Warp-SA!
    p_sa, e_sa = eng.run_sa_rect(
        pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a,
        dom_a, nem_w, nem_m, masks, sprob, sa_steps,
    )

    # Pick stratified top-32: best 8 from EACH of the 4 regimes so from-scratch & phase-transition always get full polish!
    picked_idx = []
    for reg in range(4):
        lo_r, hi_r = reg * q_seg, (reg + 1) * q_seg
        sub_ord = lo_r + np.argsort(e_sa[lo_r:hi_r])[:8]
        picked_idx.extend(sub_ord.tolist())
    K = len(picked_idx)
    p_cr = p_sa[picked_idx]

    # Stage 2: Collective Verlet-FP32 Anisotropic-Shear Crush (10 rounds!)
    le = np.full(K, float(L_inc - 0.002), dtype=np.float32)
    for rd in range(10):
        sh = rng.uniform(-0.024, 0.024, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
        cr = rng.uniform(0.004, 0.022, K).astype(np.float32)
        p_cr, _ = eng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 280, 180, 850)

    # Stage 2b: Unbiased FP32 overlap-heal at L_inc (prevents Stage-3 varL jamming!)
    lh = np.full(K, float(L_inc), dtype=np.float32)
    p_cr, _ = eng.run_f32_rect_crush(p_cr, lh, lh, lh, lh, 0, 0, 1200)

    # Stage 3a: Exact FP64 varL broad screen (3600 steps)
    L_in = np.array([min(L_inc + 0.14, max(L_inc, _inflated_rect_f(p_cr[k], 0, 0)[0])) for k in range(K)])
    p64, _, _ = eng.run_f64_rect_varF(p_cr, np.zeros(K), np.zeros(K), L_in, steps=3600, gamma_start=0.0012, gamma_end=1e-7)

    sc_g = []
    for k in range(K):
        li, gp, _ = _inflated_rect_f(p64[k], 0, 0)
        sc_g.append((li, gp, k))
    sc_g.sort(key=lambda x: x[0])

    # Stage 3b: Laser 8000-step FP64 varL on top 8 starting from FEASIBLE L_inf!
    top8 = [x[2] for x in sc_g[:8]]
    L_t8 = np.array([min(L_inc + 0.12, sc_g[i][0]) for i in range(len(top8))], dtype=np.float64)
    p_deep, _, _ = eng.run_f64_rect_varF(p64[top8], np.zeros(len(top8)), np.zeros(len(top8)), L_t8, steps=8000, gamma_start=1e-4, gamma_end=2e-7)

    deep_sc = []
    for i, ki in enumerate(top8):
        li, gp, _ = _inflated_rect_f(p_deep[i], 0, 0)
        deep_sc.append((li, gp, p_deep[i], tags[picked_idx[ki]]))
    deep_sc.sort(key=lambda x: x[0])
    best_Li, best_gp, _, best_tg = deep_sc[0]
    dt = time.monotonic() - ts

    futs = []
    for li, gp, arr_d, tg_d in deep_sc[:4]:
        if li < L_inc + 0.015:
            futs.append(pool.submit(_polish_sq_worker, (n, arr_d, L_inc, tg_d, gp)))
    print(f'  NEM256 n={n:4d} (inc={L_inc:.5f} ref={ref_L:.5f}) | GPU {dt:.1f}s -> L_inf={best_Li:.6f} (dL={L_inc-best_Li:+.6f}) gap={best_gp:.1e} -> LP:{len(futs)} | {best_tg}', flush=True)
    return futs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top-k', type=int, default=40)
    ap.add_argument('--workers', type=int, default=18)
    ap.add_argument('--B', type=int, default=256)
    ap.add_argument('--steps', type=int, default=1_800_000)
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
    by_g = cat.oriented_pareto_by_g(include_secondary=True)
    eng = FamilyGPUEngine()

    if args.targets:
        target_ns = [int(x.strip()) for x in args.targets.split(',') if x.strip()]
    else:
        ranked = sorted(
            [(max(0.0, Ls[n] - ref[n]) / math.sqrt(n), n) for n in range(100, 1001) if n != int(math.isqrt(n)) ** 2],
            reverse=True,
        )
        target_ns = [n for _, n in ranked[:args.top_k]]

    print(f'Start best={best_p.name} | targets={len(target_ns)} | B={args.B} | steps={args.steps}', flush=True)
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
                            print(f'  >>> NEM WIN n={wn:4d} ({tg_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                            for b in extract_subbricks_from_packing(gs[wn], f'nwin{wn}') + extract_extended_bricks(gs[wn], f'enwin{wn}'):
                                cat.add(b)
                    elif cur_L < Ls[n_r] + 0.002:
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
            futs = explore_one_n(n, eng, gs, Ls, ref, by_g, pool, B=args.B, sa_steps=args.steps)
            inflight.extend(futs)

        drain(wait_all=True)

    if unmerged > 0 or wins_all:
        cat.save()
        print(f'\n=== FINAL DUAL-CERTIFICATION ({len(wins_all)} NEMATIC WINS) ===', flush=True)
        merge_cycle.main()
        print('NEW CERTIFIED BEST:', load_best_csv().name, flush=True)
    print(f'\nGPU NEMATIC EXPLORER DONE in {time.monotonic()-t0:.1f}s | wins={len(wins_all)} | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
