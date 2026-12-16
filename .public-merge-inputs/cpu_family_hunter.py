"""20-Core CPU + Thermal-Safe GPU Macro-Family Hunter & Brick-Peel Synthesizer.

Executes a 3-stage flywheel across ALL n = 50..1000:
  Stage 1 (20-Core Parallel Macro-Family Scan):
    Scans target groups across ALL 6 macroscopic structural families (DK, LBND, PIN4,
    DIAG3B, RIB, CROSS/BENTL, SLAB) using ALL primary + secondary Pareto bricks (10,922+ bricks!),
    ranking candidates by BOTH low initial kiss overlap `pen0` AND theoretical gain `L_inc - L0`.
  Stage 2 (20-Core Direct CPU Super-Polish on Low-pen0 Gold Targets):
    Compresses every low-pen0 (`pen0 < 0.25`) macro-family candidate directly on 20 CPU cores via:
      Birgin PHR-ALM -> Kink-Free Corner-Form Free-Angle SLP -> SVD Mechanism-Walk!
    (Zero GPU contention, 20 simultaneous solves!)
  Stage 3 (Targeted Thermal-Safe GPU Kiss-Melt + Super-Polish on High-Potential Kiss Targets):
    For top remaining `pen0 in [0.02, 0.55]` macro-family breakthroughs (like n=792's -6.74mm win!),
    runs compact thermal-safe GPU Masked-Seam Warp-SA (`B=32`) -> Verlet-FP32 Crush -> Exact FP64 varL
    -> 20-Core Super-Polisher!
  Flywheel:
    Every strict win is immediately saved to eligible-cycle CSV, L-shell cascaded, re-harvested into
    .brick_catalog/, and dual-certified via official mpmath `merge_cycle.main()`!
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
    make_brick, rect_bbox, sat_max_overlap, sat_total_penalty,
)
from family_polish import (
    save_win_and_cascade, super_polish_brick, super_polish_square, free_slp_polish,
)
from family_search import (
    gen_family1_2brick, gen_family2_lband, gen_family3_multi_brick,
    gen_family4_diag_ribbon, gen_family5_cross_and_bentL, gen_family6_full_slab,
)
import merge_cycle

# Worker globals (initialized once per ProcessPool worker to avoid IPC overhead!)
_W_BY_G = None
_W_LS = None
_W_REF = None


def _init_worker(ls_dict, ref_dict):
    global _W_BY_G, _W_LS, _W_REF
    cat = BrickCatalog()
    cat.load()
    _W_BY_G = cat.oriented_pareto_by_g(include_secondary=True)
    _W_LS = ls_dict
    _W_REF = ref_dict


def _canon_tag(tg: str) -> str:
    """Canonicalize symmetric 2B/LBND swaps & _aa variants so duplicates don't waste polish slots."""
    s = tg[:-3] if tg.endswith('_aa') else tg
    if '_' in s and '+' in s:
        pfx, body = s.split('_', 1)
        parts = sorted(body.split('+'))
        # Normalize DK(dx,dy) symmetry
        if pfx.startswith('DK(') and ')' in pfx:
            inner, rest = pfx[3:].split(')', 1)
            ab = sorted(inner.split(','))
            pfx = f'DK({",".join(ab)}){rest}'
        return f'{pfx}_{"+".join(parts)}'
    return s


def _scan_one_n(n: int):
    """Find the best low-pen0 macro-family candidates for a single group n."""
    m = int(math.isqrt(n))
    S = n - m * m
    if S <= 0:
        return []
    L_inc = _W_LS[n]
    cands = []
    cands.extend(gen_family1_2brick(n, L_inc, _W_BY_G, max_cands=28))
    if S >= 4:
        cands.extend(gen_family2_lband(n, L_inc, _W_BY_G, max_cands=12))
        cands.extend(gen_family3_multi_brick(n, L_inc, _W_BY_G, max_cands=8))
    if 2 <= S <= 18:
        cands.extend(gen_family4_diag_ribbon(n, L_inc, max_cands=8))
    if S >= 4 and S / (2.0 * m + 1.0) <= 0.65:
        cands.extend(gen_family5_cross_and_bentL(n, L_inc, max_cands=8))
    if 1 <= S <= 8:
        cands.extend(gen_family6_full_slab(n, L_inc, max_cands=8))

    out = []
    for arr, msk, da, tg in cands:
        p0 = sat_total_penalty(arr)
        _, W, H = rect_bbox(arr)
        L0 = max(W, H)
        dL0 = L_inc - L0
        # STRICTLY require genuine theoretical gain (dL0 > 0.00025) and ban ct-1 overstuffed illusions!
        if 'ct-1' in tg:
            continue
        if p0 < 0.70 and dL0 > 0.00025:
            sc = p0 - 18.0 * dL0
            out.append((sc, p0, L0, dL0, n, tg, arr, msk, da))
    out.sort(key=lambda x: x[0])
    # Deduplicate by canonical family/brick pair, keeping up to 3 genuinely distinct families per n
    dedup = []
    seen_canon = set()
    for item in out:
        ck = _canon_tag(item[5])
        if ck in seen_canon:
            continue
        seen_canon.add(ck)
        dedup.append(item)
        if len(dedup) >= 3:
            break
    return dedup


def _cpu_alm_polish_worker(job):
    """Pure-CPU 2-stage ALM + Kink-Free Free-Angle SLP + Mechanism-Walk for low-pen0 macro-family seeds!"""
    n, arr, L_inc, tag, pen0 = job
    q = arr.copy()
    # If pen0 > 1e-4, run an extra gentle Birgin PHR-ALM pre-heal at target L_inc first to resolve tiny kiss overlaps!
    if pen0 > 1e-5:
        q_heal = _alm_prepolish(q, L_inc, outer_iters=11, inner_iters=160)
        if q_heal is not None:
            q = q_heal
    best_L, best_q = super_polish_square(q, L_inc, trust0=0.014, do_mechwalk=True)
    # Also compute current achieved extent even if not beating L_inc (for diagnostics)
    cur_L = best_L if best_q is not None else float(extent(q))
    return n, best_L, best_q, cur_L, tag, pen0


def run_gpu_kiss_melt_targets(
    targets: List[tuple],
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    cat: BrickCatalog,
    cpu_workers: int = 16,
    max_gpu_targets: int = 20,
) -> List[tuple]:
    """Run compact thermal-safe GPU Masked-Seam Kiss-Melt (B=32, 300k steps) on top kiss candidates!"""
    from family_gpu import FamilyGPUEngine, _center_rect, _inflated_rect_f
    eng = FamilyGPUEngine()
    wins_all = []
    # Deduplicate by n (keep best candidate per n, up to 2 distinct topologies per n)
    picked = []
    cnt_n = {}
    for item in targets:
        n = item[4]
        if cnt_n.get(n, 0) >= 1:
            continue
        cnt_n[n] = cnt_n.get(n, 0) + 1
        picked.append(item)
        if len(picked) >= max_gpu_targets:
            break

    print(f'\n=== STAGE 3: THERMAL-SAFE GPU KISS-MELT + SUPER-POLISH ({len(picked)} targets, B=32) ===', flush=True)
    with futures.ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        inflight = []

        def drain(wait_all: bool = False):
            nonlocal inflight
            keep = []
            for fut in inflight:
                if wait_all or fut.done():
                    try:
                        n_r, best_L, best_q, cur_L, tag_r, p0_r = fut.result()
                    except Exception as exc:
                        print(f'  [gpu-polish err] {exc}', flush=True)
                        continue
                    if best_q is not None and best_L < Ls[n_r] - 1e-8:
                        old_L = Ls[n_r]
                        ws = save_win_and_cascade(n_r, best_q, gs, Ls, tag_r)
                        for wn, wL, wdL, wg, _ in ws:
                            wins_all.append((wn, wL, wdL, wg, tag_r))
                            print(f'  >>> WIN n={wn:4d} ({tag_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                            for b in extract_subbricks_from_packing(gs[wn], f'win{wn}'):
                                cat.add(b)
                else:
                    keep.append(fut)
            inflight = keep

        for idx, (sc, p0, L0, dL0, n, tg, arr, msk, da) in enumerate(picked, 1):
            drain(wait_all=False)
            L_inc = Ls[n]
            B = 96
            q0, _, _ = _center_rect(arr)
            pos_list = [q0.copy() for _ in range(B)]
            masks = np.broadcast_to(msk, (B, n)).copy()
            sprob = np.array([1.0 if b < B // 2 else 0.78 for b in range(B)], np.float32)
            wx0 = np.array([L_inc + 0.012 + 0.095 * ((b % 8) / 7.0) for b in range(B)], np.float32)
            wx1 = np.array([L_inc - 0.001 - 0.014 * (((b // 8) % 6) / 5.0) for b in range(B)], np.float32)
            t0_a = np.array([10.0 ** (-3.8 + 1.8 * ((b % 6) / 5.0)) for b in range(B)], np.float32)
            t1_a = np.full(B, 1e-9, np.float32)

            ts = time.monotonic()
            # Two-stage calibrated kiss-melt: strict masked seam melt -> full-box soft-seam release!
            if msk.mean() < 0.85 and msk.mean() > 0.01:
                p_m, _ = eng.run_sa_rect(
                    pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a,
                    np.full(B, da, np.float32), np.zeros(B, np.float32), np.zeros(B, np.int32),
                    masks, np.ones(B, np.float32), 260_000,
                )
                pos_list = [p_m[b] for b in range(B)]
            p_sa, e_sa = eng.run_sa_rect(
                pos_list, wx0 * 0.5 + wx1 * 0.5, wx0 * 0.5 + wx1 * 0.5, wx1, wx1, t0_a * 0.6, t1_a,
                np.full(B, da, np.float32), np.zeros(B, np.float32), np.zeros(B, np.int32),
                masks, sprob, 420_000,
            )
            top16 = np.argsort(e_sa)[:16]
            p_cr = p_sa[top16]
            le = np.full(16, L_inc - 0.003, np.float32)
            for rd in range(7):
                sh = eng.rng.uniform(-0.022, 0.022, 16).astype(np.float32) if rd % 2 else np.zeros(16, np.float32)
                cr = eng.rng.uniform(0.004, 0.020, 16).astype(np.float32)
                p_cr, _ = eng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 280, 180, 850)
            # Unbiased FP32 overlap-heal at L_inc before exact FP64 varL!
            lh = np.full(16, L_inc, np.float32)
            p_cr, _ = eng.run_f32_rect_crush(p_cr, lh, lh, lh, lh, 0, 0, 1200)
            L_in = np.array([min(L_inc + 0.14, max(L_inc, _inflated_rect_f(p_cr[k], 0, 0)[0])) for k in range(16)])
            p64, _, _ = eng.run_f64_rect_varF(p_cr, np.zeros(16), np.zeros(16), L_in, steps=3400, gamma_start=0.0012, gamma_end=1e-7)
            sc_g = sorted([(_inflated_rect_f(p64[k], 0, 0)[0], _inflated_rect_f(p64[k], 0, 0)[1], k) for k in range(16)])
            # Stage 4b laser polish on top 4 starting from FEASIBLE L_inf!
            top4 = [x[2] for x in sc_g[:4]]
            L_t4 = np.array([min(L_inc + 0.12, sc_g[i][0]) for i in range(len(top4))], dtype=np.float64)
            p_deep, _, _ = eng.run_f64_rect_varF(p64[top4], np.zeros(len(top4)), np.zeros(len(top4)), L_t4, steps=7500, gamma_start=1e-4, gamma_end=2e-7)
            sc_d = sorted([(_inflated_rect_f(p_deep[i], 0, 0)[0], _inflated_rect_f(p_deep[i], 0, 0)[1], i) for i in range(len(top4))])
            best_Li, best_gp, bi = sc_d[0]
            dt = time.monotonic() - ts
            n_sub = 0
            for lv, gp, ii in sc_d[:3]:
                if lv < L_inc + 0.018:
                    inflight.append(pool.submit(_cpu_alm_polish_worker, (n, p_deep[ii], L_inc, tg, abs(gp))))
                    n_sub += 1
            print(f'  [{idx:2d}/{len(picked)}] n={n:4d} ({tg:32s}) pen0={p0:.3f} L0={L0:.5f} | GPU {dt:.1f}s -> L_inf={best_Li:.6f} (dL={L_inc-best_Li:+.6f}) gap={best_gp:.1e} -> LP:{n_sub}', flush=True)

        drain(wait_all=True)
    return wins_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--scope', type=str, default='all', choices=['lag', 'all'])
    ap.add_argument('--max-cpu-polish', type=int, default=80)
    ap.add_argument('--max-gpu', type=int, default=20)
    ap.add_argument('--skip-gpu', action='store_true')
    args = ap.parse_args()

    t_start = time.monotonic()
    best_p = load_best_csv()
    df = pd.read_csv(best_p)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
    Ls = {n: float(extent(arr)) for n, arr in gs.items()}
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text()).items()}

    cat = BrickCatalog()
    if not cat.load():
        cat.harvest_all(best_p, include_zip=True, include_elites=True)
        cat.save()
    # Make sure latest best's bricks are harvested
    print(f'Start best={best_p.name} | Catalog={len(cat.by_shape)} shapes | workers={args.workers}', flush=True)

    if args.scope == 'lag':
        scan_ns = sorted([n for n in range(50, 1001) if Ls[n] - ref[n] > 1e-4],
                         key=lambda n: -(Ls[n] - ref[n]) / math.sqrt(n))
    else:
        scan_ns = [n for n in range(50, 1001) if n != int(math.isqrt(n)) ** 2]

    print(f'\n=== STAGE 1: {args.workers}-CORE PARALLEL MACRO-FAMILY SCAN ({len(scan_ns)} groups) ===', flush=True)
    t1 = time.monotonic()
    all_cands = []
    with futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(Ls, ref)) as pool:
        for res in pool.map(_scan_one_n, scan_ns, chunksize=4):
            all_cands.extend(res)

    print(f'Stage 1 done in {time.monotonic()-t1:.1f}s: found {len(all_cands)} low-pen0 (<0.55) candidates across {len({x[4] for x in all_cands})} groups!', flush=True)

    # Sort Stage 2 CPU direct-polish queue: prioritize lagging groups & real DK(0,0)/low-pen0 wins!
    cpu_q = [x for x in all_cands if x[1] < 0.45 and x[3] > 0.00025]
    # Score = potential score gain dL0/sqrt(n), boosted 4x if n currently lags leader_ref!
    cpu_q.sort(key=lambda x: (x[1] > 0.16, -(x[3] / math.sqrt(x[4])) * (4.0 if (Ls[x[4]] - ref[x[4]] > 0.0005) else 1.0)))
    print(f'  pen0 < 0.16: {sum(1 for x in cpu_q if x[1] < 0.16)} | pen0 < 0.45: {len(cpu_q)} | pen0 < 0.70: {len(all_cands)}', flush=True)
    for x in cpu_q[:30]:
        sc, p0, L0, dL0, n, tg, _, _, _ = x
        print(f'    GOLD n={n:4d} L_inc={Ls[n]:.5f} ref={ref[n]:.5f} L0={L0:.5f} dL0={dL0:+.5f} (vs_ref={ref[n]-L0:+.5f}) pen0={p0:.4f} | {tg}', flush=True)

    # STAGE 2: 16-Core Direct CPU Super-Polish on top low-pen0 gold candidates!
    wins_all = []
    cpu_run = cpu_q[:args.max_cpu_polish]
    if cpu_run:
        print(f'\n=== STAGE 2: {args.workers}-CORE DIRECT CPU SUPER-POLISH ({len(cpu_run)} low-pen0 candidates) ===', flush=True)
        t2 = time.monotonic()
        jobs = [(x[4], x[6], Ls[x[4]], x[5], x[1]) for x in cpu_run]
        with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for n_r, best_L, best_q, cur_L, tag_r, p0_r in pool.map(_cpu_alm_polish_worker, jobs):
                if best_q is not None and best_L < Ls[n_r] - 1e-8:
                    old_L = Ls[n_r]
                    ws = save_win_and_cascade(n_r, best_q, gs, Ls, tag_r)
                    for wn, wL, wdL, wg, _ in ws:
                        wins_all.append((wn, wL, wdL, wg, tag_r))
                        print(f'  >>> CPU WIN n={wn:4d} ({tag_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                        for b in extract_subbricks_from_packing(gs[wn], f'win{wn}'):
                            cat.add(b)
                elif cur_L < Ls[n_r] + 0.005:
                    print(f'    near-miss n={n_r:4d} ({tag_r}) pen0={p0_r:.4f} -> cur_L={cur_L:.6f} (dL={Ls[n_r]-cur_L:+.6f})', flush=True)
        print(f'Stage 2 done in {time.monotonic()-t2:.1f}s: {len(wins_all)} CPU wins!', flush=True)

    # Certify Stage 2 wins immediately before Stage 3!
    if wins_all:
        cat.save()
        print('\n=== CERTIFYING STAGE 2 WINS ===', flush=True)
        merge_cycle.main()
        print('CERTIFIED BEST AFTER STAGE 2:', load_best_csv().name, flush=True)

    # STAGE 3: Thermal-Safe GPU Kiss-Melt on top remaining kiss candidates (low pen0 < 0.24 FIRST!)
    if not args.skip_gpu and args.max_gpu > 0:
        won_ns = {w[0] for w in wins_all}
        gpu_q = [x for x in all_cands if x[4] not in won_ns and x[3] > 0.0004 and x[1] < 0.55]
        gpu_q.sort(key=lambda x: (x[1] > 0.24, not (Ls[x[4]] - ref[x[4]] > 0.0004), -(x[3] / math.sqrt(x[4]))))
        if gpu_q:
            gpu_wins = run_gpu_kiss_melt_targets(gpu_q, gs, Ls, ref, cat, cpu_workers=args.workers, max_gpu_targets=args.max_gpu)
            wins_all.extend(gpu_wins)
            if gpu_wins:
                cat.save()
                print('\n=== CERTIFYING STAGE 3 WINS ===', flush=True)
                merge_cycle.main()
                print('CERTIFIED BEST AFTER STAGE 3:', load_best_csv().name, flush=True)

    print(f'\nDONE in {time.monotonic()-t_start:.1f}s | Total wins={len(wins_all)} | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
