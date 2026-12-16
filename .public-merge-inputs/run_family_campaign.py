"""Master Local-Compute Family Discovery & Compression Campaign Driver.

Executes the 2-Phase World-Best Strategy on RTX 4070 Ti SUPER + 32-thread CPU:
  Phase A (Brick Factory): Synthesize & polish Pareto-dominating rectangular bricks
           (w, h, g) directly on GPU -> feed into persistent .brick_catalog/
  Phase B (7-Family Global Framework Sweep + Compression):
           Generate macroscopic structural families (DiagKiss-2B, Adjacent L-Band,
           4-Brick Pinwheel, Diag-3B, Rational Diagonal Ribbon, Central Cross/Plus,
           Single-Sign Bent-L, Karimi Sawtooth Slab) -> GPU Masked-Seam Warp-SA +
           Aniso-Shear Crush + Exact FP64 varL -> Multi-Core Super-Polisher
           (PHR-ALM + Kink-Free Free-Angle SLP + SVD Mechanism-Walk) ->
           Instant L-Shell Cascade + Brick Re-Harvest + Exact mpmath Dual Certification!
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent
for _p in (DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd

from long_ipm import extent
from family_bricks import (
    BrickCatalog, extract_subbricks_from_packing, load_best_csv,
    make_brick, rect_bbox, sat_max_overlap,
)
from family_gpu import FamilyGPUEngine
from family_polish import (
    save_win_and_cascade, super_polish_brick, super_polish_square,
)
from family_search import generate_all_families_for_n
import merge_cycle


def _polish_square_worker(job):
    n, arr, L_inc, tag, trust0 = job
    best_L, best_q = super_polish_square(arr, L_inc, trust0=trust0, do_mechwalk=True)
    return n, best_L, best_q, tag


def _polish_brick_worker(job):
    w, h, g, arr, tag = job
    f_pol, q_pol = super_polish_brick(arr, w, h, trust0=0.015)
    return w, h, g, f_pol, q_pol, tag


def run_brick_factory_wave(
    eng: FamilyGPUEngine,
    cat: BrickCatalog,
    Ls: Dict[int, float],
    ref: Dict[int, float],
    n_holes: int = 16,
    cpu_workers: int = 8,
) -> int:
    """Synthesize & polish new Pareto-dominating bricks for the highest-impact Pareto holes."""
    holes = cat.find_pareto_holes(Ls, ref, g_range=range(2, 16), w_range=range(5, 16), h_range=range(8, 24))
    # Prioritize holes across diverse (g, w, h) covering BOTH mid-n and high-n (N up to 280)!
    picked = []
    seen_g = {}
    for h_info in holes:
        g = h_info['g']
        if seen_g.get(g, 0) >= 3:
            continue
        seen_g[g] = seen_g.get(g, 0) + 1
        picked.append(h_info)
        if len(picked) >= n_holes:
            break

    print(f'\n=== PHASE A: GPU BRICK FACTORY WAVE ({len(picked)} Pareto holes) ===', flush=True)
    added_cnt = 0
    with futures.ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        pending = []
        for idx, h_info in enumerate(picked, 1):
            w, h, g, cur_f, tgt_f = h_info['w'], h_info['h'], h_info['g'], h_info['cur_f'], h_info['target_f']
            donors = []
            for dw in (-1, 0, 1):
                for dh in (-1, 0, 1):
                    for dg in (-1, 0, 1):
                        for key in [(w + dw, h + dh, g + dg), (h + dh, w + dw, g + dg)]:
                            if key in cat.by_shape:
                                donors.extend(cat.by_shape[key])
            # Calibrate target_f slightly below cur_f so we don't over-crush existing crystal donors!
            cal_tgt = max(tgt_f, cur_f - 0.025) if cur_f < 0.99 else tgt_f
            t0 = time.monotonic()
            res = eng.synthesize_brick_gpu(w, h, g, target_f=cal_tgt, seed_bricks=donors, B=256, sa_sweeps=7500)
            dt = time.monotonic() - t0
            best_gpu_f = res[0][0] if res else 9.9
            print(f'  [{idx:2d}/{len(picked)}] ({w:2d}x{h:2d} g={g:2d} N={w*h+g:3d}) cur_f={cur_f:.5f} gpu_best={best_gpu_f:.5f} ({cur_f-best_gpu_f:+.5f}) in {dt:.2f}s', flush=True)
            for fv, qv, tg in res[:2]:
                if fv < cur_f + 0.012:
                    pending.append((cur_f, pool.submit(_polish_brick_worker, (w, h, g, qv, f'gpu_{tg}'))))
            # Drain completed brick polishes
            still = []
            for old_f, fut in pending:
                if fut.done():
                    bw, bh, bg, fp, qp, tg = fut.result()
                    if fp < old_f - 1e-5:
                        b_new = make_brick(bw, bh, bg, qp, tag=tg, check_ov=True)
                        if cat.add(b_new):
                            added_cnt += 1
                            print(f'    >>> NEW PARETO BRICK ({bw}x{bh} g={bg}) {old_f:.5f} -> {fp:.5f} (gain={old_f-fp:+.5f}) [{tg}]', flush=True)
                else:
                    still.append((old_f, fut))
            pending = still

        for old_f, fut in pending:
            bw, bh, bg, fp, qp, tg = fut.result()
            if fp < old_f - 1e-5:
                b_new = make_brick(bw, bh, bg, qp, tag=tg, check_ov=True)
                if cat.add(b_new):
                    added_cnt += 1
                    print(f'    >>> NEW PARETO BRICK ({bw}x{bh} g={bg}) {old_f:.5f} -> {fp:.5f} (gain={old_f-fp:+.5f}) [{tg}]', flush=True)

    if added_cnt > 0:
        cat.save()
    print(f'=== Brick Factory Wave Done: +{added_cnt} new Pareto bricks (catalog={len(cat.by_shape)} shapes) ===', flush=True)
    return added_cnt


def run_family_sweep(
    eng: FamilyGPUEngine,
    cat: BrickCatalog,
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    target_ns: List[int],
    batch_size: int = 64,
    cpu_workers: int = 10,
) -> List[tuple]:
    """Run the 7-Family Macro-Structure Generator + GPU Masked-Seam Compression + Super-Polish on target_ns!"""
    by_g = cat.oriented_pareto_by_g(include_secondary=False)
    all_wins = []
    print(f'\n=== PHASE B: 7-FAMILY MACRO-STRUCTURE SWEEP ({len(target_ns)} targets, B<={batch_size}) ===', flush=True)

    with futures.ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        inflight = []

        def drain(wait_all: bool = False):
            nonlocal inflight, by_g
            keep = []
            for fut in inflight:
                if wait_all or fut.done():
                    try:
                        n_r, best_L, best_q, tag_r = fut.result()
                    except Exception as exc:
                        print(f'  [polish err] {exc}', flush=True)
                        continue
                    if best_q is not None and best_L < Ls[n_r] - 1e-8:
                        old_L = Ls[n_r]
                        wins = save_win_and_cascade(n_r, best_q, gs, Ls, tag_r)
                        for wn, wL, wdL, wg, wcsv in wins:
                            all_wins.append((wn, wL, wdL, wg, tag_r))
                            ref_diff = wL - ref.get(wn, wL)
                            print(f'  >>> CERTIFIED-READY WIN n={wn:4d} ({tag_r}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score_gain={wg:+.8f} vs_ref={ref_diff:+.6f}', flush=True)
                            # Flywheel: immediately carve bricks from the winning packing!
                            new_b = 0
                            for b in extract_subbricks_from_packing(gs[wn], f'win_n{wn}'):
                                if cat.add(b):
                                    new_b += 1
                            if new_b > 0:
                                by_g = cat.oriented_pareto_by_g(include_secondary=False)
                                print(f'      [Flywheel] Harvested +{new_b} new Pareto bricks from winning n={wn}!', flush=True)
                else:
                    keep.append(fut)
            inflight = keep

        for idx, n in enumerate(target_ns, 1):
            drain(wait_all=False)
            while len(inflight) >= cpu_workers * 2:
                time.sleep(0.2)
                drain(wait_all=False)
            L_inc = Ls[n]
            L_ref = ref.get(n, L_inc)
            t0 = time.monotonic()
            cands = generate_all_families_for_n(n, L_inc, by_g, max_total=batch_size)
            t_gen = time.monotonic() - t0
            if not cands:
                print(f'  [{idx:3d}/{len(target_ns)}] n={n:4d} L={L_inc:.5f} (gap={L_inc-L_ref:+.5f}) -> 0 seeds', flush=True)
                continue
            t1 = time.monotonic()
            res = eng.melt_and_compress_batch(cands, L_inc, sa_sweeps_mask=800, sa_sweeps_full=550, crush_rounds=8)
            t_gpu = time.monotonic() - t1
            best_gpu_L, best_gpu_q, best_gap, best_tag = res[0]
            dL_gpu = L_inc - best_gpu_L
            # Submit top candidates that beat or come within 0.0012 of L_inc (Kink-Free Free-SLP can pull >0.001!)
            n_sub = 0
            for L_c, q_c, g_c, tg_c in res[:3]:
                if L_c < L_inc + 0.0012:
                    inflight.append(pool.submit(_polish_square_worker, (n, q_c, L_inc, tg_c, 0.012)))
                    n_sub += 1
            print(f'  [{idx:3d}/{len(target_ns)}] n={n:4d} L={L_inc:.5f} (ref_gap={L_inc-L_ref:+.5f}) | gen={t_gen:.1f}s gpu={t_gpu:.1f}s ({len(cands)} seeds) | best={best_gpu_L:.6f} (dL={dL_gpu:+.6f}) [{best_tag}] -> LP:{n_sub}', flush=True)

        drain(wait_all=True)

    return all_wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--brick-holes', type=int, default=12)
    ap.add_argument('--n-targets', type=int, default=45)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--targets', type=str, default='')
    ap.add_argument('--skip-bricks', action='store_true')
    args = ap.parse_args()

    best_p = load_best_csv()
    print('Starting from certified best:', best_p.name, flush=True)
    df = pd.read_csv(best_p)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
    Ls = {n: float(extent(arr)) for n, arr in gs.items()}
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text()).items()}

    cat = BrickCatalog()
    if not cat.load():
        cat.harvest_all(best_p, include_zip=True, include_elites=True)
        cat.save()
    print(f'Loaded BrickCatalog: {len(cat.by_shape)} shapes', flush=True)

    eng = FamilyGPUEngine()

    if not args.skip_bricks and args.brick_holes > 0:
        run_brick_factory_wave(eng, cat, Ls, ref, n_holes=args.brick_holes, cpu_workers=min(8, args.workers))

    if args.targets:
        target_ns = [int(x) for x in args.targets.split(',') if x.strip()]
    else:
        # Build blended target list:
        #   - Top lagging groups (largest score gap vs leader_ref)
        #   - Top brick-opportunity groups (like 912, 973, 965, 911, 849, 584, 582, 336, 342, 967, 970)
        lag = sorted(
            [( (Ls[n] - ref[n]) / math.sqrt(n), n ) for n in range(50, 1001) if Ls[n] - ref[n] > 1e-4],
            reverse=True,
        )
        special = [912, 973, 911, 965, 849, 582, 584, 804, 499, 303, 341, 792, 602, 449, 853, 913, 585, 461, 919, 643, 859, 997, 703, 989, 981, 636, 530, 401, 967, 970]
        target_ns = []
        seen = set()
        for n in special:
            if n not in seen:
                seen.add(n); target_ns.append(n)
        for _, n in lag:
            if n not in seen:
                seen.add(n); target_ns.append(n)
            if len(target_ns) >= args.n_targets:
                break
        target_ns = target_ns[:args.n_targets]

    wins = run_family_sweep(eng, cat, gs, Ls, ref, target_ns, batch_size=args.batch, cpu_workers=args.workers)
    if wins:
        cat.save()
        print(f'\n=== CERTIFYING {len(wins)} NEW WINS VIA OFFICIAL DUAL-TRANSPORT MPMATH MERGE ===', flush=True)
        merge_cycle.main()
        new_best = load_best_csv()
        print('NEW CERTIFIED BEST:', new_best.name, flush=True)
    else:
        print('\nNo strict wins certified in this wave.', flush=True)


if __name__ == '__main__':
    main()
