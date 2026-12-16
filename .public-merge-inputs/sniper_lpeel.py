"""2D Sliding-Window Proportional Sub-Band Slicer + L-Peel + Thermal-Safe GPU Brick Factory.

Mathematical insight:
  A tight tilted band (w_d x h_d, g_d) with linear density rho = (w_d*h_d + g_d)/(h_d + f_d)
  can be sliced along ANY contiguous N-square window (even dh = 1..18!) or 2D L-peeled
  (dw >= 1 AND dh >= 1, e.g. 9x21g9 -> 8x20g9, or 8x20g10 -> 8x15g8!) to yield ZERO-OVERLAP
  sniper bricks with bounding-box f ~= f_donor immediately, then compressed to machine precision
  via Exact Rectangular PHR-ALM + Kink-Free Free-Angle SLP + Thermal-Safe GPU Brick Factory!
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

from long_ipm import extent
from family_bricks import (
    BrickCatalog, d4_brick, half_extent, load_best_csv, make_brick,
    rect_bbox, sat_max_overlap, sat_total_penalty,
)
from brick_sniper import (
    assemble_and_attack_groups, full_brick_polish, _polish_brick_worker,
)
import merge_cycle


def generate_2d_slice_and_lpeel_seeds(
    cat: BrickCatalog,
    w: int,
    h: int,
    g: int,
    target_f: float,
    max_seeds: int = 40,
) -> List[Tuple[float, np.ndarray, str]]:
    """Zero-overlap 2D sliding-window sub-band slicing & L-peeling from ALL 7,113+ catalog shapes!"""
    N = w * h + g
    f_cap = min(0.97, target_f + 0.045)
    cands: List[Tuple[float, np.ndarray, str]] = []

    def _eval_and_add(sub: np.ndarray, tag: str):
        if len(sub) != N:
            return
        q, W, H = rect_bbox(sub)
        f0 = max(W - w, H - h)
        if f0 < 1.55:
            cands.append((f0, q, tag))

    # Scan ALL catalog bricks in both orientations!
    for (bw, bh, bg), blist in cat.by_shape.items():
        b0 = blist[0]
        if b0['f'] > f_cap:
            continue
        orientations = [b0]
        if bw != bh:
            orientations.append(d4_brick(b0, 'T'))
        for bo in orientations:
            wd, hd, gd = bo['w'], bo['h'], bo['g']
            Nd = len(bo['arr'])
            if wd < w or hd < h or Nd < N:
                continue
            if wd - w > 6:
                continue
            arr = bo['arr']
            hr = half_extent(arr[:, 2])
            tag_d = f'{wd}x{hd}g{gd}'

            # CASE 1: Exact same width (wd == w, ANY hd >= h!) -> 1D contiguous N-square windows along Y!
            if wd == w:
                if Nd == N:
                    _eval_and_add(arr, f'eq_{tag_d}')
                else:
                    # Sort by y center AND by tilted-row coordinate (y - slope*x)
                    ang = ((arr[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
                    ta = ang[np.abs(ang) > 0.03]
                    sl_med = math.tan(float(np.median(ta))) if len(ta) >= 6 else 0.0
                    sort_keys = [
                        ('y', arr[:, 1]),
                        ('ylo', arr[:, 1] - hr),
                        ('yhi', arr[:, 1] + hr),
                    ]
                    if abs(sl_med) > 0.08:
                        sort_keys.append(('yt', arr[:, 1] - sl_med * arr[:, 0]))
                        sort_keys.append(('ytn', arr[:, 1] + sl_med * arr[:, 0]))
                    n_pos = Nd - N + 1
                    # Sample all starts if small, else evenly spaced + exact ends
                    starts = list(range(n_pos)) if n_pos <= 16 else sorted(set(
                        [0, 1, 2, n_pos - 3, n_pos - 2, n_pos - 1]
                        + [int(round(i * (n_pos - 1) / 11.0)) for i in range(12)]
                    ))
                    best_local = None
                    for kname, keyv in sort_keys:
                        ord_i = np.argsort(keyv)
                        for s in starts:
                            idx = ord_i[s:s + N]
                            sub = arr[idx]
                            W_s = float((sub[:, 0] + hr[idx]).max() - (sub[:, 0] - hr[idx]).min())
                            H_s = float((sub[:, 1] + hr[idx]).max() - (sub[:, 1] - hr[idx]).min())
                            f_s = max(W_s - w, H_s - h)
                            if best_local is None or f_s < best_local[0]:
                                best_local = (f_s, sub, f'winY_{tag_d}_{kname}_{s}')
                    if best_local is not None and best_local[0] < target_f + 0.50:
                        _eval_and_add(best_local[1], best_local[2])

            # CASE 2: Exact same height (hd == h, wd > w) -> 1D contiguous N-square windows along X!
            elif hd == h and wd > w:
                n_pos = Nd - N + 1
                starts = list(range(n_pos)) if n_pos <= 16 else sorted(set(
                    [0, 1, n_pos - 2, n_pos - 1]
                    + [int(round(i * (n_pos - 1) / 9.0)) for i in range(10)]
                ))
                best_local = None
                for kname, keyv in (('x', arr[:, 0]), ('xlo', arr[:, 0] - hr), ('xhi', arr[:, 0] + hr)):
                    ord_i = np.argsort(keyv)
                    for s in starts:
                        idx = ord_i[s:s + N]
                        sub = arr[idx]
                        W_s = float((sub[:, 0] + hr[idx]).max() - (sub[:, 0] - hr[idx]).min())
                        H_s = float((sub[:, 1] + hr[idx]).max() - (sub[:, 1] - hr[idx]).min())
                        f_s = max(W_s - w, H_s - h)
                        if best_local is None or f_s < best_local[0]:
                            best_local = (f_s, sub, f'winX_{tag_d}_{kname}_{s}')
                if best_local is not None and best_local[0] < target_f + 0.50:
                    _eval_and_add(best_local[1], best_local[2])

            # CASE 3: 2D L-Peel / 2D Sliding-Window (wd > w AND hd > h, e.g. 9x21g9 -> 8x20g9!)
            elif wd > w and hd > h and (wd - w) <= 3:
                W_d = bo['W']
                # Try x-slabs of width w + f_d + margin anchored at Left, Right, and interior!
                x_hi = arr[:, 0] + hr
                x_lo = arr[:, 0] - hr
                best_2d = None
                for margin in (0.04, 0.14, 0.28):
                    span_x = float(w) + bo['f'] + margin
                    x_starts = [0.0, max(0.0, W_d - span_x)]
                    if wd - w >= 2:
                        x_starts.append(0.5 * max(0.0, W_d - span_x))
                    for xs in x_starts:
                        m_x = (x_lo >= xs - 0.02) & (x_hi <= xs + span_x + 0.02)
                        sub_x = arr[m_x]
                        if len(sub_x) < N:
                            continue
                        hr_x = hr[m_x]
                        # Slide N-square window along Y inside this x-slab!
                        ord_y = np.argsort(sub_x[:, 1])
                        n_pos = len(sub_x) - N + 1
                        starts = list(range(n_pos)) if n_pos <= 12 else [0, n_pos // 4, n_pos // 2, 3 * n_pos // 4, n_pos - 1]
                        for s in starts:
                            idx = ord_y[s:s + N]
                            sub = sub_x[idx]
                            W_s = float((sub[:, 0] + hr_x[idx]).max() - (sub[:, 0] - hr_x[idx]).min())
                            H_s = float((sub[:, 1] + hr_x[idx]).max() - (sub[:, 1] - hr_x[idx]).min())
                            f_s = max(W_s - w, H_s - h)
                            if best_2d is None or f_s < best_2d[0]:
                                best_2d = (f_s, sub, f'lpeel_{tag_d}_x{xs:.1f}_s{s}')
                if best_2d is not None and best_2d[0] < target_f + 0.55:
                    _eval_and_add(best_2d[1], best_2d[2])

    cands.sort(key=lambda x: x[0])
    out = []
    seen = set()
    for f0, q, tg in cands:
        fp = (tg.split('_')[1], round(f0, 4))
        if fp in seen:
            continue
        seen.add(fp)
        out.append((f0, q, tg))
        if len(out) >= max_seeds:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--use-gpu', action='store_true')
    ap.add_argument('--extra-holes', type=int, default=15)
    args = ap.parse_args()

    t0 = time.monotonic()
    best_p = load_best_csv()
    df = pd.read_csv(best_p)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
    Ls = {n: float(extent(arr)) for n, arr in gs.items()}
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text()).items()}
    cat = BrickCatalog()
    cat.load()
    print(f'Start best={best_p.name} | Catalog={len(cat.by_shape)} shapes | gpu={args.use_gpu}', flush=True)

    # All core sniper bricks unlocking Top-20 lagging groups (BOTH ct=0 AND ct=1 high-f bricks!)
    targets = [
        (8, 15,  8, 0.816, [499]),          # #2 gap n=499 (-9.5mm!) - slice from our NEW 8x20g10 (0.7987)!!
        (7, 15,  8, 0.816, [499]),          # ct=1 partner for #2 gap n=499!
        (8, 20, 11, 0.808, [804]),          # ct=1 partner for #1 gap n=804 (paired with 8x20g10=0.7987 -> pen0~0.02!!)
        (9, 19, 11, 0.808, [804]),          # ct=1 partner for #1 gap n=804!
        (8, 21, 11, 0.808, [804]),          # ct=1 partner for #1 gap n=804!
        (8, 20,  9, 0.775, [859, 981]),     # unlocks BOTH n=859 (-7.6mm) & n=981 (-8.7mm) - L-peel from 9x21g9 (0.7647)!!
        (9, 21, 10, 0.778, [919, 859]),     # ct=1 partner for n=919 & n=859!
        (8, 20, 10, 0.794, [804]),          # #1 gap n=804 - push even below 0.7987!
        (6, 13,  9, 0.934, [341]),          # #5 gap n=341 (-6.9mm!)
        (5, 13,  9, 0.934, [341]),
        (5, 14,  4, 0.715, [636]),          # #10 gap n=636 (-9.4mm!)
        (6, 14,  4, 0.715, [636]),
        (6, 11,  7, 0.892, [303]),          # #3 gap n=303 (-6.0mm!)
        (5, 12,  7, 0.892, [303]),
        (7, 17, 13, 0.962, [602]),          # #7 gap n=602 (-6.6mm!)
        (6, 18, 13, 0.962, [602]),
        (7, 14,  8, 0.818, [499]),          # alt partner for n=499
        (9, 15,  9, 0.790, [585, 643]),     # n=585, n=643
        (8, 17,  9, 0.820, [643]),          # #16 gap n=643
        (9, 16,  9, 0.820, [643]),
        (10, 20, 9, 0.778, [919]),          # #15 gap n=919
        (10, 20, 10, 0.782, [919]),
        (11, 20, 18, 0.960, [997]),         # #18 gap n=997
        (10, 21, 18, 0.960, [997]),
        (9, 17, 13, 0.930, [703]),          # #19 gap n=703
        (10, 21, 14, 0.872, [989]),         # #20 gap n=989
        (11, 20, 14, 0.872, [989]),
    ]

    if args.extra_holes > 0:
        holes = cat.find_pareto_holes(Ls, ref)[:args.extra_holes]
        seen_k = {(min(w, h), max(w, h), g) for w, h, g, _, _ in targets}
        for hd in holes:
            k = (min(hd['w'], hd['h']), max(hd['w'], hd['h']), hd['g'])
            if k not in seen_k and hd['N'] <= 260:
                seen_k.add(k)
                targets.append((k[0], k[1], hd['g'], hd['target_f'], hd['sample_ns']))

    eng = None
    if args.use_gpu:
        from family_gpu import FamilyGPUEngine
        eng = FamilyGPUEngine()

    print(f'\n=== 2D SUB-BAND SLICER + L-PEEL SNIPER ({len(targets)} bricks) ===', flush=True)
    unlocked_ns = set()
    for w, h, g, tgt_f, uns in targets:
        if w > h:
            w, h = h, w
        key = (w, h, g)
        old_f = cat.by_shape[key][0]['f'] if key in cat.by_shape else 1.0
        ts = time.monotonic()
        seeds = generate_2d_slice_and_lpeel_seeds(cat, w, h, g, tgt_f, max_seeds=36)
        best_f, best_q, best_tg = old_f, None, ''

        if seeds:
            jobs = [(w, h, tgt_f, arr, tg) for _, arr, tg in seeds]
            with futures.ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
                for fv, qv, tg in pool.map(_polish_brick_worker, jobs):
                    if fv < best_f - 1e-7:
                        best_f, best_q, best_tg = fv, qv, tg

        # If still above target and GPU enabled, run compact B=64 GPU Brick Factory!
        if args.use_gpu and eng is not None and best_f > tgt_f - 0.001:
            donors = []
            if best_q is not None:
                bc = make_brick(w, h, g, best_q, tag='lpeel_seed', check_ov=False)
                if bc is not None:
                    donors.append(bc)
            for _, arr_s, tg_s in seeds[:6]:
                bs = make_brick(w, h, g, arr_s, tag=tg_s, check_ov=False)
                if bs is not None:
                    donors.append(bs)
            g_res = eng.synthesize_brick_gpu(w, h, g, target_f=tgt_f, seed_bricks=donors, B=64, sa_sweeps=6000)
            g_jobs = [(w, h, tgt_f, qg, f'gpu_{tg}') for _, qg, tg in g_res[:4]]
            if g_jobs:
                with futures.ProcessPoolExecutor(max_workers=min(4, len(g_jobs))) as pool:
                    for fv, qv, tg in pool.map(_polish_brick_worker, g_jobs):
                        if fv < best_f - 1e-7:
                            best_f, best_q, best_tg = fv, qv, tg

        dt = time.monotonic() - ts
        if best_q is not None and best_f < old_f - 1e-6:
            nb = make_brick(w, h, g, best_q, tag=f'lp_{best_tg}', check_ov=True)
            if nb is not None:
                cat.add(nb, check_ov=False)
                cat.save()
                unlocked_ns.update(uns)
        print(f'  LPEEL ({w:2d}x{h:2d} g={g:2d} N={w*h+g:3d}) tgt={tgt_f:.4f} | old={old_f:.5f} -> new={best_f:.5f} (gain={old_f-best_f:+.5f}) [{len(seeds)} sliced, {dt:.1f}s] {best_tg}', flush=True)

    # Assemble & attack ALL top lagging groups with CPU + GPU kiss-melt!
    attack_ns = sorted(unlocked_ns | {804, 499, 303, 341, 602, 636, 859, 981, 853, 913, 582, 449, 973, 912, 585, 461, 919, 643, 997, 703, 989})
    assemble_and_attack_groups(attack_ns, cat, gs, Ls, ref, workers=args.workers, use_gpu=args.use_gpu, eng=eng)
    print(f'\n2D-SLICER L-PEEL CAMPAIGN DONE in {time.monotonic()-t0:.1f}s | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
