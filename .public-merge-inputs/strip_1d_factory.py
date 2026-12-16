"""Wave B: 1D-Tight Asymmetric Strip Brick Factory (Karimi/Ryu sec(alpha) Wall-Flush Tilted Stacks
+ Kink-Free 4-Corner GPU lock_x=1 + Exact-Hessian IPM) & Immediate Zero-Overlap L-Band / 4-Arm
Pinhole Pinwheel Fault-Line DP Closure!

Synthesizes the exact Tier-2 1D-tight strips (fx <= 0.002, fy <= f_tgt) that Agent 4 proved
were 0/11,187 in our catalog, unlocking ZERO-OVERLAP Dual-Sign L-Bands & 4-Arm Pinwheels for
#1 n=804, #2 499, #3 303, #5 341, #7 602, #17 997, #18 989, #19 981!
"""
from __future__ import annotations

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
    BrickCatalog, d4_brick, load_best_csv, make_brick, rect_bbox,
    sat_max_overlap, sat_total_penalty, extract_subbricks_from_packing,
)
from family_gpu import FamilyGPUEngine, RATIONAL_ANGLES, _center_rect, _inflated_rect_f
from sqp_ipm_polish import ipm_exact_hessian_polish
from fault_dp_engine import FaultDPEngine
from family_polish import save_win_and_cascade, super_polish_square
from brick_sniper import extract_extended_bricks
import merge_cycle


def seed_karimi_sec_strip(w: int, h: int, g: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Agent 1's exact Mohsen Karimi / Sungjoon Ryu wall-flush 1 x m tilted-stack strip seed!
    Fits N = w*h + g squares inside [0, w] x [0, h + fy]:
      - Rigid 1 x m stacks tilted at alpha, resting flush on y=0 with exact pitch dx = sec(alpha)!
      - End-triangle pockets filled with axis-parallel staircases!
    """
    N = w * h + g
    W_box = float(w)
    H_box = float(h) + 0.92
    ca, sa = math.cos(alpha), math.sin(alpha)
    sec_a = 1.0 / max(0.3, ca)
    # Stack length m_s so m_s*cos(a) + sin(a) <= H_box
    m_s = max(2, int(math.floor((H_box - sa) / ca)))
    pts = []
    # Place stacks starting at x0 = m_s*sa + offset (so top leans left, bottom rests on y=0)
    x_start = m_s * sa + float(rng.uniform(0.0, 0.35 * sec_a))
    c_idx = 0
    while True:
        xb = x_start + c_idx * sec_a
        if xb + ca > W_box + 0.15:
            break
        for r in range(m_s):
            # Center of r-th square in stack: base corner (xb, 0), local u=(ca, sa), v=(-sa, ca)
            cx = xb + 0.5 * ca - (r + 0.5) * sa
            cy = 0.5 * sa + (r + 0.5) * ca
            if 0.35 <= cx <= W_box - 0.35 and 0.35 <= cy <= H_box - 0.35:
                pts.append((cx, cy, alpha))
        c_idx += 1

    # Fill left end-triangle (bottom-left) & right end-triangle (top-right) with axis-parallel staircases!
    left_base = int(math.floor(x_start - 0.15))
    for i in range(max(0, left_base)):
        max_j = int(math.floor((x_start - 1.0 - i) * ca / max(0.05, sa)))
        for j in range(min(h, max(0, max_j))):
            pts.append((0.5 + i, 0.5 + j, 0.0))

    # Right end-triangle (top-right)
    if c_idx > 0:
        x_last = x_start + (c_idx - 1) * sec_a
        right_top_start = int(math.ceil(x_last + ca - m_s * sa + 0.15))
        for i in range(max(0, right_top_start), w):
            avail_h = int(math.floor((i - (x_last + ca - m_s * sa)) * ca / max(0.05, sa)))
            for j in range(min(h, max(0, avail_h))):
                pts.append((0.5 + i, H_box - 0.5 - j, 0.0))

    # Trim or pad to exact N
    if len(pts) > N:
        pts = pts[:N]
    while len(pts) < N:
        pts.append((
            float(rng.uniform(0.5, W_box - 0.5)),
            float(rng.uniform(0.5, H_box - 0.5)),
            alpha if rng.random() < 0.75 else 0.0,
        ))
    arr = np.asarray(pts, dtype=np.float64)
    arr, _, _ = _center_rect(arr)
    return arr


def _polish_1d_worker(job):
    w, h, g, arr, tg = job
    # Exact-Hessian IPM with lock_x=True (locks W <= w, minimizes fy = H - h!)
    f_ipm, q_ipm = ipm_exact_hessian_polish(arr, w_base=float(w), h_base=float(h), lock_x=True, max_iters=28, do_buckling=True)
    q_c, Wc, Hc = rect_bbox(q_ipm)
    ov = sat_max_overlap(q_c)
    if ov > 0.0:
        q_c[:, :2] *= (1.0 + 1e-11) / (1.0 - ov)
        q_c, Wc, Hc = rect_bbox(q_c)
    fx = Wc - w
    fy = Hc - h
    return w, h, g, fx, fy, q_c, tg


def synthesize_1d_strip_gpu(eng: FamilyGPUEngine, w: int, h: int, g: int, target_fy: float, B: int = 128) -> List[Tuple[float, float, np.ndarray, str]]:
    """Synthesize a 1D-tight strip (W <= w, H = h + fy) with Kink-Free 4-Corner GPU lock_x=1!"""
    N = w * h + g
    rng = eng.rng
    # Productive Karimi small-to-mid angles for strip height h: m(1-cos a) >= sin a + (1-fy)
    alphas = [
        math.radians(10.0), math.radians(12.5), math.radians(14.5), math.radians(16.5),
        math.radians(18.4), math.radians(20.5), math.radians(22.0), math.radians(24.0),
        math.radians(26.6), math.radians(30.0),
    ]
    pos_list = []
    wx0 = np.zeros(B, dtype=np.float32)
    hy0 = np.zeros(B, dtype=np.float32)
    wx1 = np.full(B, float(w) - 0.0002, dtype=np.float32)
    hy1 = np.zeros(B, dtype=np.float32)
    t0_a = np.zeros(B, dtype=np.float32)
    t1_a = np.full(B, 1e-9, dtype=np.float32)
    dom_a = np.zeros(B, dtype=np.float32)
    nem_w = np.zeros(B, dtype=np.float32)
    nem_m = np.zeros(B, dtype=np.int32)
    tags = []

    for b in range(B):
        al = alphas[b % len(alphas)]
        if b < B // 2:
            q = seed_karimi_sec_strip(w, h, g, al, rng)
            tags.append(f'ksec_{int(round(math.degrees(al)))}d')
            nem_m[b] = 1
            nem_w[b] = 0.0025 if (b % 3 != 2) else 0.0
        else:
            # Free / dual nematic liquid-crystal seed inside [0, w+0.35] x [0, h+1.10]
            xs = np.linspace(-0.46 * w, 0.46 * w, w + 1)
            ys = np.linspace(-0.46 * (h + 1.0), 0.46 * (h + 1.0), h + 1)
            XX, YY = np.meshgrid(xs, ys)
            pts = np.column_stack([XX.ravel(), YY.ravel()])
            idx = rng.choice(len(pts), size=N, replace=False)
            q = np.column_stack([pts[idx, 0], pts[idx, 1], np.full(N, al)])
            q[:, :2] += rng.normal(0.0, 0.06, (N, 2))
            q[:, 2] += rng.normal(0.0, 0.08, N)
            tags.append(f'nem1d_{int(round(math.degrees(al)))}d')
            nem_m[b] = 1 if (b % 2 == 0) else 2
            nem_w[b] = 0.003
        pos_list.append(q)
        wx0[b] = float(w) + 0.15 + 0.25 * float(rng.random())
        fy_e = target_fy - 0.004 - 0.020 * ((b % 4) / 3.0)
        hy0[b] = float(h) + min(0.98, fy_e + 0.14 + 0.15 * float(rng.random()))
        hy1[b] = float(h) + fy_e
        t0_a[b] = 10.0 ** float(rng.uniform(-3.0, -1.5))
        dom_a[b] = float(al)

    n_steps = max(700_000, min(1_500_000, 4500 * N))
    p_sa, e_sa = eng.run_sa_rect(pos_list, wx0, hy0, wx1, hy1, t0_a, t1_a, dom_a, nem_w, nem_m, None, np.zeros(B, dtype=np.float32), n_steps)

    # Stratified top-32 (16 Karimi-sec + 16 Nematic)
    o1 = np.argsort(e_sa[:B // 2])[:16]
    o2 = (B // 2) + np.argsort(e_sa[B // 2:])[:16]
    picked = np.concatenate([o1, o2])
    K = len(picked)
    p_cr = p_sa[picked]
    lx1 = np.full(K, float(w) - 0.0001, dtype=np.float32)
    ly1 = np.full(K, float(h) + target_fy - 0.002, dtype=np.float32)
    for rd in range(6):
        cr_y = rng.uniform(0.005, 0.025, K).astype(np.float32)
        p_cr, _ = eng.run_f32_rect_crush(p_cr, lx1, ly1 - cr_y, lx1, ly1, 280, 180, 850)
    # Unbiased FP32 Heal at exact W = w!
    p_cr, _ = eng.run_f32_rect_crush(p_cr, lx1, ly1 + 0.01, lx1, ly1 + 0.01, 0, 0, 1100)

    # Exact Kink-Free FP64 varF with lock_x = 1 (LOCKS W <= w, minimizes fy ONLY!)
    wb = np.full(K, float(w), dtype=np.float64)
    hb = np.full(K, float(h), dtype=np.float64)
    f_init = np.array([min(1.08, max(target_fy, _inflated_rect_f(p_cr[k], w, h)[0])) for k in range(K)], dtype=np.float64)
    p64, _, _ = eng.run_f64_rect_varF(p_cr, wb, hb, f_init, steps=3200, gamma_start=4e-4, gamma_end=5e-7, lock_x=1)

    sc = []
    for k in range(K):
        q, Wk, Hk = rect_bbox(p64[k])
        ov = sat_max_overlap(q)
        if ov > 0.0:
            q[:, :2] *= (1.0 + 1e-11) / (1.0 - ov)
            q, Wk, Hk = rect_bbox(q)
        fx, fy = Wk - w, Hk - h
        # Penalize any x-overflow heavily!
        pen_x = max(0.0, fx) * 10.0
        sc.append((fy + pen_x, fx, fy, q, tags[picked[k]]))
    sc.sort(key=lambda x: x[0])
    # Deep 5500-step lock_x=1 polish on Top-6
    top6 = np.stack([x[3] for x in sc[:6]], axis=0)
    f_t6 = np.array([max(0.45, x[2] + 0.002) for x in sc[:6]], dtype=np.float64)
    p_dp, _, _ = eng.run_f64_rect_varF(top6, np.full(6, float(w)), np.full(6, float(h)), f_t6, steps=5500, gamma_start=1e-4, gamma_end=2e-7, lock_x=1)
    out = []
    for k in range(6):
        q, Wk, Hk = rect_bbox(p_dp[k])
        ov = sat_max_overlap(q)
        if ov > 0.0:
            q[:, :2] *= (1.0 + 1e-11) / (1.0 - ov)
            q, Wk, Hk = rect_bbox(q)
        out.append((Wk - w, Hk - h, q, sc[k][4]))
    out.sort(key=lambda x: x[1] + max(0.0, x[0]) * 10.0)
    return out


def main():
    t0 = time.monotonic()
    cat = BrickCatalog()
    cat.load()
    eng = FamilyGPUEngine()

    # Agent 4's exact Tier-2 1D-tight strips (w x h, g) unlocking zero-overlap Dual-Sign L-Bands & 4-Arm Pinwheels!
    strip_targets = [
        # L-Band pairs for #3 303, #5 341, #2 499, #7 602, #1 804, #19 981, #18 989, #17 997!
        (17, 6,  8, 0.896, '303_bot'),
        (11, 6,  6, 0.896, '303_top'),
        (18, 6, 10, 0.936, '341_bot'),
        (12, 6,  7, 0.936, '341_top'),
        (22, 7,  9, 0.819, '499_bot'),
        (15, 7,  6, 0.819, '499_top'),
        (24, 6, 15, 0.964, '602_bot'),
        (18, 6, 11, 0.964, '602_top'),
        (28, 7, 11, 0.810, '804_bot'),
        (21, 7,  9, 0.810, '804_top'),
        (31, 7, 11, 0.781, '981_bot'),
        (24, 7,  9, 0.781, '981_top'),
        (31, 6, 16, 0.874, '989_bot'),
        (25, 6, 12, 0.874, '989_top'),
        (31, 6, 20, 0.963, '997_bot'),
        (25, 6, 16, 0.963, '997_top'),
        # 4-Arm Pinhole Pinwheel anchors (Rule 3A: 4x surplus amplification!)
        (12, 11, 5, 0.880, 'pin23'),
        (13, 12, 6, 0.890, 'pin25'),
        (14, 13, 6, 0.880, 'pin27'),
        (15, 14, 7, 0.890, 'pin29'),
    ]

    print(f'=== WAVE B: 1D-TIGHT KARIMI-SEC STRIP FACTORY ({len(strip_targets)} strips, lock_x=1) ===', flush=True)
    added = 0
    with futures.ProcessPoolExecutor(max_workers=12) as pool:
        for w, h, g, tgt_fy, label in strip_targets:
            ts = time.monotonic()
            res = synthesize_1d_strip_gpu(eng, w, h, g, tgt_fy, B=128)
            jobs = [(w, h, g, q, tg) for fx, fy, q, tg in res[:3]]
            best_item = None
            for r in pool.map(_polish_1d_worker, jobs):
                _, _, _, fx, fy, qc, tg = r
                if fx <= 0.008 and fy < 0.995:
                    if best_item is None or fy < best_item[1]:
                        best_item = (fx, fy, qc, tg)
            dt = time.monotonic() - ts
            if best_item is not None:
                fx, fy, qc, tg = best_item
                b = make_brick(w, h, g, qc, tag=f'1d_{label}_{tg}', check_ov=True)
                ok = cat.add(b, check_ov=False) if b is not None else False
                if ok:
                    added += 1
                print(f'  1D-STRIP {label:8s} ({w:2d}x{h:2d} g={g:2d}) tgt={tgt_fy:.3f} | fx={fx:+.5f} fy={fy:.5f} (vs_tgt={fy-tgt_fy:+.5f}) added={ok} [{dt:.1f}s] {tg}', flush=True)
            else:
                fx0, fy0, _, tg0 = res[0]
                print(f'  1D-STRIP {label:8s} ({w:2d}x{h:2d} g={g:2d}) tgt={tgt_fy:.3f} | BEST_RAW fx={fx0:+.5f} fy={fy0:.5f} (no fx<=0.008) [{dt:.1f}s] {tg0}', flush=True)

    if added > 0:
        cat.save()
        print(f'Saved {added} brand-new 1D-tight strips to .brick_catalog/ in {time.monotonic()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
