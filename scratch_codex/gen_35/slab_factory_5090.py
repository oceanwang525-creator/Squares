"""Campaign 35A: RTX 5090 m^2+1 Full-Span Tilted Slab Factory (n=401, 530, 577, 626, 677, 785, 842, 901, 962).

Fixes the historic w_slab=8..12 blind spot by searching the true winning width regime
w in 14..20 seeded by real donor slabs extracted from (442, 577, 626, 730, 842) +
exact sliding-lane boundary-interlocked tilted slabs + B=512 RTX 5090 Warp-SA +
12-round FP32 Aniso-Shear Crush + 2-Stage FP64 varF + Exact-Hessian IPM + Sparse SOC +
Official 1000x2 Dual Certification & L-Shell Cascade!
"""
from __future__ import annotations
import json, math, os, sys, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linprog
import warnings

# Pin HiGHS to single thread before any LP solve
from scipy.optimize import OptimizeWarning
with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, rect_bbox, half_extent, sat_max_overlap, sat_total_penalty, make_brick, d4_brick
from family_gpu import FamilyGPUEngine, _center_rect, _inflated_rect_f, seed_liquid_crystal_brick
from family_search import _sliding_lane_lattice
from sqp_ipm_polish import ipm_exact_hessian_polish
from corner_soc_sparse import run_sparse_soc, _precision_clearance
from cert_publish import CertifiedBookManager


def extract_m2p1_donor_slabs(mgr: CertifiedBookManager) -> List[Tuple[int, int, float, np.ndarray, str]]:
    """Extract exact flat-walled (w, h, f, arr, tag) bricks from all m^2+1 solutions in the current book."""
    slabs = []
    for m in range(20, 32):
        n = m * m + 1
        q, W, H = rect_bbox(mgr.gs[n])
        L = max(W, H)
        f = L - m
        a = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        he = half_extent(a)
        tilt = np.abs(a) >= 0.035
        if not np.any(tilt):
            continue
        x0, x1 = float((q[tilt, 0] - he[tilt]).min()), float((q[tilt, 0] + he[tilt]).max())
        y0, y1 = float((q[tilt, 1] - he[tilt]).min()), float((q[tilt, 1] + he[tilt]).max())
        L_cols = int(math.floor(x0 + 1e-4))
        R_cols = int(math.floor(L - x1 + 1e-4))
        B_rows = int(math.floor(y0 + 1e-4))
        T_rows = int(math.floor(L - y1 + 1e-4))
        w_s = m - L_cols - R_cols
        h_s = m - B_rows - T_rows
        in_box = (
            (q[:, 0] >= L_cols + 0.01) & (q[:, 0] <= L - R_cols - 0.01) &
            (q[:, 1] >= B_rows + 0.01) & (q[:, 1] <= L - T_rows - 0.01)
        )
        sub = q[in_box].copy()
        if len(sub) == w_s * h_s + 1:
            sub, _, _ = _center_rect(sub)
            # Standardize orientation so h_s >= w_s
            if w_s > h_s:
                sub = sub[:, [1, 0, 2]].copy()
                sub[:, 2] = -sub[:, 2]
                w_s, h_s = h_s, w_s
            slabs.append((w_s, h_s, f, sub, f'm{m}_{w_s}x{h_s}'))
    return slabs


def morph_donor_slab(arr_src: np.ndarray, ws: int, hs: int, wt: int, ht: int,
                     f_tgt: float, rng: np.random.Generator) -> np.ndarray:
    """Morph a real (ws, hs, g=1) tilted slab into exact-cardinality (wt, ht, g=1) seed!
    Uses centered coordinate affine stretch + exact row/column crop or tilted-crystal infill.
    """
    N_tgt = wt * ht + 1
    q = arr_src.copy()
    if rng.random() < 0.5:
        q[:, 0] = -q[:, 0]; q[:, 2] = -q[:, 2]
    if rng.random() < 0.5:
        q[:, 1] = -q[:, 1]; q[:, 2] = -q[:, 2]
    Wt, Ht = wt + f_tgt, ht + f_tgt
    Ws, Hs = ws + f_tgt, hs + f_tgt
    # Option A (when |N_src - N_tgt| is small or shrinking): crop by window or stretch slightly
    if len(q) >= N_tgt:
        # Pick the N_tgt squares minimizing overflow outside [-Wt/2, Wt/2] x [-Ht/2, Ht/2]
        # with slight random shift so different end-caps get tested!
        dx = float(rng.uniform(-0.5 * max(0.0, Ws - Wt) - 0.25, 0.5 * max(0.0, Ws - Wt) + 0.25))
        dy = float(rng.uniform(-0.5 * max(0.0, Hs - Ht) - 0.25, 0.5 * max(0.0, Hs - Ht) + 0.25))
        he = half_extent(q[:, 2])
        ox = np.maximum(0.0, np.abs(q[:, 0] - dx) + he - 0.5 * Wt)
        oy = np.maximum(0.0, np.abs(q[:, 1] - dy) + he - 0.5 * Ht)
        ov = np.maximum(ox, oy) + 0.1 * (ox + oy) + rng.uniform(0.0, 0.03, len(q))
        keep = np.argsort(ov)[:N_tgt]
        out = q[keep].copy()
        out[:, 0] -= dx
        out[:, 1] -= dy
    else:
        # Growing: keep entire donor slab and fill extra columns/rows along boundary with orthogonal/tilted squares
        need = N_tgt - len(q)
        extra = []
        # Try placing extra columns on right/left if wt > ws, or rows on top/bottom if ht > hs
        a_med = float(np.median(q[np.abs(q[:, 2]) > 0.04, 2])) if np.any(np.abs(q[:, 2]) > 0.04) else math.atan2(2, 5)
        q_sh = q.copy()
        q_sh[:, 0] -= 0.5 * (wt - ws)
        q_sh[:, 1] -= 0.5 * (ht - hs)
        # Candidate orth grid covering [-Wt/2, Wt/2] x [-Ht/2, Ht/2]
        xs = np.linspace(-0.5 * Wt + 0.5, 0.5 * Wt - 0.5, max(wt, 2))
        ys = np.linspace(-0.5 * Ht + 0.5, 0.5 * Ht - 0.5, max(ht, 2))
        gx, gy = np.meshgrid(xs, ys)
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        dists, _ = cKDTree(q_sh[:, :2]).query(grid, k=1)
        order = np.argsort(-dists)
        picked = grid[order[:need]]
        ang_new = np.where(rng.random(len(picked)) < 0.5, 0.0, a_med)
        out = np.vstack([q_sh, np.column_stack([picked, ang_new])])
    out, _, _ = _center_rect(out)
    return out


def seed_sliding_slab(wt: int, ht: int, f_tgt: float, theta: float, rng: np.random.Generator,
                      orth_margin_x: int = 0) -> np.ndarray:
    """Build boundary-hugging sliding-lane tilted crystal + corner orth triangles of exact count wt*ht + 1."""
    N_tgt = wt * ht + 1
    W_box = wt + f_tgt + 0.08
    H_box = ht + f_tgt + 0.08
    lmode = int(rng.integers(0, 4))
    lat = _sliding_lane_lattice(max(W_box, H_box), theta, W_box - orth_margin_x, H_box,
                                x_lo=0.0, y_lo=0.0, lane_shift_mode=lmode)
    pts = list(lat)
    # Add orth columns on right if requested
    for i in range(orth_margin_x):
        for j in range(ht):
            pts.append((W_box - 0.5 - i, 0.5 + j + 0.5 * f_tgt, 0.0))
    arr = np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)
    # Fill voids near corners with orthogonal squares!
    if len(arr) < N_tgt:
        cand_orth = []
        for i in range(wt + 1):
            for j in range(ht + 1):
                for ox in (i + 0.5, W_box - 0.5 - i):
                    for oy in (j + 0.5, H_box - 0.5 - j):
                        if 0.5 <= ox <= W_box - 0.5 and 0.5 <= oy <= H_box - 0.5:
                            cand_orth.append((ox, oy, 0.0))
        co = np.unique(np.round(np.asarray(cand_orth), 4), axis=0)
        if len(arr) > 0:
            d, _ = cKDTree(arr[:, :2]).query(co[:, :2], k=1)
            co = co[np.argsort(-d)]
        need = N_tgt - len(arr)
        add = co[:need]
        arr = np.vstack([arr, add]) if len(arr) else add
        while len(arr) < N_tgt:
            arr = np.vstack([arr, [[rng.uniform(0.5, W_box - 0.5), rng.uniform(0.5, H_box - 0.5), theta]]])
    elif len(arr) > N_tgt:
        # Keep N_tgt most-interior squares
        he = half_extent(arr[:, 2])
        margin = np.minimum(
            np.minimum(arr[:, 0] - he, W_box - he - arr[:, 0]),
            np.minimum(arr[:, 1] - he, H_box - he - arr[:, 1]),
        )
        arr = arr[np.argsort(-margin)[:N_tgt]]
    arr, _, _ = _center_rect(arr)
    return arr


def embed_slab_into_square(slab_arr: np.ndarray, w: int, h: int, m: int) -> np.ndarray:
    """Embed a verified (w, h, g=1) brick inside (w+f) x (h+f) into an m x m square (m >= max(w, h))
    by appending (m-w) orth columns and (m-h) orth rows -> exact count m^2 + 1!
    """
    q, W, H = rect_bbox(slab_arr)
    f = max(W - w, H - h)
    L = m + f
    pts = [q]
    # Add (m - w) pure orthogonal columns on right [W, W + (m-w)] x [0, h]
    if m > w:
        cols = []
        for i in range(m - w):
            for j in range(h):
                cols.append((L - 0.5 - i, 0.5 + j, 0.0))
        pts.append(np.asarray(cols, dtype=np.float64))
    # Add (m - h) pure orthogonal rows on top [0, m] x [H, H + (m-h)]
    if m > h:
        rows = []
        for j in range(m - h):
            for i in range(m):
                rows.append((0.5 + i, L - 0.5 - j, 0.0))
        pts.append(np.asarray(rows, dtype=np.float64))
    out = np.vstack(pts)
    assert len(out) == m * m + 1, f'Expected {m*m+1}, got {len(out)}'
    out, _, _ = _center_rect(out)
    return out


def synthesize_slab_5090(
    feng: FamilyGPUEngine,
    w: int,
    h: int,
    target_f: float,
    donor_slabs: List[Tuple[int, int, float, np.ndarray, str]],
    B: int = 512,
    sa_sweeps: int = 7500,
) -> List[Tuple[float, np.ndarray, str]]:
    """RTX 5090 B=512 dedicated slab synthesizer for (w, h, g=1) targeting f <= target_f."""
    N = w * h + 1
    assert N <= 1024
    rng = feng.rng
    slab_angles = [math.radians(d) for d in (19.5, 20.2, 20.8, 21.3, 21.8014, 22.3, 22.8, 23.5, 24.5, 26.565)]

    seeds_pos = []
    wx0 = np.zeros(B, dtype=np.float32)
    hy0 = np.zeros(B, dtype=np.float32)
    wx1 = np.zeros(B, dtype=np.float32)
    hy1 = np.zeros(B, dtype=np.float32)
    t0 = np.zeros(B, dtype=np.float32)
    t1 = np.zeros(B, dtype=np.float32)
    dom_a = np.zeros(B, dtype=np.float32)
    nem_w = np.zeros(B, dtype=np.float32)
    nem_m = np.zeros(B, dtype=np.int32)
    sprob = np.zeros(B, dtype=np.float32)
    tags = []

    # Sort donor slabs by closeness to (w, h)
    sorted_donors = sorted(donor_slabs, key=lambda d: abs(d[0] - w) + abs(d[1] - h))

    for b in range(B):
        th = slab_angles[b % len(slab_angles)]
        reg = (b * 4) // B
        f_end = target_f - 0.001 - 0.012 * ((b % 4) / 3.0)
        if reg == 0 and sorted_donors:
            # Regime 0 (128 chains): Morphed real m^2+1 donor slabs!
            ws, hs, fs, q_d, dtag = sorted_donors[b % min(len(sorted_donors), 6)]
            q = morph_donor_slab(q_d, ws, hs, w, h, f_end, rng)
            f_st = min(0.88, f_end + 0.04 + 0.14 * rng.random())
            t0[b] = 10.0 ** rng.uniform(-3.3, -1.7)
            t1[b] = 1e-9
            dom_a[b] = th
            nem_m[b] = 1 if (b % 3 != 2) else 0
            nem_w[b] = 0.0015 if nem_m[b] else 0.0
            tags.append(f'morph_{dtag}')
        elif reg == 1 or (reg == 0):
            # Regime 1 (128 chains): Sliding-lane rational-angle tilted slabs (19.5..26.6 deg) + orth corners!
            om = (b % 3) if w >= 15 else 0
            q = seed_sliding_slab(w, h, f_end, th, rng, orth_margin_x=om)
            f_st = min(0.90, f_end + 0.05 + 0.16 * rng.random())
            t0[b] = 10.0 ** rng.uniform(-3.0, -1.5)
            t1[b] = 1e-9
            dom_a[b] = th
            nem_m[b] = 1 if (b % 4 != 3) else 2
            nem_w[b] = 0.0028 if (b % 5 != 4) else 0.0
            tags.append(f'slide_{math.degrees(th):.1f}d')
        elif reg == 2:
            # Regime 2 (128 chains): Nematic liquid-crystal (single-tilt + orth bias at 20..23 deg!)
            nm = 1 if (b % 3 != 2) else 2
            q = seed_liquid_crystal_brick(w, h, 1, th, nm, rng)
            f_st = min(0.92, f_end + 0.10 + 0.18 * rng.random())
            q[:, 0] *= (w + f_st) / (w + 1.15)
            q[:, 1] *= (h + f_st) / (h + 1.15)
            t0[b] = 10.0 ** rng.uniform(-2.6, -1.4)
            t1[b] = 1e-9
            dom_a[b] = th
            nem_m[b] = nm
            nem_w[b] = 0.0032
            tags.append(f'nem{nm}_{math.degrees(th):.1f}d')
        else:
            # Regime 3 (128 chains): Free / weak-nematic adiabatic crystal discovery
            q = seed_liquid_crystal_brick(w, h, 1, th, 0, rng)
            f_st = min(0.94, f_end + 0.12 + 0.18 * rng.random())
            q[:, 0] *= (w + f_st) / (w + 1.15)
            q[:, 1] *= (h + f_st) / (h + 1.15)
            t0[b] = 10.0 ** rng.uniform(-2.6, -1.4)
            t1[b] = 1e-9
            dom_a[b] = th
            nem_m[b] = 1 if (b % 2 == 0) else 0
            nem_w[b] = 0.0012 if nem_m[b] else 0.0
            tags.append('free_lc')
        wx0[b] = w + f_st; hy0[b] = h + f_st
        wx1[b] = w + f_end; hy1[b] = h + f_end
        seeds_pos.append(q)

    # Phase 1: Single-Wave B=512 RTX 5090 Rectangular Warp-SA!
    n_steps = max(1_400_000, min(3_200_000, sa_sweeps * N))
    sa_pos, sa_e = feng.run_sa_rect(
        seeds_pos, wx0, hy0, wx1, hy1, t0, t1, dom_a, nem_w, nem_m, None, sprob, n_steps
    )

    # Pick top 24 per regime -> K = 96 for FP32 Aniso-Shear Crush!
    picked = []
    q_size = B // 4
    for reg in range(4):
        sub_idx = np.arange(reg * q_size, (reg + 1) * q_size)
        order = sub_idx[np.argsort(sa_e[sub_idx])][:24]
        picked.extend(order.tolist())
    K = len(picked)
    p_arr = sa_pos[picked]
    p_tags = [tags[i] for i in picked]

    # Phase 2: 10-round Verlet-FP32 Rectangular Aniso-Shear Crush + Unbiased Heal!
    lx1 = np.full(K, float(w + target_f - 0.003), dtype=np.float32)
    ly1 = np.full(K, float(h + target_f - 0.003), dtype=np.float32)
    for rd in range(10):
        sh = rng.uniform(-0.032, 0.032, size=K).astype(np.float32)
        cr = rng.uniform(0.004, 0.025, size=K).astype(np.float32)
        p_arr, _ = feng.run_f32_rect_crush(p_arr, lx1 - cr + sh, ly1 - cr - sh, lx1, ly1, 300, 200, 850)
    lx_h = np.full(K, float(w + target_f + 0.001), dtype=np.float32)
    ly_h = np.full(K, float(h + target_f + 0.001), dtype=np.float32)
    p_arr, _ = feng.run_f32_rect_crush(p_arr, lx_h, ly_h, lx_h, ly_h, 0, 0, 1400)

    # Phase 3a: Exact FP64 varF broad screen (K=96)
    wb = np.full(K, float(w), dtype=np.float64)
    hb = np.full(K, float(h), dtype=np.float64)
    f_init = np.array([min(target_f + 0.16, _inflated_rect_f(p_arr[k], w, h)[0]) for k in range(K)], dtype=np.float64)
    p64, _, _ = feng.run_f64_rect_varF(p_arr, wb, hb, f_init, steps=3000, gamma_start=0.0005, gamma_end=4e-7)

    scored = []
    for k in range(K):
        f_inf, _, q_inf = _inflated_rect_f(p64[k], w, h)
        scored.append((f_inf, k, q_inf))
    scored.sort(key=lambda x: x[0])

    # Phase 3b: Laser-precision 8500-step FP64 varF on top 16!
    top_k = [x[1] for x in scored[:16]]
    p_top = p64[top_k]
    f_top = np.array([scored[i][0] for i in range(len(top_k))], dtype=np.float64)
    p_deep, _, _ = feng.run_f64_rect_varF(
        p_top, np.full(len(top_k), float(w)), np.full(len(top_k), float(h)), f_top,
        steps=8500, gamma_start=1.2e-4, gamma_end=1.5e-7,
    )

    out = []
    for idx_i, orig_k in enumerate(top_k):
        f_inf, _, q_inf = _inflated_rect_f(p_deep[idx_i], w, h)
        out.append((f_inf, q_inf, p_tags[orig_k]))
    out.sort(key=lambda x: x[0])
    return out


def main():
    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    cat = BrickCatalog()
    cat.load()
    feng = FamilyGPUEngine()
    donors = extract_m2p1_donor_slabs(mgr)
    print(f'Extracted {len(donors)} real m^2+1 donor slabs: {[(d[0], d[1], round(d[2], 5), d[4]) for d in donors]}', flush=True)

    # Target m^2+1 campaign schedule: (m, list of w widths to attack)
    # Ordered by highest score gap!
    targets = [
        # #9 n=530 (23^2+1): L=23.523139, ref=23.517295 (-5.84mm, gap=0.000254) + cascades to n=577 (-0.97mm)!
        (23, [13, 14, 15, 16, 17, 18]),
        # #4 n=401 (20^2+1): L=20.532232, ref=20.526143 (-6.09mm, gap=0.000304)
        (20, [13, 14, 15, 16, 17, 18, 19, 20]),
        # n=785 (28^2+1): L=28.509133, ref=28.505950 (-3.18mm, gap=0.000114)
        (28, [14, 15, 16, 17, 18]),
        # n=842 (29^2+1): L=29.503247, ref=29.502143 (-1.10mm) + cascades to 901 & 962!
        (29, [14, 15, 16, 17]),
        # n=677 (26^2+1): L=26.511703, ref=26.510284 (-1.42mm, gap=0.000055)
        (26, [14, 15, 16, 17]),
        # n=626 (25^2+1): L=25.511703, ref=25.511059 (-0.64mm)
        (25, [14, 15, 16, 17]),
    ]

    summary = []
    catalog_dirty = False
    for m, widths in targets:
        if (ROOT / 'STOP_CODEX.txt').exists():
            break
        n = m * m + 1
        f_inc = mgr.Ls[n] - m
        f_ref = mgr.ref[n] - m
        print(f'\n=== TARGET n={n} ({m}^2+1) | f_inc={f_inc:.6f} | f_ref={f_ref:.6f} | gap={f_inc-f_ref:+.6f} ===', flush=True)
        for w in widths:
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            t0 = time.monotonic()
            res = synthesize_slab_5090(feng, w, m, target_f=f_ref, donor_slabs=donors, B=512, sa_sweeps=7500)
            dt = time.monotonic() - t0
            best_f_gpu = res[0][0]
            print(f'  ({w}x{m} g=1 N={w*m+1}) GPU best_f={best_f_gpu:.6f} (vs f_inc={f_inc:.6f}, df={f_inc-best_f_gpu:+.6f}) '
                  f'in {dt:.1f}s [{res[0][2]}]', flush=True)

            # Polish top 3 promising GPU outputs with Exact-Hessian IPM!
            win_cands = []
            for rank_i, (fg, qg, tg) in enumerate(res[:3]):
                if fg > f_inc + 0.0045:
                    continue
                fp, qp = ipm_exact_hessian_polish(qg, w_base=float(w), h_base=float(m), max_iters=28, do_buckling=True)
                if qp is not None and fp < fg:
                    fg, qg = fp, qp
                print(f'    polished[{rank_i}] f={fg:.6f} (vs f_inc={f_inc:.6f}, df={f_inc-fg:+.6f}) [{tg}]', flush=True)
                # Save to brick catalog if Pareto improvement!
                nb = make_brick(w, m, 1, qg, tag=f'g35slab_{tg[:10]}', check_ov=True)
                if nb is not None and cat.add(nb, check_ov=False):
                    catalog_dirty = True
                    print(f'    + Added brick ({w}x{m} g=1) f={nb["f"]:.6f} to BrickCatalog!', flush=True)
                    donors.append((w, m, nb['f'], nb['arr'].copy(), f'g35_{w}x{m}'))
                # If within +0.0005 of f_inc (or better!), embed into m^2+1 and run full-box Sparse SOC!
                if fg < f_inc + 0.0006:
                    full_q = embed_slab_into_square(qg, w, m, m)
                    try:
                        pol = run_sparse_soc(full_q, steps=24, budget=15.0,
                                             initial_radius=0.00035, max_rad=0.0012, finish=True)
                        if pol is not None:
                            full_q = pol
                    except Exception:
                        pass
                    full_q, L_full = _precision_clearance(full_q)
                    print(f'    embedded n={n} L={L_full:.9f} (vs inc={mgr.Ls[n]:.9f}, dL={mgr.Ls[n]-L_full:+.9f})', flush=True)
                    if L_full < mgr.Ls[n] - 1e-11:
                        win_cands.append((n, full_q, f'slab{w}x{m}_{tg[:12]}'))
            if win_cands:
                rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen35a', cascade_lshell=True, polish_cascade=True)
                if rep:
                    summary.append(rep)
                    f_inc = mgr.Ls[n] - m  # refresh f_inc after win!
            summary.append(dict(n=n, m=m, w=w, gpu_f=best_f_gpu, f_inc=f_inc, sec=round(dt, 1)))

    if catalog_dirty:
        cat.save()
        print('Saved updated BrickCatalog!', flush=True)
    out_log = HERE / 'campaign35a_slab_summary.json'
    out_log.write_text(json.dumps(dict(elapsed_sec=round(time.monotonic()-t_start, 1),
                                       final_book=mgr.path.name,
                                       final_worse=str(mgr.worse_score),
                                       results=summary), indent=2), encoding='utf8')
    print(f'\nCampaign 35A DONE in {time.monotonic()-t_start:.1f}s | best={mgr.path.name} ({mgr.worse_score})', flush=True)


if __name__ == '__main__':
    main()
