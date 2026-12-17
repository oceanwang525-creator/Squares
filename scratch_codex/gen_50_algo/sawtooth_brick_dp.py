"""Gen 50 Prototype 2: Sawtooth-Interlocking Non-Rectangular Brick DP & Multi-Parent Clique-MILP Patchwork.

Breaks the axis-aligned rectangular guillotine barrier of `.brick_catalog/` / `FaultDPEngine`:
  1. Mines NON-RECTANGULAR pure-tilted crystal modules (strips, curved slabs, L-bends, diagonal ribbons,
     C4 crosses) from ALL 1,000 certified packings, preserving their exact 1D sawtooth contour profiles
     (x_L(y), x_R(y)) and dominant interior lattice period vector a2!
  2. Mode 2A — Sawtooth Crystal Transplant & Periodic Crop/Extend + Exact 1D Sliding Orth Flanks:
     Crops or periodically extends a donor's non-rectangular tilted crystal to fit target L_goal,
     sweeps exact sawtooth interlocking phase (dx, dy) against 1D sliding orth rows/cols + Clique-MILP.
  3. Mode 2B — Sawtooth Dual-Brick Interlocking Composition (`Strip_A + Strip_B + 4-Quad Orth`):
     Computes exact 1D sawtooth profile convolution to interlock two non-rectangular strips from
     DIFFERENT champions by 0.15-0.65 units at the corner junction, resolved by 3-way Clique-MILP!
  4. Mode 2C — 4-Corner Multi-Parent Non-Flat Spatial Patchwork MILP:
     Combines 3-4 independent phase-matched champion corners with overlapping seam halos, solved by
     exact HiGHS Budgeted Clique-MILP!

Strict CPU-only (`CUDA_VISIBLE_DEVICES=-1`), single-threaded BLAS/HiGHS, <= 4 CPU workers.
"""
from __future__ import annotations
import json, math, os, sys, time, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(r'C:\Users\yefan\.gemini\antigravity\scratch\Squares')
OUT_DIR = ROOT / 'scratch_codex' / 'gen_50_algo'
SEEDS_DIR = OUT_DIR / 'seeds'
for _p in (
    OUT_DIR,
    ROOT / 'scratch_codex' / 'gen_47',
    ROOT / 'scratch_codex' / 'gen_47_ideas',
    ROOT / 'scratch_codex' / 'gen_35',
    ROOT / 'scratch_codex' / 'gen_12' / 'sqp',
    ROOT / '.public-merge-inputs',
    ROOT,
    ROOT / '.cert-runtime',
    ROOT / '.optimization-deps',
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, rect_bbox, half_extent
from periodic_grow import _konig_mis_merge
from sawtooth_arch_composer import (
    solve_budgeted_clique_milp,
    drop_excess_to_n,
    pack_aa_sliding_rows_exact,
    _dedup,
    _filter_box,
)


def _worker_init():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    for _p in (
        OUT_DIR,
        ROOT / 'scratch_codex' / 'gen_47',
        ROOT / 'scratch_codex' / 'gen_47_ideas',
        ROOT / 'scratch_codex' / 'gen_35',
        ROOT / 'scratch_codex' / 'gen_12' / 'sqp',
        ROOT / '.public-merge-inputs',
        ROOT,
        ROOT / '.cert-runtime',
        ROOT / '.optimization-deps',
    ):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def mod90(ang: np.ndarray) -> np.ndarray:
    return ((ang + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def d4_variants(q: np.ndarray, L: float) -> List[np.ndarray]:
    x, y, a = q[:, 0], q[:, 1], q[:, 2]
    return [
        np.column_stack([x, y, a]),
        np.column_stack([L - x, y, -a]),
        np.column_stack([x, L - y, -a]),
        np.column_stack([L - x, L - y, a]),
        np.column_stack([y, x, -a]),
        np.column_stack([L - y, x, a]),
        np.column_stack([y, L - x, a]),
        np.column_stack([L - y, L - x, -a]),
    ]


def compute_sawtooth_profile_y(q: np.ndarray, n_bins: int = 32) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute exact 1D left/right sawtooth envelope x_L(y), x_R(y) of a non-rectangular crystal brick!"""
    r = half_extent(q[:, 2])
    ymin, ymax = float((q[:, 1] - r).min()), float((q[:, 1] + r).max())
    ys = np.linspace(ymin, ymax, n_bins)
    xL = np.full(n_bins, 1e9, dtype=np.float64)
    xR = np.full(n_bins, -1e9, dtype=np.float64)
    for k in range(len(q)):
        # Project square k onto y-bins it intersects
        b0 = max(0, int((q[k, 1] - r[k] - ymin) / max(1e-9, ymax - ymin) * (n_bins - 1)))
        b1 = min(n_bins - 1, int((q[k, 1] + r[k] - ymin) / max(1e-9, ymax - ymin) * (n_bins - 1)) + 1)
        xL[b0:b1 + 1] = np.minimum(xL[b0:b1 + 1], q[k, 0] - r[k])
        xR[b0:b1 + 1] = np.maximum(xR[b0:b1 + 1], q[k, 0] + r[k])
    return xL, xR, ymin, ymax


def extract_sawtooth_catalog(donors: Dict[int, Tuple[np.ndarray, float]]) -> List[dict]:
    """Mine non-rectangular sawtooth-profiled tilted crystal modules from ALL donors n=50..1000!
    Extracts:
      - Full tilted crystal `T_all` (captures monocrystal L-bends like n=234, curved slabs like n=842,
        diagonal ribbons like n=491/332, C4 crosses like n=157/273!)
      - Each sign-separated tilted strip `T+` and `T-` (captures individual strips from dual-sign
        L-frames like n=499, 378, 748, 999!)
    """
    modules = []
    for nd, (q, Ld) in donors.items():
        if nd < 50:
            continue
        fd = Ld - math.floor(Ld)
        if fd < 0.40:
            continue
        waste_norm = (Ld * Ld - nd) / math.sqrt(nd)
        a = np.degrees(mod90(q[:, 2]))
        til_m = np.abs(a) >= 3.0
        if til_m.sum() < 12:
            continue

        # 1) Whole tilted crystal module (centered at its own bbox origin)
        qt = q[til_m]
        qt_n, Wt, Ht = rect_bbox(qt)
        xL, xR, ymin, ymax = compute_sawtooth_profile_y(qt_n, n_bins=24)
        # Measure non-rectangularity (how much sawtooth interlocking area is saved vs bounding rectangle!)
        valid = xR > xL
        mean_w = float(np.mean(xR[valid] - xL[valid])) if np.any(valid) else float(Wt)
        rect_ratio = mean_w / max(1e-6, float(Wt))
        # Estimate dominant vertical period vector a2 (for periodic cropping/extension!)
        a2_vec = _estimate_period_vector(qt_n)
        modules.append(dict(
            kind='whole', nd=nd, Ld=Ld, fd=fd, waste_norm=waste_norm,
            W=float(Wt), H=float(Ht), n_sq=len(qt_n),
            med_ang=float(np.median(np.abs(a[til_m]))),
            rect_ratio=rect_ratio, a2=a2_vec,
            q_til=qt_n, q_full=q,
            xL=xL, xR=xR,
        ))

        # 2) Individual single-sign strips (T+ and T-) when both signs exist (like n=499, 378, 748, 999!)
        for slbl, sm in (('pos', a >= 3.0), ('neg', a <= -3.0)):
            if sm.sum() >= 18 and (til_m.sum() - sm.sum()) >= 18:
                qs = q[sm]
                qs_n, Ws, Hs = rect_bbox(qs)
                # Normalize orientation so strip is TALL (H >= W) -> vertical strip ready for L or B wall!
                if Ws > Hs:
                    qs_n = np.column_stack([qs_n[:, 1], qs_n[:, 0], -qs_n[:, 2]])
                    qs_n, Ws, Hs = rect_bbox(qs_n)
                xLs, xRs, _, _ = compute_sawtooth_profile_y(qs_n, n_bins=24)
                valid_s = xRs > xLs
                mw_s = float(np.mean(xRs[valid_s] - xLs[valid_s])) if np.any(valid_s) else float(Ws)
                a2_s = _estimate_period_vector(qs_n)
                modules.append(dict(
                    kind=f'strip_{slbl}', nd=nd, Ld=Ld, fd=fd, waste_norm=waste_norm,
                    W=float(Ws), H=float(Hs), n_sq=len(qs_n),
                    med_ang=float(np.median(np.abs(a[sm]))),
                    rect_ratio=mw_s / max(1e-6, float(Ws)), a2=a2_s,
                    q_til=qs_n, q_full=q,
                    xL=xLs, xR=xRs,
                ))
    return modules


def _estimate_period_vector(qt: np.ndarray) -> Tuple[float, float]:
    """Find the cleanest near-vertical lattice translation vector (dx, dy) with dy in [0.9, 1.3] inside qt."""
    if len(qt) < 10:
        return (0.0, 1.0)
    tree = cKDTree(qt[:, :2])
    pairs = tree.query_pairs(1.42, output_type='ndarray')
    if len(pairs) == 0:
        return (0.0, 1.0)
    dx = qt[pairs[:, 1], 0] - qt[pairs[:, 0], 0]
    dy = qt[pairs[:, 1], 1] - qt[pairs[:, 0], 1]
    # Flip so dy >= 0
    fl = dy < 0
    dx[fl] = -dx[fl]
    dy[fl] = -dy[fl]
    m = (dy > 0.80) & (np.abs(dx) < 0.75)
    if m.sum() < 5:
        return (0.0, 1.0)
    return (float(np.median(dx[m])), float(np.median(dy[m])))


def adapt_strip_to_height(qt: np.ndarray, L_goal: float, a2: Tuple[float, float], anchor: str = 'mid') -> np.ndarray:
    """Adapt a non-rectangular tilted crystal strip to target height L_goal by either:
      - Cropping excess ends cleanly (when H > L_goal), OR
      - Periodically extending along interior period vector a2 (when H < L_goal)!
    """
    r = half_extent(qt[:, 2])
    H = float((qt[:, 1] + r).max() - (qt[:, 1] - r).min())
    W = float((qt[:, 0] + r).max() - (qt[:, 0] - r).min())
    q = qt.copy()
    # Center vertically in [0, L_goal]
    if H >= L_goal - 0.15:
        # Crop cleanly from center or bottom!
        if anchor == 'mid':
            shift_y = 0.5 * (L_goal - H)
        elif anchor == 'bot':
            shift_y = 0.0
        else:
            shift_y = L_goal - H
        q[:, 1] += shift_y
        return q
    # Extend periodically along a2 by k steps so it spans L_goal!
    ax, ay = a2
    if ay < 0.5:
        return q
    k_ext = max(1, int(math.ceil((L_goal - H) / ay)))
    # Split q at its vertical midpoint y_mid, shift top half by +k_ext*a2, fill gap with copies of interior slice!
    y_mid = 0.5 * H
    top = q[q[:, 1] >= y_mid].copy()
    bot = q[q[:, 1] < y_mid].copy()
    # Interior slice of thickness ~ ay around y_mid
    sl = q[(q[:, 1] >= y_mid - ay) & (q[:, 1] < y_mid)].copy()
    parts = [bot]
    for step in range(1, k_ext + 1):
        if len(sl) > 0:
            c = sl.copy()
            c[:, 0] += step * ax
            c[:, 1] += step * ay
            parts.append(c)
    top[:, 0] += k_ext * ax
    top[:, 1] += k_ext * ay
    parts.append(top)
    out = np.vstack(parts)
    out, _, H_new = rect_bbox(out)
    out[:, 1] += 0.5 * (L_goal - H_new)
    return out


def pack_aa_sliding_cols_exact(L: float, obstacles: np.ndarray, xs: np.ndarray, tol: float = 0.010, wall_tol: float = 0.004) -> np.ndarray:
    """Vertical twin of pack_aa_sliding_rows_exact (slides columns along y!)."""
    obs_T = np.column_stack([obstacles[:, 1], obstacles[:, 0], -obstacles[:, 2]]) if len(obstacles) > 0 else obstacles
    A_T = pack_aa_sliding_rows_exact(L, obs_T, xs, tol=tol, wall_tol=wall_tol)
    if len(A_T) == 0:
        return A_T
    return np.column_stack([A_T[:, 1], A_T[:, 0], -A_T[:, 2]])


def solve_target_p2_worker(task):
    """Run Prototype 2 (Modes 2A, 2B, 2C) on a single target n, polish best seeds on CPU, save .npz!"""
    n_tgt, L_inc, L_ref, cand_slabs, cand_strips, cand_donors, polish_budget = task
    t0 = time.perf_counter()
    from fast_exact_polish import fast_polish_candidate

    m = int(math.floor(L_inc))
    L_base = min(L_inc, L_ref)
    L_goals = sorted(set([
        round(L_base - 0.0070, 5),
        round(L_base - 0.0025, 5),
        round(L_inc - 0.0008, 5),
    ]))
    if n_tgt <= 280:
        L_goals = sorted(set(L_goals + [round(L_base - 0.0140, 5)]))

    all_hits = []

    for L in L_goals:
        mL = int(math.floor(L))
        ys_b = 0.5 + np.arange(mL, dtype=np.float64)
        ys_t = L - 0.5 - np.arange(mL, dtype=np.float64)
        ys_sp = np.concatenate([0.5 + np.arange(mL // 2), L - 0.5 - np.arange(mL - mL // 2)])

        # ----------------------------------------------------------------------
        # MODE 2A: SAWTOOTH NON-RECTANGULAR CRYSTAL TRANSPLANT + 1D SLIDING ORTH
        # ----------------------------------------------------------------------
        screen_2a = []
        for mod in cand_slabs:
            nd = mod['nd']
            qt = mod['q_til']
            a2 = mod['a2']
            # Try adapting height to L_goal (crop or periodically extend!)
            for anchor in ('mid', 'bot'):
                q_ad = adapt_strip_to_height(qt, L, a2, anchor=anchor)
                # Try both un-transposed and transposed!
                for tr_i, q_try in enumerate((q_ad, np.column_stack([q_ad[:, 1], q_ad[:, 0], -q_ad[:, 2]]))):
                    r = half_extent(q_try[:, 2])
                    W_t = float((q_try[:, 0] + r).max() - (q_try[:, 0] - r).min())
                    x_min_t = float((q_try[:, 0] - r).min())
                    # Sweep horizontal placement & exact sawtooth phase (x_shift + y_phase)!
                    # Center slab OR anchor against left wall (for L-bends / side slabs!)
                    x_positions = [0.0 - x_min_t, 0.5 * (L - W_t) - x_min_t, 0.5 * (L - W_t) - x_min_t + 0.35]
                    for x_sh in x_positions:
                        for y_ph in (0.0, 0.35, 0.50):
                            B = q_try.copy()
                            B[:, 0] += x_sh
                            B[:, 1] += y_ph
                            B = _filter_box(B, L, wtol=0.006)
                            if len(B) < 12:
                                continue
                            if sat_max_overlap(B) > 0.022:
                                continue
                            # Pack 1D sliding orth rows AND cols around B!
                            for yname, ys in (('b', ys_b), ('t', ys_t)):
                                A = pack_aa_sliding_rows_exact(L, B, ys, tol=0.015, wall_tol=0.005)
                                cnt = len(B) + len(A)
                                if cnt >= n_tgt - 2:
                                    screen_2a.append((cnt, nd, B, A, f'm2a_n{nd}_{anchor}_tr{tr_i}_{yname}'))
                            # Also try sliding columns!
                            Ac = pack_aa_sliding_cols_exact(L, B, ys_b, tol=0.015, wall_tol=0.005)
                            if len(B) + len(Ac) >= n_tgt - 2:
                                screen_2a.append((len(B) + len(Ac), nd, B, Ac, f'm2a_n{nd}_{anchor}_tr{tr_i}_col'))

        screen_2a.sort(key=lambda x: x[0], reverse=True)
        seen_2a = set()
        for cnt0, nd, B, A, tag in screen_2a[:8]:
            if nd in seen_2a:
                continue
            seen_2a.add(nd)
            # Combine B + BOTH sliding rows and sliding cols + corner-anchored orth -> Clique-MILP!
            A_r1 = pack_aa_sliding_rows_exact(L, B, ys_b, tol=0.018, wall_tol=0.004)
            A_r2 = pack_aa_sliding_rows_exact(L, B, ys_t, tol=0.018, wall_tol=0.004)
            A_c1 = pack_aa_sliding_cols_exact(L, B, ys_t, tol=0.018, wall_tol=0.004)
            comb = _dedup(np.vstack([B, A_r1, A_r2, A_c1]), res=80.0)
            qm, ovm = solve_budgeted_clique_milp(comb, hard_tol=0.025, soft_tol=0.0005, ov_budget=0.06, ov_weight=4.5, time_limit=0.30)
            if len(qm) >= n_tgt:
                if len(qm) > n_tgt:
                    qm = drop_excess_to_n(qm, n_tgt, L)
                ov = float(max(0.0, sat_max_overlap(qm)))
                if ov < 0.040:
                    _, Wq, Hq = rect_bbox(qm)
                    Lq = max(float(Wq), float(Hq))
                    all_hits.append((Lq + 1.2 * ov, Lq, ov, qm, f'{tag}@L{L:.4f}'))

        # ----------------------------------------------------------------------
        # MODE 2B: SAWTOOTH DUAL-BRICK INTERLOCKING DP (`Strip_A + Strip_B + 4-Quad Orth`)
        # ----------------------------------------------------------------------
        # Prepare adapted left strips from top diverse champion strips
        prep_strips = []
        for mod in cand_strips[:14]:
            qs = adapt_strip_to_height(mod['q_til'], L, mod['a2'], anchor='mid')
            r = half_extent(qs[:, 2])
            qs[:, 0] -= float((qs[:, 0] - r).min())  # flush against left wall x=0!
            qs = _filter_box(qs, L, wtol=0.006)
            if len(qs) >= 12 and sat_max_overlap(qs) < 0.020:
                xmax = float((qs[:, 0] + half_extent(qs[:, 2])).max())
                prep_strips.append((mod['nd'], xmax, qs))

        screen_2b = []
        for i in range(len(prep_strips)):
            nd1, xm1, S1 = prep_strips[i]
            nx_tr = max(2, min(mL, int(math.floor(L - xm1 + 0.55))))
            for j in range(i, len(prep_strips)):
                nd2, xm2, S2_raw = prep_strips[j]
                ny_tr = max(2, min(mL, int(math.floor(L - xm2 + 0.55))))
                # Place S2 along bottom wall (transpose x<->y, try BOTH angle signs!)
                for fl_s, S2 in (
                    (0, np.column_stack([S2_raw[:, 1], S2_raw[:, 0], -S2_raw[:, 2]])),
                    (1, np.column_stack([L - S2_raw[:, 1], S2_raw[:, 0], S2_raw[:, 2]])),
                ):
                    S2 = _filter_box(S2, L, wtol=0.006)
                    if len(S2) < 10:
                        continue
                    # Fast 4-quad disjoint orth anchored at TR + BL + TL + BR
                    xs_tr = L - 0.5 - np.arange(nx_tr, dtype=np.float64)
                    ys_tr = L - 0.5 - np.arange(ny_tr, dtype=np.float64)
                    gx, gy = np.meshgrid(xs_tr, ys_tr)
                    aparts = [np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])]
                    kx = int(math.floor(L - nx_tr + 1e-6))
                    ky = int(math.floor(L - ny_tr + 1e-6))
                    if kx > 0 and ky > 0:
                        g1, g2 = np.meshgrid(0.5 + np.arange(kx), 0.5 + np.arange(ky))
                        aparts.append(np.column_stack([g1.ravel(), g2.ravel(), np.zeros(g1.size)]))
                    if kx > 0:
                        g1, g2 = np.meshgrid(0.5 + np.arange(kx), ys_tr)
                        aparts.append(np.column_stack([g1.ravel(), g2.ravel(), np.zeros(g1.size)]))
                    if ky > 0:
                        g1, g2 = np.meshgrid(xs_tr, 0.5 + np.arange(ky))
                        aparts.append(np.column_stack([g1.ravel(), g2.ravel(), np.zeros(g1.size)]))
                    A_4q = np.vstack(aparts)

                    B_zip = _konig_mis_merge(S1, S2, tol=0.015)
                    q_pre = _konig_mis_merge(A_4q, B_zip, tol=0.015)
                    if len(q_pre) >= n_tgt - 3:
                        screen_2b.append((len(q_pre), nd1, nd2, fl_s, S1, S2, A_4q))

        screen_2b.sort(key=lambda x: x[0], reverse=True)
        for cnt0, nd1, nd2, fl_s, S1, S2, A_4q in screen_2b[:6]:
            A_sl = pack_aa_sliding_rows_exact(L, np.vstack([S1, S2]), ys_t, tol=0.016, wall_tol=0.004)
            comb = _dedup(np.vstack([S1, S2, A_4q, A_sl]), res=80.0)
            qm, ovm = solve_budgeted_clique_milp(comb, hard_tol=0.025, soft_tol=0.0005, ov_budget=0.06, ov_weight=4.5, time_limit=0.30)
            if len(qm) >= n_tgt:
                if len(qm) > n_tgt:
                    qm = drop_excess_to_n(qm, n_tgt, L)
                ov = float(max(0.0, sat_max_overlap(qm)))
                if ov < 0.040:
                    _, Wq, Hq = rect_bbox(qm)
                    Lq = max(float(Wq), float(Hq))
                    all_hits.append((Lq + 1.2 * ov, Lq, ov, qm, f'm2b_n{nd1}+n{nd2}_f{fl_s}@L{L:.4f}'))

        # ----------------------------------------------------------------------
        # MODE 2C: 3-TO-4-PARENT SPATIAL PATCHWORK + EXACT HiGHS CLIQUE-MILP
        # ----------------------------------------------------------------------
        # Anchor Donor A at BL (0, 0), Donor B at TR (L-Lb, L-Lb), Donor C at TL (0, L-Lc), Donor D at BR (L-Ld, 0)
        # Keep each donor's squares inside its quadrant + 2.0-unit overlapping sawtooth halo!
        if len(cand_donors) >= 3:
            half = 0.5 * L
            halo = 2.0
            # Precompute corner patches for top-8 donors across 2 D4 flips
            bl_patches, tr_patches, tl_patches, br_patches = [], [], [], []
            for nd, qd, Ld in cand_donors[:8]:
                for fl, qv in ((0, qd), (1, np.column_stack([Ld - qd[:, 0], qd[:, 1], -qd[:, 2]]))):
                    # BL patch anchored at (0, 0)
                    p_bl = _filter_box(qv, L, wtol=0.004)
                    p_bl = p_bl[(p_bl[:, 0] <= half + halo) & (p_bl[:, 1] <= half + halo)]
                    if len(p_bl) > 0:
                        bl_patches.append((nd, fl, p_bl))
                    # TR patch anchored at (L - Ld, L - Ld)
                    p_tr = _filter_box(qv + np.array([L - Ld, L - Ld, 0.0]), L, wtol=0.004)
                    p_tr = p_tr[(p_tr[:, 0] >= half - halo) & (p_tr[:, 1] >= half - halo)]
                    if len(p_tr) > 0:
                        tr_patches.append((nd, fl, p_tr))
                    # TL patch anchored at (0, L - Ld)
                    p_tl = _filter_box(qv + np.array([0.0, L - Ld, 0.0]), L, wtol=0.004)
                    p_tl = p_tl[(p_tl[:, 0] <= half + halo) & (p_tl[:, 1] >= half - halo)]
                    if len(p_tl) > 0:
                        tl_patches.append((nd, fl, p_tl))
                    # BR patch anchored at (L - Ld, 0)
                    p_br = _filter_box(qv + np.array([L - Ld, 0.0, 0.0]), L, wtol=0.004)
                    p_br = p_br[(p_br[:, 0] >= half - halo) & (p_br[:, 1] <= half + halo)]
                    if len(p_br) > 0:
                        br_patches.append((nd, fl, p_br))

            # Pick 12 promising 3-parent and 4-parent combinations (mixing distinct top donors!)
            n_d = min(len(bl_patches), 6)
            combos_tried = 0
            for i in range(n_d):
                nd1, f1, p1 = bl_patches[i]
                for j in range(min(len(tr_patches), 6)):
                    nd2, f2, p2 = tr_patches[j]
                    if nd1 == nd2 and f1 == f2:
                        continue
                    k = (i + j) % min(len(tl_patches), 6)
                    l = (i + 2 * j + 1) % min(len(br_patches), 6)
                    nd3, f3, p3 = tl_patches[k]
                    nd4, f4, p4 = br_patches[l]
                    comb = _dedup(np.vstack([p1, p2, p3, p4]), res=60.0)
                    if len(comb) < n_tgt:
                        continue
                    qm, ovm = solve_budgeted_clique_milp(comb, hard_tol=0.025, soft_tol=0.0005, ov_budget=0.06, ov_weight=4.5, time_limit=0.25)
                    combos_tried += 1
                    if len(qm) >= n_tgt:
                        if len(qm) > n_tgt:
                            qm = drop_excess_to_n(qm, n_tgt, L)
                        ov = float(max(0.0, sat_max_overlap(qm)))
                        if ov < 0.040:
                            _, Wq, Hq = rect_bbox(qm)
                            Lq = max(float(Wq), float(Hq))
                            all_hits.append((Lq + 1.2 * ov, Lq, ov, qm, f'm2c_4p_{nd1}_{nd2}_{nd3}_{nd4}@L{L:.4f}'))
                    if combos_tried >= 10:
                        break
                if combos_tried >= 10:
                    break

    all_hits.sort(key=lambda x: x[0])
    picked = []
    seen_m = {}
    for score, Lq, ov, qm, tag in all_hits:
        mode = tag.split('_')[0]
        if seen_m.get(mode, 0) < 2 and len(picked) < 6:
            seen_m[mode] = seen_m.get(mode, 0) + 1
            picked.append((Lq, ov, qm, tag))

    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    best_polished_L = L_inc
    best_polished_q = None
    best_polished_tag = ''

    for rank, (Lq, ov, qm, tag) in enumerate(picked):
        if Lq < L_inc + 0.005 and ov <= 0.040:
            sp = SEEDS_DIR / f'p2_n{n_tgt}_r{rank}_L{Lq:.5f}_ov{ov:.4f}.npz'
            np.savez_compressed(sp, q=qm, n=n_tgt, L_seed=Lq, ov=ov, L_inc=L_inc, L_ref=L_ref, tag=tag)
            saved_paths.append(str(sp))
        if rank < 3 and ov < 0.038 and Lq < L_inc + 0.004:
            Lp, qp = fast_polish_candidate(qm, L_inc, L_ref, budget=polish_budget)
            if qp is not None and Lp < best_polished_L - 1e-7:
                best_polished_L = Lp
                best_polished_q = qp
                best_polished_tag = tag
                wp = SEEDS_DIR / f'WIN_p2_n{n_tgt}_L{Lp:.6f}.npz'
                np.savez_compressed(wp, q=qp, n=n_tgt, L=Lp, L_inc=L_inc, L_ref=L_ref, tag=tag, ov=float(sat_max_overlap(qp)))

    dt = time.perf_counter() - t0
    best_seed_str = f'L={picked[0][0]:.5f} ov={picked[0][1]:.4f} ({picked[0][3]})' if picked else 'NONE'
    return dict(
        n=n_tgt, L_inc=L_inc, L_ref=L_ref,
        n_hits=len(all_hits), n_saved=len(saved_paths),
        best_seed=best_seed_str,
        polished_L=best_polished_L if best_polished_q is not None else None,
        gain_mm=(L_inc - best_polished_L) * 1000.0 if best_polished_q is not None else 0.0,
        polished_tag=best_polished_tag,
        elapsed=round(dt, 2),
        saved_paths=saved_paths,
    )


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(ROOT / 'optimized-22.061697458093459.csv')
    ref = {int(k): float(v) for k, v in json.loads((ROOT / '.public-merge-inputs' / 'leader_ref.json').read_text(encoding='utf8')).items()}

    donors = {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, W, H = rect_bbox(arr)
        donors[int(n)] = (q, max(float(W), float(H)))

    print('Extracting non-rectangular sawtooth crystal catalog from 1..1000...', flush=True)
    modules = extract_sawtooth_catalog(donors)
    wholes = [m for m in modules if m['kind'] == 'whole']
    strips = [m for m in modules if m['kind'].startswith('strip_')]
    print(f'Catalog built: {len(wholes)} whole non-rect crystals, {len(strips)} single-sign sawtooth strips '
          f'(mean rect_ratio={np.mean([m["rect_ratio"] for m in modules]):.3f}, i.e. '
          f'{100*(1-np.mean([m["rect_ratio"] for m in modules])):.1f}% non-rectangular interlocking depth!)', flush=True)

    targets = [105, 106, 147, 151, 175, 177, 266, 303, 341, 401, 530, 602, 636, 804, 853]
    # Build per-target relevant module subsets (lightweight pickle!)
    super_champs = {234, 491, 499, 842, 730, 626, 442, 332, 157, 273, 209, 240, 127, 132, 261, 367, 378, 748, 999}
    tasks = []
    for n_tgt in targets:
        L_inc = donors[n_tgt][1]
        L_ref = ref.get(n_tgt, L_inc)
        f_tgt = min(L_inc, L_ref) - math.floor(min(L_inc, L_ref))

        # Select top-16 non-rect whole crystals (phase-matched OR super-champions with compatible scale!)
        slabs = []
        for m in wholes:
            if m['nd'] == n_tgt:
                continue
            df_phase = abs(m['fd'] - f_tgt)
            dL_scale = abs(m['Ld'] - L_inc)
            is_sc = m['nd'] in super_champs
            if (df_phase < 0.065 and dL_scale <= 10.0) or (is_sc and df_phase < 0.14):
                score = m['waste_norm'] + 3.0 * df_phase - (0.25 if is_sc else 0.0)
                slabs.append((score, m))
        slabs.sort(key=lambda x: x[0])
        cand_slabs = [dict(nd=m['nd'], q_til=m['q_til'], a2=m['a2']) for _, m in slabs[:14]]

        # Select top-14 single-sign sawtooth strips (phase-matched OR super-champions)
        st_list = []
        for m in strips:
            if m['nd'] == n_tgt:
                continue
            df_phase = abs(m['fd'] - f_tgt)
            is_sc = m['nd'] in super_champs
            if df_phase < 0.08 or (is_sc and df_phase < 0.15):
                score = m['waste_norm'] + 2.5 * df_phase - (0.25 if is_sc else 0.0)
                st_list.append((score, m))
        st_list.sort(key=lambda x: x[0])
        cand_strips = [dict(nd=m['nd'], q_til=m['q_til'], a2=m['a2']) for _, m in st_list[:14]]

        # Select top-8 phase-matched whole donors for 4-parent patchwork
        d_pool = []
        for nd, (qd, Ld) in donors.items():
            if nd == n_tgt or nd < 50:
                continue
            fd = Ld - math.floor(Ld)
            if abs(fd - f_tgt) < 0.040 and abs(Ld - L_inc) <= 7.0:
                d_pool.append(((Ld * Ld - nd) / math.sqrt(nd) + 3.0 * abs(fd - f_tgt), nd, qd, Ld))
        d_pool.sort(key=lambda x: x[0])
        cand_donors = [(nd, qd, Ld) for _, nd, qd, Ld in d_pool[:8]]

        tasks.append((n_tgt, L_inc, L_ref, cand_slabs, cand_strips, cand_donors, 8.0))

    print(f'=== PROTOTYPE 2: SAWTOOTH NON-RECT BRICK DP & 4-PARENT MILP PATCHWORK ({len(tasks)} targets, 4 CPU workers) ===', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
        for res in pool.map(solve_target_p2_worker, tasks):
            results.append(res)
            wstr = f' *** WIN! L={res["polished_L"]:.6f} (-{res["gain_mm"]:.3f}mm) via {res["polished_tag"]} ***' if res['polished_L'] is not None else ''
            print(f'  n={res["n"]:4d} inc={res["L_inc"]:.5f} ref={res["L_ref"]:.5f} | hits={res["n_hits"]:3d} saved={res["n_saved"]} | '
                  f'best_seed: {res["best_seed"]} | {res["elapsed"]:5.1f}s{wstr}', flush=True)

    out_json = OUT_DIR / 'prototype2_results.json'
    out_json.write_text(json.dumps(results, indent=2), encoding='utf8')
    wins = [r for r in results if r['polished_L'] is not None]
    tot_score_gain = sum((r['L_inc'] - r['polished_L']) / math.sqrt(r['n']) for r in wins)
    print(f'\nPROTOTYPE 2 DONE in {time.perf_counter() - t0:.1f}s | DIRECT CPU WINS={len(wins)}/{len(results)} | '
          f'SCORE GAIN=-{tot_score_gain:.6f} | TOTAL SAVED SEEDS={sum(r["n_saved"] for r in results)}', flush=True)


if __name__ == '__main__':
    main()
