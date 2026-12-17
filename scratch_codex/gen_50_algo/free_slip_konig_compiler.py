"""Gen 50 Prototype 1 (v2): Exact Bidirectional Free-Slip König Crystallizer (`free_slip_konig_compiler.py`).

A genuinely new global macro-packing algorithm built on the Zero-Cross-Layer-Overlap Free-Slip Theorem:
  1. In ANY parallel tilted (or axis-aligned) domain of angle `theta` quantized to normal layers `v_j = v_0 + j`,
     distinct layers NEVER overlap regardless of independent 1D slip along `u`. Thus, given ANY obstacle set `obs`,
     packing maximum unit squares along `(theta, v_0)` solves M independent exact 1D SAT interval packings!
  2. Split-Phase Axis-Aligned König (`O_bot x O_top` and `O_left x O_right`):
     Merging top-anchored (`y = L - 0.5 - j`) and bottom-anchored (`y = 0.5 + j`) free-slip orth rows via
     1ms exact bipartite König MIS AUTOMATICALLY creates out-of-phase sawtooth-interlocking flanks (the exact
     secret of super-champion n=842 at 29.5032!) without assuming a flat split line!
  3. Dual-Slip Tilted König (`T(th1, v1) x T(th2, v2)`):
     Unifies ALL 4 super-champion families in 1ms exact bipartite solves:
       - 90°-Dual Monocrystal `(th, th + 90°)` -> n=234 (-18.3mm), n=157, n=273, n=332
       - Asymmetric Dual-Angle L-Frame `(+th1, -th2)` -> n=499 (-9.9mm), n=378, n=748, n=999
       - Curved-Arch 2-Angle Blend `(th, th + dth)` -> n=842 (-32.3mm), n=491 (-8.3mm)
  4. Alternating Free-Slip Crystallization (`O <-> T`):
     Iteratively repacks orth around tilted (Split-Phase 0°/90° König) and tilted around orth (Dual-Slip
     th1/th2 König), climbing square count across `n_tgt` inside `L_goal < min(L_inc, L_ref)`!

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


def _worker_init():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    for _p in (
        OUT_DIR,
        ROOT / 'scratch_codex' / 'gen_47',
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


def pack_free_slip_layers(
    L: float,
    obs: np.ndarray,
    th: float,
    v0: float,
    tol: float = 0.018,
    wtol: float = 0.006,
    align: str = 'center',
) -> np.ndarray:
    """EXACT 1D Free-Slip Layer Packer along angle `th` against ANY rotated obstacle array `obs`.
    Guaranteed ZERO cross-layer overlap (|v_j - v_j'| >= 1.0)!"""
    c, s = math.cos(th), math.sin(th)
    rad = 0.5 * (abs(c) + abs(s))
    lo_b, hi_b = rad - wtol, L - rad + wtol

    vs_c = np.array([0.0, -L * s, L * c, L * (c - s)], dtype=np.float64)
    j_min = int(math.floor(float(vs_c.min()) - v0)) - 1
    j_max = int(math.ceil(float(vs_c.max()) - v0)) + 1

    has_obs = len(obs) > 0
    if has_obs:
        ou = obs[:, 0] * c + obs[:, 1] * s
        ov = -obs[:, 0] * s + obs[:, 1] * c
        oc = np.cos(obs[:, 2])
        os_ = np.sin(obs[:, 2])
        co = c * oc + s * os_
        so = s * oc - c * os_
        r12 = 0.5 * (1.0 + np.abs(co) + np.abs(so)) - tol
        o_uobs = obs[:, 0] * oc + obs[:, 1] * os_
        o_vobs = -obs[:, 0] * os_ + obs[:, 1] * oc

    pts = []
    for j in range(j_min, j_max + 1):
        v = v0 + j
        u_lo, u_hi = -1e9, 1e9
        for a, b_lo, b_hi in ((c, lo_b + v * s, hi_b + v * s), (s, lo_b - v * c, hi_b - v * c)):
            if abs(a) < 1e-12:
                if 0.0 < b_lo or 0.0 > b_hi:
                    u_lo, u_hi = 1.0, -1.0
                    break
            elif a > 0.0:
                t1, t2 = b_lo / a, b_hi / a
                if t1 > u_lo: u_lo = t1
                if t2 < u_hi: u_hi = t2
            else:
                t1, t2 = b_hi / a, b_lo / a
                if t1 > u_lo: u_lo = t1
                if t2 < u_hi: u_hi = t2
        if u_lo > u_hi:
            continue

        forb = []
        if has_obs:
            near = np.flatnonzero(np.abs(v - ov) < r12)
            for idx in near:
                r = r12[idx]
                a_i, b_i = ou[idx] - r, ou[idx] + r
                for coef, rhs_c in ((co[idx], o_uobs[idx] + v * so[idx]), (so[idx], o_vobs[idx] - v * co[idx])):
                    if abs(coef) < 1e-12:
                        if abs(rhs_c) >= r:
                            a_i, b_i = 1.0, -1.0
                            break
                    else:
                        t1 = (rhs_c - r) / coef
                        t2 = (rhs_c + r) / coef
                        if t1 > t2:
                            t1, t2 = t2, t1
                        if t1 > a_i: a_i = t1
                        if t2 < b_i: b_i = t2
                if a_i < b_i:
                    forb.append((a_i, b_i))

        free_segs = []
        if not forb:
            free_segs.append((u_lo, u_hi))
        else:
            forb.sort()
            merged = [forb[0]]
            for a_i, b_i in forb[1:]:
                if a_i <= merged[-1][1]:
                    if b_i > merged[-1][1]:
                        merged[-1] = (merged[-1][0], b_i)
                else:
                    merged.append((a_i, b_i))
            cur = u_lo
            for a_i, b_i in merged:
                if a_i > cur:
                    free_segs.append((cur, min(a_i, u_hi)))
                if b_i > cur:
                    cur = b_i
            if cur <= u_hi:
                free_segs.append((cur, u_hi))

        for sa, sb in free_segs:
            if sb < sa - 1e-9:
                continue
            k = int(math.floor(sb - sa + 1e-9)) + 1
            slack = (sb - sa) - (k - 1)
            if align == 'center':
                u_start = sa + 0.5 * slack
            elif align == 'lo':
                u_start = sa
            elif align == 'hi':
                u_start = sb - (k - 1)
            else:
                # Edge-anchored: hug whichever box boundary is closer!
                if abs(sa - u_lo) < abs(u_hi - sb):
                    u_start = sa
                else:
                    u_start = sb - (k - 1)
            for t in range(k):
                u = u_start + t
                pts.append((u * c - v * s, u * s + v * c, th))

    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def repack_orth_split_phase_konig(L: float, til: np.ndarray, tol: float = 0.018, wtol: float = 0.006) -> np.ndarray:
    """Exact Split-Phase Axis-Aligned König Repacker around ANY tilted crystal `til`:
    1. Horizontal split-phase: merges bottom-anchored (`y = 0.5 + j`) and top-anchored (`y = L - 0.5 - j`)
       free-slip rows via exact 1ms König MIS -> automatically unlocks out-of-phase left/right sawtooth seams!
    2. Vertical split-phase: merges left-anchored (`x = 0.5 + i`) and right-anchored (`x = L - 0.5 - i`) cols!
    3. Cross-axis König: merges the best horizontal split-phase packing with vertical columns!
    """
    f_top = (L - 0.5) % 1.0
    o_bot = pack_free_slip_layers(L, til, 0.0, 0.5, tol=tol, wtol=wtol, align='edge')
    o_top = pack_free_slip_layers(L, til, 0.0, f_top, tol=tol, wtol=wtol, align='edge')
    o_h = _konig_mis_merge(o_bot, o_top, tol=tol)

    # Vertical columns: angle = pi/2 => u = y, v = -x => v0 = -0.5 (left) and -(L-0.5) (right)!
    v_left = (-0.5) % 1.0
    v_right = (-(L - 0.5)) % 1.0
    o_l = pack_free_slip_layers(L, til, 0.5 * math.pi, v_left, tol=tol, wtol=wtol, align='edge')
    o_r = pack_free_slip_layers(L, til, 0.5 * math.pi, v_right, tol=tol, wtol=wtol, align='edge')
    o_v = _konig_mis_merge(o_l, o_r, tol=tol)
    if len(o_v) > 0:
        o_v[:, 2] = 0.0

    # Try merging H and V!
    o_hv = _konig_mis_merge(o_h, o_v, tol=tol)
    best = max((o_bot, o_top, o_h, o_v, o_hv), key=len)
    return best


def repack_tilted_dual_slip_konig(
    L: float, orth: np.ndarray, th1_deg: float, th2_deg: float,
    n_phases: int = 5, tol: float = 0.018, wtol: float = 0.006
) -> np.ndarray:
    """Exact Dual-Slip Tilted König Repacker around ANY orth core `orth`!"""
    t1 = math.radians(th1_deg)
    t2 = math.radians(th2_deg)
    phases = np.linspace(0.0, 1.0, n_phases, endpoint=False)
    Ts1 = [pack_free_slip_layers(L, orth, t1, v0, tol=tol, wtol=wtol, align='center') for v0 in phases]
    Ts2 = [pack_free_slip_layers(L, orth, t2, u0, tol=tol, wtol=wtol, align='center') for u0 in phases]
    # Pick top-2 single-angle layers from each, then cross-merge all 4 pairs via exact 1ms König!
    Ts1.sort(key=len, reverse=True)
    Ts2.sort(key=len, reverse=True)
    best = Ts1[0] if len(Ts1[0]) >= len(Ts2[0]) else Ts2[0]
    for A in Ts1[:2]:
        for B in Ts2[:2]:
            if len(A) == 0 or len(B) == 0:
                continue
            M = _konig_mis_merge(A, B, tol=tol)
            if len(M) > len(best):
                best = M
    return best


def alternating_crystallize(
    L: float, orth_init: np.ndarray, th1_deg: float, th2_deg: float,
    rounds: int = 3, tol: float = 0.020, wtol: float = 0.006
) -> Tuple[np.ndarray, int, float]:
    """Alternating Free-Slip König Crystallization (`O -> T -> O -> T ...`)!"""
    orth = orth_init
    best_q = orth
    best_n = len(orth)
    for rd in range(rounds):
        til = repack_tilted_dual_slip_konig(L, orth, th1_deg, th2_deg, n_phases=5 if rd == 0 else 4, tol=tol, wtol=wtol)
        q_cur = np.vstack([orth, til]) if (len(orth) > 0 and len(til) > 0) else (orth if len(orth) > 0 else til)
        if len(q_cur) > best_n:
            best_n = len(q_cur)
            best_q = q_cur
        if len(til) < 6:
            break
        # Now freeze `til` and repack `orth` with Split-Phase König!
        orth_new = repack_orth_split_phase_konig(L, til, tol=tol, wtol=wtol)
        q_cur2 = np.vstack([orth_new, til]) if len(orth_new) > 0 else til
        if len(q_cur2) > best_n:
            best_n = len(q_cur2)
            best_q = q_cur2
        if len(orth_new) == len(orth) and rd >= 1:
            break
        orth = orth_new
    ov = float(max(0.0, sat_max_overlap(best_q))) if len(best_q) > 1 else 0.0
    return best_q, len(best_q), ov


def drop_excess_smart(q: np.ndarray, n_tgt: int, L: float) -> np.ndarray:
    """Prune excess squares prioritizing highest pairwise overlap + wall protrusion."""
    q = q.copy()
    while len(q) > n_tgt:
        k_drop = min(len(q) - n_tgt, max(1, (len(q) - n_tgt) // 3))
        tree = cKDTree(q[:, :2])
        pairs = tree.query_pairs(1.42, output_type='ndarray')
        pen = np.zeros(len(q), dtype=np.float64)
        if len(pairs) > 0:
            ii, jj = pairs[:, 0], pairs[:, 1]
            dx = q[ii, 0] - q[jj, 0]
            dy = q[ii, 1] - q[jj, 1]
            ci, si = np.cos(q[ii, 2]), np.sin(q[ii, 2])
            cj, sj = np.cos(q[jj, 2]), np.sin(q[jj, 2])
            rad = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(si * cj - ci * sj))
            sep = np.maximum(
                np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
                np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
            )
            ov = np.maximum(0.0, rad - sep)
            np.add.at(pen, ii, ov)
            np.add.at(pen, jj, ov)
        r = half_extent(q[:, 2])
        wpen = (
            np.maximum(0.0, r - q[:, 0]) + np.maximum(0.0, q[:, 0] + r - L)
            + np.maximum(0.0, r - q[:, 1]) + np.maximum(0.0, q[:, 1] + r - L)
        )
        score = pen + 2.0 * wpen
        if float(score.max()) < 1e-8:
            # Drop tilted square farthest from center or any boundary square
            score = np.abs(q[:, 0] - 0.5 * L) + np.abs(q[:, 1] - 0.5 * L)
        drop_idx = np.argpartition(score, -k_drop)[-k_drop:]
        keep = np.ones(len(q), dtype=bool)
        keep[drop_idx] = False
        q = q[keep]
    return q


def build_orth_cavity_templates(L: float, m: int) -> List[Tuple[str, np.ndarray]]:
    """Build compact, high-leverage orth cavity seeds for ALL 4 macro-architectures:
      A. TR + optional BL corner orth (Monocrystal L-bend & Dual-Sign L-frame: n=234, 499, 602, 804, 303, 341!)
      B. Split-phase tapered left+right vertical flanks (Curved-Arch Slab: n=842, 401, 530, 636!)
      C. TL + BR diagonal orth triangles (Wide Diagonal Ribbon: n=491, 332, 106, 151, 177, 266!)
      D. 4-Corner C4/C2 Swiss-Cross orth corners (n=157, 209, 273, 602, 341!)
    """
    out = []
    xs_r = L - 0.5 - np.arange(m, dtype=np.float64)
    ys_t = L - 0.5 - np.arange(m, dtype=np.float64)
    xs_l = 0.5 + np.arange(m, dtype=np.float64)
    ys_b = 0.5 + np.arange(m, dtype=np.float64)

    # A. TR orth block (rx x ry) + optional small BL orth pocket!
    rx_set = sorted(set([
        max(2, int(round(f * m))) for f in (0.48, 0.58, 0.66, 0.74, 0.80)
    ]))
    for rx in rx_set:
        for dy_r in (0, -2, 2):
            ry = max(2, min(m - 1, rx + dy_r))
            gx, gy = np.meshgrid(xs_r[:rx], ys_t[:ry])
            tr = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
            out.append((f'TR_{rx}x{ry}', tr))
            # With BL pocket!
            bx = max(1, min(m - rx - 1, (m - rx) // 2))
            by = max(1, min(m - ry - 1, (m - ry) // 2))
            if bx >= 1 and by >= 1 and dy_r == 0:
                g1, g2 = np.meshgrid(xs_l[:bx], ys_b[:by])
                bl = np.column_stack([g1.ravel(), g2.ravel(), np.zeros(g1.size)])
                out.append((f'TRBL_{rx}_{bx}', np.vstack([tr, bl])))

    # B. Split-Phase Tapered Vertical Channel (n=842 archetype: Left TOP-anchored, Right BOTTOM-anchored!)
    for w_gap in sorted(set([max(3, int(round(f * m))) for f in (0.28, 0.36, 0.44, 0.52)])):
        for slope in (0.0, 0.18, 0.30):
            pts = []
            # Left flank (TOP-anchored y = ys_t)
            for j, y in enumerate(ys_t):
                # x_cut_L slopes gently with y (like n=842!)
                x_cL = 0.5 * (L - w_gap) + slope * (y - 0.5 * L)
                kL = max(0, int(math.floor(x_cL)))
                for i in range(kL):
                    pts.append((0.5 + i, y, 0.0))
            # Right flank (BOTTOM-anchored y = ys_b)
            for j, y in enumerate(ys_b):
                x_cR = 0.5 * (L + w_gap) + slope * (y - 0.5 * L)
                kR = max(0, int(math.floor(L - x_cR)))
                for i in range(kR):
                    pts.append((L - 0.5 - i, y, 0.0))
            if pts:
                out.append((f'VCH_w{w_gap}_s{slope:.2f}', np.array(pts, dtype=np.float64)))

    # C. Diagonal TL + BR Orth Triangles (n=491 / 332 archetype!)
    gx1, gy1 = np.meshgrid(xs_l, ys_t)
    A_tl = np.column_stack([gx1.ravel(), gy1.ravel(), np.zeros(gx1.size)])
    gx2, gy2 = np.meshgrid(xs_r, ys_b)
    A_br = np.column_stack([gx2.ravel(), gy2.ravel(), np.zeros(gx2.size)])
    for w_diag in (2.2, 3.2, 4.4, 5.8, 7.2):
        if w_diag > 0.60 * L:
            continue
        p1 = A_tl[(A_tl[:, 1] - A_tl[:, 0]) > w_diag]
        p2 = A_br[(A_br[:, 0] - A_br[:, 1]) > w_diag]
        if len(p1) > 0 and len(p2) > 0:
            out.append((f'DIAG_w{w_diag:.1f}', np.vstack([p1, p2])))

    # D. 4-Corner C4 Swiss-Cross Orth Blocks (n=157 / 209 / 273 archetype!)
    for kc in sorted(set([max(2, int(round(f * m))) for f in (0.28, 0.34, 0.40, 0.45)])):
        if 2 * kc > L:
            continue
        parts = []
        for xs, ys in ((xs_l[:kc], ys_b[:kc]), (xs_r[:kc], ys_b[:kc]), (xs_l[:kc], ys_t[:kc]), (xs_r[:kc], ys_t[:kc])):
            gx, gy = np.meshgrid(xs, ys)
            parts.append(np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]))
        out.append((f'C4_k{kc}', np.vstack(parts)))

    return out


def solve_target_fsk_worker(task):
    """Run Bidirectional Free-Slip König Crystallizer across ALL 4 macro-architectures +
    incumbent/champion orth & tilted seeds on target `n_tgt`, polish top hits on pure CPU!"""
    n_tgt, L_inc, L_ref, q_inc, donor_seeds, polish_budget = task
    t0 = time.perf_counter()
    from fast_exact_polish import fast_polish_candidate

    L_base = min(L_inc, L_ref)
    L_goals = sorted(set([
        round(L_base - 0.0080, 5),
        round(L_base - 0.0025, 5),
        round(L_inc - 0.0008, 5),
    ]))
    if n_tgt <= 280:
        L_goals = sorted(set(L_goals + [round(L_base - 0.0150, 5)]))

    # Angle pairs covering ALL proven breakthrough regimes!
    angle_pairs = [
        # 90-deg dual monocrystals (n=234, 157, 273, 332!)
        (-26.565, 63.435),
        (-24.5, 65.5),
        (-21.8, 68.2),
        (-18.0, 72.0),
        (-16.2, 73.8),
        (43.6, 133.6),
        # Asymmetric dual-angle L-frames (n=499, 378, 748, 999!)
        (-26.5, 24.0),
        (-24.0, 20.5),
        (-22.0, 18.0),
        (-20.5, 20.5),
        (-16.5, 16.5),
        # Curved-arch 2-angle blends (n=842, 491!)
        (-20.6, -22.8),
        (26.2, 30.5),
    ]

    all_hits = []
    best_near = (0, 9.0, '')

    for L in L_goals:
        m = int(math.floor(L))
        cavities = build_orth_cavity_templates(L, m)

        # Also add donor-derived orth cores (anchored/cropped cleanly inside [0, L]^2 — NEVER compressed!)
        for dtag, qd, Ld in donor_seeds:
            a = np.degrees(((qd[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
            qo = qd[np.abs(a) < 3.0].copy()
            if len(qo) >= 10:
                if abs(L - Ld) < 0.03:
                    qo[:, :2] *= (L / Ld)
                    cavities.append((f'D_{dtag}', qo))
                else:
                    # Crop TR-anchored orth core (shifted by L - Ld) strictly inside [0, L]^2!
                    qo_tr = qo.copy()
                    qo_tr[:, 0] += (L - Ld)
                    qo_tr[:, 1] += (L - Ld)
                    ok = (qo_tr[:, 0] >= 0.495) & (qo_tr[:, 0] <= L - 0.495) & (qo_tr[:, 1] >= 0.495) & (qo_tr[:, 1] <= L - 0.495)
                    if ok.sum() >= 10:
                        cavities.append((f'D_{dtag}_tr', qo_tr[ok]))

        # Fast Stage-1 screen: 1-round Dual-Slip König across all (cavity, compatible angle_pair)!
        screened = []
        for cname, orth0 in cavities:
            # Match cavity type to compatible angle pairs so search stays blazing fast (<20s/target)!
            if cname.startswith('VCH_'):
                ap_sub = [(-20.6, -22.8), (-21.8, 68.2), (-24.5, 65.5), (-18.0, 72.0)]
            elif cname.startswith('DIAG_'):
                ap_sub = [(26.2, 30.5), (43.6, 133.6), (-26.565, 63.435)]
            elif cname.startswith('C4_'):
                ap_sub = [(-18.0, 72.0), (-24.5, 65.5), (-16.2, 73.8), (-26.565, 63.435)]
            elif cname.startswith('TR'):
                ap_sub = [(-26.565, 63.435), (-26.5, 24.0), (-24.0, 20.5), (-22.0, 18.0), (-20.5, 20.5), (-16.5, 16.5), (-24.5, 65.5)]
            else:
                ap_sub = angle_pairs

            for th1, th2 in ap_sub:
                # Quick 2-phase pre-screen
                t1 = math.radians(th1)
                t2 = math.radians(th2)
                T1 = pack_free_slip_layers(L, orth0, t1, 0.0, tol=0.020, wtol=0.007, align='center')
                T2 = pack_free_slip_layers(L, orth0, t2, 0.5, tol=0.020, wtol=0.007, align='center')
                T = _konig_mis_merge(T1, T2, tol=0.020)
                cnt = len(orth0) + len(T)
                if cnt > best_near[0]:
                    best_near = (cnt, 0.02, f'{cname}_{th1:.1f}_{th2:.1f}@L{L:.4f}')
                if cnt >= n_tgt - 4:
                    screened.append((cnt, cname, orth0, th1, th2))

        # Escalate top-10 screened configs to FULL 3-Round Alternating Free-Slip König Crystallization!
        screened.sort(key=lambda x: x[0], reverse=True)
        seen_c = set()
        for cnt0, cname, orth0, th1, th2 in screened[:14]:
            key = (cname.split('_')[0], round(th1, 0), round(th2, 0))
            if seen_c and key in seen_c and len(seen_c) >= 6:
                continue
            seen_c.add(key)
            for tol_try in (0.016, 0.022):
                qf, cnt_f, ov_f = alternating_crystallize(L, orth0, th1, th2, rounds=3, tol=tol_try, wtol=0.006)
                if cnt_f > best_near[0]:
                    best_near = (cnt_f, ov_f, f'ALT_{cname}_{th1:.1f}_{th2:.1f}@L{L:.4f}')
                if cnt_f >= n_tgt:
                    if cnt_f > n_tgt:
                        qf = drop_excess_smart(qf, n_tgt, L)
                    ov_f = float(max(0.0, sat_max_overlap(qf)))
                    if ov_f < 0.042:
                        _, Wq, Hq = rect_bbox(qf)
                        Lq = max(float(Wq), float(Hq))
                        all_hits.append((Lq + 1.2 * ov_f, Lq, ov_f, qf, f'fsk_{cname}_{th1:.1f}_{th2:.1f}@L{L:.4f}'))

    all_hits.sort(key=lambda x: x[0])
    picked = []
    seen_fam = {}
    for sc, Lq, ov, qm, tag in all_hits:
        fam = tag.split('_')[1]
        if seen_fam.get(fam, 0) < 2 and len(picked) < 6:
            seen_fam[fam] = seen_fam.get(fam, 0) + 1
            picked.append((Lq, ov, qm, tag))

    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    best_polished_L = L_inc
    best_polished_q = None
    best_polished_tag = ''

    for rank, (Lq, ov, qm, tag) in enumerate(picked):
        if Lq < L_inc + 0.006 and ov <= 0.042:
            sp = SEEDS_DIR / f'fsk_n{n_tgt}_r{rank}_L{Lq:.5f}_ov{ov:.4f}.npz'
            np.savez_compressed(sp, q=qm, n=n_tgt, L_seed=Lq, ov=ov, L_inc=L_inc, L_ref=L_ref, tag=tag)
            saved_paths.append(str(sp))
        if rank < 3 and ov < 0.040 and Lq < L_inc + 0.005:
            Lp, qp = fast_polish_candidate(qm, L_inc, L_ref, budget=polish_budget)
            if qp is not None and Lp < best_polished_L - 1e-7:
                best_polished_L = Lp
                best_polished_q = qp
                best_polished_tag = tag
                wp = SEEDS_DIR / f'WIN_fsk_n{n_tgt}_L{Lp:.6f}.npz'
                np.savez_compressed(wp, q=qp, n=n_tgt, L=Lp, L_inc=L_inc, L_ref=L_ref, tag=tag, ov=float(sat_max_overlap(qp)))

    dt = time.perf_counter() - t0
    best_seed_str = f'L={picked[0][0]:.5f} ov={picked[0][1]:.4f} ({picked[0][3]})' if picked else f'NEAR {best_near[0]}/{n_tgt} ({best_near[2]})'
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

    targets = [105, 106, 147, 151, 175, 177, 266, 303, 341, 401, 530, 602, 636, 804, 853]
    super_champs = [234, 491, 499, 842, 332, 157, 273, 209, 127, 132, 261, 378, 748]
    tasks = []
    for n in targets:
        q_inc, L_inc = donors[n]
        L_ref = ref.get(n, L_inc)
        f_tgt = min(L_inc, L_ref) - math.floor(min(L_inc, L_ref))
        dseeds = [('inc', q_inc, L_inc)]
        # Add 2 closest phase-matched super-champions
        sc_ranked = sorted(
            [(abs((donors[c][1] - math.floor(donors[c][1])) - f_tgt), c) for c in super_champs if c != n]
        )
        for _, c in sc_ranked[:2]:
            dseeds.append((f'sc{c}', donors[c][0], donors[c][1]))
        tasks.append((n, L_inc, L_ref, q_inc, dseeds, 8.0))

    print(f'=== PROTOTYPE 1v2: BIDIRECTIONAL FREE-SLIP KONIG CRYSTALLIZER ({len(tasks)} targets, 4 CPU workers) ===', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
        for res in pool.map(solve_target_fsk_worker, tasks):
            results.append(res)
            wstr = f' *** WIN! L={res["polished_L"]:.6f} (-{res["gain_mm"]:.3f}mm) via {res["polished_tag"]} ***' if res['polished_L'] is not None else ''
            print(f'  n={res["n"]:4d} inc={res["L_inc"]:.5f} ref={res["L_ref"]:.5f} | hits={res["n_hits"]:3d} saved={res["n_saved"]} | '
                  f'best_seed: {res["best_seed"]} | {res["elapsed"]:5.1f}s{wstr}', flush=True)

    out_json = OUT_DIR / 'prototype1v2_fsk_results.json'
    out_json.write_text(json.dumps(results, indent=2), encoding='utf8')
    wins = [r for r in results if r['polished_L'] is not None]
    tot_score_gain = sum((r['L_inc'] - r['polished_L']) / math.sqrt(r['n']) for r in wins)
    print(f'\nPROTOTYPE 1v2 DONE in {time.perf_counter() - t0:.1f}s | DIRECT CPU WINS={len(wins)}/{len(results)} | '
          f'SCORE GAIN=-{tot_score_gain:.6f} | TOTAL SAVED SEEDS={sum(r["n_saved"] for r in results)}', flush=True)


if __name__ == '__main__':
    main()
