"""The 7-Family Macro-Structure Explorer & Global Packing Generator.

Searches BIG STRUCTURAL FAMILIES first (before compression) across all n = 1..1000:
  Family 1: 2-Brick Opposite-Corner (Stagger-2B, Corner-Touch, Stepped, DiagKiss ov<=3, ct in -1..2)
            with exact D4 x D4 low-pen0 orientation selection & smart kiss-zone deletion!
  Family 2: 2-Brick Adjacent-Wall Dual-Sign L-Band (Left + Bottom meeting at BL corner junction + TR AA sea)
            directly targeting dual-band WR families (n=804, 499, 792, 602, 853, 919, 859, 997, ...)
  Family 3: 3-Brick Diagonal Triple (Stagger-3B / Kiss-3B) & 4-Brick Pinwheel Frame (C4 / Asymmetric 4B)
  Family 4: Parametric Rational-Slope Diagonal Ribbon (n=491 / 367 / 261 WR-crusher family!)
  Family 5: Parametric Central Cross/Plus (n=273 / 209 WR-crusher!) & Single-Sign Bent-L (n=234 -18.3mm WR!)
  Family 6: Mohsen Karimi Full-Span Vertical Tilted Slab (S=1..6: n=401, 530, 577, 785, 842, 901, 962!)
  Family 7: Period-Spliced Brick Generator (for GPU Brick Factory) & Nematic From-Scratch Full-Box Explorer
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent
for _p in (DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from scipy.spatial import cKDTree

from family_bricks import (
    BrickCatalog, d4_brick, half_extent, rect_bbox,
    sat_max_overlap, sat_total_penalty,
)
from family_gpu import RATIONAL_ANGLES
from periodic_grow import _konig_mis_merge


def _sliding_lane_lattice(L: float, theta: float, w_max: float, h_max: float,
                          x_lo: float = 0.0, y_lo: float = 0.0,
                          lane_shift_mode: int = 0) -> np.ndarray:
    """Build a boundary-hugging sliding-lane tilted crystal inside [x_lo, x_lo+w_max] x [y_lo, y_lo+h_max]!
    Unlike a rigid lattice (which wastes ~0.5 square at EVERY lane end -> loses 6-12 squares!),
    each lane along the tilted u-axis slides independently along v to hug the box boundary!
    """
    ct, st = math.cos(theta), math.sin(theta)
    rad = 0.5 * (abs(ct) + abs(st))
    x_min, x_max = x_lo + rad - 0.015, x_lo + w_max - rad + 0.015
    y_min, y_max = y_lo + rad - 0.015, y_lo + h_max - rad + 0.015
    if x_max <= x_min or y_max <= y_min:
        return np.zeros((0, 3), dtype=np.float64)
    # Corners in rotated frame (u, v): x = u*ct - v*st, y = u*st + v*ct
    # => u = x*ct + y*st, v = -x*st + y*ct
    cx = np.array([x_min, x_max, x_min, x_max])
    cy = np.array([y_min, y_min, y_max, y_max])
    us = cx * ct + cy * st
    u_lo = int(math.floor(us.min())) - 1
    u_hi = int(math.ceil(us.max())) + 1
    pts = []
    # For each parallel lane u_k (pitch 1.0 along u), compute exact valid interval [v_lo, v_hi]
    # satisfying x_min <= u*ct - v*st <= x_max AND y_min <= u*st + v*ct <= y_max!
    u_off = 0.25 if (lane_shift_mode % 2 == 0) else 0.75
    for k in range(u_lo, u_hi + 1):
        u = float(k) + u_off
        # x = u*ct - v*st in [x_min, x_max]
        v_lo, v_hi = -1e9, 1e9
        if abs(st) > 1e-9:
            a1 = (u * ct - x_max) / st
            a2 = (u * ct - x_min) / st
            if a1 > a2:
                a1, a2 = a2, a1
            v_lo = max(v_lo, a1); v_hi = min(v_hi, a2)
        elif not (x_min <= u * ct <= x_max):
            continue
        # y = u*st + v*ct in [y_min, y_max]
        if abs(ct) > 1e-9:
            b1 = (y_min - u * st) / ct
            b2 = (y_max - u * st) / ct
            if b1 > b2:
                b1, b2 = b2, b1
            v_lo = max(v_lo, b1); v_hi = min(v_hi, b2)
        elif not (y_min <= u * st <= y_max):
            continue
        if v_hi < v_lo - 1e-6:
            continue
        cnt_lane = int(math.floor(v_hi - v_lo + 1e-6)) + 1
        if cnt_lane <= 0:
            continue
        slack = (v_hi - v_lo) - (cnt_lane - 1)
        if lane_shift_mode < 2:
            v0 = v_lo + 0.5 * slack  # centered in lane
        elif lane_shift_mode == 2:
            v0 = v_lo + (0.05 * slack if (k % 2 == 0) else 0.95 * slack)  # alternating wall-hug
        else:
            v0 = v_lo + 0.02 * slack  # bottom-hug
        for j in range(cnt_lane):
            v = v0 + float(j)
            pts.append((u * ct - v * st, u * st + v * ct, theta))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def _dominant_angle(arr: np.ndarray) -> float:
    a = ((arr[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    t = np.abs(a[np.abs(a) > 0.03])
    return float(np.median(t)) if len(t) >= 4 else math.atan(0.5)


def _pair_aabb_ov(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ha = half_extent(a[:, 2])[:, None]
    hb = half_extent(b[:, 2])[None, :]
    ox = np.maximum(0.0, np.minimum(a[:, 0:1] + ha, b[None, :, 0] + hb) - np.maximum(a[:, 0:1] - ha, b[None, :, 0] - hb))
    oy = np.maximum(0.0, np.minimum(a[:, 1:2] + ha, b[None, :, 1] + hb) - np.maximum(a[:, 1:2] - ha, b[None, :, 1] - hb))
    return ox * oy


def _sat_conflict_against_set(cands: np.ndarray, fixed: np.ndarray, tol: float = 0.002) -> np.ndarray:
    """Return boolean array of len(cands): True if candidate collides (>tol) with ANY square in fixed."""
    if len(cands) == 0 or len(fixed) == 0:
        return np.zeros(len(cands), dtype=bool)
    sdm = cKDTree(cands[:, :2]).sparse_distance_matrix(cKDTree(fixed[:, :2]), max_distance=1.415 - tol, output_type='coo_matrix')
    if sdm.nnz == 0:
        return np.zeros(len(cands), dtype=bool)
    ii, jj = sdm.row, sdm.col
    dx = cands[ii, 0] - fixed[jj, 0]
    dy = cands[ii, 1] - fixed[jj, 1]
    ci, si = np.cos(cands[ii, 2]), np.sin(cands[ii, 2])
    cj, sj = np.cos(fixed[jj, 2]), np.sin(fixed[jj, 2])
    rad = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(si * cj - ci * sj))
    sep = np.maximum(
        np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
        np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)),
    )
    bad = np.zeros(len(cands), dtype=bool)
    bad[ii[(rad - sep) > tol]] = True
    return bad


def _greedy_delete_overlaps(arr: np.ndarray, k_del: int, focus_xy: Tuple[float, float],
                            protected_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Greedily delete exactly k_del squares maximizing overlap reduction near focus_xy."""
    n = len(arr)
    if k_del <= 0:
        return np.arange(n, dtype=np.int32)
    keep = np.ones(n, dtype=bool)
    if protected_mask is None:
        protected_mask = np.zeros(n, dtype=bool)
    d2 = (arr[:, 0] - focus_xy[0]) ** 2 + (arr[:, 1] - focus_xy[1]) ** 2
    # Compute pairwise SAT overlap matrix for close pairs only
    pairs = cKDTree(arr[:, :2]).query_pairs(1.415, output_type='ndarray')
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        dx = arr[i, 0] - arr[j, 0]; dy = arr[i, 1] - arr[j, 1]
        ci, si = np.cos(arr[i, 2]), np.sin(arr[i, 2])
        cj, sj = np.cos(arr[j, 2]), np.sin(arr[j, 2])
        rad = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(si * cj - ci * sj))
        sep = np.maximum(
            np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
            np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)),
        )
        ov = rad - sep
        for a_i, b_i, o_v in zip(i.tolist(), j.tolist(), ov.tolist()):
            if o_v > 1e-6:
                w = o_v * o_v
                adj[a_i].append((b_i, w))
                adj[b_i].append((a_i, w))
    ov_sum = np.array([sum(w for _, w in adj[i]) for i in range(n)], dtype=np.float64)
    for _ in range(k_del):
        elig = np.flatnonzero(keep & (~protected_mask))
        if len(elig) == 0:
            elig = np.flatnonzero(keep)
        # Prefer squares with positive overlap, then closest to focus_xy
        pos = elig[ov_sum[elig] > 1e-10]
        if len(pos):
            # Score by overlap / (1 + 0.08 * dist^2)
            sc = ov_sum[pos] / (1.0 + 0.04 * d2[pos])
            pick = int(pos[int(np.argmax(sc))])
        else:
            pick = int(elig[int(np.argmin(d2[elig]))])
        keep[pick] = False
        for nb, w in adj[pick]:
            if keep[nb]:
                ov_sum[nb] = max(0.0, ov_sum[nb] - w)
    return np.flatnonzero(keep)


# ============================================================================
# FAMILY 1: 2-Brick Opposite-Corner (Stagger-2B, Corner-Touch, Stepped, DiagKiss)
# ============================================================================
def assemble_2b_diagkiss(
    m: int,
    b1: dict,
    b2: dict,
    ct: int = 0,
    del_aa_mode: int = 0,  # 0=delete from bricks only, 1=hybrid (delete some AA from BL/TR corners!)
    L_override: Optional[float] = None,
) -> Optional[Tuple[float, np.ndarray, np.ndarray, float, str]]:
    """Exact 4-Quadrant Opposite-Corner 2-Brick Assembler covering:
      - Stagger / Edge-Touch / Corner-Touch (ov_x <= 0, ov_y <= 0)
      - Stepped Edge-Kiss (ov_x > 0 or ov_y > 0)
      - Diagonal-Kiss (ov_x in 1..3, ov_y in 1..3)
      - Corner Transmutation ct in {-1, 0, +1, +2} -> n = m^2 + g1 + g2 - ct
    Tests best D4 orientations of (b1, b2) to minimize initial kiss penalty pen0!
    """
    K1, W1, g1 = int(b1['w']), int(b1['h']), int(b1['g'])
    W2, K2, g2 = int(b2['w']), int(b2['h']), int(b2['g'])
    if K1 < 2 or W1 < 2 or W2 < 2 or K2 < 2 or K1 >= m or W2 >= m or W1 >= m or K2 >= m:
        return None
    dx = K1 + W2 - m
    dy = W1 + K2 - m
    if dx < -2 or dy < -2 or dx > 3 or dy > 3:
        return None
    target_n = m * m + g1 + g2 - ct

    f = max(b1['f'], b2['f'])
    L = float(m) + f if L_override is None else float(L_override)

    # Build AA complement blocks!
    if dx >= 0 and dy >= 0:
        bl_nx, bl_ny = m - W2, m - W1
        tr_nx, tr_ny = W2 - dx, W1 - dy
        if bl_nx < 1 or bl_ny < 1 or tr_nx < 0 or tr_ny < 0:
            return None
        bl_pts = [(i + 0.5, j + 0.5, 0.0) for i in range(bl_nx) for j in range(bl_ny)]
        tr_x0, tr_y0 = L - tr_nx, L - tr_ny
        tr_pts = [(tr_x0 + i + 0.5, tr_y0 + j + 0.5, 0.0) for i in range(tr_nx) for j in range(tr_ny)]
        aa_pts = bl_pts + tr_pts
        cx_k = bl_nx + 0.5 * (dx + f)
        cy_k = bl_ny + 0.5 * (dy + f)
    else:
        # Staggered / non-overlapping along at least one axis: use exact stagger2b complement!
        # B1 at TL: [0, K1+fx1] x [L-(W1+fy1), L]; B2 at BR: [L-(W2+fx2), L] x [0, K2+fy2]
        aa_pts = []
        # Left under B1: K1 x (m - W1)
        for i in range(K1):
            for j in range(m - W1):
                aa_pts.append((i + 0.5, j + 0.5, 0.0))
        # Right above B2: W2 x (m - K2)
        for i in range(W2):
            for j in range(m - K2):
                aa_pts.append((L - W2 + i + 0.5, L - (m - K2) + j + 0.5, 0.0))
        # Middle strip if dx < 0 (d = -dx > 0 columns between B1 and B2)
        if dx < 0:
            d = -dx
            x_bot0 = L - W2 - b2['fx'] - d
            x_top0 = K1 + b1['fx']
            x_mid0 = K1 + 0.5 * f
            for i in range(d):
                for j in range(K2):
                    aa_pts.append((x_bot0 + i + 0.5, j + 0.5, 0.0))
                for j in range(K2, m - W1):
                    aa_pts.append((x_mid0 + i + 0.5, j + 0.5 + 0.5 * f, 0.0))
                for j in range(max(K2, m - W1), m):
                    aa_pts.append((x_top0 + i + 0.5, j + 0.5 + f, 0.0))
        elif dy < 0:
            # Overlap in x (dx >= 0) but gap in y (-dy > 0): flip role to rows!
            # Simpler: put BL = (m-W2) x (m-W1), TR = (m-K1) x (m-K2), plus middle horizontal rows!
            aa_pts = []
            for i in range(m - W2):
                for j in range(m - W1):
                    aa_pts.append((i + 0.5, j + 0.5, 0.0))
            for i in range(m - K1):
                for j in range(m - K2):
                    aa_pts.append((L - (m - K1) + i + 0.5, L - (m - K2) + j + 0.5, 0.0))
            # Remaining gap between x in [m-W2, K1] and y in [K2, m-W1]
            for i in range(dx):
                for j in range(-dy):
                    aa_pts.append((m - W2 + 0.5 * f + i + 0.5, K2 + 0.5 * f + j + 0.5, 0.0))
        cx_k = 0.5 * (K1 + (L - W2))
        cy_k = 0.5 * (K2 + (L - W1))

    aa_arr = np.asarray(aa_pts, dtype=np.float64) if aa_pts else np.zeros((0, 3), dtype=np.float64)
    k_del = len(b1['arr']) + len(b2['arr']) + len(aa_arr) - target_n
    if k_del < -1 or k_del > 12:
        return None

    # Test 4 same-shape D4 orientations for b1 and b2 -> pick the lowest kiss-overlap orientation!
    b1_vars = [d4_brick(b1, op) for op in ('id', 'flipx', 'flipy', 'rot180')]
    b2_vars = [d4_brick(b2, op) for op in ('id', 'flipx', 'flipy', 'rot180')]

    best_res = None
    for o1, bv1 in enumerate(b1_vars):
        p1 = bv1['arr'].copy()
        p1[:, 1] += L - W1 - bv1['fy']
        for o2, bv2 in enumerate(b2_vars):
            p2 = bv2['arr'].copy()
            p2[:, 0] += L - W2 - bv2['fx']
            # Quick AABB kiss score between p1 and p2
            all_p = np.vstack([p1, p2, aa_arr]) if len(aa_arr) else np.vstack([p1, p2])
            n_br = len(p1) + len(p2)
            if k_del > 0:
                prot = np.zeros(len(all_p), dtype=bool)
                if del_aa_mode == 0:
                    prot[n_br:] = True  # delete only from bricks
                else:
                    # Allow deleting near kiss corner from BOTH bricks and AA!
                    dist_k = np.hypot(all_p[:, 0] - cx_k, all_p[:, 1] - cy_k)
                    prot = dist_k > max(3.5, math.hypot(max(1, dx), max(1, dy)) + 2.2)
                keep_idx = _greedy_delete_overlaps(all_p, k_del, (cx_k, cy_k), prot)
                arr = all_p[keep_idx]
            elif k_del == -1:
                # Corner insertion (ct = -1): insert 1 square at the kiss center!
                ins = np.array([[cx_k, cy_k, 0.5 * (_dominant_angle(p1) + _dominant_angle(p2))]], dtype=np.float64)
                arr = np.vstack([all_p, ins])
            else:
                arr = all_p
            if len(arr) != target_n:
                continue
            pen0 = sat_total_penalty(arr)
            if best_res is None or pen0 < best_res[0]:
                # Build exact seam melt_mask: squares within radius of kiss zone + brick inner borders!
                rk = max(3.2, math.hypot(max(1, abs(dx)), max(1, abs(dy))) + 2.5)
                near_kiss = np.hypot(arr[:, 0] - cx_k, arr[:, 1] - cy_k) <= rk
                near_seam = (
                    (np.abs(arr[:, 0] - (K1 + b1['fx'])) < 1.6)
                    | (np.abs(arr[:, 0] - (L - W2 - b2['fx'])) < 1.6)
                    | (np.abs(arr[:, 1] - (L - W1 - b1['fy'])) < 1.6)
                    | (np.abs(arr[:, 1] - (K2 + b2['fy'])) < 1.6)
                )
                msk = (near_kiss | near_seam).astype(np.uint8)
                da = _dominant_angle(arr)
                tag = f'DK({dx},{dy})ct{ct}_{K1}x{W1}g{g1}+{W2}x{K2}g{g2}'
                best_res = (pen0, arr, msk, da, tag)
    return best_res


def gen_family1_2brick(n: int, L_inc: float, by_g: Dict[int, List[dict]], max_cands: int = 40) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    """Generate top Family 1 (2-Brick Opposite-Corner: Stagger / Touch / Stepped / DiagKiss) candidates!"""
    m = int(math.isqrt(n))
    S = n - m * m
    if S <= 0 or m < 8:
        return []
    f_inc = L_inc - m
    # Collect promising (f_pair, b1, b2, ct) pairs strictly beating f_inc + 0.004 (so melting can pull below f_inc!)
    pairs = []
    f_cap = f_inc + 0.004
    for g1 in range(1, S + 3):
        if g1 not in by_g:
            continue
        for b1 in by_g[g1]:
            if b1['f'] >= f_cap:
                break
            K1, W1 = b1['w'], b1['h']
            if K1 >= m or W1 >= m:
                continue
            for ct in (0, 1, 2):
                g2 = S + ct - g1
                if g2 < g1 or g2 not in by_g:
                    continue
                for b2 in by_g[g2]:
                    fp = max(b1['f'], b2['f'])
                    if fp >= f_cap:
                        break
                    W2, K2 = b2['w'], b2['h']
                    if W2 >= m or K2 >= m:
                        continue
                    dx = K1 + W2 - m
                    dy = W1 + K2 - m
                    if -1 <= dx <= 3 and -1 <= dy <= 3:
                        # Priority: prefer low fp AND low overlap area (easier to melt cleanly!)
                        ov_area = max(0, dx) * max(0, dy) + 0.4 * (max(0, dx) + max(0, dy)) + 0.5 * abs(ct)
                        score = fp + 0.005 * ov_area
                        pairs.append((score, fp, b1, b2, ct))
    pairs.sort(key=lambda x: x[0])

    # Assemble top diverse pairs and rank by actual initial kiss penalty pen0 + 20 * (fp - f_inc)!
    assembled = []
    seen = set()
    for _, fp, b1, b2, ct in pairs[:max_cands * 3]:
        sig = (b1['w'], b1['h'], b1['g'], b2['w'], b2['h'], b2['g'], ct)
        if sig in seen:
            continue
        seen.add(sig)
        for dm in (0, 1):
            res = assemble_2b_diagkiss(m, b1, b2, ct=ct, del_aa_mode=dm)
            if res is not None:
                pen0, arr, msk, da, tag = res
                # Score combines theoretical f and kiss overlap penalty
                rank_sc = pen0 + 18.0 * max(0.0, fp - (f_inc - 0.015))
                assembled.append((rank_sc, pen0, arr, msk, da, tag + ('' if dm == 0 else '_aa')))
        if len(assembled) >= max_cands * 2:
            break
    assembled.sort(key=lambda x: x[0])
    return [(x[2], x[3], x[4], x[5]) for x in assembled[:max_cands]]


# ============================================================================
# FAMILY 2: Adjacent-Wall Dual-Sign L-Band (Left + Bottom meeting at BL corner!)
# ============================================================================
def gen_family2_lband(n: int, L_inc: float, by_g: Dict[int, List[dict]], max_cands: int = 24) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    """Build Adjacent-Wall Dual-Sign L-Band layouts (Mohsen Karimi / n=810, 985, 805 family!):
      - Left-wall vertical tilted band B1 (w1 x h1 + g1) at [0, w1+fx1] x [L - h1 - fy1, L] with +theta
      - Bottom-wall horizontal tilted band B2 (w2 x h2 + g2) at [L - w2 - fx2, L] x [0, h2+fy2] with -theta
      -Wait: when h1 > m - h2 AND w2 > m - w1, B1 runs along LEFT wall down to BL corner,
        B2 runs along BOTTOM wall left to BL corner, and TR is a giant (m - w1) x (m - h2) pure AA sea!
      - Directly attacks single-band wrong-basin traps like n=804, 499, 792, 602, 853, 919, 859, 997!
    """
    m = int(math.isqrt(n))
    S = n - m * m
    if S < 4 or m < 12:
        return []
    f_inc = L_inc - m
    f_cap = f_inc + 0.010

    # Find elongated thin bricks (aspect ratio >= 1.5, w <= m//2, h >= m//2) for vertical/horizontal bands!
    tall_by_g: Dict[int, List[dict]] = {}
    for g, lst in by_g.items():
        if g > S + 4:
            continue
        talls = [b for b in lst if b['f'] < f_cap and b['w'] <= m // 2 + 1 and b['h'] >= m // 2 and b['h'] <= m and b['h'] > b['w']]
        if talls:
            tall_by_g[g] = talls[:20]

    cands = []
    seen = set()
    # v13: iterate balanced dual-band splits g1 ~ S/2 FIRST so small g1=1 bricks never starve balanced L-bands!
    g1_order = sorted(tall_by_g.keys(), key=lambda g: (abs(g - 0.5 * S), g))
    for g1 in g1_order:
        lst1 = tall_by_g[g1]
        per_g1 = 0
        for b1 in lst1:
            w1, h1 = b1['w'], b1['h']
            for ct in (0, 1, 2, -1):
                g2 = S + ct - g1
                if g2 < 1 or g2 not in tall_by_g:
                    continue
                for b2_tall in tall_by_g[g2]:
                    # Transpose b2_tall so it lies horizontally along the bottom wall: (w2 = b2_tall.h, h2 = b2_tall.w)!
                    w2, h2 = b2_tall['h'], b2_tall['w']
                    if w1 + h2 >= m + 3:
                        continue
                    ov_y = h1 + h2 - m
                    if not (-1 <= ov_y <= 4):
                        continue
                    fp = max(b1['f'], b2_tall['f'])
                    if fp >= f_cap:
                        continue
                    sig = (w1, h1, g1, w2, h2, g2, ct)
                    if sig in seen:
                        continue
                    seen.add(sig)

                    # Orient B1 to positive tilt (+theta) and B2 to negative tilt (-theta) for OPPOSITE-SIGN L-band!
                    b2 = d4_brick(b2_tall, 'T')
                    L = float(m) + fp
                    p1_base = b1['arr'].copy()
                    a1 = ((p1_base[:, 2] + math.pi / 4) % (math.pi / 2)) - math.pi / 4
                    if float(np.median(a1[np.abs(a1) > 0.03])) < 0 if np.any(np.abs(a1) > 0.03) else False:
                        b1_use = d4_brick(b1, 'flipx')
                    else:
                        b1_use = b1
                    p2_base = b2['arr'].copy()
                    a2 = ((p2_base[:, 2] + math.pi / 4) % (math.pi / 2)) - math.pi / 4
                    if float(np.median(a2[np.abs(a2) > 0.03])) > 0 if np.any(np.abs(a2) > 0.03) else False:
                        b2_use = d4_brick(b2, 'flipy')
                    else:
                        b2_use = b2

                    # Place B1 at TL [0, w1+fx1] x [L - h1 - fy1, L]
                    p1 = b1_use['arr'].copy()
                    p1[:, 1] += L - h1 - b1_use['fy']
                    # Place B2 at BL [0, w2+fx2] x [0, h2+fy2]
                    p2 = b2_use['arr'].copy()
                    # Fill AA complement:
                    #   1) TR block: (m - w1) x (m - h2) at [L - (m - w1), L] x [L - (m - h2), L]
                    #   2) BR extension (if w2 < m): (m - w2) x h2 at [L - (m - w2), L] x [0, h2]
                    #   3) 1-row AA gutter (if ov_y == -1): w1 x 1 at [0, w1] x [h2 + 0.5*fp, h2 + 0.5*fp + 1]
                    aa_pts = []
                    tr_nx, tr_ny = m - w1, m - h2
                    for i in range(tr_nx):
                        for j in range(tr_ny):
                            aa_pts.append((L - tr_nx + i + 0.5, L - tr_ny + j + 0.5, 0.0))
                    if w2 < m:
                        for i in range(m - w2):
                            for j in range(h2):
                                aa_pts.append((L - (m - w2) + i + 0.5, j + 0.5, 0.0))
                    if ov_y == -1:
                        for i in range(w1):
                            aa_pts.append((i + 0.5, h2 + 0.5 * fp + 0.5, 0.0))
                    aa_arr = np.asarray(aa_pts, dtype=np.float64) if aa_pts else np.zeros((0, 3), dtype=np.float64)
                    all_p = np.vstack([p1, p2, aa_arr]) if len(aa_arr) else np.vstack([p1, p2])
                    k_del = len(all_p) - n
                    if k_del < 0 or k_del > max(0, w1 * ov_y) + 4:
                        continue
                    # Delete k_del overlapping squares in the BL junction [0, w1+1] x [L-h1-1, h2+1]!
                    jx, jy = 0.5 * w1, 0.5 * (h2 + (L - h1))
                    prot = np.zeros(len(all_p), dtype=bool)
                    prot[len(p1) + len(p2):] = True  # protect AA sea
                    keep = _greedy_delete_overlaps(all_p, k_del, (jx, jy), prot)
                    arr = all_p[keep]
                    if len(arr) != n:
                        continue
                    pen0 = sat_total_penalty(arr)
                    # Melt mask: BL junction + tilted band inner boundaries!
                    msk = (
                        ((arr[:, 0] < w1 + 2.0) & (arr[:, 1] < h2 + 2.5))
                        | (np.abs(arr[:, 0] - (w1 + b1_use['fx'])) < 1.5)
                        | (np.abs(arr[:, 1] - (h2 + b2_use['fy'])) < 1.5)
                    ).astype(np.uint8)
                    da = _dominant_angle(arr)
                    tag = f'LBND_ov{ov_y}ct{ct}_{w1}x{h1}g{g1}+{w2}x{h2}g{g2}'
                    cands.append((pen0 + 18.0 * max(0.0, fp - (f_inc - 0.012)), arr, msk, da, tag))
                    per_g1 += 1
                    if per_g1 >= 8 or len(cands) >= max_cands * 4:
                        break
                if per_g1 >= 8 or len(cands) >= max_cands * 4:
                    break
            if per_g1 >= 8 or len(cands) >= max_cands * 4:
                break
        if len(cands) >= max_cands * 4:
            break

    cands.sort(key=lambda x: x[0])
    return [(x[1], x[2], x[3], x[4]) for x in cands[:max_cands]]


# ============================================================================
# FAMILY 3: 3-Brick Diagonal Triple & 4-Brick Pinwheel Frame!
# ============================================================================
def gen_family3_multi_brick(n: int, L_inc: float, by_g: Dict[int, List[dict]], max_cands: int = 20) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    """Generates BOTH:
      - 3a) Stagger-3B / Kiss-3B: 3 bricks along the anti-diagonal (w1+w2+w3 <= m+1, h1+h2+h3 <= m+1)
      - 3b) 4-Brick Pinwheel Frame (C4 / 2-pair symmetric around a central AA core!)
            Huge leverage for high S = 12..36 where 4 small bricks beat 2 big bricks!
    """
    m = int(math.isqrt(n))
    S = n - m * m
    if S < 3 or m < 12:
        return []
    f_inc = L_inc - m
    f_cap = f_inc + 0.008
    out = []

    # --- 3b: 4-Brick Pinwheel Frame (TL-left w x h, TR-top h x w, BR-right w x h, BL-bot h x w) ---
    # Exact pinwheel algebra: w + h = m + ov (ov in {0, 1}), central AA core = (h - w) x (h - w) (or (h-w-ov)!)
    # Total area: 4*(w*h + g) + (m - 2*w)^2? Wait:
    # Let brick B = (w, h, g) with w < h and w + h = m + ov (ov in 0..1)!
    #   Brick 1 (Left-Top):  [0, w+fx] x [L-(h+fy), L]
    #   Brick 2 (Top-Right): rot270(B) = (h, w) at [L-(h+fy), L] x [L-(w+fx), L] ->Wait: width h, height w!
    #   Brick 3 (Right-Bot): rot180(B) = (w, h) at [L-(w+fx), L] x [0, h+fy]
    #   Brick 4 (Bot-Left):  rot90(B)  = (h, w) at [0, h+fy] x [0, w+fx]
    #   Central AA square: (m - 2*w) x (m - 2*w) centered at (L/2, L/2)!
    #   Check count when w + h = m (ov=0):
    #     4*w*h + (m - 2*w)^2 = 4*w*(m-w) + m^2 - 4*m*w + 4*w^2 = m^2 !! EXACT IDENTITY!!
    #     Plus 4*g surplus -> TOTAL = m^2 + 4*g !!
    #   AND when w + h = m + 1 (ov=1):
    #     4*w*(m+1-w) + (m - 2*w)^2 = m^2 + 4*w ->Wait: overlaps at 4 corners of size 1x(w)?? No!
    #     At each of the 4 corners, B_i and B_{i+1} overlap in a w x w? NO!
    #     Check B1 [0, w] x [m-h, m] and B2 [m-h, m] x [m-w, m]:
    #       When w + h = m: B1 x=[0, w], B2 x=[w, m] -> DISJOINT (only fractional fx+fy overlap)!
    #       When w + h = m + 1: B1 x=[0, w], B2 x=[w-1, m] -> overlap is 1 x w? No, B2 y=[m-w, m] so overlap is 1 x w!
    #   Even better: asymmetric 2-pair pinwheel with B1=(w1, h1, g1) on Left & Right and B2=(h2, w2, g2) on Top & Bot
    #   where w1 + h2 = m and h1 + w2 = m -> 2*w1*h1 + 2*w2*h2 + (m - 2*w1)*(m - 2*w2)?
    #     Let's check: w1+h2 = m => h2 = m-w1; h1+w2 = m => h1 = m-w2.
    #     2*w1*(m-w2) + 2*w2*(m-w1) + (m-2*w1)*(m-2*w2) = m^2 !! EXACT IDENTITY FOR ANY (w1, w2)!!
    #     TOTAL = m^2 + 2*(g1 + g2)!! (Or with 4 DIFFERENT bricks of same (w1, h1) & (h2, w2): m^2 + g1+g2+g3+g4!!)
    for w1 in range(3, m // 2):
        for w2 in range(w1, m // 2):
            h1 = m - w2
            h2 = m - w1
            # Need bricks of shape (w1, h1) and (w2, h2) with g1+g2+g3+g4 - ct = S!
            # Collect best bricks for shape1=(w1, h1) and shape2=(w2, h2) centered around g ~ S/4!
            s1_list = []
            s2_list = []
            g_max_arm = max(3, S - 2)
            for g in range(1, g_max_arm + 1):
                for b in by_g.get(g, []):
                    if b['f'] >= f_cap:
                        break
                    if b['w'] == w1 and b['h'] == h1:
                        s1_list.append(b)
                    if b['w'] == w2 and b['h'] == h2:
                        s2_list.append(b)
            if not s1_list or not s2_list:
                continue
            g_target = 0.25 * S
            s1_list.sort(key=lambda b: (abs(b['g'] - g_target), b['f']))
            s2_list.sort(key=lambda b: (abs(b['g'] - g_target), b['f']))
            s2_by_g: Dict[int, List[dict]] = {}
            for b in s2_list:
                s2_by_g.setdefault(b['g'], []).append(b)
            # Match g1 + g3 + g2 + g4 = S + ct (ct in {0, 1, 2})
            for b1 in s1_list[:8]:
                for b3 in s1_list[:8]:
                    if b3['g'] < b1['g']:
                        continue
                    for b2 in s2_list[:8]:
                        for ct in (0, 1, 2):
                            g4 = S + ct - (b1['g'] + b3['g'] + b2['g'])
                            if g4 < b2['g'] or g4 not in s2_by_g:
                                continue
                            b4 = s2_by_g[g4][0]
                            fp = max(b1['f'], b2['f'], b3['f'], b4['f'])
                            if fp >= f_cap:
                                continue
                            L = float(m) + fp
                            # Place 4 bricks in pinwheel:
                            #   B1 (w1 x h1) at Left-Top:  [0, w1+fx1] x [L-(h1+fy1), L]
                            #   B2_T (h2 x w2) at Top-Right: [L-(h2+fy2), L] x [L-(w2+fx2), L]
                            #   B3_180 (w1 x h1) at Right-Bot: [L-(w1+fx3), L] x [0, h1+fy3]
                            #   B4_T180 (h2 x w2) at Bot-Left: [0, h2+fy4] x [0, w2+fx4]
                            p1 = b1['arr'].copy(); p1[:, 1] += L - h1 - b1['fy']
                            b2r = d4_brick(b2, 'rot270')
                            p2 = b2r['arr'].copy(); p2[:, 0] += L - h2 - b2r['fx']; p2[:, 1] += L - w2 - b2r['fy']
                            b3r = d4_brick(b3, 'rot180')
                            p3 = b3r['arr'].copy(); p3[:, 0] += L - w1 - b3r['fx']
                            b4r = d4_brick(b4, 'rot90')
                            p4 = b4r['arr'].copy()
                            # Central AA core: (m - 2*w1) x (m - 2*w2) centered!
                            cx_n, cy_n = m - 2 * w1, m - 2 * w2
                            aa_pts = []
                            cx0 = 0.5 * (L - cx_n)
                            cy0 = 0.5 * (L - cy_n)
                            for i in range(cx_n):
                                for j in range(cy_n):
                                    aa_pts.append((cx0 + i + 0.5, cy0 + j + 0.5, 0.0))
                            aa_arr = np.asarray(aa_pts, dtype=np.float64) if aa_pts else np.zeros((0, 3), dtype=np.float64)
                            all_p = np.vstack([p1, p2, p3, p4, aa_arr]) if len(aa_arr) else np.vstack([p1, p2, p3, p4])
                            k_del = len(all_p) - n
                            if k_del < 0 or k_del > 4:
                                continue
                            if k_del > 0:
                                prot = np.zeros(len(all_p), dtype=bool)
                                prot[len(all_p) - len(aa_arr):] = True
                                keep = _greedy_delete_overlaps(all_p, k_del, (0.5 * L, 0.5 * L), prot)
                                arr = all_p[keep]
                            else:
                                arr = all_p
                            if len(arr) != n:
                                continue
                            pen0 = sat_total_penalty(arr)
                            # Melt mask: the 4 corner-junction seams + inner core border!
                            msk = (
                                (np.abs(arr[:, 0] - w1) < 1.8) | (np.abs(arr[:, 0] - (L - w1)) < 1.8)
                                | (np.abs(arr[:, 1] - w2) < 1.8) | (np.abs(arr[:, 1] - (L - w2)) < 1.8)
                            ).astype(np.uint8)
                            tag = f'PIN4_ct{ct}_{w1}x{h1}({b1["g"]},{b3["g"]})+{w2}x{h2}({b2["g"]},{b4["g"]})'
                            out.append((pen0 + 18.0 * max(0.0, fp - (f_inc - 0.012)), arr, msk, _dominant_angle(arr), tag))
                            if len(out) >= 40:
                                break

    # --- 3a: 3-Brick Diagonal Triple (w1+w2+w3 == m, h1+h2+h3 == m, g1+g2+g3 == S) ---
    for g1 in range(1, S // 3 + 1):
        l1 = [b for b in by_g.get(g1, []) if b['f'] < f_cap and b['w'] <= m - 6 and b['h'] <= m - 6][:8]
        for b1 in l1:
            for g2 in range(g1, (S - g1) // 2 + 1):
                g3 = S - g1 - g2
                if g3 < g2:
                    continue
                l2 = [b for b in by_g.get(g2, []) if b['f'] < f_cap and b1['w'] + b['w'] <= m - 3 and b1['h'] + b['h'] <= m - 3][:6]
                l3 = [b for b in by_g.get(g3, []) if b['f'] < f_cap and b['w'] <= m - 6 and b['h'] <= m - 6][:6]
                for b2 in l2:
                    for b3 in l3:
                        dx = m - (b1['w'] + b2['w'] + b3['w'])
                        dy = m - (b1['h'] + b2['h'] + b3['h'])
                        if dx < 0 or dy < 0 or dx > 2 or dy > 2:
                            continue
                        fp = max(b1['f'], b2['f'], b3['f'])
                        L = float(m) + fp
                        w1, h1 = b1['w'], b1['h']
                        w2, h2 = b2['w'], b2['h']
                        w3, h3 = b3['w'], b3['h']
                        p1 = b1['arr'].copy(); p1[:, 1] += L - h1 - b1['fy']
                        p3 = b3['arr'].copy(); p3[:, 0] += L - w3 - b3['fx']
                        dx_L = 1 if dx >= 1 else 0; dx_R = dx - dx_L
                        dy_B = 1 if dy >= 1 else 0; dy_T = dy - dy_B
                        ox2 = 0.5 * (float(w1 + dx_L) + (L - float(w3 + dx_R + w2) - b2['fx']))
                        oy2 = 0.5 * (float(h3 + dy_B) + (L - float(h1 + dy_T + h2) - b2['fy']))
                        p2 = b2['arr'].copy(); p2[:, 0] += ox2; p2[:, 1] += oy2
                        aa = []
                        for i in range(w1):
                            for j in range(m - h1):
                                aa.append((i + 0.5, j + 0.5, 0.0))
                        for i in range(w3):
                            for j in range(m - h3):
                                aa.append((L - w3 + i + 0.5, h3 + fp + j + 0.5, 0.0))
                        for i in range(w2):
                            for j in range(h3 + dy_B):
                                aa.append((w1 + dx_L + i + 0.5, j + 0.5, 0.0))
                        for i in range(w2):
                            for j in range(h1 + dy_T):
                                aa.append((L - w3 - dx_R - w2 + i + 0.5, L - h1 - dy_T + j + 0.5, 0.0))
                        for i in range(dx_L):
                            for j in range(h3 + dy_B + h2):
                                aa.append((w1 + i + 0.5, j + 0.5, 0.0))
                            for j in range(h1 + dy_T):
                                aa.append((w1 + b1['fx'] + i + 0.5, L - h1 - dy_T + j + 0.5, 0.0))
                        for i in range(dx_R):
                            for j in range(h3 + dy_B):
                                aa.append((L - w3 - b3['fx'] - dx_R + i + 0.5, j + 0.5, 0.0))
                            for j in range(h2 + dy_T + h1):
                                aa.append((L - w3 - dx_R + i + 0.5, h3 + dy_B + fp + j + 0.5, 0.0))
                        arr = np.vstack([p1, p2, p3, np.asarray(aa, dtype=np.float64)])
                        if len(arr) != n:
                            continue
                        pen0 = sat_total_penalty(arr)
                        n_br = len(p1) + len(p2) + len(p3)
                        msk = np.zeros(n, dtype=np.uint8)
                        msk[:n_br] = 1
                        # Unfreeze AA seam next to the 3 bricks so boundary locks relax smoothly
                        if n_br < n:
                            d_br = cKDTree(arr[:n_br, :2]).query(arr[n_br:, :2], k=1)[0]
                            msk[n_br:][d_br < 2.2] = 1
                        out.append((pen0 + 18.0 * max(0.0, fp - (f_inc - 0.012)), arr, msk, _dominant_angle(arr),
                                    f'DIAG3B_{w1}x{h1}g{g1}+{w2}x{h2}g{g2}+{w3}x{h3}g{g3}'))
                        if len(out) >= 70:
                            break
    out.sort(key=lambda x: x[0])
    return [(x[1], x[2], x[3], x[4]) for x in out[:max_cands]]


# ============================================================================
# FAMILY 4: Parametric Rational-Slope Diagonal Ribbon (n=491 / 367 / 261 WR Family!)
#   Upgraded with Sliding-Lane Boundary-Hugging + Exact Dinic König MIS AA Infill!
# ============================================================================
def gen_family4_diag_ribbon(n: int, L_inc: float, max_cands: int = 24) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    m = int(math.isqrt(n))
    S = n - m * m
    if S < 2 or m < 10:
        return []
    L = L_inc - 0.004
    cands = []
    angles = [math.atan2(1, 2), math.atan2(1, 3), math.atan2(2, 5), math.atan2(3, 7), math.atan2(2, 3), math.atan2(3, 5)]
    nw_grid = np.array([(i + 0.5, L - 0.5 - j, 0.0) for i in range(m) for j in range(m) if (L - 0.5 - j) > (i + 0.5) - 1.5], dtype=np.float64)
    se_grid = np.array([(L - 0.5 - i, j + 0.5, 0.0) for i in range(m) for j in range(m) if (L - 0.5 - i) > (j + 0.5) - 1.5], dtype=np.float64)

    for th in angles:
        for lmode in (0, 2):
            lat = _sliding_lane_lattice(L, th, L, L, 0.0, 0.0, lane_shift_mode=lmode)
            if len(lat) < 30:
                continue
            for w_rib in (3.0, 4.5, 6.0, 7.5, 9.5, 11.5):
                half_b = 0.5 * w_rib * math.sqrt(2.0)
                rib = lat[np.abs(lat[:, 0] - lat[:, 1]) <= half_b]
                if len(rib) < 16:
                    continue
                # Exact König MIS merge of rib + NW AA sea, then + SE AA sea!
                m1 = _konig_mis_merge(rib, nw_grid[nw_grid[:, 1] > nw_grid[:, 0] + 0.1], tol=0.025)
                merged = _konig_mis_merge(m1, se_grid[se_grid[:, 0] > se_grid[:, 1] + 0.1], tol=0.025)
                tot = len(merged)
                if tot < n - 8 or tot > n + 12:
                    continue
                arr = merged.copy()
                if len(arr) > n:
                    keep = _greedy_delete_overlaps(arr, len(arr) - n, (0.5 * L, 0.5 * L))
                    arr = arr[keep]
                elif len(arr) < n:
                    # Insert extra squares from lat near ribbon edges with max distance to existing
                    out_rib = lat[np.abs(lat[:, 0] - lat[:, 1]) > half_b]
                    if len(out_rib) < n - len(arr):
                        continue
                    d_min = cKDTree(arr[:, :2]).query(out_rib[:, :2], k=1)[0]
                    arr = np.vstack([arr, out_rib[np.argsort(-d_min)[:n - len(arr)]]])
                pen0 = sat_total_penalty(arr)
                d_rib = cKDTree(rib[:, :2]).query(arr[:, :2], k=1)[0]
                msk = (d_rib < 2.4).astype(np.uint8)
                tag = f'RIB_{int(math.degrees(th))}d_w{w_rib:.1f}_d{tot-n:+d}'
                cands.append((pen0 + 0.08 * abs(tot - n), arr, msk, th, tag))
    cands.sort(key=lambda x: x[0])
    seen = set()
    out = []
    for _, arr, msk, th, tag in cands:
        key = tag.split('_d')[0]
        if key in seen:
            continue
        seen.add(key)
        out.append((arr, msk, th, tag))
        if len(out) >= max_cands:
            break
    return out


# ============================================================================
# FAMILY 5: Central Cross/Plus (n=273 / 209 WR!) & Single-Sign Bent-L (n=234 -18.3mm WR!)
#   Upgraded with Sliding-Lane Boundary-Hugging + Exact Dinic König MIS!
# ============================================================================
def gen_family5_cross_and_bentL(n: int, L_inc: float, max_cands: int = 24) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    m = int(math.isqrt(n))
    S = n - m * m
    if S < 4 or m < 10:
        return []
    L = L_inc - 0.004
    cands = []
    angles = [math.atan2(1, 2), math.atan2(1, 3), math.atan2(2, 5), math.atan2(3, 7), math.atan2(1, 4)]

    for th in angles:
        lat = _sliding_lane_lattice(L, th, L, L, 0.0, 0.0, lane_shift_mode=0)
        if len(lat) < 30:
            continue
        # --- 5b: Single-Sign Bent-L via Exact König MIS between sliding-lane lat and TR AA rectangle! ---
        for a in range(max(4, m // 2), m - 2, max(1, (m // 2 - 2) // 4)):
            for b in (a, max(4, a - 2)):
                aa = np.array([(L - a + i + 0.5, L - b + j + 0.5, 0.0) for i in range(a) for j in range(b)], dtype=np.float64)
                merged = _konig_mis_merge(lat, aa, tol=0.025)
                tot = len(merged)
                if n - 8 <= tot <= n + 10:
                    arr = merged.copy()
                    if len(arr) > n:
                        keep = _greedy_delete_overlaps(arr, len(arr) - n, (L - a, L - b))
                        arr = arr[keep]
                    elif len(arr) < n:
                        d_min = cKDTree(arr[:, :2]).query(lat[:, :2], k=1)[0]
                        pick = np.argsort(-d_min)[:n - len(arr)]
                        arr = np.vstack([arr, lat[pick]])
                    pen0 = sat_total_penalty(arr)
                    msk = ((arr[:, 0] < L - a + 2.2) | (arr[:, 1] < L - b + 2.2)).astype(np.uint8)
                    cands.append((pen0 + 0.08 * abs(tot - n), arr, msk, th, f'BENTL_{int(math.degrees(th))}d_{a}x{b}'))

        # --- 5a: Central Cross / Plus via Exact König MIS between sliding-lane lat and 4 AA corners! ---
        for c1 in range(max(3, m // 4), m // 2, max(1, (m // 4) // 3)):
            c2 = c1
            pts = []
            for i in range(c1):
                for j in range(c2):
                    pts.append((i + 0.5, j + 0.5, 0.0))
                    pts.append((L - c1 + i + 0.5, j + 0.5, 0.0))
                    pts.append((i + 0.5, L - c2 + j + 0.5, 0.0))
                    pts.append((L - c1 + i + 0.5, L - c2 + j + 0.5, 0.0))
            aa = np.asarray(pts, dtype=np.float64)
            merged = _konig_mis_merge(lat, aa, tol=0.025)
            tot = len(merged)
            if n - 8 <= tot <= n + 10:
                arr = merged.copy()
                if len(arr) > n:
                    keep = _greedy_delete_overlaps(arr, len(arr) - n, (0.5 * L, 0.5 * L))
                    arr = arr[keep]
                elif len(arr) < n:
                    d_min = cKDTree(arr[:, :2]).query(lat[:, :2], k=1)[0]
                    arr = np.vstack([arr, lat[np.argsort(-d_min)[:n - len(arr)]]])
                pen0 = sat_total_penalty(arr)
                msk = (~((arr[:, 0] < c1 - 1.5) & (arr[:, 1] < c2 - 1.5))
                       & ~((arr[:, 0] > L - c1 + 1.5) & (arr[:, 1] < c2 - 1.5))
                       & ~((arr[:, 0] < c1 - 1.5) & (arr[:, 1] > L - c2 + 1.5))
                       & ~((arr[:, 0] > L - c1 + 1.5) & (arr[:, 1] > L - c2 + 1.5))).astype(np.uint8)
                cands.append((pen0 + 0.08 * abs(tot - n), arr, msk, th, f'CROSS_{int(math.degrees(th))}d_{c1}x{c2}'))

    cands.sort(key=lambda x: x[0])
    seen = set()
    out = []
    for _, arr, msk, th, tag in cands:
        if tag in seen:
            continue
        seen.add(tag)
        out.append((arr, msk, th, tag))
        if len(out) >= max_cands:
            break
    return out


# ============================================================================
# FAMILY 6: Mohsen Karimi Sawtooth-Interlocked Full-Span Vertical Tilted Slab (S = 1..8!)
#   Uses König MIS to interlock left/right AA columns directly into the slab's sawtooth teeth!
# ============================================================================
def gen_family6_full_slab(n: int, L_inc: float, max_cands: int = 20) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    """Constructs Mohsen Karimi's sawtooth-interlocked full-span vertical tilted slab + AA flanks!"""
    m = int(math.isqrt(n))
    S = n - m * m
    if S < 1 or S > 10 or m < 12:
        return []
    L = L_inc - 0.005
    f = L - m
    cands = []
    # Full left-anchored and right-anchored AA grids for König MIS sawtooth interlocking!
    left_aa = np.array([(i + 0.5, j + 0.5 + 0.5 * f, 0.0) for i in range(m) for j in range(m)], dtype=np.float64)
    right_aa = np.array([(L - 0.5 - i, j + 0.5 + 0.5 * f, 0.0) for i in range(m) for j in range(m)], dtype=np.float64)
    for w_slab in range(6, min(18, m - 2), 2):
        W_avail = w_slab + f
        n_left = (m - w_slab) // 2
        x_mid0 = float(n_left) - 0.65
        x_mid1 = float(n_left) + W_avail + 0.65
        l_sub = left_aa[left_aa[:, 0] < n_left + 1.5]
        r_sub = right_aa[right_aa[:, 0] > n_left + W_avail - 1.5]
        for deg in (18.5, 20.0, 21.0, 22.0, 23.0, 24.5, 26.5):
            th = math.radians(deg)
            slab = _sliding_lane_lattice(L, th, x_mid1 - x_mid0, L, x_lo=x_mid0, y_lo=0.0, lane_shift_mode=0)
            if len(slab) < 30:
                continue
            m1 = _konig_mis_merge(slab, l_sub, tol=0.025)
            merged = _konig_mis_merge(m1, r_sub, tol=0.025)
            cnt = len(merged)
            if cnt < n - 8 or cnt > n + 12:
                continue
            arr = merged.copy()
            if len(arr) > n:
                keep = _greedy_delete_overlaps(arr, len(arr) - n, (n_left + 0.5 * W_avail, 0.5 * L))
                arr = arr[keep]
            elif len(arr) < n:
                # Insert missing squares from slab near seams
                d_min = cKDTree(arr[:, :2]).query(slab[:, :2], k=1)[0]
                pick = np.argsort(-d_min)[:n - len(arr)]
                arr = np.vstack([arr, slab[pick]])
            pen0 = sat_total_penalty(arr)
            msk = ((arr[:, 0] >= n_left - 1.5) & (arr[:, 0] <= n_left + W_avail + 1.5)).astype(np.uint8)
            cands.append((pen0 + 0.08 * abs(cnt - n), arr, msk, th, f'SLAB_w{w_slab}_{deg:.1f}d_d{cnt-n:+d}'))

    cands.sort(key=lambda x: x[0])
    out = []
    seen = set()
    for _, arr, msk, th, tag in cands:
        key = tag.split('_d')[0]
        if key in seen:
            continue
        seen.add(key)
        out.append((arr, msk, th, tag))
        if len(out) >= max_cands:
            break
    return out


# ============================================================================
# MASTER DISPATCHER: Build Unified Multi-Family Portfolio for Any Target n!
# ============================================================================
def generate_all_families_for_n(
    n: int,
    L_inc: float,
    by_g: Dict[int, List[dict]],
    max_total: int = 96,
) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    """Build a balanced multi-family candidate batch for target n across ALL macroscopic families!"""
    m = int(math.isqrt(n))
    S = n - m * m
    phase = S / (2.0 * m + 1.0)
    batch: List[Tuple[np.ndarray, np.ndarray, float, str]] = []

    # 1. Family 1: 2-Brick Opposite-Corner (DiagKiss / Stepped / Corner-Touch)
    batch.extend(gen_family1_2brick(n, L_inc, by_g, max_cands=36))

    # 2. Family 2: Adjacent-Wall Dual-Sign L-Band
    if S >= 4:
        batch.extend(gen_family2_lband(n, L_inc, by_g, max_cands=20))

    # 3. Family 3: 3-Brick & 4-Brick Pinwheel Frame
    if S >= 4:
        batch.extend(gen_family3_multi_brick(n, L_inc, by_g, max_cands=16))

    # 4. Family 4: Rational-Slope Diagonal Ribbon (prime territory S = 3..16)
    if 2 <= S <= 18:
        batch.extend(gen_family4_diag_ribbon(n, L_inc, max_cands=16))

    # 5. Family 5: Central Cross / Plus & Single-Sign Bent-L (prime territory phase 0.15..0.60)
    if S >= 4 and phase <= 0.65:
        batch.extend(gen_family5_cross_and_bentL(n, L_inc, max_cands=16))

    # 6. Family 6: Mohsen Karimi Full-Span Vertical Tilted Slab (prime territory S = 1..8)
    if 1 <= S <= 8:
        batch.extend(gen_family6_full_slab(n, L_inc, max_cands=16))

    # Deduplicate tags and cap to max_total (keeping balanced representation across families!)
    if len(batch) > max_total:
        # Round-robin by family prefix so every family gets GPU representation!
        by_fam: Dict[str, List[Tuple[np.ndarray, np.ndarray, float, str]]] = {}
        for item in batch:
            fam = item[3].split('_')[0].split('(')[0]
            by_fam.setdefault(fam, []).append(item)
        picked = []
        idx = 0
        while len(picked) < max_total:
            added = False
            for fam, lst in by_fam.items():
                if idx < len(lst) and len(picked) < max_total:
                    picked.append(lst[idx])
                    added = True
            if not added:
                break
            idx += 1
        batch = picked
    return batch


if __name__ == '__main__':
    import json, time
    import pandas as pd
    from family_bricks import load_best_csv
    best_p = load_best_csv()
    cat = BrickCatalog(); cat.load()
    by_g = cat.oriented_pareto_by_g(include_secondary=False)
    df = pd.read_csv(best_p)
    Ls = {int(n): max(rect_bbox(g[['x', 'y', 'angle']].to_numpy())[1:]) for n, g in df.groupby('n')}
    # Smoke test multi-family generation on our TOP 8 hardest lagging groups!
    for n in [804, 499, 303, 401, 341, 582, 792, 602, 449, 853, 912, 973, 530]:
        t0 = time.monotonic()
        cands = generate_all_families_for_n(n, Ls[n], by_g, max_total=64)
        fams = {}
        for _, _, _, tg in cands:
            f = tg.split('_')[0].split('(')[0]
            fams[f] = fams.get(f, 0) + 1
        print(f'n={n:4d} (L={Ls[n]:.5f}): generated {len(cands):2d} macro-family seeds in {time.monotonic()-t0:.2f}s | {fams}', flush=True)
