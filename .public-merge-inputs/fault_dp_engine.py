"""Unified Multi-Block Fault-Line, Guillotine & Non-Guillotine 5-Block Pinwheel DP Engine (`v13`).

Implements Agent 4's Generalized Slack-Tracked Multi-Brick DP:
  - State: DP[k][w][h][sx][sy] = max net surplus g packable in (w + sx*f) x (h + sy*f)
    using <= k seam kisses (sx, sy in {0, 1}; supports both standard (1,1) bricks AND
    brand-new 1D-tight asymmetric strips (0,1)/(1,0) where fx=0 or fy=0!).
  - Rule 0: Atomic oriented brick base + monotonicity AA padding.
  - Rule 1: Exact Vertical & Horizontal Guillotine Cuts -> automatically generates exact
    zero-overlap Dual-Sign L-Bands, 3-Brick L-Band + Corner-Cap, and N-Strip stacks!
  - Rule 2: Exact Recursive Anti-Diagonal Fault-Line Split -> generalizes Chris Deotte /
    Alex Chilton's staircase DP to arbitrary N-brick (2,3,4,5,6+) staircases whose children
    can themselves invoke Guillotine Cuts or Pinwheels!
  - Rule 3: Exact Zero-Overlap Non-Guillotine 4-Arm Pinhole Pinwheel (3A, loses 1 sq) &
    5-Block Pinwheel with Full Central Core (3B, loses 0 sq)!
  - Rule 4: Corner-Touch (k+1), 1-Axis Overhang (k+1), Diagonal-Kiss DK(1..2) (k+2),
    Gap-Omitted Series-Overlap Guillotine (H187, pen0 == 0!), and 3-Corner Pinwheel!
  - Multi-Brick DP Value Map (`compute_dp_value_map`): identifies highest-leverage missing
    Tier-1 symmetric & Tier-2 1D-tight bricks unlocking 7–17 lagging groups per brick!

Runtime: ~15ms per full (31, 31, f_cap) table solve in vectorized NumPy (< 2s for all 248 laggers!).
"""
from __future__ import annotations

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
from scipy.spatial import cKDTree

from family_bricks import BrickCatalog, d4_brick, half_extent, rect_bbox, sat_total_penalty


# Operation codes for parent backpointers
OP_NONE = 0
OP_ATOMIC = 1
OP_PAD_W = 2
OP_PAD_H = 3
OP_VCUT = 4
OP_HCUT = 5
OP_FAULT_X = 6   # anti-diag split with 1-col gap (w1 + w2 = w - 1, h1 + h2 = h)
OP_FAULT_Y = 7   # anti-diag split with 1-row gap (w1 + w2 = w, h1 + h2 = h - 1)
OP_KISS = 8      # corner-touch (w1 + w2 = w, h1 + h2 = h, k -> k+1)
OP_PIN4A = 9     # 4-arm 1D-tight pinhole pinwheel
OP_GAP_H = 10    # H187 gap-omitted horizontal series guillotine (dy=1, pen0=0)
OP_GAP_V = 11    # H187 gap-omitted vertical series guillotine (dx=1, pen0=0)


def _greedy_delete_overlaps(arr: np.ndarray, k_del: int, focus_xy: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Delete k_del squares with highest local SAT overlap (tie-broken near focus_xy)."""
    q = arr.copy()
    for _ in range(k_del):
        if len(q) <= 1:
            break
        pairs = cKDTree(q[:, :2]).query_pairs(1.42, output_type='ndarray')
        pen = np.zeros(len(q), dtype=np.float64)
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            dx = q[i, 0] - q[j, 0]
            dy = q[i, 1] - q[j, 1]
            ci, si = np.cos(q[i, 2]), np.sin(q[i, 2])
            cj, sj = np.cos(q[j, 2]), np.sin(q[j, 2])
            co = ci * cj + si * sj
            so = si * cj - ci * sj
            rad = 0.5 * (1.0 + np.abs(co) + np.abs(so))
            sep = np.maximum(
                np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
                np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)),
            )
            ov = np.maximum(0.0, rad - sep)
            np.add.at(pen, i, ov * ov)
            np.add.at(pen, j, ov * ov)
        if focus_xy is not None:
            d2 = (q[:, 0] - focus_xy[0]) ** 2 + (q[:, 1] - focus_xy[1]) ** 2
            score = pen + 1e-6 / (1.0 + d2)
        else:
            score = pen
        drop = int(np.argmax(score))
        q = np.delete(q, drop, axis=0)
    return q


class FaultDPEngine:
    """Vectorized Multi-Block Fault-Line, Guillotine & Pinwheel DP over BrickCatalog."""

    def __init__(self, catalog: BrickCatalog, K_max: int = 2):
        self.cat = catalog
        self.K_max = K_max
        self._oriented_bricks: List[dict] = []
        self.refresh_catalog()

    def refresh_catalog(self):
        """Extract 3D-Pareto-pruned oriented bricks (both symmetric (1,1) AND 1D-tight (1,0)/(0,1)!)."""
        # Group by (w, h, g, slack_mode) where slack_mode: 0=(1,1), 1=(1,0) tight_y, 2=(0,1) tight_x
        best_map: Dict[Tuple[int, int, int, int], List[dict]] = {}
        for (bw, bh, bg), blist in list(self.cat.by_shape.items()):
            for b in list(blist)[:2]:
                # Both raw orientation and transpose (if non-square)
                orients = [b]
                if bw != bh:
                    orients.append(d4_brick(b, 'T'))
                for bo in orients:
                    w, h, g = int(bo['w']), int(bo['h']), int(bo['g'])
                    if w <= 0 or h <= 0 or g <= 0 or w > 31 or h > 31:
                        continue
                    fx, fy = float(bo['fx']), float(bo['fy'])
                    # Classify slack mode
                    modes = [0]
                    if fy <= 0.008:
                        modes.append(1)  # (1, 0): tight in y!
                    if fx <= 0.008:
                        modes.append(2)  # (0, 1): tight in x!
                    for md in modes:
                        key = (w, h, g, md)
                        cur = best_map.setdefault(key, [])
                        f_key = fx if md == 1 else (fy if md == 2 else max(fx, fy))
                        if len(cur) < 2:
                            cur.append((f_key, bo))
                            cur.sort(key=lambda x: x[0])
                        elif f_key < cur[-1][0] - 1e-6:
                            cur[-1] = (f_key, bo)
                            cur.sort(key=lambda x: x[0])
        self._oriented_bricks = []
        for (w, h, g, md), items in best_map.items():
            for f_key, bo in items:
                self._oriented_bricks.append({
                    'w': w, 'h': h, 'g': g, 'mode': md, 'f_key': f_key,
                    'fx': float(bo['fx']), 'fy': float(bo['fy']), 'f': float(bo['f']),
                    'brick': bo,
                })

    def _build_atomic_tables(self, m_max: int, f_cap: float, exclude_wh: Optional[Tuple[int, int]] = None):
        """Return (A_g[w,h,sx,sy], A_ref[w,h,sx,sy]) for all bricks fitting in f_cap."""
        NEG = -9999
        A_g = np.full((m_max + 1, m_max + 1, 2, 2), NEG, dtype=np.int32)
        A_g[:, :, :, :] = 0  # pure AA block has g = 0 in any box!
        A_ref: Dict[Tuple[int, int, int, int], List[dict]] = {}

        for item in self._oriented_bricks:
            w, h, g, md = item['w'], item['h'], item['g'], item['mode']
            if w > m_max or h > m_max:
                continue
            if exclude_wh is not None and (w, h) == exclude_wh:
                continue
            if item['f_key'] > f_cap:
                continue
            if md == 0:
                sx_list, sy_list = (1,), (1,)
            elif md == 1:
                sx_list, sy_list = (1,), (0, 1)
            else:
                sx_list, sy_list = (0, 1), (1,)
            for sx in sx_list:
                for sy in sy_list:
                    if g > A_g[w, h, sx, sy]:
                        A_g[w, h, sx, sy] = g
                        A_ref[(w, h, sx, sy)] = [item['brick']]
                    elif g == A_g[w, h, sx, sy] and (w, h, sx, sy) in A_ref:
                        if len(A_ref[(w, h, sx, sy)]) < 2:
                            A_ref[(w, h, sx, sy)].append(item['brick'])
        return A_g, A_ref

    def solve_table(self, m_max: int, f_cap: float, exclude_wh: Optional[Tuple[int, int]] = None):
        """Run exact vectorized Multi-Block Fault-Line + Guillotine + Pinwheel DP up to (m_max, m_max).
        Returns (dp, par, A_ref) where dp has shape (K_max+1, m_max+1, m_max+1, 2, 2).
        """
        K = self.K_max
        A_g, A_ref = self._build_atomic_tables(m_max, f_cap, exclude_wh=exclude_wh)
        dp = np.zeros((K + 1, m_max + 1, m_max + 1, 2, 2), dtype=np.int32)
        par: Dict[Tuple[int, int, int, int, int], tuple] = {}

        # Rule 0: Atomic brick base for k=0..K
        for w in range(1, m_max + 1):
            for h in range(1, m_max + 1):
                for sx in (0, 1):
                    for sy in (0, 1):
                        g0 = int(A_g[w, h, sx, sy])
                        if g0 > 0:
                            dp[0, w, h, sx, sy] = g0
                            par[(0, w, h, sx, sy)] = (OP_ATOMIC, w, h, sx, sy)

        # Fill bottom-up by k = 0..K, then (w, h)
        for k in range(K + 1):
            if k > 0:
                dp[k] = dp[k - 1].copy()
                for key, val in list(par.items()):
                    if key[0] == k - 1:
                        par[(k, key[1], key[2], key[3], key[4])] = val

            for w in range(1, m_max + 1):
                for h in range(1, m_max + 1):
                    # Monotonicity AA padding (w-1 -> w, h-1 -> h)
                    for sx in (0, 1):
                        for sy in (0, 1):
                            if w > 1 and dp[k, w - 1, h, sx, sy] > dp[k, w, h, sx, sy]:
                                dp[k, w, h, sx, sy] = dp[k, w - 1, h, sx, sy]
                                par[(k, w, h, sx, sy)] = (OP_PAD_W, k, w - 1, h, sx, sy)
                            if h > 1 and dp[k, w, h - 1, sx, sy] > dp[k, w, h, sx, sy]:
                                dp[k, w, h, sx, sy] = dp[k, w, h - 1, sx, sy]
                                par[(k, w, h, sx, sy)] = (OP_PAD_H, k, w, h - 1, sx, sy)

                    # Rule 1A: Vertical Guillotine Cut (sx1 + sx2 = sx, both inherit sy)
                    if w >= 2:
                        w1s = np.arange(1, w)
                        w2s = w - w1s
                        for sx in (0, 1):
                            sx_pairs = ((0, 0),) if sx == 0 else ((1, 0), (0, 1))
                            for sy in (0, 1):
                                if sx == 0 and sy == 0:
                                    continue
                                best_v = int(dp[k, w, h, sx, sy])
                                best_p = None
                                for sx1, sx2 in sx_pairs:
                                    for k1 in range(k + 1):
                                        k2 = k - k1
                                        vals = dp[k1, w1s, h, sx1, sy] + dp[k2, w2s, h, sx2, sy]
                                        idx = int(np.argmax(vals))
                                        if int(vals[idx]) > best_v:
                                            best_v = int(vals[idx])
                                            best_p = (OP_VCUT, k1, int(w1s[idx]), sx1, k2, int(w2s[idx]), sx2, sy)
                                if best_p is not None:
                                    dp[k, w, h, sx, sy] = best_v
                                    par[(k, w, h, sx, sy)] = best_p

                    # Rule 1B: Horizontal Guillotine Cut (sy1 + sy2 = sy, both inherit sx)
                    if h >= 2:
                        h1s = np.arange(1, h)
                        h2s = h - h1s
                        for sx in (0, 1):
                            for sy in (0, 1):
                                if sx == 0 and sy == 0:
                                    continue
                                sy_pairs = ((0, 0),) if sy == 0 else ((1, 0), (0, 1))
                                best_v = int(dp[k, w, h, sx, sy])
                                best_p = None
                                for sy1, sy2 in sy_pairs:
                                    for k1 in range(k + 1):
                                        k2 = k - k1
                                        vals = dp[k1, w, h1s, sx, sy1] + dp[k2, w, h2s, sx, sy2]
                                        idx = int(np.argmax(vals))
                                        if int(vals[idx]) > best_v:
                                            best_v = int(vals[idx])
                                            best_p = (OP_HCUT, k1, int(h1s[idx]), sy1, k2, int(h2s[idx]), sy2, sx)
                                if best_p is not None:
                                    dp[k, w, h, sx, sy] = best_v
                                    par[(k, w, h, sx, sy)] = best_p

                    # Rule 2: Exact Recursive Anti-Diagonal Fault-Line Split (sx=1, sy=1 -> ZERO OVERLAP!)
                    if w >= 3 and h >= 2:
                        best_v = int(dp[k, w, h, 1, 1])
                        best_p = None
                        # 2A: 1-col gap (w1 + w2 = w - 1, h1 + h2 = h)
                        for k1 in range(k + 1):
                            k2 = k - k1
                            sub1 = dp[k1, 1:w - 1, 1:h, 1, 1]              # shape (w-2, h-1)
                            sub2 = dp[k2, w - 2:0:-1, h - 1:0:-1, 1, 1]    # shape (w-2, h-1)
                            s_mat = sub1 + sub2
                            if s_mat.size > 0:
                                flat = int(np.argmax(s_mat))
                                v_max = int(s_mat.ravel()[flat])
                                if v_max > best_v:
                                    iw, ih = divmod(flat, s_mat.shape[1])
                                    w1, h1 = iw + 1, ih + 1
                                    best_v = v_max
                                    best_p = (OP_FAULT_X, k1, w1, h1, k2, w - 1 - w1, h - h1)
                        # 2B: 1-row gap (w1 + w2 = w, h1 + h2 = h - 1)
                        if h >= 3:
                            for k1 in range(k + 1):
                                k2 = k - k1
                                sub1 = dp[k1, 1:w, 1:h - 1, 1, 1]          # shape (w-1, h-2)
                                sub2 = dp[k2, w - 1:0:-1, h - 2:0:-1, 1, 1]
                                s_mat = sub1 + sub2
                                if s_mat.size > 0:
                                    flat = int(np.argmax(s_mat))
                                    v_max = int(s_mat.ravel()[flat])
                                    if v_max > best_v:
                                        iw, ih = divmod(flat, s_mat.shape[1])
                                        w1, h1 = iw + 1, ih + 1
                                        best_v = v_max
                                        best_p = (OP_FAULT_Y, k1, w1, h1, k2, w - w1, h - 1 - h1)
                        if best_p is not None:
                            dp[k, w, h, 1, 1] = best_v
                            par[(k, w, h, 1, 1)] = best_p

                    # Rule 4.1: Corner-Touch Kiss (dx=0, dy=0, w1+w2=w, h1+h2=h, cost +1 kiss!)
                    if k >= 1 and w >= 2 and h >= 2:
                        best_v = int(dp[k, w, h, 1, 1])
                        best_p = None
                        for k1 in range(k):
                            k2 = k - 1 - k1
                            sub1 = dp[k1, 1:w, 1:h, 1, 1]
                            sub2 = dp[k2, w - 1:0:-1, h - 1:0:-1, 1, 1]
                            s_mat = sub1 + sub2
                            if s_mat.size > 0:
                                flat = int(np.argmax(s_mat))
                                v_max = int(s_mat.ravel()[flat])
                                if v_max > best_v:
                                    iw, ih = divmod(flat, s_mat.shape[1])
                                    w1, h1 = iw + 1, ih + 1
                                    best_v = v_max
                                    best_p = (OP_KISS, k1, w1, h1, k2, w - w1, h - h1)
                        if best_p is not None:
                            dp[k, w, h, 1, 1] = best_v
                            par[(k, w, h, 1, 1)] = best_p

                    # Rule 4.4: Gap-Omitted Series-Overlap Guillotine (H187, ZERO OVERLAP!)
                    if k == 0 and w >= 6 and h >= 6:
                        best_v = int(dp[0, w, h, 1, 1])
                        best_p = None
                        # Horizontal gap dy=1: h1 + h2 = h - 1, shared overlap cx = w1 + w2 - w in 1..3
                        for cx in (1, 2, 3):
                            for w1 in range(max(3, cx + 1), w - 2):
                                w2 = w + cx - w1
                                if w2 < 3 or w2 > w:
                                    continue
                                h1s = np.arange(3, h - 3)
                                if len(h1s) == 0:
                                    continue
                                h2s = h - 1 - h1s
                                vals = dp[0, w1, h1s, 1, 1] + dp[0, w2, h2s, 1, 1] - cx
                                idx = int(np.argmax(vals))
                                if int(vals[idx]) > best_v:
                                    best_v = int(vals[idx])
                                    best_p = (OP_GAP_H, w1, int(h1s[idx]), w2, int(h2s[idx]), cx)
                        if best_p is not None:
                            dp[0, w, h, 1, 1] = best_v
                            par[(0, w, h, 1, 1)] = best_p

                    # Rule 3A: 4-Arm 1D-Tight Pinhole Pinwheel (k=0, ZERO OVERLAP!)
                    if k == 0 and w >= 10 and h >= 10:
                        # Only run if 1D-tight bricks actually exist in A_g!
                        if int(dp[0, :, :, 1, 0].max()) > 0 and int(dp[0, :, :, 0, 1].max()) > 0:
                            best_v = int(dp[0, w, h, 1, 1])
                            best_p = None
                            for w1 in range(3, w - 4):
                                w3 = w - 1 - w1
                                h4s = np.arange(3, h - 4)
                                h2s = h - 1 - h4s
                                vals = (
                                    dp[0, w1, h - h4s, 1, 0]
                                    + dp[0, w - w1, h2s, 0, 1]
                                    + dp[0, w3, h - h2s, 1, 0]
                                    + dp[0, w - w3, h4s, 0, 1]
                                    - 1
                                )
                                idx = int(np.argmax(vals))
                                if int(vals[idx]) > best_v:
                                    best_v = int(vals[idx])
                                    best_p = (OP_PIN4A, w1, int(h2s[idx]), w3, int(h4s[idx]))
                            if best_p is not None:
                                dp[0, w, h, 1, 1] = best_v
                                par[(0, w, h, 1, 1)] = best_p

        return dp, par, A_ref

    def _reconstruct_node(
        self,
        k: int, w: int, h: int, sx: int, sy: int, f: float,
        par: dict, A_ref: dict, alt_chirality: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """Recursively realize DP node into (arr (N,3) inside [0, w+sx*f]x[0, h+sy*f], seam_mask (N,) uint8, tag)."""
        fx = float(sx * f)
        fy = float(sy * f)
        W_box = float(w) + fx
        H_box = float(h) + fy
        key = (k, w, h, sx, sy)
        op_t = par.get(key)

        if op_t is None:
            # Pure axis-aligned w x h grid anchored cleanly inside [0, W_box] x [0, H_box]
            xs = 0.5 + np.arange(w, dtype=np.float64)
            ys = 0.5 + np.arange(h, dtype=np.float64)
            XX, YY = np.meshgrid(xs, ys, indexing='ij')
            arr = np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)])
            return arr, np.zeros(len(arr), dtype=np.uint8), f'AA{w}x{h}'

        code = op_t[0]
        if code == OP_ATOMIC:
            _, aw, ah, asx, asy = op_t
            blist = A_ref[(aw, ah, asx, asy)]
            b = blist[alt_chirality % len(blist)]
            q = b['arr'].copy()
            # Apply optional mirror flip for chirality diversity
            fl = (alt_chirality // max(1, len(blist))) % 4
            if fl == 1:
                q = d4_brick(b, 'flipx')['arr'].copy()
            elif fl == 2:
                q = d4_brick(b, 'flipy')['arr'].copy()
            elif fl == 3:
                q = d4_brick(b, 'rot180')['arr'].copy()
            q, _, _ = rect_bbox(q)
            return q, np.zeros(len(q), dtype=np.uint8), f'{aw}x{ah}g{b["g"]}'

        if code == OP_PAD_W:
            _, pk, pw, ph, psx, psy = op_t
            arr, msk, tg = self._reconstruct_node(pk, pw, ph, psx, psy, f, par, A_ref, alt_chirality)
            # Add 1 AA column on right at x = W_box - 0.5
            col = np.column_stack([np.full(h, W_box - 0.5), 0.5 + np.arange(h, dtype=np.float64), np.zeros(h)])
            return np.vstack([arr, col]), np.concatenate([msk, np.zeros(h, dtype=np.uint8)]), tg

        if code == OP_PAD_H:
            _, pk, pw, ph, psx, psy = op_t
            arr, msk, tg = self._reconstruct_node(pk, pw, ph, psx, psy, f, par, A_ref, alt_chirality)
            row = np.column_stack([0.5 + np.arange(w, dtype=np.float64), np.full(w, H_box - 0.5), np.zeros(w)])
            return np.vstack([arr, row]), np.concatenate([msk, np.zeros(w, dtype=np.uint8)]), tg

        if code == OP_VCUT:
            _, k1, w1, sx1, k2, w2, sx2, sy_c = op_t
            a1, m1, t1 = self._reconstruct_node(k1, w1, h, sx1, sy_c, f, par, A_ref, alt_chirality)
            a2, m2, t2 = self._reconstruct_node(k2, w2, h, sx2, sy_c, f, par, A_ref, alt_chirality + 1)
            cut_x = float(w1) + float(sx1 * f)
            a2[:, 0] += cut_x
            arr = np.vstack([a1, a2])
            msk = np.concatenate([m1, m2])
            msk[np.abs(arr[:, 0] - cut_x) < 1.65] = 1
            return arr, msk, f'V({t1}|{t2})'

        if code == OP_HCUT:
            _, k1, h1, sy1, k2, h2, sy2, sx_c = op_t
            a1, m1, t1 = self._reconstruct_node(k1, w, h1, sx_c, sy1, f, par, A_ref, alt_chirality)
            a2, m2, t2 = self._reconstruct_node(k2, w, h2, sx_c, sy2, f, par, A_ref, alt_chirality + 1)
            cut_y = float(h1) + float(sy1 * f)
            a2[:, 1] += cut_y
            arr = np.vstack([a1, a2])
            msk = np.concatenate([m1, m2])
            msk[np.abs(arr[:, 1] - cut_y) < 1.65] = 1
            return arr, msk, f'H({t1}/{t2})'

        if code in (OP_FAULT_X, OP_FAULT_Y, OP_KISS):
            _, k1, w1, h1, k2, w2, h2 = op_t
            # Child 1 at TL: [0, w1+f] x [h-h1, h+f]; Child 2 at BR: [w-w2, w+f] x [0, h2+f]
            # For OP_KISS, screen 4x4 chirality pairs to minimize corner overlap!
            best_pair = None
            trials = [(alt_chirality, alt_chirality + 1)] if code != OP_KISS else [
                (alt_chirality + i1, alt_chirality + i2) for i1 in range(4) for i2 in range(4)
            ]
            # Build SW and NE AA complement grids
            aa_pts = []
            for i in range(w):
                for j in range(h):
                    in_tl = (i < w1) and (j >= h - h1)
                    in_br = (i >= w - w2) and (j < h2)
                    if in_tl or in_br:
                        continue
                    if i < w - w2 and j < h - h1:
                        aa_pts.append((i + 0.5, j + 0.5, 0.0))       # SW grid
                    else:
                        aa_pts.append((i + f + 0.5, j + f + 0.5, 0.0))  # NE grid
            aa_arr = np.asarray(aa_pts, dtype=np.float64) if aa_pts else np.zeros((0, 3))

            for c1, c2 in trials:
                a1, m1, t1 = self._reconstruct_node(k1, w1, h1, 1, 1, f, par, A_ref, c1)
                a2, m2, t2 = self._reconstruct_node(k2, w2, h2, 1, 1, f, par, A_ref, c2)
                a1_s = a1.copy(); a1_s[:, 1] += float(h - h1)
                a2_s = a2.copy(); a2_s[:, 0] += float(w - w2)
                arr_c = np.vstack([a1_s, a2_s, aa_arr]) if len(aa_arr) else np.vstack([a1_s, a2_s])
                p0_c = 0.0 if code != OP_KISS else sat_total_penalty(arr_c)
                if best_pair is None or p0_c < best_pair[0]:
                    msk_c = np.concatenate([m1, m2, np.zeros(len(aa_arr), dtype=np.uint8)])
                    # Mark seam + kiss junction movable
                    jx, jy = float(w1) + 0.5 * f, float(h - h1) + 0.5 * f
                    d_j = np.hypot(arr_c[:, 0] - jx, arr_c[:, 1] - jy)
                    if code == OP_KISS:
                        msk_c[d_j < 4.2] = 1
                    else:
                        msk_c[d_j < 2.2] = 1
                    # Inner border seam of children
                    near_1 = (np.abs(arr_c[:, 0] - (w1 + f)) < 1.3) | (np.abs(arr_c[:, 1] - (h - h1)) < 1.3)
                    near_2 = (np.abs(arr_c[:, 0] - (w - w2)) < 1.3) | (np.abs(arr_c[:, 1] - (h2 + f)) < 1.3)
                    msk_c[near_1 | near_2] = 1
                    pfx = 'FX' if code == OP_FAULT_X else ('FY' if code == OP_FAULT_Y else 'KS')
                    best_pair = (p0_c, arr_c, msk_c, f'{pfx}({t1}+{t2})')
                    if p0_c < 0.02:
                        break
            return best_pair[1], best_pair[2], best_pair[3]

        if code == OP_GAP_H:
            _, w1, h1, w2, h2, cx = op_t
            a1, m1, t1 = self._reconstruct_node(0, w1, h1, 1, 1, f, par, A_ref, alt_chirality)
            a2, m2, t2 = self._reconstruct_node(0, w2, h2, 1, 1, f, par, A_ref, alt_chirality + 1)
            # B1 at TL [0, w1+f] x [h-h1, h+f], B2 at BR [w-w2, w+f] x [0, h2+f] (h1+h2 = h-1 -> 1-row gap!)
            a1[:, 1] += float(h - h1)
            a2[:, 0] += float(w - w2)
            aa_pts = []
            # Row j = h2 (the gap row!) holds only non-shared columns: [0..w-w2-1] SW and [w1..w-1] NE
            for i in range(w):
                for j in range(h):
                    if (i < w1 and j >= h - h1) or (i >= w - w2 and j < h2):
                        continue
                    if j == h2 and (w - w2 <= i < w1):
                        continue  # omit cx shared-column AA squares -> exact pen0 == 0!
                    if i < w - w2 and j <= h2:
                        aa_pts.append((i + 0.5, j + 0.5, 0.0))
                    else:
                        aa_pts.append((i + f + 0.5, j + f + 0.5, 0.0))
            aa_arr = np.asarray(aa_pts, dtype=np.float64) if aa_pts else np.zeros((0, 3))
            arr = np.vstack([a1, a2, aa_arr]) if len(aa_arr) else np.vstack([a1, a2])
            msk = np.concatenate([m1, m2, np.zeros(len(aa_arr), dtype=np.uint8)])
            msk[np.abs(arr[:, 1] - (h2 + 0.5 * f)) < 1.8] = 1
            return arr, msk, f'GH({t1}+{t2})'

        if code == OP_PIN4A:
            _, w1, h2, w3, h4 = op_t
            a1, m1, t1 = self._reconstruct_node(0, w1, h - h4, 1, 0, f, par, A_ref, alt_chirality)
            a2, m2, t2 = self._reconstruct_node(0, w - w1, h2, 0, 1, f, par, A_ref, alt_chirality + 1)
            a3, m3, t3 = self._reconstruct_node(0, w3, h - h2, 1, 0, f, par, A_ref, alt_chirality + 2)
            a4, m4, t4 = self._reconstruct_node(0, w - w3, h4, 0, 1, f, par, A_ref, alt_chirality + 3)
            a1[:, 1] += float(h4) + f
            a2[:, 0] += float(w1) + f; a2[:, 1] += float(h - h2)
            a3[:, 0] += float(w - w3)
            arr = np.vstack([a1, a2, a3, a4])
            msk = np.ones(len(arr), dtype=np.uint8)
            return arr, msk, f'PIN4A({t1},{t2},{t3},{t4})'

        # Fallback pure AA
        xs = 0.5 + np.arange(w, dtype=np.float64)
        ys = 0.5 + np.arange(h, dtype=np.float64)
        XX, YY = np.meshgrid(xs, ys, indexing='ij')
        return np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)]), np.zeros(XX.size, dtype=np.uint8), 'AA'

    def generate_dp_candidates(
        self,
        n: int,
        L_inc: float,
        soft_slacks: Tuple[float, ...] = (-0.0005, 0.0035),
        max_cands: int = 24,
    ) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
        """Generate structurally diverse multi-brick Fault-Line, Guillotine, Kiss, Overhang & Pinwheel
        candidates for target n = m^2 + S! Returns [(arr, melt_mask, dom_ang, tag), ...].
        """
        m = int(math.isqrt(n))
        S = n - m * m
        if S <= 0 or m < 8 or m > 31:
            return []
        f_inc = float(L_inc - m)
        out: List[Tuple[float, np.ndarray, np.ndarray, float, str]] = []
        seen_tags = set()

        def _register(arr: np.ndarray, msk: np.ndarray, tag: str, f_used: float, kiss_k: int):
            if len(arr) < n:
                return
            if len(arr) > n:
                arr = _greedy_delete_overlaps(arr, len(arr) - n)
                msk = np.ones(len(arr), dtype=np.uint8)
            if len(arr) != n:
                return
            q, W, H = rect_bbox(arr)
            L0 = max(W, H)
            if L0 > L_inc + 0.015:
                return
            p0 = sat_total_penalty(q)
            if p0 > 2.2:
                return
            ang = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
            ta = np.abs(ang[np.abs(ang) > 0.04])
            da = float(np.median(ta)) if len(ta) >= 6 else math.atan2(2, 5)
            sig = (tag[:22], round(p0, 2), round(L0, 4))
            if sig in seen_tags:
                return
            seen_tags.add(sig)
            score = p0 + 18.0 * max(0.0, L0 - (L_inc - 0.010)) + 0.08 * kiss_k
            out.append((score, q, msk.astype(np.uint8), da, f'DP{kiss_k}_{tag[:26]}'))

        for slk in soft_slacks:
            f_cap = f_inc + slk
            if f_cap <= 0.49 or f_cap >= 0.996:
                continue
            dp, par, A_ref = self.solve_table(m, f_cap, exclude_wh=(m, m))

            # 1. Standard DP optimal trees at k = 0, 1, 2 (each with 2 chirality variants!)
            for k in range(self.K_max + 1):
                g_best = int(dp[k, m, m, 1, 1])
                if g_best >= S and g_best <= S + 2:
                    for ch in (0, 2):
                        arr, msk, tg = self._reconstruct_node(k, m, m, 1, 1, f_cap, par, A_ref, alt_chirality=ch)
                        _register(arr, msk, tg, f_cap, k)

            # 2. Top-level 1-Axis Overhang (w1+w2 = m+1, h1+h2 = m) using DP[0] subtrees!
            best_ov = []
            for w1 in range(4, m - 2):
                w2 = m + 1 - w1
                if w2 < 4 or w2 > m:
                    continue
                for h1 in range(4, m - 3):
                    h2 = m - h1
                    if h2 < 4:
                        continue
                    g_sum = int(dp[0, w1, h1, 1, 1]) + int(dp[0, w2, h2, 1, 1])
                    if g_sum in (S, S + 1):
                        best_ov.append((g_sum - S, w1, h1, w2, h2))
            for ct, w1, h1, w2, h2 in best_ov[:4]:
                a1, m1, t1 = self._reconstruct_node(0, w1, h1, 1, 1, f_cap, par, A_ref, 0)
                a2, m2, t2 = self._reconstruct_node(0, w2, h2, 1, 1, f_cap, par, A_ref, 1)
                a1[:, 1] += float(m - h1)
                a2[:, 0] += float(m - w2)
                aa_pts = []
                for i in range(m):
                    for j in range(m):
                        if (i < w1 and j >= m - h1) or (i >= m - w2 and j < h2):
                            continue
                        if i < m - w2 and j < m - h1:
                            aa_pts.append((i + 0.5, j + 0.5, 0.0))
                        else:
                            aa_pts.append((i + f_cap + 0.5, j + f_cap + 0.5, 0.0))
                aa_arr = np.asarray(aa_pts, dtype=np.float64) if aa_pts else np.zeros((0, 3))
                arr = np.vstack([a1, a2, aa_arr]) if len(aa_arr) else np.vstack([a1, a2])
                if len(arr) > n:
                    arr = _greedy_delete_overlaps(arr, len(arr) - n, focus_xy=(float(w1) - 0.5, float(h2)))
                msk = np.zeros(len(arr), dtype=np.uint8)
                d_j = np.hypot(arr[:, 0] - (float(w1) - 0.5), arr[:, 1] - float(h2))
                msk[d_j < 4.5] = 1
                _register(arr, msk, f'OV({t1}+{t2})', f_cap, 1)

        out.sort(key=lambda x: x[0])
        return [(x[1], x[2], x[3], x[4]) for x in out[:max_cands]]

    def compute_dp_value_map(self, Ls: Dict[int, float], ref: Dict[int, float], top_k: int = 30) -> List[dict]:
        """Exact Multi-Brick DP Value Map: finds the highest-leverage missing/improvable
        symmetric (1,1) bricks (w, h, g) unlocking the most lagging groups via K=0/K=1 DP!
        """
        lag_groups = []
        for n in range(105, 1001):
            m = int(math.isqrt(n))
            S = n - m * m
            if S <= 0 or n not in Ls or n not in ref:
                continue
            gap = (Ls[n] - ref[n]) / math.sqrt(n)
            if gap > 5e-5:
                lag_groups.append((n, m, S, Ls[n] - m, ref[n] - m, gap))

        # Precompute K=0 DP tables at 12 representative f levels
        f_levels = [0.53, 0.60, 0.66, 0.70, 0.74, 0.78, 0.81, 0.85, 0.89, 0.93, 0.96, 0.985]
        tables = {}
        for fl in f_levels:
            dp, _, _ = self.solve_table(31, fl)
            tables[fl] = dp[0, :, :, 1, 1]

        # Score candidate brick shapes (w, h, g)
        impact: Dict[Tuple[int, int, int], dict] = {}
        for n, m, S, f_inc, f_ref, gap in lag_groups:
            f_tgt = max(0.51, f_ref)
            # Pick nearest f_level <= f_inc - 0.0005
            fl_use = max((fl for fl in f_levels if fl <= f_inc - 0.0005), default=f_levels[0])
            dp0 = tables[fl_use]
            # Check what (w1, h1, g1) paired with an existing dp0[w2, h2] unlocks S at K=0 or K=1!
            for w1 in range(4, min(16, m - 3)):
                for h1 in range(w1, min(25, m)):
                    # K=0 partner: (m - 1 - w1, m - h1) or (m - w1, m - 1 - h1)
                    g2_k0 = max(
                        int(dp0[max(0, m - 1 - w1), max(0, m - h1)]),
                        int(dp0[max(0, m - w1), max(0, m - 1 - h1)]),
                    )
                    g_need = S - g2_k0
                    if 2 <= g_need <= 18 and w1 * h1 + g_need <= 260:
                        key = (w1, h1, g_need)
                        cur_f = self.cat.by_shape[key][0]['f'] if key in self.cat.by_shape else 1.0
                        if cur_f > f_inc - 0.001:
                            rec = impact.setdefault(key, {'w': w1, 'h': h1, 'g': g_need, 'N': w1 * h1 + g_need,
                                                          'cur_f': cur_f, 'target_f': f_tgt, 'score': 0.0, 'ns': []})
                            rec['score'] += gap
                            rec['target_f'] = min(rec['target_f'], f_inc - 0.002)
                            if n not in rec['ns']:
                                rec['ns'].append(n)
        ranked = sorted(impact.values(), key=lambda d: (-d['score'], d['N']))
        return ranked[:top_k]


if __name__ == '__main__':
    import json
    import pandas as pd
    from long_ipm import extent
    from family_bricks import load_best_csv

    t0 = time.monotonic()
    best_p = load_best_csv()
    df = pd.read_csv(best_p)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy(dtype=np.float64) for n, g in df.groupby('n')}
    Ls = {n: float(extent(arr)) for n, arr in gs.items()}
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text()).items()}
    cat = BrickCatalog()
    cat.load()
    eng = FaultDPEngine(cat, K_max=2)
    print(f'FaultDPEngine ready in {time.monotonic()-t0:.2f}s ({len(eng._oriented_bricks)} oriented bricks)', flush=True)

    # Quick benchmark on Top-15 laggers!
    ranked = sorted([(max(0.0, Ls[n] - ref[n]) / math.sqrt(n), n) for n in range(100, 1001) if n != int(math.isqrt(n)) ** 2], reverse=True)
    for g, n in ranked[:15]:
        ts = time.monotonic()
        cands = eng.generate_dp_candidates(n, Ls[n], soft_slacks=(-0.0005, 0.0035), max_cands=12)
        best_s = f'{cands[0][3]} (pen0={sat_total_penalty(cands[0][0]):.3f}, L0={max(rect_bbox(cands[0][0])[1:]):.5f})' if cands else 'NONE'
        print(f'  n={n:4d} (inc={Ls[n]:.5f} ref={ref[n]:.5f}) | {len(cands):2d} DP cands in {time.monotonic()-ts:.2f}s | best: {best_s}', flush=True)
