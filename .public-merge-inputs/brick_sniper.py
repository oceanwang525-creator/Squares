"""Sniper Brick Synthesizer: Extended Carver, Peel/Splice/Period-Excision Engine,
Exact Rectangular PHR-ALM + Kink-Free Free-Angle SLP + Thermal-Safe GPU Brick Factory.

Targets the exact single-brick bottlenecks that unlock massive -5mm..-14mm macroscopic wins
(e.g., 8x20g10 -> #1 n=804, 8x15g8 -> #2 n=499, 8x20g9 -> n=859 & n=981, 6x13g9 -> #5 n=341,
5x14g4 -> #10 n=636, 6x11g7 -> #3 n=303, 7x17g13 -> #7 n=602, and S=1..2 full-height slabs -> n=401, 530, 785).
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
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from long_ipm import extent, _alm_prepolish
from family_bricks import (
    BrickCatalog, d4_brick, extract_subbricks_from_packing, half_extent,
    load_best_csv, make_brick, rect_bbox, sat_max_overlap, sat_total_penalty,
)
from family_polish import (
    _rect_measure, free_slp_polish, mechwalk_kick, save_win_and_cascade,
    super_polish_brick, super_polish_square,
)
from family_search import _sliding_lane_lattice, gen_family1_2brick, gen_family2_lband
import merge_cycle


# ============================================================================
# 1. EXACT RECTANGULAR BIRGIN PHR-ALM (L-BFGS-B) DIRECTLY MINIMIZING f = max(W-w, H-h)
# ============================================================================
def rect_alm_polish(
    p: np.ndarray,
    w_base: int,
    h_base: int,
    f_target: Optional[float] = None,
    outer_iters: int = 13,
    inner_iters: int = 160,
    rho0: float = 150.0,
    eps: float = 1e-8,
) -> Tuple[float, np.ndarray]:
    """Exact Birgin-Martinez-Raydan PHR Augmented Lagrangian for a rectangular box
    W = w_base + f, H = h_base + f, directly minimizing f while healing arbitrary
    initial overlaps (from interior splices, peels, or square insertions)!
    """
    q = p.copy().astype(np.float64)
    q, W0, H0 = rect_bbox(q)
    q[:, 0] -= 0.5 * W0
    q[:, 1] -= 0.5 * H0
    n = len(q)
    f_cur, _, best_q = _rect_measure(q, float(w_base), float(h_base))
    best_f = float(f_cur)

    f0 = max(W0 - w_base, H0 - h_base)
    if f_target is not None:
        f0 = min(f0, float(f_target) + 0.06)
    z = np.append(q.ravel(), float(f0))
    lam_wx = np.zeros(n, dtype=np.float64)
    lam_wy = np.zeros(n, dtype=np.float64)
    pair_lam: Dict[Tuple[int, int], float] = {}
    rho = float(rho0)
    wb = float(w_base)
    hb = float(h_base)

    for _ in range(outer_iters):
        p_cur = z[:-1].reshape(n, 3)
        pairs = cKDTree(p_cur[:, :2]).query_pairs(1.48, output_type='ndarray')
        if len(pairs):
            ii = pairs[:, 0]
            jj = pairs[:, 1]
            lam_p = np.array([pair_lam.get((int(a), int(b)), 0.0) for a, b in pairs], dtype=np.float64)
        else:
            ii = np.empty(0, dtype=np.int32)
            jj = np.empty(0, dtype=np.int32)
            lam_p = np.empty(0, dtype=np.float64)
        inv_rho = 1.0 / rho

        def obj_grad(zv):
            fv = float(zv[-1])
            pv = zv[:-1].reshape(n, 3)
            x, y, a = pv[:, 0], pv[:, 1], pv[:, 2]
            C = np.cos(a)
            S = np.sin(a)
            ac = np.abs(C)
            as_ = np.abs(S)
            rad = 0.5 * (ac + as_)
            vx = np.abs(x) + rad - 0.5 * (wb + fv)
            vy = np.abs(y) + rad - 0.5 * (hb + fv)
            sx = np.maximum(0.0, lam_wx + rho * vx)
            sy = np.maximum(0.0, lam_wy + rho * vy)
            E = 0.5 * inv_rho * float(np.sum(sx * sx - lam_wx * lam_wx + sy * sy - lam_wy * lam_wy))
            gc = C / np.maximum(eps, ac)
            gs_ = S / np.maximum(eps, as_)
            gx = np.sign(x) * sx
            gy = np.sign(y) * sy
            ga = -0.5 * (sx + sy) * (gc * S - gs_ * C)
            gF = -0.5 * float(np.sum(sx + sy))
            if len(ii):
                dx = x[ii] - x[jj]
                dy = y[ii] - y[jj]
                ci, si, cj, sj = C[ii], S[ii], C[jj], S[jj]
                co = ci * cj + si * sj
                so = si * cj - ci * sj
                aco = np.abs(co)
                aso = np.abs(so)
                r = 0.5 * (1.0 + aco + aso)
                u = dx * ci + dy * si
                v = dy * ci - dx * si
                w = dx * cj + dy * sj
                zz = dy * cj - dx * sj
                au, av, aw, az = np.abs(u), np.abs(v), np.abs(w), np.abs(zz)
                m = np.maximum(np.maximum(au, av), np.maximum(aw, az))
                ov = r - m
                sp = np.maximum(0.0, lam_p + rho * ov)
                mask = sp > 0.0
                if np.any(mask):
                    E += 0.5 * inv_rho * float(np.sum(sp * sp - lam_p * lam_p))
                    mi, mj = ii[mask], jj[mask]
                    sp_m = sp[mask]
                    dxm, dym = dx[mask], dy[mask]
                    cim, sim, cjm, sjm = ci[mask], si[mask], cj[mask], sj[mask]
                    com, som, acom, asom = co[mask], so[mask], aco[mask], aso[mask]
                    um, vm, wm, zm = u[mask], v[mask], w[mask], zz[mask]
                    aum, avm, awm, azm, mm = au[mask], av[mask], aw[mask], az[mask], m[mask]
                    is_u = (aum == mm)
                    is_v = (~is_u) & (avm == mm)
                    is_w = (~is_u) & (~is_v) & (awm == mm)
                    nx = np.where(is_u, cim * np.sign(um), np.where(is_v, -sim * np.sign(vm), np.where(is_w, cjm * np.sign(wm), -sjm * np.sign(zm))))
                    ny = np.where(is_u, sim * np.sign(um), np.where(is_v, cim * np.sign(vm), np.where(is_w, sjm * np.sign(wm), cjm * np.sign(zm))))
                    owner = np.where(is_u | is_v, mi, mj)
                    torque = 0.5 * ((som / np.maximum(eps, asom)) * com - (com / np.maximum(eps, acom)) * som) * sp_m
                    fx_e = nx * sp_m
                    fy_e = ny * sp_m
                    np.add.at(gx, mi, -fx_e)
                    np.add.at(gy, mi, -fy_e)
                    np.add.at(ga, mi, torque)
                    np.add.at(gx, mj, fx_e)
                    np.add.at(gy, mj, fy_e)
                    np.add.at(ga, mj, -torque)
                    np.add.at(ga, owner, -(dym * nx - dxm * ny) * sp_m)
                elif np.any(lam_p > 0.0):
                    E -= 0.5 * inv_rho * float(np.sum(lam_p * lam_p))
            grad = np.empty_like(zv)
            grad[:-1] = np.column_stack([gx, gy, ga]).ravel()
            grad[-1] = 1.0 + gF
            return fv + E, grad

        try:
            res = minimize(obj_grad, z, jac=True, method='L-BFGS-B',
                           options={'maxiter': inner_iters, 'ftol': 1e-16, 'gtol': 1e-10})
            z = res.x
        except Exception:
            break
        pv = z[:-1].reshape(n, 3)
        fv = float(z[-1])
        if not np.isfinite(pv).all() or not math.isfinite(fv):
            break
        C = np.cos(pv[:, 2])
        S = np.sin(pv[:, 2])
        rad = 0.5 * (np.abs(C) + np.abs(S))
        vx = np.abs(pv[:, 0]) + rad - 0.5 * (wb + fv)
        vy = np.abs(pv[:, 1]) + rad - 0.5 * (hb + fv)
        lam_wx = np.clip(lam_wx + rho * vx, 0.0, 1e6)
        lam_wy = np.clip(lam_wy + rho * vy, 0.0, 1e6)
        max_v = float(max(0.0, vx.max(), vy.max()))
        new_plam: Dict[Tuple[int, int], float] = {}
        if len(ii):
            dx = pv[ii, 0] - pv[jj, 0]
            dy = pv[ii, 1] - pv[jj, 1]
            ci, si, cj, sj = C[ii], S[ii], C[jj], S[jj]
            co = ci * cj + si * sj
            so = si * cj - ci * sj
            r = 0.5 * (1.0 + np.abs(co) + np.abs(so))
            m = np.maximum(
                np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
                np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)),
            )
            ov = r - m
            max_v = max(max_v, float(ov.max()))
            upd = np.clip(lam_p + rho * ov, 0.0, 1e6)
            for k_idx in np.where(upd > 1e-10)[0]:
                new_plam[(int(ii[k_idx]), int(jj[k_idx]))] = float(upd[k_idx])
        pair_lam = new_plam
        f_e, _, q_e = _rect_measure(pv, wb, hb)
        if f_e < best_f:
            best_f = float(f_e)
            best_q = q_e
        if max_v < 1e-10:
            break
        rho = min(5e6, rho * 2.8)
    return best_f, best_q


def full_brick_polish(p0: np.ndarray, w: int, h: int, target_f: float, do_mechwalk: bool = True) -> Tuple[float, np.ndarray]:
    """Complete 3-stage CPU rectangular brick optimizer:
      1. Exact Rectangular PHR-ALM (heals overlaps & crushes bounding box f = max(W-w, H-h))
      2. Kink-Free Corner-Form Free-Angle SLP (converges to 1e-12 precision)
      3. Contact-Jacobian Mechanism-Walk Kick + re-squeeze!
    """
    f1, q1 = rect_alm_polish(p0, w, h, f_target=target_f, outer_iters=14, inner_iters=180, rho0=140.0)
    best_f, best_q = f1, q1
    f2, q2 = free_slp_polish(best_q, w_base=float(w), h_base=float(h), iters=20, trust0=0.018, use_lp_repair=True)
    if f2 < best_f - 1e-11:
        best_f, best_q = f2, q2
    if do_mechwalk and best_f < target_f + 0.035:
        rng = np.random.default_rng()
        for amp in (0.012, 0.005):
            qk = mechwalk_kick(best_q, step_amp=amp, rng=rng)
            fk, qkp = rect_alm_polish(qk, w, h, f_target=best_f - 0.003, outer_iters=10, inner_iters=120, rho0=200.0)
            fk2, qkp2 = free_slp_polish(qkp, w_base=float(w), h_base=float(h), iters=14, trust0=0.012, use_lp_repair=True)
            if fk2 < fk:
                fk, qkp = fk2, qkp2
            if fk < best_f - 1e-10:
                best_f, best_q = fk, qkp
    return best_f, best_q


# ============================================================================
# 2. EXTENDED FULL-SPAN & INTERIOR SUB-BRICK HARVESTER
# ============================================================================
def extract_extended_bricks(arr: np.ndarray, tag_prefix: str) -> List[dict]:
    """Carve full-height / near-full-height wall bands (h_i in m-1..m) AND interior
    vertical/horizontal tilted strips that standard corner carving skips!
    """
    q, W0, H0 = rect_bbox(arr)
    L = max(W0, H0)
    m = int(math.floor(L))
    f = L - m
    if f > 0.985 or m < 6:
        return []
    ang = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    tilt = np.abs(ang) > 0.02
    if int(tilt.sum()) < 4:
        return []
    hr = half_extent(q[:, 2])
    x_lo, x_hi = q[:, 0] - hr, q[:, 0] + hr
    y_lo, y_hi = q[:, 1] - hr, q[:, 1] + hr

    best: Dict[Tuple[int, int, int], Tuple[float, np.ndarray, str]] = {}

    def _try_sub(mask: np.ndarray, w: int, h_i: int, tag: str):
        cnt = int(mask.sum())
        g = cnt - w * h_i
        if g < 1 or int((mask & tilt).sum()) < 4:
            return
        W = float(x_hi[mask].max() - x_lo[mask].min())
        H = float(y_hi[mask].max() - y_lo[mask].min())
        fc = max(W - w, H - h_i)
        if fc <= f + 0.012 and fc < 0.985:
            key = (w, h_i, g)
            if key not in best or fc < best[key][0]:
                best[key] = (fc, q[mask], tag)

    # A) Full-height & (m-1)-height vertical strips touching Left or Right wall (and transposed Top/Bottom!)
    for w in range(2, m):
        # Left wall full height
        mx_L = x_hi <= w + f + 0.032
        mx_R = x_lo >= m - w - 0.032
        for side, mx in (('L', mx_L), ('R', mx_R)):
            if int((mx & tilt).sum()) < 4:
                continue
            _try_sub(mx, w, m, f'{tag_prefix}_full{side}')
            # Also height m-1 from bottom or top
            _try_sub(mx & (y_hi <= (m - 1) + f + 0.032), w, m - 1, f'{tag_prefix}_m1{side}B')
            _try_sub(mx & (y_lo >= 1.0 - 0.032), w, m - 1, f'{tag_prefix}_m1{side}T')

        # Bottom & Top wall full width
        my_B = y_hi <= w + f + 0.032
        my_T = y_lo >= m - w - 0.032
        for side, my in (('B', my_B), ('T', my_T)):
            if int((my & tilt).sum()) < 4:
                continue
            _try_sub(my, m, w, f'{tag_prefix}_full{side}')
            _try_sub(my & (x_hi <= (m - 1) + f + 0.032), m - 1, w, f'{tag_prefix}_m1{side}L')
            _try_sub(my & (x_lo >= 1.0 - 0.032), m - 1, w, f'{tag_prefix}_m1{side}R')

    # B) Interior vertical/horizontal slabs (for S=1..6 full-span vertical slabs & central crosses!)
    for w in range(2, min(11, m - 2)):
        for ox in range(1, m - w):
            mx = (x_lo >= ox - 0.032) & (x_hi <= ox + w + f + 0.032)
            if int((mx & tilt).sum()) >= 4:
                _try_sub(mx, w, m, f'{tag_prefix}_intX{ox}')
        for oy in range(1, m - w):
            my = (y_lo >= oy - 0.032) & (y_hi <= oy + w + f + 0.032)
            if int((my & tilt).sum()) >= 4:
                _try_sub(my, m, w, f'{tag_prefix}_intY{oy}')

    out = []
    for (w, h_i, g), (_, sub, tag) in best.items():
        b = make_brick(w, h_i, g, sub, tag=tag, check_ov=False)
        if b is not None:
            out.append(b)
    return out


def harvest_extended_catalog(cat: BrickCatalog, best_csv: Path) -> int:
    df = pd.read_csv(best_csv)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
    added = 0
    for n, arr in gs.items():
        if n < 36:
            continue
        for b in extract_extended_bricks(arr, f'ext{n}'):
            if cat.add(b, check_ov=False):
                added += 1
    el_dir = ROOT / '.elite_archive'
    if el_dir.exists():
        for npz in sorted(el_dir.glob('n_*.npz')):
            try:
                n_val = int(npz.stem.split('_')[1])
                if n_val < 100:
                    continue
                d = np.load(npz)
                arrs = d['arrs'] if 'arrs' in d.files else [d[k] for k in sorted(d.files) if k.startswith('arr_')]
                for idx_e in range(min(4, len(arrs))):
                    arr = arrs[idx_e].astype(np.float64)
                    for b in extract_extended_bricks(arr, f'extel{n_val}_{idx_e}'):
                        if cat.add(b, check_ov=True):
                            added += 1
            except Exception:
                pass
    if added > 0:
        cat.save()
    return added


# ============================================================================
# 3. MULTI-MECHANISM BRICK SEED GENERATOR (PEEL + INTERIOR SPLICE + INSERT + CRYSTAL)
# ============================================================================
def _oriented_donors(cat: BrickCatalog, w: int, h: int, g: int) -> List[Tuple[dict, int, int, int]]:
    """Collect nearby oriented bricks (dw, dh, dg) around target (w, h, g)."""
    res = []
    seen = set()
    for dw in range(-2, 3):
        for dh in range(-3, 4):
            for dg in range(-2, 3):
                wt, ht, gt = w + dw, h + dh, g + dg
                if wt < 2 or ht < 2 or gt < 1:
                    continue
                if abs(dw) + abs(dh) + abs(dg) > 4:
                    continue
                key = (min(wt, ht), max(wt, ht), gt)
                if key not in cat.by_shape:
                    continue
                for idx, b in enumerate(cat.by_shape[key]):
                    bo = b if (b['w'] == wt and b['h'] == ht) else d4_brick(b, 'T')
                    sig = (wt, ht, gt, idx, round(bo['f'], 5))
                    if sig in seen:
                        continue
                    seen.add(sig)
                    res.append((bo, dw, dh, dg))
    res.sort(key=lambda x: x[0]['f'])
    return res


def _insert_squares_in_cavities(arr: np.ndarray, k_add: int, W: float, H: float, dom_ang: float) -> np.ndarray:
    """Insert k_add squares at the highest-clearance empty cavities inside [0, W] x [0, H]."""
    q = arr.copy()
    for _ in range(k_add):
        gx = np.linspace(0.55, max(0.6, W - 0.55), max(12, int(W * 4)))
        gy = np.linspace(0.55, max(0.6, H - 0.55), max(12, int(H * 4)))
        XX, YY = np.meshgrid(gx, gy)
        pts = np.column_stack([XX.ravel(), YY.ravel()])
        tree = cKDTree(q[:, :2])
        dists, _ = tree.query(pts, k=1)
        best_i = int(np.argmax(dists))
        nx, ny = float(pts[best_i, 0]), float(pts[best_i, 1])
        # Pick best angle among {0, +dom_ang, -dom_ang, pi/4}
        best_th, best_p = dom_ang, 1e18
        for th in (0.0, dom_ang, -dom_ang, math.pi / 4.0):
            cand = np.vstack([q, [[nx, ny, th]]])
            pen = sat_total_penalty(cand)
            if pen < best_p:
                best_p = pen
                best_th = th
        q = np.vstack([q, [[nx, ny, best_th]]])
    return q


def generate_sniper_brick_seeds(
    cat: BrickCatalog,
    w: int,
    h: int,
    g: int,
    target_f: float,
    max_seeds: int = 44,
) -> List[Tuple[float, np.ndarray, str]]:
    """Generate diverse high-precision seeds for target brick (w, h, g) (N = w*h + g):
      1. Exact incumbent & direct (w, h, g) donors (if present)
      2. Multi-way Zero-Overlap Boundary Peels from (w, h+1, g), (w+1, h, g), (w, h, g+1), etc.
      3. Interior Tilted-Period Excisions (tooth-mesh horizontal/vertical shift splices!)
      4. Interior Tilted-Period Extensions from smaller tight bricks (e.g. h-1, h-2, h-3 -> h)
      5. Cavity Insertion from (w, h, g-1)
      6. Parametric Rational-Slope Sliding-Lane Crystals (atan(1/2), atan(1/3), atan(2/5), ...)
    Returns sorted list of `(score, arr (N,3), tag)`.
    """
    N = w * h + g
    donors = _oriented_donors(cat, w, h, g)
    cands: List[Tuple[float, np.ndarray, str]] = []

    def _add(arr: np.ndarray, tag: str, bonus: float = 0.0):
        if len(arr) != N:
            return
        q, W, H = rect_bbox(arr)
        f0 = max(W - w, H - h)
        if f0 > 1.85:
            return
        p0 = sat_total_penalty(q)
        if p0 > 2.2:
            return
        # Prioritize low f0 + small pen0
        sc = f0 + 0.45 * p0 - bonus
        cands.append((sc, q, tag))

    # --- Mechanism 1 & 2: Direct donors & Multi-way Zero-Overlap Boundary Peels ---
    for bo, dw, dh, dg in donors[:60]:
        arr = bo['arr'].copy()
        Nb = len(arr)
        f_don = bo['f']
        if f_don > target_f + 0.14:
            continue
        hr = half_extent(arr[:, 2])
        diff = Nb - N
        tag_b = f'{bo["w"]}x{bo["h"]}g{bo["g"]}'

        if diff == 0:
            _add(arr, f'direct_{tag_b}', bonus=0.05)

        # Boundary peels (diff > 0): zero-overlap peels from top/bottom or left/right!
        if diff > 0 and diff <= max(w, h) * 2 + 2:
            # Top/Bottom peel if dh > 0 or dg > 0
            if dh > 0 or (dh == 0 and dw == 0 and dg > 0):
                order_top = np.argsort(-(arr[:, 1] + hr))
                order_bot = np.argsort(arr[:, 1] - hr)
                n_splits = min(diff + 1, 7)
                ks = sorted(set(int(round(i * diff / max(1, n_splits - 1))) for i in range(n_splits)))
                for k_top in ks:
                    k_bot = diff - k_top
                    drop = set(order_top[:k_top].tolist()) | set(order_bot[:k_bot].tolist())
                    if len(drop) == diff:
                        keep = [i for i in range(Nb) if i not in drop]
                        _add(arr[keep], f'peelY_{tag_b}_{k_top}_{k_bot}', bonus=0.03)
            # Left/Right peel if dw > 0 or dg > 0
            if dw > 0 or (dh == 0 and dw == 0 and dg > 0):
                order_r = np.argsort(-(arr[:, 0] + hr))
                order_l = np.argsort(arr[:, 0] - hr)
                n_splits = min(diff + 1, 7)
                ks = sorted(set(int(round(i * diff / max(1, n_splits - 1))) for i in range(n_splits)))
                for k_r in ks:
                    k_l = diff - k_r
                    drop = set(order_r[:k_r].tolist()) | set(order_l[:k_l].tolist())
                    if len(drop) == diff:
                        keep = [i for i in range(Nb) if i not in drop]
                        _add(arr[keep], f'peelX_{tag_b}_{k_r}_{k_l}', bonus=0.03)

            # --- Mechanism 3: Interior Tilted-Period Excision (Tooth-Mesh Shift Splice!) ---
            if dh in (1, 2, 3) and dw == 0 and abs(dg) <= 2 and f_don < target_f + 0.045:
                W_d, H_d = bo['W'], bo['H']
                ang = ((arr[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
                t_a = ang[np.abs(ang) > 0.03]
                th_med = float(np.median(t_a)) if len(t_a) >= 4 else 0.0
                for frac in (0.28, 0.42, 0.50, 0.58, 0.72):
                    y_cut = frac * H_d
                    # Try both horizontal cut and tilted-lane cut!
                    for slope in (0.0, math.tan(th_med) if abs(th_med) > 0.05 else 0.0):
                        dist = np.abs((arr[:, 1] - slope * (arr[:, 0] - 0.5 * W_d)) - y_cut)
                        drop_idx = np.argsort(dist)[:diff]
                        keep_mask = np.ones(Nb, dtype=bool)
                        keep_mask[drop_idx] = False
                        sub = arr[keep_mask].copy()
                        upper = (sub[:, 1] - slope * (sub[:, 0] - 0.5 * W_d)) > y_cut
                        # Sweep horizontal shear dx & vertical shift dy for exact tooth re-meshing!
                        best_p, best_sub = 1e18, None
                        for dy in (float(dh) * 0.96, float(dh), float(dh) * 1.04):
                            for dx in np.linspace(-0.52, 0.52, 13):
                                st = sub.copy()
                                st[upper, 1] -= dy
                                st[upper, 0] += dx
                                # Clip within [0, W_d] roughly? No, rect_bbox measures actual W!
                                p_val = sat_total_penalty(st)
                                if p_val < best_p:
                                    best_p = p_val
                                    best_sub = st
                        if best_sub is not None and best_p < 1.2:
                            _add(best_sub, f'excY_{tag_b}_f{int(frac*100)}', bonus=0.06)

            if dw in (1, 2) and dh == 0 and abs(dg) <= 2 and f_don < target_f + 0.045:
                W_d, H_d = bo['W'], bo['H']
                for frac in (0.35, 0.50, 0.65):
                    x_cut = frac * W_d
                    dist = np.abs(arr[:, 0] - x_cut)
                    drop_idx = np.argsort(dist)[:diff]
                    keep_mask = np.ones(Nb, dtype=bool)
                    keep_mask[drop_idx] = False
                    sub = arr[keep_mask].copy()
                    right = sub[:, 0] > x_cut
                    best_p, best_sub = 1e18, None
                    for dy in np.linspace(-0.52, 0.52, 13):
                        st = sub.copy()
                        st[right, 0] -= float(dw)
                        st[right, 1] += dy
                        p_val = sat_total_penalty(st)
                        if p_val < best_p:
                            best_p = p_val
                            best_sub = st
                    if best_sub is not None and best_p < 1.2:
                        _add(best_sub, f'excX_{tag_b}_f{int(frac*100)}', bonus=0.05)

        # --- Mechanism 4: Cavity Insertion (diff == -1 or -2) ---
        if diff in (-1, -2) and dw == 0 and dh == 0 and f_don < target_f + 0.03:
            ang = ((arr[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
            t_a = ang[np.abs(ang) > 0.03]
            th_med = float(np.median(t_a)) if len(t_a) >= 4 else math.atan(0.5)
            q_ins = _insert_squares_in_cavities(arr, -diff, bo['W'], bo['H'], th_med)
            _add(q_ins, f'ins_{-diff}_{tag_b}', bonus=0.04)

        # --- Mechanism 5: Interior Period Extension (dh in {-1, -2, -3} from super-tight shorter brick!) ---
        if dh in (-1, -2, -3) and dw == 0 and f_don < target_f + 0.025 and diff < 0:
            need = -diff
            W_d, H_d = bo['W'], bo['H']
            span = float(-dh)
            y_mid = 0.5 * H_d
            # Take interior band [y_mid - 0.5*span, y_mid + 0.5*span] and duplicate it!
            dist_mid = np.abs(arr[:, 1] - y_mid)
            dup_idx = np.argsort(dist_mid)[:need]
            band = arr[dup_idx].copy()
            # Split original at y_mid: shift upper up by +span
            base_s = arr.copy()
            upper = base_s[:, 1] > y_mid
            best_p, best_ext = 1e18, None
            for dx in np.linspace(-0.5, 0.5, 11):
                st = base_s.copy()
                st[upper, 1] += span
                st[upper, 0] += dx
                b_sh = band.copy()
                b_sh[:, 1] += 0.5 * span
                b_sh[:, 0] += 0.5 * dx
                comb = np.vstack([st, b_sh])
                pv = sat_total_penalty(comb)
                if pv < best_p:
                    best_p = pv
                    best_ext = comb
            if best_ext is not None and best_p < 1.8:
                _add(best_ext, f'extY_{tag_b}', bonus=0.05)

    # --- Mechanism 6: Parametric Rational-Slope Sliding-Lane Crystals ---
    W_t = float(w) + min(0.95, target_f + 0.04)
    H_t = float(h) + min(0.95, target_f + 0.04)
    for p_r, q_r in [(1, 2), (1, 3), (2, 5), (3, 7), (3, 8), (2, 3), (4, 9), (1, 4), (5, 12)]:
        th = math.atan2(p_r, q_r)
        for sign in (1.0,):
            for lmode in (0, 1, 2):
                lat = _sliding_lane_lattice(max(W_t, H_t), sign * th, W_t, H_t, 0.0, 0.0, lane_shift_mode=lmode)
                if len(lat) >= N - 2 and len(lat) <= N + 6:
                    if len(lat) > N:
                        # Drop outermost corner squares
                        cx, cy = 0.5 * W_t, 0.5 * H_t
                        r2 = (lat[:, 0] - cx) ** 2 + (lat[:, 1] - cy) ** 2
                        lat = lat[np.argsort(r2)[:N]]
                    elif len(lat) < N:
                        lat = _insert_squares_in_cavities(lat, N - len(lat), W_t, H_t, th)
                    _add(lat, f'lat_{p_r}o{q_r}_m{lmode}', bonus=0.02)

    # Sort & deduplicate by (f0, pen0, tag_prefix)
    cands.sort(key=lambda x: x[0])
    out = []
    seen_fp = set()
    for sc, q, tg in cands:
        _, W, H = rect_bbox(q)
        fp = (tg.split('_')[0], round(W, 3), round(H, 3), round(sc, 3))
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        out.append((sc, q, tg))
        if len(out) >= max_seeds:
            break
    return out


def _polish_brick_worker(job):
    w, h, target_f, arr, tag = job
    fv, qv = full_brick_polish(arr, w, h, target_f, do_mechwalk=True)
    return fv, qv, tag


def synthesize_sniper_brick(
    cat: BrickCatalog,
    w: int,
    h: int,
    g: int,
    target_f: float,
    workers: int = 20,
    use_gpu: bool = False,
    eng=None,
) -> Tuple[Optional[dict], float, float]:
    """Run full CPU + optional GPU synthesis for target brick (w, h, g)."""
    if w > h:
        w, h = h, w
    key = (w, h, g)
    old_f = cat.by_shape[key][0]['f'] if key in cat.by_shape else 1.0
    t0 = time.monotonic()

    seeds = generate_sniper_brick_seeds(cat, w, h, g, target_f, max_seeds=48)
    best_f = old_f
    best_q = None
    best_tag = ''

    # Stage 1: 20-Core CPU Rectangular PHR-ALM + Kink-Free Free-Angle SLP + MechWalk
    if seeds:
        jobs = [(w, h, target_f, arr, tg) for _, arr, tg in seeds]
        with futures.ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for fv, qv, tg in pool.map(_polish_brick_worker, jobs):
                if fv < best_f - 1e-7:
                    best_f = fv
                    best_q = qv
                    best_tag = tg

    # Stage 2: Optional compact thermal-safe GPU Brick Factory warm-started from best seeds!
    if use_gpu and eng is not None and best_f > target_f - 0.002:
        donors = [b for b, _, _, _ in _oriented_donors(cat, w, h, g)[:12]]
        # Also inject our best CPU-polished seed as a donor!
        if best_q is not None:
            b_cpu = make_brick(w, h, g, best_q, tag='cpu_seed', check_ov=False)
            if b_cpu is not None:
                donors.insert(0, b_cpu)
        g_res = eng.synthesize_brick_gpu(w, h, g, target_f=target_f, seed_bricks=donors, B=64, sa_sweeps=6000)
        # CPU Free-SLP polish top 4 GPU outputs!
        g_jobs = [(w, h, target_f, qg, f'gpu_{tg}') for _, qg, tg in g_res[:4]]
        with futures.ProcessPoolExecutor(max_workers=min(4, len(g_jobs))) as pool:
            for fv, qv, tg in pool.map(_polish_brick_worker, g_jobs):
                if fv < best_f - 1e-7:
                    best_f = fv
                    best_q = qv
                    best_tag = tg

    dt = time.monotonic() - t0
    new_brick = None
    if best_q is not None and best_f < old_f - 1e-6:
        new_brick = make_brick(w, h, g, best_q, tag=f'snip_{best_tag}', check_ov=True)
        if new_brick is not None:
            cat.add(new_brick, check_ov=False)
            cat.save()
    print(f'  SNIPER ({w:2d}x{h:2d} g={g:2d} N={w*h+g:3d}) tgt={target_f:.4f} | old={old_f:.5f} -> new={best_f:.5f} (gain={old_f-best_f:+.5f}) [{len(seeds)} seeds, {dt:.1f}s] {best_tag}', flush=True)
    return new_brick, old_f, best_f


# ============================================================================
# 4. INSTANT TARGET ASSEMBLY AFTER SNIPER BRICK SYNTHESIS
# ============================================================================
def _polish_sq_job(job):
    n, arr, L_inc, tag, p0 = job
    q = arr.copy()
    if p0 > 1e-5:
        qh = _alm_prepolish(q, L_inc, outer_iters=12, inner_iters=180)
        if qh is not None:
            q = qh
    best_L, best_q = super_polish_square(q, L_inc, trust0=0.015, do_mechwalk=True)
    return n, best_L, best_q, float(extent(q)) if best_q is None else best_L, tag, p0


def assemble_and_attack_groups(
    target_ns: List[int],
    cat: BrickCatalog,
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    workers: int = 20,
    use_gpu: bool = False,
    eng=None,
) -> List[tuple]:
    """Assemble DK(0,0)/2B/LBND for target_ns using updated catalog, run CPU + optional GPU kiss-melt!"""
    by_g = cat.oriented_pareto_by_g(include_secondary=True)
    wins = []
    gpu_queue = []
    cpu_jobs = []

    print(f'\n=== ASSEMBLING {len(target_ns)} TARGET GROUPS WITH NEW SNIPER BRICKS ===', flush=True)
    for n in target_ns:
        L_inc = Ls[n]
        cands = gen_family1_2brick(n, L_inc, by_g, max_cands=32) + gen_family2_lband(n, L_inc, by_g, max_cands=12)
        scored = []
        for arr, msk, da, tg in cands:
            p0 = sat_total_penalty(arr)
            _, W, H = rect_bbox(arr)
            L0 = max(W, H)
            dL0 = L_inc - L0
            if dL0 > 0.0003 and p0 < 0.75:
                scored.append((p0 - 18.0 * dL0, p0, L0, dL0, n, tg, arr, msk, da))
        scored.sort(key=lambda x: x[0])
        if scored:
            top = scored[0]
            print(f'  n={n:4d} L_inc={L_inc:.5f} ref={ref[n]:.5f} | best L0={top[2]:.5f} dL0={top[3]:+.5f} pen0={top[1]:.4f} | {top[5]}', flush=True)
            for item in scored[:3]:
                if item[1] < 0.35:
                    cpu_jobs.append((n, item[6], L_inc, item[5], item[1]))
            gpu_queue.append(top)
        else:
            print(f'  n={n:4d} L_inc={L_inc:.5f} ref={ref[n]:.5f} | no beating brick pair yet', flush=True)

    # 20-core direct CPU polish first!
    if cpu_jobs:
        with futures.ProcessPoolExecutor(max_workers=min(workers, len(cpu_jobs))) as pool:
            for n_r, best_L, best_q, cur_L, tg, p0 in pool.map(_polish_sq_job, cpu_jobs):
                if best_q is not None and best_L < Ls[n_r] - 1e-8:
                    old_L = Ls[n_r]
                    ws = save_win_and_cascade(n_r, best_q, gs, Ls, tg)
                    for wn, wL, wdL, wg, _ in ws:
                        wins.append((wn, wL, wdL, wg, tg))
                        print(f'  >>> CPU WIN n={wn:4d} ({tg}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                        for b in extract_subbricks_from_packing(gs[wn], f'win{wn}') + extract_extended_bricks(gs[wn], f'ewin{wn}'):
                            cat.add(b)

    # Optional thermal-safe GPU kiss-melt for remaining groups!
    if use_gpu and eng is not None and gpu_queue:
        from cpu_family_hunter import run_gpu_kiss_melt_targets
        won_ns = {w[0] for w in wins}
        rem = [x for x in gpu_queue if x[4] not in won_ns]
        if rem:
            g_wins = run_gpu_kiss_melt_targets(rem, gs, Ls, ref, cat, cpu_workers=workers, max_gpu_targets=len(rem))
            wins.extend(g_wins)

    if wins:
        cat.save()
        print('\n=== CERTIFYING SNIPER ASSEMBLY WINS ===', flush=True)
        merge_cycle.main()
        print('CERTIFIED BEST:', load_best_csv().name, flush=True)
    return wins


# ============================================================================
# 5. FULL-HEIGHT S=1..2 VERTICAL SLAB EXCISION ATTACK (n = 401, 530, 785, 677, 730)
# ============================================================================
def attack_vertical_slabs(
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    cat: BrickCatalog,
    workers: int = 20,
) -> List[tuple]:
    """Excise exact tilted periods from our ultra-tight S=1..2 full-height vertical slabs
    (n=962 f=0.5032, n=842 f=0.5032, n=626 f=0.512, n=577 f=0.518) and shrink them to
    k = 20 (n=401), k = 23 (n=530), k = 28 (n=785), k = 26 (n=677), k = 27 (n=730)!
    """
    print('\n=== FULL-HEIGHT VERTICAL TILTED-SLAB EXCISION (S=1..2) ===', flush=True)
    donor_ns = [962, 842, 626, 577, 901, 730, 677]
    target_ns = [401, 530, 785, 677, 730, 485, 577, 626, 842, 901]
    jobs = []

    for n_t in target_ns:
        m_t = int(math.isqrt(n_t))
        S_t = n_t - m_t * m_t
        L_inc = Ls[n_t]
        if L_inc - ref[n_t] < 0.0005 and L_inc - m_t < 0.510:
            continue
        for n_d in donor_ns:
            m_d = int(math.isqrt(n_d))
            S_d = n_d - m_d * m_d
            if m_d <= m_t or S_d != S_t:
                continue
            arr_d, W_d, H_d = rect_bbox(gs[n_d])
            if max(W_d, H_d) - m_d >= L_inc - m_t - 0.001:
                continue
            # Ensure tilted slab is vertical (more tilted squares spread along y than x)
            ang = ((arr_d[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
            tilt = np.abs(ang) > 0.03
            if int(tilt.sum()) < 8:
                continue
            if np.ptp(arr_d[tilt, 0]) > np.ptp(arr_d[tilt, 1]):
                arr_d = arr_d[:, [1, 0, 2]].copy()
                arr_d[:, 2] = -arr_d[:, 2]
                arr_d, W_d, H_d = rect_bbox(arr_d)
                ang = ((arr_d[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
                tilt = np.abs(ang) > 0.03

            # Isolate vertical tilted slab + AA flanks:
            hr = half_extent(arr_d[:, 2])
            x_t_lo = float((arr_d[tilt, 0] - hr[tilt]).min())
            x_t_hi = float((arr_d[tilt, 0] + hr[tilt]).max())
            # Slab squares: all squares inside [x_t_lo - 0.1, x_t_hi + 0.1]
            in_slab = (arr_d[:, 0] >= x_t_lo - 0.05) & (arr_d[:, 0] <= x_t_hi + 0.05)
            slab = arr_d[in_slab].copy()
            slab_x0 = float((slab[:, 0] - half_extent(slab[:, 2])).min())
            slab_x1 = float((slab[:, 0] + half_extent(slab[:, 2])).max())
            W_slab = slab_x1 - slab_x0
            w_slab = int(math.floor(W_slab + 0.05))
            # Check how many squares are in the slab vs w_slab * m_d
            g_slab = len(slab) - w_slab * m_d
            if g_slab < S_t or w_slab >= m_t:
                continue
            # Excise dh = m_d - m_t rows from interior of vertical slab!
            dh = m_d - m_t
            n_slab_target = w_slab * m_t + g_slab
            diff = len(slab) - n_slab_target
            if diff <= 0:
                continue
            slab[:, 0] -= slab_x0
            for frac in (0.35, 0.50, 0.65):
                y_cut = frac * H_d
                dist = np.abs(slab[:, 1] - y_cut)
                drop = np.argsort(dist)[:diff]
                keep = np.ones(len(slab), dtype=bool)
                keep[drop] = False
                sub = slab[keep].copy()
                upper = sub[:, 1] > y_cut
                best_p, best_s = 1e18, None
                for dy in (dh - 0.04, float(dh), dh + 0.04):
                    for dx in np.linspace(-0.4, 0.4, 9):
                        st = sub.copy()
                        st[upper, 1] -= dy
                        st[upper, 0] += dx
                        pv = sat_total_penalty(st)
                        if pv < best_p:
                            best_p = pv
                            best_s = st
                if best_s is None or best_p > 1.5:
                    continue
                # Assemble full square packing: put shortened slab on left, fill right flank with (m_t - w_slab) x m_t AA grid!
                best_s, Ws, Hs = rect_bbox(best_s)
                n_cols_aa = m_t - w_slab
                if n_cols_aa <= 0:
                    continue
                L_est = max(m_t + (Ws - w_slab), Hs)
                aa_pts = []
                for c in range(n_cols_aa):
                    x_c = Ws + 0.5 + float(c)
                    for r in range(m_t):
                        y_r = 0.5 + float(r)
                        aa_pts.append((x_c, y_r, 0.0))
                comb = np.vstack([best_s, np.asarray(aa_pts, dtype=np.float64)])
                if len(comb) == n_t:
                    p0_c = sat_total_penalty(comb)
                    jobs.append((n_t, comb, L_inc, f'VSLAB_d{n_d}_f{int(frac*100)}', p0_c))

    print(f'  Generated {len(jobs)} vertical-slab excision candidates across S=1..2 targets!', flush=True)
    wins = []
    if jobs:
        with futures.ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for n_r, best_L, best_q, cur_L, tg, p0 in pool.map(_polish_sq_job, jobs):
                if best_q is not None and best_L < Ls[n_r] - 1e-8:
                    old_L = Ls[n_r]
                    ws = save_win_and_cascade(n_r, best_q, gs, Ls, tg)
                    for wn, wL, wdL, wg, _ in ws:
                        wins.append((wn, wL, wdL, wg, tg))
                        print(f'  >>> VSLAB WIN n={wn:4d} ({tg}) {old_L if wn==n_r else wL+wdL:.6f} -> {wL:.6f} dL={wdL:+.6f} score={wg:+.8f} vs_ref={wL-ref.get(wn,wL):+.6f}', flush=True)
                elif cur_L < Ls[n_r] + 0.008:
                    print(f'    vslab near-miss n={n_r:4d} ({tg}) cur_L={cur_L:.6f} (dL={Ls[n_r]-cur_L:+.6f})', flush=True)
    if wins:
        print('\n=== CERTIFYING VERTICAL SLAB WINS ===', flush=True)
        merge_cycle.main()
        print('CERTIFIED BEST:', load_best_csv().name, flush=True)
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--use-gpu', action='store_true')
    ap.add_argument('--skip-harvest', action='store_true')
    ap.add_argument('--skip-slabs', action='store_true')
    ap.add_argument('--extra-holes', type=int, default=12)
    args = ap.parse_args()

    t0 = time.monotonic()
    best_p = load_best_csv()
    df = pd.read_csv(best_p)
    gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
    Ls = {n: float(extent(arr)) for n, arr in gs.items()}
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text()).items()}

    cat = BrickCatalog()
    cat.load()
    print(f'Start best={best_p.name} | Catalog={len(cat.by_shape)} shapes', flush=True)

    # Step A: Harvest full-span & interior sub-bricks into catalog!
    if not args.skip_harvest:
        added_ext = harvest_extended_catalog(cat, best_p)
        print(f'Extended Full-Span & Interior Harvester: +{added_ext} new Pareto bricks (total shapes={len(cat.by_shape)})', flush=True)

    # Step B: Attack S=1..2 full-height vertical slabs right away!
    if not args.skip_slabs:
        attack_vertical_slabs(gs, Ls, ref, cat, workers=args.workers)

    # Step C: Synthesize the exact Top Sniper Bricks unlocking the biggest lagging groups!
    # Format: (w, h, g, target_f, unlocked_ns)
    sniper_targets = [
        (8, 20, 10, 0.805, [804]),          # #1 gap n=804 (-12mm!) from 8x21g10 (0.7960!)
        (8, 15,  8, 0.816, [499]),          # #2 gap n=499 (-9.5mm!) paired with 7x14g7 (0.8170!)
        (8, 20,  9, 0.775, [859, 981]),     # unlocks BOTH n=859 (-7.6mm) AND n=981 (-8.7mm)!
        (6, 13,  9, 0.934, [341]),          # #5 gap n=341 (-6.9mm!) paired with 5x12g8 (0.9273!)
        (5, 13,  9, 0.934, [341]),          # alt for #5 gap n=341
        (5, 14,  4, 0.715, [636]),          # #10 gap n=636 (-9.4mm!) paired with 11x20g7 (0.7011!)
        (6, 14,  4, 0.715, [636]),          # alt for #10 gap n=636
        (6, 11,  7, 0.892, [303]),          # #3 gap n=303 (-6mm!)
        (5, 12,  7, 0.892, [303]),          # alt for #3 gap n=303
        (7, 17, 13, 0.962, [602]),          # #7 gap n=602 (-6.6mm!)
        (6, 18, 13, 0.962, [602]),          # alt for #7 gap n=602
        (9, 19,  8, 0.768, [799, 858]),     # high-value 2B brick
        (8, 18,  8, 0.785, [692, 745]),     # high-value 2B brick
        (7, 15,  6, 0.760, [497, 543]),     # high-value 2B brick
    ]

    # Also auto-append top Pareto holes discovered across lagging groups!
    if args.extra_holes > 0:
        holes = cat.find_pareto_holes(Ls, ref)[:args.extra_holes]
        existing_keys = {(min(w, h), max(w, h), g) for w, h, g, _, _ in sniper_targets}
        for hd in holes:
            k = (min(hd['w'], hd['h']), max(hd['w'], hd['h']), hd['g'])
            if k not in existing_keys and hd['N'] <= 260:
                existing_keys.add(k)
                sniper_targets.append((k[0], k[1], hd['g'], hd['target_f'], hd['sample_ns']))

    eng = None
    if args.use_gpu:
        from family_gpu import FamilyGPUEngine
        eng = FamilyGPUEngine()

    print(f'\n=== SNIPER BRICK SYNTHESIS ({len(sniper_targets)} target bricks, workers={args.workers}, gpu={args.use_gpu}) ===', flush=True)
    unlocked_ns = set()
    for w, h, g, tgt_f, uns in sniper_targets:
        nb, old_f, new_f = synthesize_sniper_brick(cat, w, h, g, tgt_f, workers=args.workers, use_gpu=args.use_gpu, eng=eng)
        if nb is not None or new_f < tgt_f + 0.012:
            unlocked_ns.update(uns)

    # Always also include the core top-10 lagging groups to assemble with extended + newly synthesized bricks!
    core_attack = sorted(unlocked_ns | {804, 499, 303, 341, 602, 636, 859, 981, 853, 913, 582, 449, 973, 912})
    assemble_and_attack_groups(core_attack, cat, gs, Ls, ref, workers=args.workers, use_gpu=args.use_gpu, eng=eng)

    print(f'\nSNIPER CAMPAIGN DONE in {time.monotonic()-t0:.1f}s | Best={load_best_csv().name}', flush=True)


if __name__ == '__main__':
    main()
