"""Gen 47 Parametric & Transplanted World-Record Archetype Seeders.

Implements the 4 super-record crystal archetypes discovered by Global 1..1000 Mining
and Literature Synthesis:
  A. Monocrystalline 26.6 deg (arctan 1/2) Zero-Seam L-Bend (n=234 -18.3mm, 127 -10.1mm, 132 -9.6mm)
  B. Diagonal 26.5 deg Ribbon & Detuned 43.6 deg Wide Slab (n=491 -8.3mm, 261 -7.8mm, 332 -6.3mm)
  C. Exact C4-Symmetric Tilted Swiss-Cross (n=157 -6.7mm <13, 273 -5.8mm, 240 -5.1mm, 209 -4.9mm)
  D. Smoothly Arched Full-Height Tilted Slab (m^2+1 / Göbel 0.53553 breaker: 18.4-23.2 deg)
  E. Direct Neighbor/Sister Crystal Transplant (DEL1/INS1/XDK-shift from our 39 super-records)
"""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree

from family_bricks import half_extent, sat_max_overlap


def _trim_or_pad_to_n(
    orth: np.ndarray,
    til: np.ndarray,
    n: int,
    L: float,
    rng: np.random.Generator,
    prioritize_orth: bool = False,
) -> Optional[np.ndarray]:
    """Combine orth + tilted arrays and greedily select exact `n` squares minimizing pairwise overlap."""
    if len(orth) == 0 and len(til) == 0:
        return None
    all_q = np.vstack([a for a in (orth, til) if len(a) > 0])
    # Filter strictly inside box (with tiny 0.12 margin so ALM can pull in)
    h = half_extent(all_q[:, 2])
    H = 0.5 * L + 0.14
    in_b = (np.abs(all_q[:, 0]) + h <= H) & (np.abs(all_q[:, 1]) + h <= H)
    all_q = all_q[in_b]
    if len(all_q) < n:
        return None
    if len(all_q) == n:
        return all_q

    # Fast iterative overlap-penalized pruning down to exact n
    q = all_q.copy()
    is_orth = np.abs(((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0) < 0.04
    while len(q) > n:
        k_drop = min(len(q) - n, max(1, (len(q) - n) // 3))
        tree = cKDTree(q[:, :2])
        pairs = tree.query_pairs(1.415, output_type='ndarray')
        pen = np.zeros(len(q), dtype=np.float64)
        if len(pairs) > 0:
            ii, jj = pairs[:, 0], pairs[:, 1]
            dx = q[ii, 0] - q[jj, 0]
            dy = q[ii, 1] - q[jj, 1]
            ci, si = np.cos(q[ii, 2]), np.sin(q[ii, 2])
            cj, sj = np.cos(q[jj, 2]), np.sin(q[jj, 2])
            ext = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(-si * cj + ci * sj))
            sep = np.maximum(
                np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
                np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
            )
            ov = np.maximum(0.0, ext - sep)
            np.add.at(pen, ii, ov)
            np.add.at(pen, jj, ov)
        # Add wall protrusion penalty
        hh = half_extent(q[:, 2])
        wpen = np.maximum(0.0, np.abs(q[:, 0]) + hh - 0.5 * L) + np.maximum(0.0, np.abs(q[:, 1]) + hh - 0.5 * L)
        score = pen + 1.5 * wpen
        if prioritize_orth:
            score -= 0.005 * is_orth.astype(np.float64)
        score += rng.uniform(0.0, 1e-4, len(q))
        if float(score.max()) < 1e-3:
            # Drop outermost/random tilted squares if already clean
            score += 0.01 * (1.0 - is_orth.astype(np.float64))
        drop_idx = np.argpartition(score, -k_drop)[-k_drop:]
        keep = np.ones(len(q), dtype=bool)
        keep[drop_idx] = False
        q = q[keep]
        is_orth = is_orth[keep]
    return q


def _tilted_lattice_in_box(L: float, theta: float, du: float = 0.0, dv: float = 0.0, pad: float = 0.10) -> np.ndarray:
    """Generate a full rigid tilted square lattice at angle `theta` covering [-L/2, L/2]^2."""
    c, s = math.cos(theta), math.sin(theta)
    R = int(math.ceil(L * 0.78)) + 2
    us = np.arange(-R, R + 1, dtype=np.float64) + du
    vs = np.arange(-R, R + 1, dtype=np.float64) + dv
    UU, VV = np.meshgrid(us, vs)
    xs = UU.ravel() * c - VV.ravel() * s
    ys = UU.ravel() * s + VV.ravel() * c
    h = 0.5 * (abs(c) + abs(s))
    H = 0.5 * L + pad
    m = (np.abs(xs) + h <= H) & (np.abs(ys) + h <= H)
    return np.column_stack([xs[m], ys[m], np.full(int(m.sum()), theta, dtype=np.float64)])


def seed_archetype_a_lbend(n: int, L: float, rng: np.random.Generator, count: int = 40) -> List[np.ndarray]:
    """Archetype A: Monocrystalline ~26.6 deg (arctan 1/2) Zero-Seam L-Bend (like n=234, 127, 132)."""
    out = []
    H = 0.5 * L
    m_i = int(math.floor(L))
    for k in range(count):
        th = float(rng.choice([math.atan(0.5), math.radians(24.5), math.radians(26.0), math.radians(27.2), math.atan(1 / 3), math.atan(2 / 5)]))
        if rng.random() < 0.5:
            th = -th
        # Solid TR orth block of size (rx x ry) anchored flush to (+H, +H)
        rx = int(rng.integers(max(2, int(0.32 * m_i)), max(3, int(0.76 * m_i))))
        ry = int(rng.integers(max(2, int(0.32 * m_i)), max(3, int(0.76 * m_i))))
        xs_tr = H - 0.5 - np.arange(rx, dtype=np.float64)
        ys_tr = H - 0.5 - np.arange(ry, dtype=np.float64)
        gx, gy = np.meshgrid(xs_tr, ys_tr)
        orth_pts = [np.column_stack([gx.ravel(), gy.ravel(), np.zeros(rx * ry)])]

        # Optional small opposite BL orth corner block (like n=234 has Q3 small orth block!)
        if rng.random() < 0.70:
            bx = int(rng.integers(1, max(2, m_i - rx)))
            by = int(rng.integers(1, max(2, m_i - ry)))
            if bx * by <= int(0.22 * n):
                xb = -H + 0.5 + np.arange(bx, dtype=np.float64)
                yb = -H + 0.5 + np.arange(by, dtype=np.float64)
                gbx, gby = np.meshgrid(xb, yb)
                orth_pts.append(np.column_stack([gbx.ravel(), gby.ravel(), np.zeros(bx * by)]))

        # Optional 1-square outer orth rim on some walls
        if rng.random() < 0.35:
            xs_r = -H + 0.5 + np.arange(m_i, dtype=np.float64)
            orth_pts.append(np.column_stack([xs_r, np.full(m_i, -H + 0.5), np.zeros(m_i)]))
        orth = np.vstack(orth_pts)
        # Deduplicate orth
        if len(orth) > 1:
            _, uq = np.unique(np.round(orth[:, :2] * 100), axis=0, return_index=True)
            orth = orth[uq]

        du = float(rng.uniform(0.0, 1.0))
        dv = float(rng.uniform(0.0, 1.0))
        til = _tilted_lattice_in_box(L, th, du, dv, pad=0.08)
        # Keep only tilted squares not deeply overlapping TR orth interior
        x_tr_min = H - rx + 0.25
        y_tr_min = H - ry + 0.25
        keep_t = ~((til[:, 0] > x_tr_min) & (til[:, 1] > y_tr_min))
        til = til[keep_t]

        q = _trim_or_pad_to_n(orth, til, n, L, rng, prioritize_orth=True)
        if q is not None:
            out.append(q)
    return out


def seed_archetype_b_diag_ribbon(n: int, L: float, rng: np.random.Generator, count: int = 40) -> List[np.ndarray]:
    """Archetype B: Diagonal 26.5 deg Ribbon / Detuned 43.6 deg Wide Slab between 2 Orth Triangles (n=491, 261, 367, 332)."""
    out = []
    H = 0.5 * L
    m_i = int(math.floor(L))
    for k in range(count):
        th = float(rng.choice([math.atan(0.5), math.radians(26.2), math.radians(26.8), math.radians(43.6), math.radians(42.5), math.atan(2 / 5)]))
        if rng.random() < 0.5:
            th = -th
        # Corridor width along x + y = offset (normal (1,1)/sqrt(2))
        w_cor = float(rng.uniform(3.2, min(8.5, 0.52 * L)))
        off = float(rng.uniform(-0.18 * L, 0.18 * L))
        inv_s2 = 1.0 / math.sqrt(2.0)

        # Two opposite orth triangular seas anchored to (-H,-H) and (+H,+H)
        i_grid = np.arange(m_i, dtype=np.float64)
        g1x, g1y = np.meshgrid(-H + 0.5 + i_grid, -H + 0.5 + i_grid)
        g2x, g2y = np.meshgrid(H - 0.5 - i_grid, H - 0.5 - i_grid)
        p1 = np.column_stack([g1x.ravel(), g1y.ravel()])
        p2 = np.column_stack([g2x.ravel(), g2y.ravel()])
        d1 = (p1[:, 0] + p1[:, 1] - off) * inv_s2
        d2 = (p2[:, 0] + p2[:, 1] - off) * inv_s2
        # Keep p1 below corridor (-w_cor/2) and p2 above corridor (+w_cor/2)
        p1 = p1[d1 < -0.5 * w_cor + 0.35]
        p2 = p2[d2 > 0.5 * w_cor - 0.35]
        orth_parts = []
        if len(p1):
            orth_parts.append(np.column_stack([p1, np.zeros(len(p1))]))
        if len(p2):
            orth_parts.append(np.column_stack([p2, np.zeros(len(p2))]))
        # Optional 1-square protective outer rim (like n=491 walls=0!)
        if rng.random() < 0.60:
            rim = []
            for t in range(m_i):
                rim.append((-H + 0.5 + t, -H + 0.5, 0.0))
                rim.append((H - 0.5 - t, H - 0.5, 0.0))
                rim.append((-H + 0.5, -H + 0.5 + t, 0.0))
                rim.append((H - 0.5, H - 0.5 - t, 0.0))
            orth_parts.append(np.asarray(rim, dtype=np.float64))
        orth = np.vstack(orth_parts) if orth_parts else np.zeros((0, 3))
        if len(orth) > 1:
            _, uq = np.unique(np.round(orth[:, :2] * 50), axis=0, return_index=True)
            orth = orth[uq]

        til = _tilted_lattice_in_box(L, th, float(rng.uniform(0, 1)), float(rng.uniform(0, 1)), pad=0.06)
        dt = (til[:, 0] + til[:, 1] - off) * inv_s2
        til = til[np.abs(dt) <= 0.5 * w_cor + 0.55]

        q = _trim_or_pad_to_n(orth, til, n, L, rng, prioritize_orth=False)
        if q is not None:
            out.append(q)
    return out


def seed_archetype_c_c4_swisscross(n: int, L: float, rng: np.random.Generator, count: int = 44) -> List[np.ndarray]:
    """Archetype C: Exact C4-Symmetric Tilted Swiss-Cross (like n=157, 209, 240, 273, 308)!

    Generates 4 congruent corner orthogonal blocks + optional 1-sq outer rim + C4-symmetric
    central tilted lattice at theta in [14, 28] deg! Handles ANY n (exact C4 for n mod 4 in {0,1},
    and minimal 1-2 drop from next C4 multiple for n mod 4 in {2,3}).
    """
    out = []
    H = 0.5 * L
    m_box = int(math.floor(L))
    n_c4 = n if (n % 4 in (0, 1)) else (n + (4 - (n % 4)))
    has_center = (n_c4 % 4 == 1)
    q_target = (n_c4 - (1 if has_center else 0)) // 4

    for k in range(count):
        th = float(rng.choice([
            math.radians(16.5), math.radians(17.8), math.radians(19.5),
            math.radians(21.5), math.radians(23.4), math.radians(24.7),
            math.atan(0.5), math.atan(1 / 3),
        ]))
        if rng.random() < 0.5:
            th = -th
        c, s = math.cos(th), math.sin(th)

        # Build ONE quadrant (Q1: x >= 0, y >= 0), then C4-replicate!
        # Corner orth block of size (cx x cy) anchored at (+H, +H)
        max_c = max(2, int(0.45 * m_box))
        cx = int(rng.integers(max(1, int(0.18 * m_box)), max_c + 1))
        cy = int(rng.integers(max(1, int(0.18 * m_box)), max_c + 1))
        xs_o = H - 0.5 - np.arange(cx, dtype=np.float64)
        ys_o = H - 0.5 - np.arange(cy, dtype=np.float64)
        gox, goy = np.meshgrid(xs_o, ys_o)
        orth_q1 = np.column_stack([gox.ravel(), goy.ravel(), np.zeros(cx * cy)])

        # Optional L-rim along top/right edges (like n=157/273/308 outer rim!)
        if rng.random() < 0.65:
            rim_len = int(rng.integers(cx, max(cx + 1, int(0.5 * m_box) + 2)))
            rx_arr = H - 0.5 - np.arange(rim_len, dtype=np.float64)
            ry_arr = H - 0.5 - np.arange(rim_len, dtype=np.float64)
            rim_pts = np.vstack([
                np.column_stack([rx_arr, np.full(rim_len, H - 0.5), np.zeros(rim_len)]),
                np.column_stack([np.full(rim_len, H - 0.5), ry_arr, np.zeros(rim_len)]),
            ])
            orth_q1 = np.vstack([orth_q1, rim_pts])
        # Keep strictly in Q1 fundamental domain: x > 0 and y >= 0 (no overlap with C4 copies!)
        orth_q1 = orth_q1[(orth_q1[:, 0] > 0.52) & (orth_q1[:, 1] >= 0.52)]
        if len(orth_q1) > 1:
            _, uq = np.unique(np.round(orth_q1[:, :2] * 100), axis=0, return_index=True)
            orth_q1 = orth_q1[uq]

        # Central C4-symmetric tilted lattice:
        # If has_center (mod4=1): lattice centered at (0,0) -> (u,v) in Z^2
        # If not has_center (mod4=0): lattice shifted by (0.5, 0.5) -> C4 invariant with 0 center square!
        off_uv = 0.0 if has_center else 0.5
        R = int(math.ceil(L * 0.60)) + 1
        til_q1 = []
        ht = 0.5 * (abs(c) + abs(s))
        for iu in range(-R, R + 1):
            for iv in range(-R, R + 1):
                u = iu + off_uv
                v = iv + off_uv
                if has_center and iu == 0 and iv == 0:
                    continue
                # Pick exact 1 representative per C4 orbit: (u > 0 and v >= 0)
                if not (u > 0.0 and v >= 0.0):
                    continue
                x = u * c - v * s
                y = u * s + v * c
                if abs(x) + ht <= H + 0.08 and abs(y) + ht <= H + 0.08:
                    til_q1.append((x, y, th))
        til_q1_arr = np.asarray(til_q1, dtype=np.float64) if til_q1 else np.zeros((0, 3))

        # Replicate a candidate subset in Q1 -> full C4 to evaluate overlap cleanly!
        # First score each tilted candidate against orth_q1 (and its 90-deg C4 images)
        def _c4_expand(q1: np.ndarray) -> np.ndarray:
            if len(q1) == 0:
                return np.zeros((0, 3))
            r1 = np.column_stack([-q1[:, 1], q1[:, 0], q1[:, 2]])
            r2 = np.column_stack([-q1[:, 0], -q1[:, 1], q1[:, 2]])
            r3 = np.column_stack([q1[:, 1], -q1[:, 0], q1[:, 2]])
            return np.vstack([q1, r1, r2, r3])

        # Prune Q1 orth + tilted jointly to exact q_target orbitals!
        cand_q1 = np.vstack([a for a in (orth_q1, til_q1_arr) if len(a) > 0])
        if len(cand_q1) < q_target:
            continue

        # Fast C4-consistent greedy pruning down to exact q_target orbits
        keep_mask = np.ones(len(cand_q1), dtype=bool)
        is_o = np.abs(cand_q1[:, 2]) < 0.02
        while int(keep_mask.sum()) > q_target:
            idx_cur = np.flatnonzero(keep_mask)
            q1_cur = cand_q1[idx_cur]
            full = _c4_expand(q1_cur)
            if has_center:
                full = np.vstack([full, [[0.0, 0.0, th]]])
            M = len(idx_cur)
            # Compute overlap score of each Q1 representative against ALL squares in full!
            tree = cKDTree(full[:, :2])
            pen = np.zeros(M, dtype=np.float64)
            pairs = tree.query_pairs(1.415, output_type='ndarray')
            if len(pairs) > 0:
                ii, jj = pairs[:, 0], pairs[:, 1]
                dx = full[ii, 0] - full[jj, 0]
                dy = full[ii, 1] - full[jj, 1]
                ci, si = np.cos(full[ii, 2]), np.sin(full[ii, 2])
                cj, sj = np.cos(full[jj, 2]), np.sin(full[jj, 2])
                ext = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(-si * cj + ci * sj))
                sep = np.maximum(
                    np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
                    np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
                )
                ov = np.maximum(0.0, ext - sep)
                m_i = ii < M
                m_j = jj < M
                if m_i.any():
                    np.add.at(pen, ii[m_i], ov[m_i])
                if m_j.any():
                    np.add.at(pen, jj[m_j], ov[m_j])
            hh = half_extent(q1_cur[:, 2])
            wpen = np.maximum(0.0, np.abs(q1_cur[:, 0]) + hh - H) + np.maximum(0.0, np.abs(q1_cur[:, 1]) + hh - H)
            sc = pen + 1.5 * wpen + rng.uniform(0, 1e-4, M)
            if float(sc.max()) < 1e-3:
                sc += 0.01 * (~is_o[idx_cur]).astype(np.float64) * np.hypot(q1_cur[:, 0], q1_cur[:, 1])
            k_drop = min(M - q_target, max(1, (M - q_target) // 3))
            bad = np.argpartition(sc, -k_drop)[-k_drop:]
            keep_mask[idx_cur[bad]] = False

        q1_fin = cand_q1[keep_mask]
        full_fin = _c4_expand(q1_fin)
        if has_center:
            full_fin = np.vstack([full_fin, [[0.0, 0.0, th]]])
        # If n mod 4 in {2, 3}, drop 1-2 highest-overlap squares
        if len(full_fin) > n:
            full_fin = _trim_or_pad_to_n(np.zeros((0, 3)), full_fin, n, L, rng)
        if full_fin is not None and len(full_fin) == n:
            out.append(full_fin)
    return out


def seed_archetype_d_arched_slab(n: int, L: float, rng: np.random.Generator, count: int = 32) -> List[np.ndarray]:
    """Archetype D: Full-Height Gently Arched Tilted Slab (18.4-23.2 deg) + Interlocked Orth Flanks (m^2+1 / Göbel breaker)."""
    out = []
    H = 0.5 * L
    m_i = int(math.floor(L))
    for k in range(count):
        th0 = float(rng.choice([math.atan(2 / 5), math.atan(3 / 8), math.atan(1 / 3), math.radians(21.0), math.radians(22.5), math.atan(1 / 2)]))
        if rng.random() < 0.5:
            th0 = -th0
        arch_amp = float(rng.uniform(-0.04, 0.04))  # +-2.3 deg smooth end-cap arch!
        # Left orth cols (c_L) and right orth cols (c_R)
        w_slab = float(rng.uniform(max(4.0, 0.35 * L), min(16.0, 0.72 * L)))
        c_L = int(rng.integers(1, max(2, int(L - w_slab))))
        c_R = max(1, m_i - c_L - int(round(w_slab)) + 1)

        # Build left & right orth flanks
        ys_o = -H + 0.5 + np.arange(m_i, dtype=np.float64)
        orth_parts = []
        if c_L > 0:
            xs_l = -H + 0.5 + np.arange(c_L, dtype=np.float64)
            glx, gly = np.meshgrid(xs_l, ys_o)
            orth_parts.append(np.column_stack([glx.ravel(), gly.ravel(), np.zeros(len(xs_l) * len(ys_o))]))
        if c_R > 0:
            xs_r = H - 0.5 - np.arange(c_R, dtype=np.float64)
            grx, gry = np.meshgrid(xs_r, ys_o)
            orth_parts.append(np.column_stack([grx.ravel(), gry.ravel(), np.zeros(len(xs_r) * len(ys_o))]))
        orth = np.vstack(orth_parts) if orth_parts else np.zeros((0, 3))

        # Fill slab x in [-H + c_L - 0.3, H - c_R + 0.3] with gently arched tilted lattice
        til = _tilted_lattice_in_box(L, th0, float(rng.uniform(0, 1)), float(rng.uniform(0, 1)), pad=0.06)
        x_lo = -H + c_L - 0.35
        x_hi = H - c_R + 0.35
        til = til[(til[:, 0] >= x_lo) & (til[:, 0] <= x_hi)]
        if len(til) > 0 and abs(arch_amp) > 1e-4:
            # Gentle quadratic end-cap tilt arch
            yn = til[:, 1] / max(1.0, H)
            til[:, 2] += arch_amp * (yn * yn - 0.33)
        q = _trim_or_pad_to_n(orth, til, n, L, rng, prioritize_orth=False)
        if q is not None:
            out.append(q)
    return out


def seed_transplants_and_neighbors(
    n: int,
    L_tgt: float,
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    rng: np.random.Generator,
    count: int = 36,
) -> List[np.ndarray]:
    """Direct DEL1/DEL2/INS1/INS2 from neighbors n+-1..3 AND scaled transplants from top archetype champions!"""
    out = []
    # 1) Immediate neighbors n+1, n+2 (drop worst/random) and n-1 (void insert)
    for dn in (1, 2, 3):
        if (n + dn) in gs:
            qn = gs[n + dn].copy()
            h = half_extent(qn[:, 2])
            qn[:, 0] -= 0.5 * (float((qn[:, 0] - h).min()) + float((qn[:, 0] + h).max()))
            qn[:, 1] -= 0.5 * (float((qn[:, 1] - h).min()) + float((qn[:, 1] + h).max()))
            for _ in range(4):
                idx = rng.choice(len(qn), size=n, replace=False)
                out.append(qn[idx])
    for dn in (-1, -2):
        if (n + dn) in gs:
            qn = gs[n + dn].copy()
            h = half_extent(qn[:, 2])
            qn[:, 0] -= 0.5 * (float((qn[:, 0] - h).min()) + float((qn[:, 0] + h).max()))
            qn[:, 1] -= 0.5 * (float((qn[:, 1] - h).min()) + float((qn[:, 1] + h).max()))
            for _ in range(3):
                # Orientation-aware void insertion: sample 256 random (x, y, theta) points and pick lowest overlap!
                extra = []
                cur = qn.copy()
                for _ins in range(-dn):
                    pts = rng.uniform(-0.46 * L_tgt, 0.46 * L_tgt, (180, 2))
                    angs = rng.choice([0.0, math.atan(0.5), -math.atan(0.5), math.atan(2 / 5), -math.atan(2 / 5)], size=180)
                    tree = cKDTree(cur[:, :2])
                    dists, _ = tree.query(pts, k=1)
                    best_i = int(np.argmax(dists))
                    cur = np.vstack([cur, [[pts[best_i, 0], pts[best_i, 1], angs[best_i]]]])
                out.append(cur)

    # 2) Direct super-record donor crops/grows (champions: 234, 127, 132, 491, 261, 367, 157, 209, 240, 273, 308, 332, 499)
    champions = [90, 127, 132, 157, 209, 234, 240, 261, 273, 308, 332, 367, 491, 499]
    for nd in champions:
        if nd not in gs or nd == n:
            continue
        Ld = float(Ls[nd])
        if abs(Ld - L_tgt) > 4.5:
            continue
        qd = gs[nd].copy()
        h = half_extent(qd[:, 2])
        qd[:, 0] -= 0.5 * (float((qd[:, 0] - h).min()) + float((qd[:, 0] + h).max()))
        qd[:, 1] -= 0.5 * (float((qd[:, 1] - h).min()) + float((qd[:, 1] + h).max()))
        scale = L_tgt / Ld
        if nd > n:
            # Shrink & trim to exact n
            q_s = qd.copy()
            q_s[:, :2] *= min(1.0, scale)
            q_fin = _trim_or_pad_to_n(np.zeros((0, 3)), q_s, n, L_tgt, rng)
            if q_fin is not None:
                out.append(q_fin)
        else:
            # Grow by adding (n - nd) squares in largest voids / expanded frame!
            q_s = qd.copy()
            q_s[:, :2] *= max(1.0, scale)
            cur = q_s
            need = n - nd
            if need <= 45:
                for _ in range(need):
                    pts = rng.uniform(-0.47 * L_tgt, 0.47 * L_tgt, (128, 2))
                    tree = cKDTree(cur[:, :2])
                    dists, nn = tree.query(pts, k=1)
                    bi = int(np.argmax(dists))
                    cur = np.vstack([cur, [[pts[bi, 0], pts[bi, 1], float(cur[nn[bi], 2])]]])
                out.append(cur)
        if len(out) >= count:
            break
    return out[:count]
