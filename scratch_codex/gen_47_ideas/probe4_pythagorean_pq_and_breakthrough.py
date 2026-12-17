"""Probe 4: Exact Pythagorean Oblique-Shear Commensurate Lattice P(p, q)
  a1 = ((q^2-p^2)/(q^2+p^2), -2pq/(q^2+p^2)),  a2 = (p/q, 1)   [exact a2.n = 1, q*a2 = (p,q)!]
+ Exact 1D Sliding-Lane AA Flanks + Full 4-Pocket Oblique Dual-L + Concentric Curved-Chain + Memetic Splice!

Single-threaded CPU (<12s), zero GPU, scratch-only.
"""
from __future__ import annotations
import math, os, sys, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(ROOT / '.public-merge-inputs'), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
import pandas as pd

from family_bricks import sat_max_overlap, rect_bbox
from periodic_grow import _konig_mis_merge
from probe2_sheared_dualslide import pack_aa_sliding_rows, make_rect_aa
from probe3_oblique_shear_breakthrough import make_oblique_vertical_channel, solve_theta_for_width
from probe1_milp_csl_breakers import solve_budgeted_clique_milp


def make_pq_oblique_slab(
    L: float, p: int, q: int, k_bar: int, x0: float, y0: float,
    d_ang_deg: float = 0.0, d_sig: float = 0.0, wall_tol: float = 0.004
) -> np.ndarray:
    """Exact Pythagorean Oblique-Shear Commensurate Slab P(p, q)!
    At d_ang_deg=0, d_sig=0:
      theta = -2*atan(p/q), sigma = -p/q
      a1 = (cos(th), sin(th)), a2 = (p/q, 1.0) -> EXACT (p, q) period & 1:1 AA row lock!
    """
    th = -2.0 * math.atan2(p, q) + math.radians(d_ang_deg)
    ct, st = math.cos(th), math.sin(th)
    sig = -(p / q) + d_sig
    a1x, a1y = ct, st
    a2x, a2y = -st + sig * ct, ct + sig * st  # a2 . n == 1.000000 ALWAYS!
    rad = 0.5 * (abs(ct) + abs(st))
    lo, hi = rad - wall_tol, L - rad + wall_tol

    # Find j range covering [0, L]
    j_min = int(math.floor((lo - y0 - k_bar * min(0.0, a1y)) / a2y)) - 2
    j_max = int(math.ceil((hi - y0 - k_bar * max(0.0, a1y)) / a2y)) + 2
    ii = np.arange(0, k_bar, dtype=np.float64)
    jj = np.arange(j_min, j_max + 1, dtype=np.float64)
    II, JJ = np.meshgrid(ii, jj, indexing='ij')
    X = x0 + II * a1x + JJ * a2x
    Y = y0 + II * a1y + JJ * a2y
    ok = (X >= lo) & (X <= hi) & (Y >= lo) & (Y <= hi)
    if not np.any(ok):
        return np.zeros((0, 3), dtype=np.float64)
    return np.column_stack([X[ok], Y[ok], np.full(ok.sum(), th)])


def test_pq_sliding_m2p1(n_tgt: int, L: float, tol: float = 0.010):
    """Test P(p, q) Oblique-Shear Slab + Exact 1D Sliding AA Rows on m^2+1 & Gobel-wall groups!"""
    m = int(math.floor(L))
    best = (0, 1.0, 0, '')
    pq_list = [(1, 5), (1, 6), (1, 7), (2, 9), (2, 11)]
    ys_b = 0.5 + np.arange(m, dtype=np.float64)
    ys_split = np.concatenate([0.5 + np.arange(m // 2), L - 0.5 - np.arange(m - m // 2)])

    for p, q in pq_list:
        th0 = -2.0 * math.atan2(p, q)
        ct0, st0 = math.cos(th0), math.sin(th0)
        # Pick k_bar so horizontal span k_bar*ct0 + |st0| is near (int + 0.45..0.52)
        k_cands = []
        for kb in range(8, min(23, m - 2)):
            span = kb * ct0 + abs(st0)
            frac = span - math.floor(span)
            if 0.36 <= frac <= 0.58:
                k_cands.append(kb)
        for kb in k_cands[:3]:
            span = kb * ct0 + abs(st0)
            # Center slab near middle of box, aligning x0 so bottom-left starts near integer flank
            x_center = 0.5 * (L - span) - 0.5 * L * (p / q) + 0.5 * (abs(ct0) + abs(st0))
            for dx0 in (0.0, 0.35, 0.70):
                for d_ang in (-0.8, 0.0, +0.8):
                    B = make_pq_oblique_slab(L, p, q, kb, x_center + dx0, 0.5, d_ang_deg=d_ang, wall_tol=tol)
                    if len(B) < 60:
                        continue
                    # 1) Exact 1D sliding AA rows around B!
                    for yname, ys in (('bot', ys_b), ('spl', ys_split)):
                        A = pack_aa_sliding_rows(L, B, ys, tol=tol, mode='left')
                        cnt = len(B) + len(A)
                        if cnt > best[0]:
                            q_all = np.vstack([B, A])
                            best = (cnt, sat_max_overlap(q_all), len(B),
                                    f'PQ({p},{q})_k{kb}_da{d_ang:+.1f}_dx{dx0:.2f}_{yname}')
    return best


def test_oblique_dual_L_4pocket(n_tgt: int, L: float, tol: float = 0.018):
    """Exact Oblique-Shear Dual-L WITH ALL 4 AA POCKETS (TR + BL + TL + BR) via Clique-MILP / Konig!
    Fixes the missing BL/TL/BR AA pockets from Probe 3B-1 (which hit 997/999 with TR alone!).
    """
    m = int(math.floor(L))
    m_ceil = int(math.ceil(L))
    best = (0, 1.0, 0, '')

    for k_bar in range(5, min(11, m // 2 + 1)):
        for w_int in (k_bar, k_bar - 1):
            nx_tr = m_ceil - w_int
            W1 = L - nx_tr
            if nx_tr < 3 or W1 < 3.0 or W1 > L - 3.0:
                continue
            for dW in (-0.012, 0.0, +0.012):
                for th in solve_theta_for_width(k_bar, W1 + dW):
                    deg = math.degrees(th)
                    if deg < 11.0 or deg > 28.0:
                        continue
                    sec = 1.0 / math.cos(th)
                    # Build TR AA grid (nx_tr + 2 cols/rows anchored at TR so it pokes into tapered ends!)
                    # PLUS BL pocket anchored at (0, 0) up to (m - nx_tr - 2) -> ZERO overlap with TR!
                    # Actually: m = floor(L). If we split at kx = m - (nx_tr + 2) -> NO dead gap,
                    # Wait: if L = 31.997, m = 31, nx_tr = 25, then TR cols = 27 -> kx_bl = 4!
                    # Wait: in n=999, BL had x=[0.5..8.5], TR had x=[5.49..31.49] — they overlapped in x ONLY
                    # because BL was at y<4 while TR was at y>4!
                    # SO BUILD DISJOINT 4-REGION AA:
                    #   TR: x in [L-(nx_tr+2)..L], y in [L-(nx_tr+2)..L]  (main core + tapered inner wings!)
                    #   BL: x in [0..w_int+1], y in [0..w_int+1] excluding TR! (BL corner!)
                    #   TL: x in [0..w_int-2], y in [L-4..L] (TL corner!)
                    #   BR: x in [L-4..L], y in [0..w_int-2] (BR corner!)
                    n_tr = min(m, nx_tr + 2)
                    A_tr = make_rect_aa(L - n_tr, L - n_tr, n_tr, n_tr)
                    # Non-overlapping BL, TL, BR squares strictly outside A_tr bbox!
                    tr_lo = L - n_tr  # e.g. 31.997 - 27 = 4.997
                    k_out = int(math.floor(tr_lo + 1e-6))  # e.g. 4 cols strictly < tr_lo!
                    parts = [A_tr]
                    if k_out > 0:
                        parts.append(make_rect_aa(0.0, 0.0, k_out, k_out))
                        parts.append(make_rect_aa(0.0, L - n_tr, k_out, n_tr))
                        parts.append(make_rect_aa(L - n_tr, 0.0, n_tr, k_out))
                        # Also allow BL to extend along bottom/left INSIDE [k_out, w_int] where TR is NOT!
                        # Wait: A_tr already covers [tr_lo, L] x [tr_lo, L], and BR covers [tr_lo, L] x [0, k_out],
                        # TL covers [0, k_out] x [tr_lo, L]! So ALL 4 regions cover [0, L]^2 with ZERO overlap!!
                    A_all = np.vstack(parts)

                    for yf1 in (0.0, 0.25, 0.5, 0.75):
                        B1 = make_oblique_vertical_channel(L, 0.0, k_bar, th, yf1 * sec, wall_tol=tol, sign=+1)
                        if len(B1) == 0:
                            continue
                        for dyf in (0.0, 0.25, 0.5):
                            if dyf == 0.0:
                                B2 = np.column_stack([B1[:, 1], B1[:, 0], -B1[:, 2]])
                            else:
                                B2v = make_oblique_vertical_channel(L, 0.0, k_bar, th, ((yf1 + dyf) % 1.0) * sec, wall_tol=tol, sign=+1)
                                B2 = np.column_stack([B2v[:, 1], B2v[:, 0], -B2v[:, 2]])
                            B_zip = _konig_mis_merge(B1, B2, tol=tol)
                            q = _konig_mis_merge(A_all, B_zip, tol=tol)
                            nt = int(np.sum(np.abs(q[:, 2]) > 0.05))
                            if len(q) > best[0] or (len(q) == best[0] and sat_max_overlap(q) < best[1]):
                                best = (len(q), sat_max_overlap(q), nt,
                                        f'OBL4P_k{k_bar}_W{W1:.3f}_a{deg:.2f}_y{yf1:.2f}/{dyf:.2f}')
    return best


def make_concentric_curved_ribbon(
    L: float, cx: float, cy: float, r0: float, w_rings: int,
    phi_start: float, phi_end: float, wall_tol: float = 0.005
) -> np.ndarray:
    """EXACT Zero-Overlap Concentric Curved-Chain Ribbon (Algorithm 1)!
    w_rings concentric rings of unit squares around center of curvature (cx, cy).
    Radial recursion: r_{k+1} = sqrt((sqrt(r_k^2 - 1/4) + 1)^2 + 1/4) -> 100% ZERO radial overlap!
    Angular step per ring: dphi_k = 2*asin(1 / (2*r_k)) -> 100% ZERO tangential overlap!
    Wedge waste = 0.5 * w_rings * |phi_end - phi_start| (w_rings times smaller than rigid hinge!).
    """
    pts = []
    r = float(r0)
    for _ in range(w_rings):
        h = math.sqrt(max(0.01, r * r - 0.25))
        r_mid = h + 0.5
        dphi = 2.0 * math.asin(min(0.999, 0.5 / r))
        n_sq = int(math.floor((phi_end - phi_start) / dphi))
        for j in range(max(0, n_sq)):
            phi = phi_start + (j + 0.5) * dphi
            x = cx + r_mid * math.cos(phi)
            y = cy + r_mid * math.sin(phi)
            # Square rotated so inner edge is tangent to circle -> angle = phi
            rad = 0.5 * (abs(math.cos(phi)) + abs(math.sin(phi)))
            if rad - wall_tol <= x <= L - rad + wall_tol and rad - wall_tol <= y <= L - rad + wall_tol:
                pts.append((x, y, phi))
        r = math.sqrt((h + 1.0) ** 2 + 0.25)
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def test_cross_n_memetic_splice(df):
    """Quick proof-of-concept for Algorithm 4 (Cross-n Memetic Patch-Splicing + Seam-Bridge)!
    Splice halves of DIFFERENT elite n's (from our book!) across vertical/horizontal/diagonal cuts
    using exact Konig MIS at L_try < L_inc on real lagging targets (303, 449, 585, 602, 636, 853)!
    """
    print('\n=== PROBE 4C: Cross-n Memetic Patch-Splicing (Algorithm 4 PoC) ===')
    # Load normalized packings for selected donor pool
    donors = {}
    for nd in range(150, 1001):
        sub = df[df.n == nd]
        arr = np.column_stack([sub.x.to_numpy(), sub.y.to_numpy(), sub.angle.to_numpy()])
        q, W, H = rect_bbox(arr)
        donors[nd] = (q, max(W, H))

    def d4_views(q, L):
        # 4 key D4 views: id, flipx, flipy, rot180
        v0 = q
        v1 = np.column_stack([L - q[:, 0], q[:, 1], -q[:, 2]])
        v2 = np.column_stack([q[:, 0], L - q[:, 1], -q[:, 2]])
        v3 = np.column_stack([L - q[:, 0], L - q[:, 1], q[:, 2]])
        return [v0, v1, v2, v3]

    targets = [
        (303, 17.895, 17.90179, 17.89592),
        (449, 21.701, 21.70674, 21.70159),
        (585, 24.692, 24.69809, 24.69240),
        (602, 24.964, 24.97090, 24.96430),
        (636, 25.720, 25.72742, 25.72100),
        (853, 29.691, 29.69913, 29.69166),
    ]
    for n_tgt, L_try, L_inc, L_ref in targets:
        tg = time.perf_counter()
        # Pick 12 nearby + cross-shell cousin donors with similar fractional part f = L - floor(L)!
        f_tgt = L_try - math.floor(L_try)
        cands = []
        for nd, (qd, Ld) in donors.items():
            if nd == n_tgt:
                continue
            fd = Ld - math.floor(Ld)
            if abs(fd - f_tgt) < 0.04 and abs(Ld - L_try) <= 4.5:
                # Score donor by low waste per sqrt(n)
                cands.append(((Ld*Ld - nd)/math.sqrt(nd), nd, qd, Ld))
        cands.sort()
        top_d = cands[:10]
        best = (0, 1.0, '')
        # Pairwise cross-n splice: Left half of P1 (anchored at x=0) + Right half of P2 (anchored at x=L_try)!
        # AND Bottom-Left of P1 + Top-Right of P2 (anchored at (L_try-L2, L_try-L2))!
        for i in range(len(top_d)):
            _, n1, q1, L1 = top_d[i]
            # Filter q1 to fit inside [0, L_try]^2 anchored at (0, 0)
            r1 = 0.5 * (np.abs(np.cos(q1[:, 2])) + np.abs(np.sin(q1[:, 2])))
            m1 = (q1[:, 0] + r1 <= L_try + 0.015) & (q1[:, 1] + r1 <= L_try + 0.015)
            p1_bl = q1[m1]
            for j in range(i, len(top_d)):
                _, n2, q2, L2 = top_d[j]
                for vi, q2v in enumerate(d4_views(q2, L2)[:2]):
                    # Shift q2v to anchor at Right-Top (L_try - L2, L_try - L2)
                    q2_s = q2v + np.array([L_try - L2, L_try - L2, 0.0])
                    r2 = 0.5 * (np.abs(np.cos(q2_s[:, 2])) + np.abs(np.sin(q2_s[:, 2])))
                    m2 = (q2_s[:, 0] - r2 >= -0.015) & (q2_s[:, 1] - r2 >= -0.015) & \
                         (q2_s[:, 0] + r2 <= L_try + 0.015) & (q2_s[:, 1] + r2 <= L_try + 0.015)
                    p2_tr = q2_s[m2]
                    if len(p1_bl) == 0 or len(p2_tr) == 0:
                        continue
                    q_sp = _konig_mis_merge(p1_bl, p2_tr, tol=0.018)
                    if len(q_sp) > best[0]:
                        best = (len(q_sp), sat_max_overlap(q_sp), f'SPLICE({n1}+{n2}_v{vi})')
        dt = time.perf_counter() - tg
        hit = ' <<< BEAT REF!!' if best[0] >= n_tgt else ''
        print(f'n={n_tgt:4d} @ L={L_try:.3f} (inc={L_inc:.5f}, ref={L_ref:.5f}) [{dt:.2f}s]: cnt={best[0]:4d} (gap={best[0]-n_tgt:+3d}) ov={best[1]:.5f} [{best[2]}]{hit}')


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(ROOT / 'optimized-22.061876096899527.csv')

    print('=== PROBE 4A: Pythagorean Oblique-Shear P(p, q) + Sliding AA on m^2+1 & Gobel ===')
    for n_tgt, L_try, L_inc, L_ref in [
        (362, 19.532, 19.53553, 19.53553),
        (401, 20.524, 20.53223, 20.52614),
        (530, 23.515, 23.52313, 23.51730),
        (785, 28.504, 28.50913, 28.50595),
        (842, 29.501, 29.50325, 29.50214),
        (901, 30.500, 30.50322, 30.50215),
        (962, 31.498, 31.50322, 31.50215),
    ]:
        tg = time.perf_counter()
        b = test_pq_sliding_m2p1(n_tgt, L_try, tol=0.012)
        dt = time.perf_counter() - tg
        hit = ' <<< BEAT REF!!' if b[0] >= n_tgt and L_try < L_ref else (' << BEAT INC!' if b[0] >= n_tgt and L_try < L_inc else '')
        print(f'n={n_tgt:4d} @ L={L_try:.3f} (inc={L_inc:.5f}, ref={L_ref:.5f}) [{dt:.2f}s]: cnt={b[0]:4d} (gap={b[0]-n_tgt:+3d}, tilt={b[2]:3d}) ov={b[1]:.5f} [{b[3]}]{hit}')

    print('\n=== PROBE 4B: 4-Pocket Oblique-Shear Dual-L on Integer Breakers & Laggers ===')
    for n_tgt, L_try, L_inc, L_ref in [
        (303, 17.894, 17.90179, 17.89592),
        (602, 24.962, 24.97090, 24.96430),
        (605, 24.997, 25.00000, 24.99913),
        (937, 30.993, 30.99486, 30.99422),
        (999, 31.991, 31.99496, 31.99174),
        (1000, 31.997, 32.00000, 31.99817),
    ]:
        tg = time.perf_counter()
        b = test_oblique_dual_L_4pocket(n_tgt, L_try, tol=0.018)
        dt = time.perf_counter() - tg
        hit = ' <<< BEAT REF!!' if b[0] >= n_tgt and L_try < L_ref else (' << BEAT INC!' if b[0] >= n_tgt and L_try < L_inc else '')
        print(f'n={n_tgt:4d} @ L={L_try:.3f} (inc={L_inc:.5f}, ref={L_ref:.5f}) [{dt:.2f}s]: cnt={b[0]:4d} (gap={b[0]-n_tgt:+3d}, tilt={b[2]:3d}) ov={b[1]:.5f} [{b[3]}]{hit}')

    # Quick zero-overlap verification of Concentric Curved-Chain Ribbon (Algorithm 1)!
    print('\n=== PROBE 4D: Concentric Curved-Chain Ribbon Zero-Overlap Verification ===')
    curv = make_concentric_curved_ribbon(22.66, cx=45.0, cy=-15.0, r0=38.0, w_rings=6,
                                         phi_start=math.radians(110), phi_end=math.radians(160))
    print(f'Concentric Curved Ribbon (w=6 rings, 50-deg sweep): count={len(curv)}, exact sat_max_overlap={sat_max_overlap(curv):.8f}')

    test_cross_n_memetic_splice(df)
    print(f'Total elapsed: {time.perf_counter() - t0:.2f}s')

if __name__ == '__main__':
    main()
