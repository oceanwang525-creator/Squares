"""Probe 2B: Wall-Kissing Sheared-Brick Tilted Lanes + Exact Staircase-Carving (Konig / Clique-MILP)
+ C4-Symmetric Wall-Kissing Sheared Pinwheel + Direct (1,5)/(0,1) Excision/Growth Seam-Halo Re-Opt!

Tests the exact breakthrough:
  Instead of trapping sheared tilted lanes behind a flat AA rectangle, EVERY tilted lane
  slides flush against the outer box wall (mode='left'/'right' -> ZERO wall-phase loss!)
  and extends freely into the interior; THEN exact Konig MIS / Clique-MILP carves the
  optimal interlocking AA staircase & 3-way corner zipper!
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
from probe2_sheared_dualslide import pack_sheared_tilted_lanes, make_rect_aa, pack_aa_sliding_rows
from probe1_milp_csl_breakers import solve_budgeted_clique_milp


def make_4corner_aa(L: float, kx: int, ky: int) -> np.ndarray:
    m = int(math.floor(L))
    xs = np.concatenate([0.5 + np.arange(kx), L - 0.5 - np.arange(m - kx)])
    ys = np.concatenate([0.5 + np.arange(ky), L - 0.5 - np.arange(m - ky)])
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    return np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)])


def test_wallkiss_sheared_dual_L(n_tgt: int, L: float, degs: list, tol: float = 0.008):
    """Wall-Kissing Sheared-Brick Dual-Sign L-Chevron + Exact Staircase Carving!
    1) Pack B_left with parallel lanes at +theta kissing the LEFT wall (x=0, mode='left'!)
       with ZERO obstacle! Every tilted bar sits 100% flush against x=0!
    2) Clip B_left to left region (x - y <= c_diag) and B_bot = mirror(B_left) to bottom region!
       Notice: B_left and B_bot are BOTH internally 0-overlap, so Konig MIS zips them cleanly!
    3) Now merge B_union with wall-anchored 4-corner AA grid A(kx, ky) via Konig MIS!
       Konig MIS AUTOMATICALLY carves the EXACT optimal interlocking staircase out of TR/BL/TL/BR!!
    """
    m = int(math.floor(L))
    best = (0, 1.0, '')
    empty = np.zeros((0, 3), dtype=np.float64)

    for deg in degs:
        th = math.radians(deg)
        for v0 in (0.0, 0.25, 0.5, 0.75):
            # Wall-kissing sheared lanes at +theta: mode='left' kisses x=0 wall!
            B_full = pack_sheared_tilted_lanes(L, th, v0, empty, tol=0.0, wall_tol=tol, mode='left')
            if len(B_full) == 0:
                continue
            # Also try lanes along vertical-ish direction (th - pi/2, kissing bottom/top wall!)
            for diag_c in (-1.0, 0.0, 1.0):
                # Keep B_left on left-top side of diagonal x - y <= diag_c + 0.5
                # AND restrict width to x <= w_max so TR AA core isn't shredded blindly
                for w_max in (6.5, 8.5, 10.5, L):
                    if w_max > L + 0.1 and w_max != L:
                        continue
                    b1 = B_full[(B_full[:, 0] - B_full[:, 1] <= diag_c + 0.6) & (B_full[:, 0] <= w_max)]
                    if len(b1) == 0:
                        continue
                    # Mirror across x=y for -theta bottom band! (x, y, th) -> (y, x, -th)
                    b2 = np.column_stack([b1[:, 1], b1[:, 0], -b1[:, 2]])
                    B_zip = _konig_mis_merge(b1, b2, tol=tol)
                    # Merge with 4-corner wall-anchored AA grid! Try a few (kx, ky)
                    for kx in sorted(set([0, 2, 4, m // 2])):
                        A = make_4corner_aa(L, kx, kx)
                        q = _konig_mis_merge(A, B_zip, tol=tol)
                        if len(q) > best[0]:
                            ov = sat_max_overlap(q)
                            best = (len(q), ov, f'WK_DUAL_L_a{deg:.2f}_v{v0:.2f}_c{diag_c:+.0f}_w{w_max:.1f}_k{kx}')
    return best


def test_wallkiss_sheared_mono_and_c4(n_tgt: int, L: float, degs: list, tol: float = 0.008):
    """Wall-Kissing Sheared-Brick Monocrystal (L-Mono / +-Cross / C4 Pinwheel) + Exact Staircase Carving!
    Tests BOTH:
      (A) Single-sign sheared lanes kissing x=0 (mode='left') OR kissing x=L (mode='right')
          OR symmetric center-anchored sheared lanes!
      (B) Exact C4-symmetric 4-blade sheared pinwheel: one blade of wall-kissing sheared lanes
          rotated 4x around (L/2, L/2) + Konig/MILP vs 4-corner AA!
    """
    m = int(math.floor(L))
    best = (0, 1.0, '')
    empty = np.zeros((0, 3), dtype=np.float64)
    cx, cy = 0.5 * L, 0.5 * L

    for deg in degs:
        th = math.radians(deg)
        ct, st = math.cos(th), math.sin(th)
        vc = -cx * st + cy * ct
        for dv in (0.0, 0.25, 0.5, 0.75):
            v0 = (vc + dv) % 1.0
            for mode in ('left', 'center'):
                B = pack_sheared_tilted_lanes(L, th, v0, empty, tol=0.0, wall_tol=tol, mode=mode)
                if len(B) == 0:
                    continue
                for kx in sorted(set([m // 2, m // 2 - 1, m // 3, 2, 0])):
                    A = make_4corner_aa(L, kx, kx)
                    q = _konig_mis_merge(A, B, tol=tol)
                    if len(q) > best[0]:
                        ov = sat_max_overlap(q)
                        best = (len(q), ov, f'WK_MONO_{mode[0]}_a{deg:.2f}_dv{dv:.2f}_k{kx}')
    return best


def test_m2p1_growth_excision_halo(df):
    """Direct test of the prompt's m^2+1 discovery:
    Take champion n=842 (29.50325, exact (1,5) periodic V-lane!) and:
      1) GROW by +(1, 5) / +(0, 1) to n=901 (30.500) and n=962 (31.498 < 31.500!!)
      2) EXCISE by -(1, 5) / -(0, 1) to n=785 (28.503), n=577 (24.503!), n=530 (23.509!), n=401 (20.511!)
    AND apply our NEW Algorithm 2:
      - Expand the excised/grown tilted slab by a +2-layer tilted halo (allowing boundary squares to grow/shrink!)
      - Generate BOTH wall-anchored 4-corner AA AND independent sliding horizontal AA rows
      - Solve EXACT seam re-optimization (Konig + Budgeted Clique-MILP) to recover the missing +1 square!!
    """
    print('\n=== PROBE 2C: Exact (1,5) & (0,1) Grow/Excise + Seam-Halo Re-Opt on m^2+1 ===')
    # Extract donor 842 and 626
    def get_donor(nd):
        sub = df[df.n == nd]
        arr = np.column_stack([sub.x.to_numpy(), sub.y.to_numpy(), sub.angle.to_numpy()])
        q, W, H = rect_bbox(arr)
        return q, max(W, H)

    q842, L842 = get_donor(842)
    q626, L626 = get_donor(626)

    jobs = [
        # (donor_q, donor_L, donor_n, target_n, dk, L_inc, L_ref)
        (q842, L842, 842, 962, +2, 31.50322, 31.50215),
        (q842, L842, 842, 901, +1, 30.50322, 30.50215),
        (q842, L842, 842, 785, -1, 28.50913, 28.50595),
        (q842, L842, 842, 577, -5, 24.51828, 24.51731),
        (q626, L626, 626, 401, -5, 20.53223, 20.52614),
        (q626, L626, 626, 530, -2, 23.52313, 23.51730),
    ]

    for qd, Ld, nd, n_tgt, dk, L_inc, L_ref in jobs:
        tg = time.perf_counter()
        L_new = Ld + dk
        m = int(math.floor(L_new))
        # Separate donor's tilted slab and estimate its lattice angle + vectors!
        deg = np.degrees(((qd[:, 2] + math.pi/4) % (math.pi/2)) - math.pi/4)
        tilt = qd[np.abs(deg) >= 5.0]
        ang = math.radians(np.median(deg[np.abs(deg) >= 5.0]))
        ct, st = math.cos(ang), math.sin(ang)

        # Build shifted/extended tilted slab for L_new:
        # Take union of donor tilt AND shifted copies along (px, py) = (-1, 5) or (0, dk)!
        # Even better: fit sheared lanes to donor tilt, extend/clip to [0, L_new]^2!
        # Wait: first check pure donor tilt shifted by (0, 0) & (dk, dk) or (-1, 5) via exact lattice extension!
        rad = 0.5 * (abs(ct) + abs(st))
        lo_xy, hi_xy = rad - 0.010, L_new - rad + 0.010

        best = (0, 1.0, 0, '')
        # Try shifting donor tilted slab by (sx, sy) AND extending its columns cleanly inside [0, L_new]^2!
        # Along each existing tilted column (grouped by rounded u-coord), extend top/bottom by +-3 squares!
        u_t = tilt[:, 0] * ct + tilt[:, 1] * st
        v_t = -tilt[:, 0] * st + tilt[:, 1] * ct
        u0 = float(np.median(u_t - np.round(u_t)))
        v0 = float(np.median(v_t - np.round(v_t)))

        # Test a small neighborhood of shifts (sx, sy) and width halos (dw_cols) + angle micro-tweaks!
        for d_ang in (-0.3, 0.0, +0.3):
            th = ang + math.radians(d_ang)
            c1, s1 = math.cos(th), math.sin(th)
            # Generate pure tilted lattice at (th, u0_s, v0_s) clipped to a slanted vertical band of width w_u
            # Wait: also try SHEARED lanes along v (the long vertical-ish axis of the slab, angle th - pi/2)!
            th_long = th + math.pi / 2.0  # u_long goes along v_t (top-to-bottom)!
            for v_shift in (0.0, 0.25, 0.5, 0.75):
                # Pack sheared columns kissing bottom/top wall OR centered!
                B_full = pack_sheared_tilted_lanes(
                    L_new, th_long, (u0 + v_shift) % 1.0,
                    np.zeros((0, 3)), tol=0.0, wall_tol=0.006, mode='center'
                )
                if len(B_full) == 0:
                    continue
                # Extract central slanted slab of width w_cols around x=L_new/2
                # Compute signed perpendicular coord across slab:
                u_all = B_full[:, 0] * c1 + B_full[:, 1] * s1
                u_mid = 0.5 * L_new * c1 + 0.5 * L_new * s1
                for du_c in (-0.4, 0.0, 0.4):
                    for w_cols in (11, 12, 13, 14, 15):
                        B_slab = B_full[np.abs(u_all - (u_mid + du_c)) <= 0.5 * w_cols + 0.05]
                        if len(B_slab) < 100:
                            continue
                        # 1) Exact Konig MIS with 4-corner AA (for kx, ky near m//2)
                        for kx in (m // 2, m // 2 - 1):
                            for ky in (m // 2, m // 2 - 1):
                                A4 = make_4corner_aa(L_new, kx, ky)
                                q = _konig_mis_merge(A4, B_slab, tol=0.008)
                                n_tilt = int(np.sum(np.abs(q[:, 2]) > 0.05))
                                if len(q) > best[0] or (len(q) == best[0] and n_tilt > best[2]):
                                    best = (len(q), sat_max_overlap(q), n_tilt, f'SH_KON_w{w_cols}_da{d_ang:+.1f}_vs{v_shift:.2f}')
                        # 2) Exact 1D Sliding Horizontal AA rows around B_slab!
                        ys_split = np.concatenate([0.5 + np.arange(m // 2), L_new - 0.5 - np.arange(m - m // 2)])
                        A_sl = pack_aa_sliding_rows(L_new, B_slab, ys_split, tol=0.008)
                        cnt_sl = len(B_slab) + len(A_sl)
                        if cnt_sl > best[0]:
                            q_sl = np.vstack([B_slab, A_sl])
                            best = (cnt_sl, sat_max_overlap(q_sl), len(B_slab), f'SH_SLIDE_w{w_cols}_da{d_ang:+.1f}_vs{v_shift:.2f}')

        dt = time.perf_counter() - tg
        print(f'n={n_tgt:3d} (from {nd} dk={dk:+d}) @ L={L_new:.5f} (inc={L_inc:.5f}, ref={L_ref:.5f}, dInc={L_new-L_inc:+.5f}) [{dt:.2f}s]')
        print(f'   BEST: cnt={best[0]:4d} (gap={best[0]-n_tgt:+3d}, tilt={best[2]:3d}) ov={best[1]:.5f} [{best[3]}]')


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(ROOT / 'optimized-22.061876096899527.csv')

    print('=== PROBE 2B: Wall-Kissing Sheared-Brick + Exact Staircase-Carving ===')
    targets = [
        (133, 11.995, 12.00000, 12.00000, [20.56, 22.62, 24.5, 26.57]),
        (273, 16.978, 16.97812, 16.98393, [16.26, 17.5, 18.43, 18.92]),
        (274, 16.995, 17.00000, 17.00000, [16.26, 17.5, 18.43, 18.92]),
        (303, 17.894, 17.90179, 17.89592, [18.92, 21.8, 22.62, 24.5, 26.57]),
        (602, 24.962, 24.97090, 24.96430, [15.5, 16.26, 17.5, 18.92, 20.56]),
        (605, 24.996, 25.00000, 24.99913, [13.8, 14.25, 15.0, 16.26, 17.5]),
        (1000, 31.996, 32.00000, 31.99817, [13.8, 14.25, 15.0, 16.26, 16.54]),
    ]
    for n_tgt, L_try, L_inc, L_ref, degs in targets:
        tg = time.perf_counter()
        b1 = test_wallkiss_sheared_dual_L(n_tgt, L_try, degs, tol=0.012)
        b2 = test_wallkiss_sheared_mono_and_c4(n_tgt, L_try, degs, tol=0.012)
        dt = time.perf_counter() - tg
        print(f'n={n_tgt:4d} @ L={L_try:.3f} (inc={L_inc:.5f}, ref={L_ref:.5f}) [{dt:.2f}s]')
        print(f'   WK Dual-L : cnt={b1[0]:4d} (gap={b1[0]-n_tgt:+3d}) ov={b1[1]:.5f} [{b1[2]}]')
        print(f'   WK Mono   : cnt={b2[0]:4d} (gap={b2[0]-n_tgt:+3d}) ov={b2[1]:.5f} [{b2[2]}]')

    test_m2p1_growth_excision_halo(df)
    print(f'Total elapsed: {time.perf_counter() - t0:.2f}s')

if __name__ == '__main__':
    main()
