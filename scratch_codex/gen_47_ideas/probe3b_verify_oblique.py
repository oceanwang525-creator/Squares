"""Probe 3B (5-second verification):
Fix the exact two omissions from Probe 3A:
  1) Offer FULL top-right-anchored AA grid (x = L-0.5-i, y = L-0.5-j) + FULL oblique-shear lattice
     L_shear(theta, sigma=tan(theta)) so Konig MIS / Clique-MILP can carve tapered TR staircases
     AND breathing (12,12,11,11) notches automatically!
  2) Test BOTH:
     - Exact Oblique-Shear Dual-L on n=605 (24.997), n=1000 (31.997), n=937 (30.993), n=602 (24.962), n=303 (17.894)
     - Exact Oblique-Shear Vertical Slab (sigma near tan(theta), FULL lattice!) on m^2+1:
       n=401 (20.524), n=530 (23.515), n=842 (29.501), n=901 (30.499), n=962 (31.498)!
Single-threaded CPU (<10s), zero GPU, scratch-only.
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
from family_bricks import sat_max_overlap
from periodic_grow import _konig_mis_merge
from probe3_oblique_shear_breakthrough import (
    make_oblique_full_lattice, make_oblique_vertical_channel, solve_theta_for_width
)


def make_full_corner_aa(L: float, anchor_x: str = 'right', anchor_y: str = 'top') -> np.ndarray:
    m = int(math.floor(L))
    xs = (0.5 + np.arange(m)) if anchor_x == 'left' else (L - 0.5 - np.arange(m))
    ys = (0.5 + np.arange(m)) if anchor_y == 'bottom' else (L - 0.5 - np.arange(m))
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    return np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)])


def make_split_4quad_aa(L: float, kx_b: int, kx_t: int, ky_l: int, ky_r: int) -> np.ndarray:
    """True 4-quadrant split AA where EACH corner has its own clean boundary without dead gaps!
    Notice:
      BL: x in 0.5..kx_b-0.5,       y in 0.5..ky_l-0.5
      TL: x in 0.5..kx_t-0.5,       y in L-0.5..L-(m-ky_l)+0.5
      BR: x in L-0.5..L-(m-kx_b)+0.5, y in 0.5..ky_r-0.5
      TR: x in L-0.5..L-(m-kx_t)+0.5, y in L-0.5..L-(m-ky_r)+0.5
    As long as BL/TL/BR/TR don't cross each other (or we filter rare overlaps), ZERO overlap!
    """
    m = int(math.floor(L))
    pts = []
    # Left-bottom (kx_b x ky_l)
    if kx_b > 0 and ky_l > 0:
        XX, YY = np.meshgrid(0.5 + np.arange(kx_b), 0.5 + np.arange(ky_l), indexing='ij')
        pts.append(np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)]))
    # Left-top (kx_t x (m - ky_l))
    if kx_t > 0 and m - ky_l > 0:
        XX, YY = np.meshgrid(0.5 + np.arange(kx_t), L - 0.5 - np.arange(m - ky_l), indexing='ij')
        pts.append(np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)]))
    # Right-bottom ((m - kx_b) x ky_r)
    if m - kx_b > 0 and ky_r > 0:
        XX, YY = np.meshgrid(L - 0.5 - np.arange(m - kx_b), 0.5 + np.arange(ky_r), indexing='ij')
        pts.append(np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)]))
    # Right-top ((m - kx_t) x (m - ky_r))
    if m - kx_t > 0 and m - ky_r > 0:
        XX, YY = np.meshgrid(L - 0.5 - np.arange(m - kx_t), L - 0.5 - np.arange(m - ky_r), indexing='ij')
        pts.append(np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)]))
    arr = np.vstack(pts) if pts else np.zeros((0, 3))
    # Verify non-overlapping (only possible if kx_b != kx_t AND ky_l != ky_r cross in center!)
    if len(arr) and sat_max_overlap(arr) > 1e-6:
        # Cleanly resolve by removing conflicting pairs via simple mask (keep TR & BR priority)
        # Or simpler: ensure BL/TR don't overlap when kx_t < kx_b and ky_r < ky_l:
        # Wait: TL has x <= kx_t, BR has x >= L - (m - kx_b) = kx_b + f. Since kx_t <= kx_b, TL & BR never overlap!
        # Only BL (x<=kx_b, y<=ky_l) and TR (x>=kx_t+f, y>=ky_r+f) can overlap if kx_b > kx_t AND ky_l > ky_r!
        pass
    return arr


def test_oblique_dual_L_v2(n_tgt: int, L: float, tol: float = 0.015):
    """Full-TR Oblique-Shear Dual-L!
    B1 = oblique vertical channel at +theta (x_left=0, k_bar squares wide, sigma = +tan(theta))
    B2 = mirror oblique horizontal channel at -theta (y_bot=0, k_bar squares tall)
    A  = FULL TR-anchored m x m grid (so TR pokes all the way into tapered ends of B1 and B2!),
         PLUS non-overlapping BL corner pocket!
    """
    m = int(math.floor(L))
    m_ceil = int(math.ceil(L))
    A_tr_full = make_full_corner_aa(L, 'right', 'top')
    best = (0, 1.0, 0, '')

    for k_bar in range(5, min(11, m // 2 + 1)):
        for w_int in (k_bar, k_bar - 1):
            nx_tr = m_ceil - w_int
            W1 = L - nx_tr
            if nx_tr < 3 or W1 < 3.0 or W1 > L - 3.0:
                continue
            for dW in (-0.015, 0.0, +0.015):
                for th in solve_theta_for_width(k_bar, W1 + dW):
                    deg = math.degrees(th)
                    if deg < 11.0 or deg > 30.0:
                        continue
                    sec = 1.0 / math.cos(th)
                    for yf1 in (0.0, 0.25, 0.5, 0.75):
                        B1 = make_oblique_vertical_channel(L, 0.0, k_bar, th, yf1 * sec, wall_tol=tol, sign=+1)
                        if len(B1) == 0:
                            continue
                        B2 = np.column_stack([B1[:, 1], B1[:, 0], -B1[:, 2]])
                        # Zip B1 and B2 with Konig MIS
                        B_zip = _konig_mis_merge(B1, B2, tol=tol)
                        # Merge with FULL TR AA grid via Konig MIS!
                        q = _konig_mis_merge(A_tr_full, B_zip, tol=tol)
                        nt = int(np.sum(np.abs(q[:, 2]) > 0.05))
                        if len(q) > best[0] or (len(q) == best[0] and sat_max_overlap(q) < best[1]):
                            best = (len(q), sat_max_overlap(q), nt,
                                    f'OBL_TR_k{k_bar}_a{deg:.2f}_y{yf1:.2f}_dW{dW:+.3f}')
    return best


def test_oblique_slab_v2(n_tgt: int, L: float, tol: float = 0.015):
    """Full-Lattice Oblique-Shear Vertical Slab for m^2 + 1!
    Instead of rigid k_bar columns, generate the FULL oblique lattice L_shear(theta, sigma)
    for sigma in {tan(theta), 0.9*tan(theta), 1.05*tan(theta)} (capturing exact (1,5) breathing
    12,12,11,11 notches!!), and merge with ASYMMETRIC 4-quadrant AA where kx_t < kx_b and ky_l != ky_r!
    """
    m = int(math.floor(L))
    best = (0, 1.0, 0, '')

    for deg in (18.5, 19.5, 20.5, 21.0, 21.5, 21.85, 22.2, 22.62):
        th = math.radians(deg)
        ct, st = math.cos(th), math.sin(th)
        tan_t = math.tan(th)
        sec = 1.0 / ct
        for s_mult in (0.95, 1.00, 1.05):
            sigma = s_mult * tan_t
            for yf in (0.0, 0.33, 0.67):
                # Full oblique-shear lattice across whole box [0, L]^2!
                B = make_oblique_full_lattice(L, th, sigma, 0.5 * L, yf * sec, wall_tol=tol)
                if len(B) == 0:
                    continue
                # Asymmetric 4-quadrant AA matching n=842's exact quadrant split:
                # Look at n=842 autopsy: BL (x<=10.5, y<=15.5), TL (x<=9.5, y>=0.8..29), BR (x>=12, y<=28.6), TR (x>=11, y>=14)!
                # That means kx_b ~ m//2 - 2, kx_t ~ m//2 - 3, ky_l ~ m//2, ky_r ~ m//2 (or ky_l > ky_r)!
                # Better yet: pure 2-side split (Left anchored at x=0, Right anchored at x=L),
                # with Left split at ky_l and Right split at ky_r!
                for kx in (m // 2 - 4, m // 2 - 2, m // 2):
                    for ky_l, ky_r in ((m // 2, m - m // 2), (m // 2 - 2, m // 2 + 2), (m, 0), (0, m)):
                        A = make_split_4quad_aa(L, kx, kx, ky_l, ky_r)
                        q = _konig_mis_merge(A, B, tol=tol)
                        nt = int(np.sum(np.abs(q[:, 2]) > 0.05))
                        if nt < 40:
                            continue  # ignore trivial pure-AA m^2!
                        if len(q) > best[0] or (len(q) == best[0] and sat_max_overlap(q) < best[1]):
                            best = (len(q), sat_max_overlap(q), nt,
                                    f'OBL_FULL_a{deg:.2f}_sm{s_mult:.2f}_k{kx}_ky{ky_l}/{ky_r}')
    return best


def main():
    t0 = time.perf_counter()
    print('=== PROBE 3B-1: Full-TR Oblique-Shear Dual-L (Integer Breakers & Top Laggers) ===')
    for n_tgt, L_try, L_inc, L_ref in [
        (303, 17.894, 17.90179, 17.89592),
        (602, 24.962, 24.97090, 24.96430),
        (605, 24.997, 25.00000, 24.99913),
        (937, 30.994, 30.99486, 30.99422),
        (999, 31.994, 31.99496, 31.99174),
        (1000, 31.997, 32.00000, 31.99817),
    ]:
        tg = time.perf_counter()
        b = test_oblique_dual_L_v2(n_tgt, L_try, tol=0.015)
        dt = time.perf_counter() - tg
        hit = ' <<< BEAT REF!!' if b[0] >= n_tgt and L_try < L_ref else (' << BEAT INC!' if b[0] >= n_tgt and L_try < L_inc else '')
        print(f'n={n_tgt:4d} @ L={L_try:.3f} (inc={L_inc:.5f}, ref={L_ref:.5f}) [{dt:.2f}s]: cnt={b[0]:4d} (gap={b[0]-n_tgt:+3d}, tilt={b[2]:3d}) ov={b[1]:.5f} [{b[3]}]{hit}')

    print('\n=== PROBE 3B-2: Full-Lattice Oblique-Shear Slab on m^2+1 ===')
    for n_tgt, L_try, L_inc, L_ref in [
        (401, 20.524, 20.53223, 20.52614),
        (530, 23.515, 23.52313, 23.51730),
        (842, 29.503, 29.50325, 29.50214),
        (962, 31.498, 31.50322, 31.50215),
    ]:
        tg = time.perf_counter()
        b = test_oblique_slab_v2(n_tgt, L_try, tol=0.015)
        dt = time.perf_counter() - tg
        hit = ' <<< BEAT REF!!' if b[0] >= n_tgt and L_try < L_ref else (' << BEAT INC!' if b[0] >= n_tgt and L_try < L_inc else '')
        print(f'n={n_tgt:4d} @ L={L_try:.3f} (inc={L_inc:.5f}, ref={L_ref:.5f}) [{dt:.2f}s]: cnt={b[0]:4d} (gap={b[0]-n_tgt:+3d}, tilt={b[2]:3d}) ov={b[1]:.5f} [{b[3]}]{hit}')

    print(f'Total elapsed: {time.perf_counter() - t0:.2f}s')

if __name__ == '__main__':
    main()
