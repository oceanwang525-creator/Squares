"""Probe 2: Exact Sheared-Brick Sliding Tilted-Lane SAT-Complement Engine (DualSlide)
+ C4-Symmetric Sheared Pinwheel + Sheared Dual-Sign L-Chevron + Sheared Slab!

Key mathematical breakthrough:
  Every existing constructive engine uses RIGID Z^2 tilted lattices.
  Inspection of n=999 (W/m=0.771), n=937 (W/m=0.764), n=273 (-5.8mm vs ref), n=157 (-6.7mm)
  reveals that optimal tilted domains are NOT rigid Z^2 lattices: they are SHEARED-BRICK
  PARALLEL SLIDING LANES (v = v0 + k, exact perpendicular spacing 1.0, each lane sliding
  continuously along u via exact 1D SAT forbidden-interval complement!).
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
    str(ROOT / '.public-merge-inputs'), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from family_bricks import sat_max_overlap
from periodic_grow import _konig_mis_merge


def pack_1d_complement(lo_lim: float, hi_lim: float, forb: list, mode: str = 'center', eps: float = 1e-6) -> list:
    """Exact max-count 1D unit-spaced packing in [lo_lim, hi_lim] avoiding open intervals `forb`."""
    lo_lim += eps
    hi_lim -= eps
    if hi_lim < lo_lim - 1e-12:
        return []
    if not forb:
        cnt = int(math.floor(hi_lim - lo_lim + 1e-12)) + 1
        slack = (hi_lim - lo_lim) - (cnt - 1)
        s = lo_lim + (0.0 if mode == 'left' else (slack if mode == 'right' else 0.5 * slack))
        return [s + i for i in range(cnt)]
    forb.sort()
    pts = []
    cur = lo_lim
    for a, b in forb:
        if b <= cur:
            continue
        if a > cur:
            end = min(a, hi_lim)
            if end >= cur - 1e-12:
                cnt = int(math.floor(end - cur + 1e-12)) + 1
                slack = (end - cur) - (cnt - 1)
                s = cur + (0.0 if mode == 'left' else (slack if mode == 'right' else 0.5 * slack))
                for i in range(cnt):
                    pts.append(s + i)
        if b > cur:
            cur = b
        if cur > hi_lim:
            break
    if cur <= hi_lim + 1e-12:
        cnt = int(math.floor(hi_lim - cur + 1e-12)) + 1
        slack = (hi_lim - cur) - (cnt - 1)
        s = cur + (0.0 if mode == 'left' else (slack if mode == 'right' else 0.5 * slack))
        for i in range(cnt):
            pts.append(s + i)
    return pts


def pack_sheared_tilted_lanes(
    L: float,
    theta: float,
    v0: float,
    obs: np.ndarray,
    tol: float = 0.0,
    wall_tol: float = 0.0,
    clip_fn=None,
    mode: str = 'center',
) -> np.ndarray:
    """EXACT Sheared-Brick Sliding Tilted-Lane Constructor!
    Packs parallel tilted lanes v = v0 + k (angle `theta`, perpendicular spacing 1.0) inside [0, L]^2,
    avoiding arbitrary obstacle squares `obs` (N, 3) with exact closed-form 1D SAT complement!
    Because adjacent lanes are separated by exact perpendicular distance 1.0, squares in different
    lanes NEVER overlap regardless of their independent continuous sliding shifts along u!
    """
    ct, st = math.cos(theta), math.sin(theta)
    rad = 0.5 * (abs(ct) + abs(st))
    lo_xy = rad - wall_tol
    hi_xy = L - rad + wall_tol

    # Box [lo_xy, hi_xy]^2 in rotated (u, v) coords:
    #   x = u*ct - v*st in [lo_xy, hi_xy]
    #   y = u*st + v*ct in [lo_xy, hi_xy]
    corners = np.array([[lo_xy, lo_xy], [hi_xy, lo_xy], [lo_xy, hi_xy], [hi_xy, hi_xy]])
    vc_all = -corners[:, 0] * st + corners[:, 1] * ct
    k_min = int(math.floor(vc_all.min() - v0)) - 1
    k_max = int(math.ceil(vc_all.max() - v0)) + 1

    # Precompute obstacle coords in rotated frame (u_obs, v_obs, rel_angle)
    has_obs = len(obs) > 0
    if has_obs:
        ou = obs[:, 0] * ct + obs[:, 1] * st
        ov_c = -obs[:, 0] * st + obs[:, 1] * ct
        dth = obs[:, 2] - theta
        oc = np.cos(dth)
        os_ = np.sin(dth)
        oR = 0.5 * (1.0 + np.abs(oc) + np.abs(os_)) - tol

    out = []
    for k in range(k_min, k_max + 1):
        vk = v0 + k
        # Exact u-interval inside [lo_xy, hi_xy]^2 for fixed v = vk:
        # 1) lo_xy <= u*ct - vk*st <= hi_xy
        u_lo, u_hi = -1e9, 1e9
        if abs(ct) > 1e-12:
            a1 = (lo_xy + vk * st) / ct
            b1 = (hi_xy + vk * st) / ct
            if a1 > b1: a1, b1 = b1, a1
            u_lo = max(u_lo, a1); u_hi = min(u_hi, b1)
        elif not (lo_xy <= -vk * st <= hi_xy):
            continue
        # 2) lo_xy <= u*st + vk*ct <= hi_xy
        if abs(st) > 1e-12:
            a2 = (lo_xy - vk * ct) / st
            b2 = (hi_xy - vk * ct) / st
            if a2 > b2: a2, b2 = b2, a2
            u_lo = max(u_lo, a2); u_hi = min(u_hi, b2)
        elif not (lo_xy <= vk * ct <= hi_xy):
            continue
        if u_hi < u_lo - 1e-9:
            continue

        if clip_fn is not None:
            c_lo, c_hi = clip_fn(vk, u_lo, u_hi)
            u_lo = max(u_lo, c_lo); u_hi = min(u_hi, c_hi)
            if u_hi < u_lo - 1e-9:
                continue

        # Exact SAT forbidden u-intervals against every obstacle in rotated frame!
        # In rotated frame, our lane square is AXIS-ALIGNED at (u, vk) with angle 0,
        # and obstacle j is at (ou[j], ov_c[j]) with angle dth[j]!
        # SAT overlap iff max(|du|, |dv|, |du*oc + dv*os|, |-du*os + dv*oc|) < oR[j]!
        forb = []
        if has_obs:
            dv = vk - ov_c
            mask = np.abs(dv) < oR
            if np.any(mask):
                for j in np.flatnonzero(mask):
                    Re = float(oR[j])
                    dvj = float(dv[j])
                    cj = float(oc[j])
                    sj = float(os_[j])
                    uj = float(ou[j])
                    lo = -Re
                    hi = Re
                    if abs(cj) > 1e-9:
                        a1 = (-Re - dvj * sj) / cj
                        b1 = (Re - dvj * sj) / cj
                        if a1 > b1: a1, b1 = b1, a1
                        if a1 > lo: lo = a1
                        if b1 < hi: hi = b1
                    if abs(sj) > 1e-9:
                        a2 = (dvj * cj - Re) / sj
                        b2 = (dvj * cj + Re) / sj
                        if a2 > b2: a2, b2 = b2, a2
                        if a2 > lo: lo = a2
                        if b2 < hi: hi = b2
                    if lo < hi:
                        forb.append((uj + lo, uj + hi))

        us = pack_1d_complement(u_lo, u_hi, forb, mode=mode)
        for u_val in us:
            x = u_val * ct - vk * st
            y = u_val * st + vk * ct
            out.append((x, y, theta))

    return np.array(out, dtype=np.float64) if out else np.zeros((0, 3), dtype=np.float64)


def pack_aa_sliding_rows(L: float, obs: np.ndarray, ys: np.ndarray, tol: float = 0.0, mode: str = 'center') -> np.ndarray:
    """Pack AA squares along given y-rows avoiding obs via exact 1D SAT complement."""
    # Reuse pack_sheared_tilted_lanes at theta=0? Wait: ys can be split bottom+top anchored!
    # Do fast exact loop over ys:
    has_obs = len(obs) > 0
    if has_obs:
        ox, oy = obs[:, 0], obs[:, 1]
        oc, os_ = np.cos(obs[:, 2]), np.sin(obs[:, 2])
        oR = 0.5 * (1.0 + np.abs(oc) + np.abs(os_)) - tol
    out = []
    for yk in ys:
        forb = []
        if has_obs:
            dy = yk - oy
            mask = np.abs(dy) < oR
            if np.any(mask):
                for j in np.flatnonzero(mask):
                    Re = float(oR[j]); dyj = float(dy[j]); cj = float(oc[j]); sj = float(os_[j]); xj = float(ox[j])
                    lo, hi = -Re, Re
                    if abs(cj) > 1e-9:
                        a1 = (-Re - dyj * sj) / cj; b1 = (Re - dyj * sj) / cj
                        if a1 > b1: a1, b1 = b1, a1
                        if a1 > lo: lo = a1
                        if b1 < hi: hi = b1
                    if abs(sj) > 1e-9:
                        a2 = (dyj * cj - Re) / sj; b2 = (dyj * cj + Re) / sj
                        if a2 > b2: a2, b2 = b2, a2
                        if a2 > lo: lo = a2
                        if b2 < hi: hi = b2
                    if lo < hi:
                        forb.append((xj + lo, xj + hi))
        xs = pack_1d_complement(0.5, L - 0.5, forb, mode=mode)
        for xv in xs:
            out.append((xv, float(yk), 0.0))
    return np.array(out, dtype=np.float64) if out else np.zeros((0, 3), dtype=np.float64)


def make_rect_aa(x0: float, y0: float, nx: int, ny: int) -> np.ndarray:
    if nx <= 0 or ny <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    xs = x0 + 0.5 + np.arange(nx, dtype=np.float64)
    ys = y0 + 0.5 + np.arange(ny, dtype=np.float64)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    return np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)])


def test_sheared_dual_L(n_tgt: int, L: float, degs: list, tol: float = 0.005):
    """Sheared Dual-Sign L-Band:
    - Giant TR AA rectangle of size (W_aa x H_aa) anchored at top-right wall (L-W_aa, L-H_aa)
    - Left vertical channel packed by SHEARED sliding tilted lanes at +theta1 (sliding along u1!)
    - Bottom horizontal channel packed by SHEARED sliding tilted lanes at -theta2 (sliding along v2!)
    - Exact Konig MIS merges Left(+theta1) and Bottom(-theta2) in the BL corner + optional BL AA pocket!
    """
    m = int(math.floor(L))
    best = (0, 1.0, '')
    # Try TR AA widths/heights leaving tilted bands of thickness 4..10
    for w_ch in range(4, min(11, m // 2 + 1)):
        nx = m - w_ch
        ny = m - w_ch
        # TR AA core anchored at top-right!
        A_tr = make_rect_aa(L - nx, L - ny, nx, ny)
        # Also test slightly asymmetric (nx, ny+1) or (nx-1, ny)
        for deg in degs:
            th = math.radians(deg)
            for v0 in (0.0, 0.25, 0.5, 0.75):
                # Left vertical sheared band at +th (lanes run nearly horizontally across channel width w_ch,
                # OR lanes run nearly vertically? WAIT: test BOTH!
                # In n=999: Tilt(+) at +16.5d had v=int, u=sliding!
                # Wait: at +16.5d, u = (cos, sin) is nearly HORIZONTAL!
                # So v = const are HORIZONTAL-ISH tilted bars of width ~w_ch sliding to kiss x=0 and x=L-nx!!
                B_left = pack_sheared_tilted_lanes(L, th, v0, A_tr, tol=tol, wall_tol=tol)
                # Keep B_left mostly in left half (x < L - nx + 1.5)
                if len(B_left):
                    B_left = B_left[B_left[:, 0] <= (L - nx + 1.5)]
                # Bottom horizontal sheared band at -th:
                # Mirror of B_left across diagonal x=y! (x,y,th) -> (y,x,-th)!!
                if len(B_left):
                    B_bot = np.column_stack([B_left[:, 1], B_left[:, 0], -B_left[:, 2]])
                    # Exact Konig MIS between B_left and B_bot (both conflict-free internally and vs A_tr!)
                    B_union = _konig_mis_merge(B_left, B_bot, tol=max(0.002, tol))
                else:
                    B_union = B_left
                # Fill any leftover AA pockets (BL, TL, BR) with wall-anchored AA via Konig MIS or greedy!
                # Quick exact check: pack BL/TL/BR wall-anchored AA avoiding A_tr + B_union!
                comb = np.vstack([A_tr, B_union]) if len(B_union) else A_tr
                # Check leftover AA candidates along outer walls (xs_l, ys_b, etc.)
                ys_all = np.concatenate([0.5 + np.arange(w_ch + 1), L - 0.5 - np.arange(ny)])
                # Actually even faster: generate BL/TL/BR AA wall-anchored grid minus A_tr, then Konig MIS!
                # Wait: A_tr is already anchored at (L - nx, L - ny).
                # Any AA square on grid (0.5+i, 0.5+j) or (L-0.5-i, 0.5+j) or (0.5+i, L-0.5-j)
                # outside A_tr can be added if zero overlap with comb!
                extra = []
                # Left-bottom pocket x=0.5..w_ch-0.5, y=0.5..w_ch-0.5
                p_bl = make_rect_aa(0.0, 0.0, w_ch, w_ch)
                p_tl = make_rect_aa(0.0, L - ny, w_ch, ny)
                p_br = make_rect_aa(L - nx, 0.0, nx, w_ch)
                p_cand = np.vstack([p_bl, p_tl, p_br])
                # Filter p_cand strictly non-overlapping with comb
                # Wait: use Konig MIS between (A_tr + p_cand) and B_union? Even better!
                # Because A_tr, p_bl, p_tl, p_br are ALL mutually non-overlapping if nx+w_ch <= L and ny+w_ch <= L!
                # YES!! Since nx = m - w_ch, w_ch + nx = m <= L!! SO ALL 4 AA QUADRANTS ARE 100% DISJOINT!!
                A_all = np.vstack([A_tr, p_bl, p_tl, p_br])
                q = _konig_mis_merge(A_all, B_union, tol=max(0.002, tol))
                cnt = len(q)
                if cnt > best[0]:
                    ov = sat_max_overlap(q)
                    best = (cnt, ov, f'SHEAR_DUAL_L_w{w_ch}_a{deg:.2f}_v{v0:.2f}')
    return best


def test_c4_sheared_pinwheel(n_tgt: int, L: float, degs: list, tol: float = 0.005):
    """EXACT C4-Symmetric Sheared-Brick Pinwheel Constructor (generalizes n=157 and n=273 to ALL m!)
    - 4 identical C4-rotated AA corner staircases (parameterized by (w, h) rectangle + triangle)
    - Central C4-symmetric tilted core (c x c squares at angle theta centered at (L/2, L/2))
    - 4 C4-rotated sheared-brick sliding tilted lanes filling the 4 pinwheel slots around the core!
    """
    best = (0, 1.0, '')
    m = int(math.floor(L))
    cx, cy = 0.5 * L, 0.5 * L

    def rot90(pts):
        if len(pts) == 0:
            return pts
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        return np.column_stack([cx - dy, cy + dx, pts[:, 2]])

    for w_aa in range(max(2, m // 4), m // 2 + 1):
        for h_aa in range(w_aa, min(m - w_aa, w_aa + 3) + 1):
            # Build BL AA corner rectangle w_aa x h_aa (plus full corner grid up to m//2+2, let Konig trim!)
            bl = make_rect_aa(0.0, 0.0, w_aa, h_aa)
            br = rot90(bl)
            tr = rot90(br)
            tl = rot90(tr)
            A4 = np.vstack([bl, br, tr, tl])
            if sat_max_overlap(A4) > 1e-6:
                continue
            for deg in degs:
                th = math.radians(deg)
                ct, st = math.cos(th), math.sin(th)
                # Pack central cavity with sheared tilted lanes at angle th!
                # Center v0 at box center so lanes are symmetric!
                vc = -cx * st + cy * ct
                for dv in (0.0, 0.5):
                    v0 = (vc + dv) % 1.0
                    B = pack_sheared_tilted_lanes(L, th, v0, A4, tol=tol, wall_tol=tol)
                    q = np.vstack([A4, B]) if len(B) else A4
                    cnt = len(q)
                    if cnt > best[0]:
                        ov = sat_max_overlap(q)
                        best = (cnt, ov, f'C4_SHEAR_w{w_aa}x{h_aa}_a{deg:.2f}_dv{dv:.1f}')
    return best


def test_sheared_slab_m2p1(n_tgt: int, L: float, degs: list, tol: float = 0.005):
    """Sheared-Brick Tilted Slab + Alternating Sliding AA Rows for m^2 + 1!"""
    m = int(math.floor(L))
    best = (0, 1.0, '')
    for deg in degs:
        th = math.radians(deg)
        # Try 2-flank AA wall-anchored leaving central tilted channel of width w_ch
        for kx_l in (m // 3, m // 2 - 2, m // 2):
            for w_ch in range(7, min(16, m - 2)):
                kx_r = m - w_ch - kx_l
                if kx_r < 2:
                    continue
                # Build left & right AA flanks (with top/bottom rows = m, leaving central channel!)
                # Wait: in n=842, the tilted slab is tilted at -21.8d, so left flank is trapezoidal!
                # Even better: build FULL 4-corner AA, then pack sheared tilted lanes across the whole box
                # with NO obstacles, then run Konig MIS between A4 and B_sheared!
                # Wait: if we pack sheared lanes avoiding ONLY the box walls, every lane kisses top/bottom walls!
                pass
        # Direct Dual-Slide: pack sheared tilted slab flush to TOP & BOTTOM walls (vertical-ish lanes:
        # at angle th ~ 22d, v-axis is at 22d from vertical, so lanes along v run top-to-bottom!
        # Wait: pass theta_lane = th - pi/2 so u_lane runs TOP-TO-BOTTOM at angle -68d = 22d from vertical!)
        th_vert = th - math.pi / 2.0
        for v0 in (0.0, 0.25, 0.5, 0.75):
            # Pack FULL box of vertical sheared tilted lanes (every column kisses top/bottom walls!)
            B_full = pack_sheared_tilted_lanes(L, th_vert, v0, np.zeros((0, 3)), tol=tol, wall_tol=tol)
            if len(B_full) == 0:
                continue
            # Take central slab of w_cols lanes around box center x = L/2!
            ct, st = math.cos(th_vert), math.sin(th_vert)
            vs = -B_full[:, 0] * st + B_full[:, 1] * ct
            v_mid = -0.5 * L * st + 0.5 * L * ct
            for w_cols in range(8, min(16, m - 2)):
                sel = np.abs(vs - v_mid) <= 0.5 * w_cols + 0.01
                B_slab = B_full[sel]
                if len(B_slab) == 0:
                    continue
                # Now pack exact sliding horizontal AA rows around B_slab!
                # Try both bottom-anchored (0.5..m-0.5) and split-anchored (ky bottom + m-ky top)!
                for ky in (m, m // 2):
                    ys = np.concatenate([0.5 + np.arange(ky), L - 0.5 - np.arange(m - ky)])
                    A_slide = pack_aa_sliding_rows(L, B_slab, ys, tol=tol)
                    cnt = len(B_slab) + len(A_slide)
                    if cnt > best[0]:
                        q = np.vstack([B_slab, A_slide])
                        ov = sat_max_overlap(q)
                        best = (cnt, ov, f'SHEAR_SLAB_w{w_cols}_a{deg:.2f}_v{v0:.2f}_ky{ky}')
                # ALSO test Konig MIS with 4-corner wall-anchored AA!
                for kx in (m // 2, m // 2 - 2):
                    A4 = np.vstack([
                        make_rect_aa(0.0, 0.0, kx, m // 2),
                        make_rect_aa(L - (m - kx), 0.0, m - kx, m // 2),
                        make_rect_aa(0.0, L - (m - m // 2), kx, m - m // 2),
                        make_rect_aa(L - (m - kx), L - (m - m // 2), m - kx, m - m // 2),
                    ])
                    q = _konig_mis_merge(A4, B_slab, tol=max(0.002, tol))
                    if len(q) > best[0]:
                        ov = sat_max_overlap(q)
                        best = (len(q), ov, f'SHEAR_KONIG_w{w_cols}_a{deg:.2f}_v{v0:.2f}_kx{kx}')
    return best


def main():
    t0 = time.perf_counter()

    # Quick check: how many sheared_brick contacts exist in 842, 442, 234, 491, 499?
    df = pd.read_csv(ROOT / 'optimized-22.061876096899527.csv')
    print('=== Sheared-brick audit on existing champions ===')
    for n in [234, 442, 491, 499, 842, 937, 999]:
        sub = df[df.n == n]
        x, y, a = sub.x.to_numpy(), sub.y.to_numpy(), sub.angle.to_numpy()
        deg = np.degrees(((a + math.pi/4) % (math.pi/2)) - math.pi/4)
        for sgn, sname in [(1, '+'), (-1, '-')]:
            m = (deg > 4.0) if sgn > 0 else (deg < -4.0)
            if m.sum() < 20: continue
            ang = math.radians(np.median(deg[m]))
            ct, st = math.cos(ang), math.sin(ang)
            u = x[m]*ct + y[m]*st; v = -x[m]*st + y[m]*ct
            uv = np.column_stack([u, v])
            pairs = cKDTree(uv).query_pairs(1.03, output_type='ndarray')
            du = np.abs(u[pairs[:,0]] - u[pairs[:,1]])
            dv = np.abs(v[pairs[:,0]] - v[pairs[:,1]])
            aligned = int(np.sum((du < 0.05) | (dv < 0.05)))
            sheared = len(pairs) - aligned
            print(f'  n={n:3d} ({sname}{abs(math.degrees(ang)):4.1f}d, cnt={m.sum():3d}): aligned={aligned:3d}, SHEARED={sheared:3d} ({100*sheared/max(1,len(pairs)):4.1f}%)')

    print('\n=== PROBE 2A: Sheared-DualL & C4-Sheared-Pinwheel on Integer Breakers & Top Laggers ===')
    targets_brk = [
        (133, 11.995, 12.00000, 12.00000, [20.0, 22.62, 24.5, 26.57]),
        (273, 16.978, 16.97812, 16.98393, [16.26, 17.5, 18.43, 18.92]),
        (274, 16.995, 17.00000, 17.00000, [16.26, 17.5, 18.43, 18.92]),
        (303, 17.894, 17.90179, 17.89592, [18.92, 21.8, 22.62, 24.5, 26.57]),
        (602, 24.962, 24.97090, 24.96430, [16.26, 17.5, 18.92, 20.56]),
        (605, 24.996, 25.00000, 24.99913, [14.25, 15.5, 16.26, 17.5]),
        (1000, 31.996, 32.00000, 31.99817, [13.8, 14.25, 15.5, 16.26]),
    ]
    for n_tgt, L_try, L_inc, L_ref, degs in targets_brk:
        tg = time.perf_counter()
        b_dl = test_sheared_dual_L(n_tgt, L_try, degs, tol=0.008)
        b_c4 = test_c4_sheared_pinwheel(n_tgt, L_try, degs, tol=0.008)
        dt = time.perf_counter() - tg
        print(f'n={n_tgt:4d} @ L={L_try:.3f} (inc={L_inc:.5f}, ref={L_ref:.5f}) [{dt:.2f}s]')
        print(f'   Sheared Dual-L : cnt={b_dl[0]:4d} (gap={b_dl[0]-n_tgt:+3d}) ov={b_dl[1]:.5f} [{b_dl[2]}]')
        print(f'   C4 Sheared Pin : cnt={b_c4[0]:4d} (gap={b_c4[0]-n_tgt:+3d}) ov={b_c4[1]:.5f} [{b_c4[2]}]')

    print('\n=== PROBE 2B: Sheared-Slab DualSlide on m^2+1 Targets ===')
    targets_m2p1 = [
        (401, 20.524, 20.53223, 20.52614, [20.56, 21.2, 21.8, 22.62]),
        (530, 23.515, 23.52313, 23.51730, [20.56, 21.2, 21.8, 22.62]),
        (962, 31.499, 31.50322, 31.50215, [21.2, 21.8, 22.2, 22.62]),
    ]
    for n_tgt, L_try, L_inc, L_ref, degs in targets_m2p1:
        tg = time.perf_counter()
        b_sl = test_sheared_slab_m2p1(n_tgt, L_try, degs, tol=0.008)
        dt = time.perf_counter() - tg
        print(f'n={n_tgt:4d} @ L={L_try:.3f} (inc={L_inc:.5f}, ref={L_ref:.5f}) [{dt:.2f}s]')
        print(f'   Sheared Slab   : cnt={b_sl[0]:4d} (gap={b_sl[0]-n_tgt:+3d}) ov={b_sl[1]:.5f} [{b_sl[2]}]')

    print(f'Total elapsed: {time.perf_counter() - t0:.2f}s')

if __name__ == '__main__':
    main()
