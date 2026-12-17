"""Deep Mathematical Probe of Mechanisms 1, 2, 3, 4:
  A. Reverse-engineer exact lattice/shear/curvature/seam of super-champions (842, 491, 234, 499, 273, 332, 157).
  B. Mathematical test of Idea 4: Variable-Angle Curved Chain vs Constant-Angle Strip in width W = k + f.
  C. Mathematical test of Idea 1: Sawtooth Interlocking Depth between tilted & orth-staircase profiles.
CPU-only, single-threaded, <10s.
"""
from __future__ import annotations
import math, os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from pathlib import Path
ROOT = Path(r'C:\Users\yefan\.gemini\antigravity\scratch\Squares')
for _p in (ROOT / '.public-merge-inputs', ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from family_bricks import rect_bbox, sat_max_overlap, half_extent

CSV_PATH = ROOT / 'optimized-22.061697458093459.csv'


def mod90(ang: np.ndarray) -> np.ndarray:
    return ((ang + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def inspect_crystal_lattice(name: str, q: np.ndarray, L: float):
    """Extract exact nearest-neighbor lattice vectors in local square frames of tilted squares,
    plus the exact orth-tilted seam staircase profile!"""
    a = mod90(q[:, 2])
    til_idx = np.flatnonzero(np.abs(a) >= math.radians(3.0))
    orth_idx = np.flatnonzero(np.abs(a) < math.radians(3.0))
    qt = q[til_idx]
    qo = q[orth_idx]
    at = np.degrees(a[til_idx])

    # Local frame neighbor vectors (du, dv) between tilted pairs within dist < 1.35
    tree = cKDTree(qt[:, :2])
    pairs = tree.query_pairs(1.38, output_type='ndarray')
    local_vecs = []
    dthetas = []
    for i, j in pairs:
        if abs(at[i] - at[j]) > 8.0:
            continue
        dx = qt[j, 0] - qt[i, 0]
        dy = qt[j, 1] - qt[i, 1]
        th = a[til_idx[i]]
        c, s = math.cos(th), math.sin(th)
        du = dx * c + dy * s
        dv = -dx * s + dy * c
        # Fold to first quadrant / positive du or dv
        if abs(du) < 1.35 and abs(dv) < 1.35:
            local_vecs.append((du, dv, dx, dy))
            dthetas.append(abs(at[j] - at[i]))
    lv = np.array(local_vecs) if local_vecs else np.zeros((0, 4))
    # Cluster local vectors into "row" (|dv|<0.08, du~1) vs "sheared-col" (|du|<0.55, dv~1)
    print(f'\n--- CRYSTAL LATTICE X-RAY: {name} (L={L:.6f}, orth={len(qo)}, til={len(qt)}) ---')
    if len(lv) > 0:
        # Take vectors with dv > 0.85 (across-row neighbor) and check shear du!
        v_up = lv[lv[:, 1] > 0.85]
        v_rt = lv[lv[:, 0] > 0.85]
        if len(v_rt) > 0:
            print(f'  Along-row vecs ({len(v_rt)}): local du={np.median(v_rt[:,0]):.4f} dv={np.median(v_rt[:,1]):.4f} '
                  f'| world dx={np.median(v_rt[:,2]):.4f} dy={np.median(v_rt[:,3]):.4f}')
        if len(v_up) > 0:
            shears = v_up[:, 0]
            # Histogram of shear values!
            q25, q50, q75 = np.percentile(shears, [25, 50, 75])
            print(f'  Cross-row vecs ({len(v_up)}): local shear du=[p25:{q25:+.4f}, med:{q50:+.4f}, p75:{q75:+.4f}] '
                  f'dv={np.median(v_up[:,1]):.4f} | world dx={np.median(v_up[:,2]):+.4f} dy={np.median(v_up[:,3]):+.4f}')
            # Also check if there are MULTIPLE distinct shear modes!
            hist, ed = np.histogram(shears, bins=np.linspace(-0.6, 0.6, 25))
            modes = [(round(0.5*(ed[b]+ed[b+1]), 3), int(hist[b])) for b in np.argsort(hist)[::-1][:4] if hist[b] >= 4]
            print(f'  Shear modes (du): {modes} | median |dtheta|={np.median(dthetas):.3f} deg (p90={np.percentile(dthetas,90):.3f})')

    # Measure orth-tilted seam interlocking!
    # For each row of orth squares (grouped by y mod 1), check how far the tilted bbox penetrates into the orth bbox!
    if len(qo) > 0 and len(qt) > 0:
        ro = half_extent(qo[:, 2])
        rt = half_extent(qt[:, 2])
        ox_min, ox_max = (qo[:, 0] - ro).min(), (qo[:, 0] + ro).max()
        tx_min, tx_max = (qt[:, 0] - rt).min(), (qt[:, 0] + rt).max()
        oy_min, oy_max = (qo[:, 1] - ro).min(), (qo[:, 1] + ro).max()
        ty_min, ty_max = (qt[:, 1] - rt).min(), (qt[:, 1] + rt).max()
        # Check orth-tilted touching pairs (gap < 0.05) to see seam geometry
        t_all = cKDTree(q[:, :2])
        ot_pairs = 0
        for oi in orth_idx:
            nbrs = t_all.query_ball_point(q[oi, :2], 1.42)
            for ni in nbrs:
                if abs(a[ni]) >= math.radians(3.0):
                    ot_pairs += 1
        print(f'  Tilted bbox: x=[{tx_min:.3f}, {tx_max:.3f}] y=[{ty_min:.3f}, {ty_max:.3f}] | Orth-Tilted seam pairs={ot_pairs}')
        # Specifically for n=842/442, print per-y-slice (width 2.0) of left-orth-max-x, til-min/max-x, right-orth-min-x, til-count, med-angle
        if name in ('n=842', 'n=491', 'n=234', 'n=499'):
            print('  Y-slice profile (y_lo..y_hi | orth_L_cnt til_cnt orth_R_cnt | til_x_range | til_ang_med):')
            step = L / 10.0
            for s_i in range(10):
                y0, y1 = s_i * step, (s_i + 1) * step
                mt = (qt[:, 1] >= y0) & (qt[:, 1] < y1)
                mo = (qo[:, 1] >= y0) & (qo[:, 1] < y1)
                if mt.sum() > 0:
                    txm = qt[mt, 0].mean()
                    ol = int((qo[mo, 0] < txm).sum())
                    orr = int((qo[mo, 0] >= txm).sum())
                    print(f'    y=[{y0:4.1f},{y1:4.1f}]: oL={ol:2d} til={int(mt.sum()):2d} oR={orr:2d} '
                          f'tx=[{qt[mt,0].min():5.2f}..{qt[mt,0].max():5.2f}] ang={np.median(at[mt]):+5.2f} (std={np.std(at[mt]):4.2f})')
                else:
                    print(f'    y=[{y0:4.1f},{y1:4.1f}]: orth_only={int(mo.sum()):2d}')


def test_curved_strip_vs_constant():
    """MATHEMATICAL TEST OF IDEA 4:
    Can a variable-angle curved chain of K unit squares in a narrow strip of width W = 1 + f
    (between y=0 and y=W) pack strictly tighter (smaller length X) than ANY constant-angle strip?
    We test BOTH:
      Case 1: 1-layer chain of K=10 squares in strip width W in [1.05, 1.98]
      Case 2: 2-layer chain (2xK) in strip width W in [1.55, 2.95] (like 2-wide Friedman/Gobel/Chung-Graham strips!)
    """
    print('\n=== MATHEMATICAL TEST OF IDEA 4: VARIABLE-ANGLE CURVED CHAIN vs CONSTANT-ANGLE STRIP ===')
    # Case 1: Single layer of K squares in [0, X] x [0, W].
    # At constant angle theta in [0, pi/4]:
    #   Need cos(th) + sin(th) <= W (height fit).
    #   For a horizontal chain touching side-to-side vs corner-to-side:
    #   Actually, if every square has angle theta and sits staggered top/bottom against y=0 and y=W:
    #   Wait: if square i touches y=0 (y_i = r(th)) and square i+1 touches y=W (y_{i+1} = W - r(th)),
    #   with r(th) = (cos th + sin th)/2, what is min dx between i and i+1?
    #   If theta_i == theta_{i+1} == th, exact SAT separation along local axes gives min dx!
    #   Wait: what if theta_i alternates (+th, -th) (ZIGZAG / HERRINGBONE) or varies smoothly (CURVED)?!
    def min_pair_dx(th1, y1, th2, y2):
        # Exact minimum dx >= 0 such that square(0, y1, th1) and square(dx, y2, th2) do not overlap!
        # SAT over 4 axes: u1=(c1,s1), v1=(-s1,c1), u2=(c2,s2), v2=(-s2,c2).
        # Pair separates iff max_a ( |dx*ax + dy*ay| - rad_a ) >= 0.
        # For each axis a=(ax, ay), |dx*ax + dy*ay| >= rad_a gives an excluded interval for dx!
        # Wait: since dx >= 0, we want smallest dx >= 0 outside the intersection of all 4 excluded intervals!
        dy = y2 - y1
        c1, s1 = math.cos(th1), math.sin(th1)
        c2, s2 = math.cos(th2), math.sin(th2)
        co = c1 * c2 + s1 * s2
        so = s1 * c2 - c1 * s2
        r12 = 0.5 * (1.0 + abs(co) + abs(so))
        axes = [(c1, s1, r12), (-s1, c1, r12), (c2, s2, r12), (-s2, c2, r12)]
        # Overlap iff for ALL 4 axes: -r < dx*ax + dy*ay < r.
        # So overlap interval for dx is intersection of ( (-r - dy*ay)/ax, (r - dy*ay)/ax )!
        lo, hi = -1e9, 1e9
        for ax, ay, r in axes:
            if abs(ax) < 1e-12:
                if abs(dy * ay) >= r - 1e-12:
                    return 0.0  # already separated vertically!
                continue
            a = (-r - dy * ay) / ax
            b = (r - dy * ay) / ax
            if a > b:
                a, b = b, a
            lo = max(lo, a)
            hi = min(hi, b)
        if lo >= hi:
            return 0.0
        return max(0.0, hi)

    print('Strip width W | Const-Angle best pitch | ZigZag (+th,-th) pitch | Alternating (0, th) pitch | Smooth-Opt K=8 avg pitch')
    for W in [1.45, 1.50, 1.5355, 1.60, 1.6569, 1.7071, 1.75, 1.80, 1.8229, 1.88, 1.95]:
        # 1. Constant angle (same th, staggered y_bot / y_top)
        best_const = 9.0
        for deg in np.linspace(0, 45, 451):
            th = math.radians(deg)
            r = 0.5 * (abs(math.cos(th)) + abs(math.sin(th)))
            if 2 * r > W + 1e-9:
                continue
            # Check both straight (y1=y2=r) and staggered (y1=r, y2=W-r)
            d1 = min_pair_dx(th, r, th, r)
            d2 = min_pair_dx(th, r, th, W - r)
            # Also check 3rd square clearance: 2*d2 must clear sq0 vs sq2 (same y=r -> >= d1)
            pitch = max(d2, 0.5 * d1)
            best_const = min(best_const, min(d1, pitch))

        # 2. ZigZag (+th, -th) staggered top/bottom
        best_zz = 9.0
        for deg in np.linspace(0, 45, 451):
            th = math.radians(deg)
            r = 0.5 * (abs(math.cos(th)) + abs(math.sin(th)))
            if 2 * r > W + 1e-9:
                continue
            d12 = min_pair_dx(th, r, -th, W - r)
            d02 = min_pair_dx(th, r, th, r)
            pitch = max(d12, 0.5 * d02)
            best_zz = min(best_zz, pitch)

        # 3. Alternating (0 deg, th) or (th1, th2) staggered!
        best_alt = 9.0
        for d1 in np.linspace(0, 45, 91):
            t1 = math.radians(d1)
            r1 = 0.5 * (abs(math.cos(t1)) + abs(math.sin(t1)))
            if 2 * r1 > W + 1e-9:
                continue
            for d2 in np.linspace(-45, 45, 181):
                t2 = math.radians(d2)
                r2 = 0.5 * (abs(math.cos(t2)) + abs(math.sin(t2)))
                if 2 * r2 > W + 1e-9:
                    continue
                x12 = min_pair_dx(t1, r1, t2, W - r2)
                x23 = min_pair_dx(t2, W - r2, t1, r1)
                x13 = min_pair_dx(t1, r1, t1, r1)
                x24 = min_pair_dx(t2, W - r2, t2, W - r2)
                period = max(x12 + x23, x13, x24)
                best_alt = min(best_alt, 0.5 * period)

        # 4. General K=8 unconstrained angles + y's via Nelder-Mead/Powell on exact DP x-placement
        def eval_chain(params):
            K = 8
            ths = np.clip(params[:K], -math.pi/4, math.pi/4)
            ys_f = np.clip(params[K:], 0.0, 1.0)
            rs = 0.5 * (np.abs(np.cos(ths)) + np.abs(np.sin(ths)))
            if np.any(2 * rs > W):
                return 10.0 + 100.0 * float(np.maximum(0.0, 2 * rs - W).sum())
            ys = rs + ys_f * (W - 2 * rs)
            xs = np.zeros(K)
            for k in range(1, K):
                mx = 0.0
                for j in range(max(0, k - 3), k):
                    mx = max(mx, xs[j] + min_pair_dx(ths[j], ys[j], ths[k], ys[k]))
                xs[k] = mx
            return (xs[-1] + rs[-1] - (xs[0] - rs[0])) / K

        best_gen = best_alt
        rng = np.random.default_rng(42)
        for trial in range(12):
            if trial == 0:
                p0 = np.r_[np.linspace(-0.4, 0.4, 8), np.array([0, 1, 0, 1, 0, 1, 0, 1], float)]
            elif trial == 1:
                p0 = np.r_[np.full(8, 0.45), np.array([0, 1, 0, 1, 0, 1, 0, 1], float)]
            else:
                p0 = np.r_[rng.uniform(-0.7, 0.7, 8), rng.uniform(0, 1, 8)]
            res = minimize(eval_chain, p0, method='Powell', options={'maxiter': 80, 'ftol': 1e-5})
            if res.fun < best_gen:
                best_gen = float(res.fun)

        print(f'  W={W:6.4f}    | {best_const:22.5f} | {best_zz:22.5f} | {best_alt:25.5f} | {best_gen:24.5f}')

    # NOW TEST THE TRUE CHUNG-GRAHAM PHENOMENON:
    # A 1D strip of fixed width W = 1+f has area waste ~ O(L).
    # What about a CURVED WALL-TANGENT STRIP of varying thickness (or a 2D curved arch of thickness k)
    # where the boundary against the orth grid curves smoothly from angle th_start to th_end?
    # Let's compute the EXACT wasted area per square of a sheared oblique strip of width k_bar and shear sigma!
    print('\n=== EXACT SEAM-WASTE ANALYSIS OF SHEARED OBLIQUE SLABS (CHUNG-GRAHAM / PYTHAGOREAN GENERALIZATION) ===')
    # Consider a tilted lattice with a1 = (cos th, sin th), a2 = (-sin th + sig*cos th, cos th + sig*sin th).
    # Notice: det(a1, a2) = 1.000000 ALWAYS! Zero interior waste!!
    # The ONLY waste in a tilted slab is on its 2 side seams (against orth blocks) and 2 endcaps (against walls)!
    # Suppose the slab's left/right seam moves along vector a2 = (a2x, a2y).
    # For the seam to run PARALLEL to a rational orth staircase (p cols right per q rows up):
    #   Need a2x / a2y = p / q  (OR for an EXACT 1:1 row-locked seam: a2y = 1.0 => cos(th) + sig*sin(th) = 1 => sig = (1 - cos th)/sin th = tan(th/2)!!).
    # WAIT A SECOND!! CHECK THAT FORMULA!!
    # At sig = tan(th/2):
    #   a2y = cos(th) + tan(th/2)*sin(th) = 1.000000 EXACTLY FOR EVERY CONTINUOUS ANGLE theta!!
    #   a2x = -sin(th) + tan(th/2)*cos(th) = -tan(th/2)!!
    #   WAIT A MINUTE!! CHECK IF |sig| <= 1!! For ALL th in (-45, 45), |tan(th/2)| <= 0.4142 < 1!!
    #   SO EVERY SINGLE ANGLE theta HAS AN EXACT ZERO-GAP 1:1 ROW-LOCKED CONTINUOUS SHEAR LATTICE!!
    #   AND WHAT IS THE EXACT INTERLOCKING GAP BETWEEN THIS SLAB AND AN ORTH COLUMN AT EVERY SINGLE ROW y = j + 0.5?!
    print('EXACT 1:1 ROW-LOCKED SHEARED SLAB (sig = tan(th/2) => a2 = (-tan(th/2), 1.0), ZERO interior waste!):')
    for deg in [12, 15, 18, 20, 21.74, 22.62, 24, 26.565, 30, 35, 40, 43.6]:
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        sig = math.tan(0.5 * th)
        # Square at (0, 0, th) vs orth square at (dx, dy, 0).
        # At dy = 0 (same row!), min dx for non-overlap = 0.5 + 0.5*(c + s) = 0.5*(1 + c + s).
        # Wait: what if the orth row is shifted vertically by phase phi in [0, 1) relative to tilted row?
        # Let's compute the EXACT average x-gap per row between the orth staircase and the tilted seam!
        # Wait: each step j -> j+1 shifts the tilted square by dx_step = -tan(th/2), dy_step = 1.0!
        # Over q rows, the tilted seam drifts horizontally by -q * tan(th/2).
        # If tan(th/2) = p / q (rational!), the orth staircase steps left by p every q rows!
        # WAIT: EVEN BETTER! What if EVERY orth row slides independently in x by dx_row (1D sliding row, NOT locked to integer x-grid!)?
        # Then EACH orth row j kisses the tilted boundary at x_orth(j) = x_til(j) + min_dx(th, dy=phi)!!
        best_gap = 9.0
        best_phi = 0.0
        for phi in np.linspace(-0.5, 0.5, 101):
            # Orth at (dx, phi, 0) must not overlap ANY tilted square (j*(-sig), j, th) for j in {-1, 0, 1}!
            req_dx = 0.0
            for j in (-1, 0, 1):
                # relative vector from tilted(j) to orth: (dx + j*sig, phi - j)
                dy = phi - j
                # min dx_rel so (dx_rel, dy) separates tilted(th) and orth(0)
                d_rel = min_pair_dx(th, 0.0, 0.0, dy)
                req_dx = max(req_dx, d_rel - j * sig)
            # Excess width beyond exact unit area conservation:
            # Tilted center at x=0 occupies x in [-0.5*c..+0.5*c] on average; orth occupies [req_dx-0.5..req_dx+0.5].
            # Wait: exact seam waste per unit y = (req_dx - 0.5) - 0.5*(1/c? no, average width of tilted square along y=1 is 1.0?!)
            # Actually: a tilted square of area 1 has vertical pitch dy=1, so its average horizontal footprint is 1.0!
            # Its x-center is 0, so its right effective area-boundary is +0.5!
            # The orth square's left boundary is req_dx - 0.5!
            # THEREFORE: EXACT SEAM WASTED AREA PER UNIT LENGTH = (req_dx - 0.5) - 0.5 = req_dx - 1.0!!
            waste_per_row = req_dx - 1.0
            if waste_per_row < best_gap:
                best_gap = waste_per_row
                best_phi = phi
        # Compare against FLAT RECTANGULAR BRICK (no interlocking): flat seam requires 0.5*(c+s) + 0.5 - 1.0 = 0.5*(c+s-1)
        flat_waste = 0.5 * (c + s - 1.0)
        print(f'  th={deg:6.2f} deg (sig={sig:.4f}): FLAT seam waste={flat_waste:.4f}/row | '
              f'SAWTOOTH-INTERLOCK waste={best_gap:.4f}/row (at phi={best_phi:+.2f}) | SAVINGS={(flat_waste-best_gap):.4f}/row ({100*(1-best_gap/max(1e-9,flat_waste)):.1f}%!)')


def main():
    df = pd.read_csv(CSV_PATH)
    for n in [842, 491, 234, 499, 273, 332, 157]:
        sub = df[df.n == n]
        arr = sub[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, W, H = rect_bbox(arr)
        inspect_crystal_lattice(f'n={n}', q, max(float(W), float(H)))

    test_curved_strip_vs_constant()


if __name__ == '__main__':
    main()
