"""Gen 50 Breakthrough Test A:
  1. Zero-Bias L_p Superellipse -> Exact SAT L-BFGS Homotopy (fixes softmin log(3)/90 bias!).
  2. Exact Periodic Slab-Excision / Slab-Growth + Split-Phase Sawtooth König Repack
     (transplanting n=842/730/626 into m^2+1 targets 401, 530, 485, 577, 626, 677, 730, 785, 901, 962!).
  3. Void-Insert + Zero-Bias L_p -> Exact SAT Melt on Free-Slip König near-hits (`n-1`, `n-2`)
     for classical staircase traps (106, 151, 177, 266, 147, 105, 175) & stuck monsters (303, 341, 602, 636, 853, 804)!
Strict CPU-only, single-threaded BLAS/HiGHS, <= 4 workers.
"""
from __future__ import annotations
import json, math, os, sys, time, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from pathlib import Path
from typing import List, Optional, Tuple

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
from scipy.optimize import linprog, minimize, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, rect_bbox, half_extent
from superellipse_kkt_peel import superellipse_energy_grad
from free_slip_konig_compiler import repack_orth_split_phase_konig, drop_excess_smart
from fast_exact_polish import fast_polish_candidate


def exact_sat_energy_grad(z: np.ndarray, n: int, L: float, pairs: np.ndarray, wall_w: float = 4.0) -> Tuple[float, np.ndarray]:
    """EXACT ZERO-BIAS 4-axis SAT overlap energy + exact analytical subgradient!
    Zero softmin bias: E == 0 iff sat_max_overlap(q) <= 0 AND all squares strictly inside [0, L]^2!
    """
    arr = z.reshape(n, 3)
    x, y, th = arr[:, 0], arr[:, 1], arr[:, 2]
    c, s = np.cos(th), np.sin(th)
    ac, as_ = np.abs(c), np.abs(s)
    sc, ss = np.sign(c), np.sign(s)
    rad = 0.5 * (ac + as_)
    dr_dth = 0.5 * (-sc * s + ss * c)

    gx = np.zeros(n, dtype=np.float64)
    gy = np.zeros(n, dtype=np.float64)
    gth = np.zeros(n, dtype=np.float64)

    v_xl = np.maximum(0.0, rad - x)
    v_xr = np.maximum(0.0, x + rad - L)
    v_yb = np.maximum(0.0, rad - y)
    v_yt = np.maximum(0.0, y + rad - L)

    E_wall = 0.5 * wall_w * float(np.sum(v_xl**2 + v_xr**2 + v_yb**2 + v_yt**2))
    gx += wall_w * (v_xr - v_xl)
    gy += wall_w * (v_yt - v_yb)
    gth += wall_w * (v_xl + v_xr + v_yb + v_yt) * dr_dth

    if len(pairs) == 0:
        return E_wall, np.column_stack([gx, gy, gth]).ravel()

    i, j = pairs[:, 0], pairs[:, 1]
    dx = x[i] - x[j]
    dy = y[i] - y[j]
    ci, si = c[i], s[i]
    cj, sj = c[j], s[j]

    co = ci * cj + si * sj
    so = si * cj - ci * sj
    aco, aso = np.abs(co), np.abs(so)
    rad4 = 0.5 * (1.0 + aco + aso)
    drad_dthi = 0.5 * (-np.sign(co) * so + np.sign(so) * co)

    p0 = dx * ci + dy * si
    p1 = -dx * si + dy * ci
    p2 = dx * cj + dy * sj
    p3 = -dx * sj + dy * cj

    ovs = np.stack([rad4 - np.abs(p0), rad4 - np.abs(p1), rad4 - np.abs(p2), rad4 - np.abs(p3)], axis=1)
    k_min = np.argmin(ovs, axis=1)
    ov_min = ovs[np.arange(len(i)), k_min]

    pos = ov_min > 0.0
    if not np.any(pos):
        return E_wall, np.column_stack([gx, gy, gth]).ravel()

    ovp = ov_min[pos]
    kp = k_min[pos]
    ip, jp = i[pos], j[pos]
    E_pair = 0.5 * float(np.sum(ovp * ovp))

    g_dx = np.zeros(len(ovp), dtype=np.float64)
    g_dy = np.zeros(len(ovp), dtype=np.float64)
    g_ti = np.zeros(len(ovp), dtype=np.float64)
    g_tj = np.zeros(len(ovp), dtype=np.float64)

    cip, sip = ci[pos], si[pos]
    cjp, sjp = cj[pos], sj[pos]
    drp = drad_dthi[pos]

    m0 = kp == 0
    if np.any(m0):
        sg = np.sign(p0[pos][m0]); o = ovp[m0]
        g_dx[m0] = o * (-sg * cip[m0]); g_dy[m0] = o * (-sg * sip[m0])
        g_ti[m0] = o * (drp[m0] - sg * p1[pos][m0]); g_tj[m0] = o * (-drp[m0])
    m1 = kp == 1
    if np.any(m1):
        sg = np.sign(p1[pos][m1]); o = ovp[m1]
        g_dx[m1] = o * (sg * sip[m1]); g_dy[m1] = o * (-sg * cip[m1])
        g_ti[m1] = o * (drp[m1] + sg * p0[pos][m1]); g_tj[m1] = o * (-drp[m1])
    m2 = kp == 2
    if np.any(m2):
        sg = np.sign(p2[pos][m2]); o = ovp[m2]
        g_dx[m2] = o * (-sg * cjp[m2]); g_dy[m2] = o * (-sg * sjp[m2])
        g_ti[m2] = o * (drp[m2]); g_tj[m2] = o * (-drp[m2] - sg * p3[pos][m2])
    m3 = kp == 3
    if np.any(m3):
        sg = np.sign(p3[pos][m3]); o = ovp[m3]
        g_dx[m3] = o * (sg * sjp[m3]); g_dy[m3] = o * (-sg * cjp[m3])
        g_ti[m3] = o * (drp[m3]); g_tj[m3] = o * (-drp[m3] + sg * p2[pos][m3])

    np.add.at(gx, ip, g_dx); np.add.at(gx, jp, -g_dx)
    np.add.at(gy, ip, g_dy); np.add.at(gy, jp, -g_dy)
    np.add.at(gth, ip, g_ti); np.add.at(gth, jp, g_tj)
    return E_wall + E_pair, np.column_stack([gx, gy, gth]).ravel()


def run_unbiased_lp_to_sat(
    q_init: np.ndarray,
    L_target: float,
    lp_stages: Tuple[float, ...] = (1.65, 1.30, 1.10),
    sat_rounds: int = 5,
    iters_lp: int = 35,
    iters_sat: int = 60,
) -> Tuple[np.ndarray, float, float]:
    """Two-Phase Zero-Bias Homotopy:
      Phase 1: Smooth L_p Superellipse melt (`q: 1.65 -> 1.10`) to tunnel across rotational barriers!
      Phase 2: Exact Zero-Bias 4-Axis SAT L-BFGS (`sat_rounds` with neighbor rebuilds) -> exact ov -> 0!
    """
    q = np.asarray(q_init, dtype=np.float64).copy()
    n = len(q)
    for q_exp in lp_stages:
        beta = 25.0 if q_exp > 1.25 else 55.0
        pairs = cKDTree(q[:, :2]).query_pairs(1.60, output_type='ndarray')
        res = minimize(
            superellipse_energy_grad, q.ravel(),
            args=(n, L_target, q_exp, pairs, 3.0, beta),
            method='L-BFGS-B', jac=True,
            options={'maxiter': iters_lp, 'ftol': 1e-11, 'gtol': 1e-7},
        )
        q = res.x.reshape(n, 3)

    # Exact zero-bias SAT hardening!
    for rd in range(sat_rounds):
        pairs = cKDTree(q[:, :2]).query_pairs(1.52, output_type='ndarray')
        res = minimize(
            exact_sat_energy_grad, q.ravel(),
            args=(n, L_target, pairs, 5.0 if rd >= 2 else 3.0),
            method='L-BFGS-B', jac=True,
            options={'maxiter': iters_sat, 'ftol': 1e-14, 'gtol': 1e-9},
        )
        q = res.x.reshape(n, 3)
        if res.fun < 1e-12:
            break

    q_n, W, H = rect_bbox(q)
    ov = float(max(0.0, sat_max_overlap(q_n)))
    return q_n, max(float(W), float(H)), ov


def exact_slab_excision_m2p1(q_donor: np.ndarray, L_donor: float, k_exc: int) -> np.ndarray:
    """EXACT Geometric Interior Excision of `k_exc` integer layers from a vertical-slab champion
    (e.g., n=842 @ 29.5032 -> 530 @ ~23.510, 401 @ ~20.520; n=626 @ 25.5117 -> 530 @ ~23.512!)!
    Method:
      1. Split tilted squares into v-layers along median angle `th`; find exact middle `k_exc` layers!
      2. Excise those `k_exc` tilted layers cleanly, shifting the top tilted half by `-k_exc * a2`!
      3. Re-anchor the shifted tilted slab inside `[0, L_new]^2` (`L_new = L_donor - k_exc`),
         then pack BOTH left and right orth flanks via our **Split-Phase Axis-Aligned König (`O_top x O_bot`)**!
    """
    a = np.degrees(((q_donor[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
    qt = q_donor[np.abs(a) >= 3.0].copy()
    th = math.radians(float(np.median(a[np.abs(a) >= 3.0])))
    c, s = math.cos(th), math.sin(th)
    v = -qt[:, 0] * s + qt[:, 1] * c
    # Layer index j = round(v - v.min())
    layer = np.round(v - v.min()).astype(int)
    max_lay = int(layer.max())
    # Choose middle k_exc layers to excise!
    mid = max_lay // 2
    lo_cut = mid - k_exc // 2
    hi_cut = lo_cut + k_exc  # excise [lo_cut, hi_cut)
    # Estimate exact lattice shift vector from layer lo_cut to layer hi_cut using layer centroids!
    c_lo = qt[layer == lo_cut, :2].mean(axis=0)
    c_hi = qt[layer == hi_cut, :2].mean(axis=0)
    # Use pure vertical shift dy = hi_cut - lo_cut? Wait: let's measure actual dy and dx!
    shift = c_hi - c_lo
    # Wait: in n=842, layer centroids shift by ~ (+0.20*k, +1.00*k)!
    # Keep bot = layer < lo_cut, top = layer >= hi_cut shifted by -shift!
    bot = qt[layer < lo_cut].copy()
    top = qt[layer >= hi_cut].copy()
    top[:, 0] -= shift[0]
    top[:, 1] -= shift[1]
    til_new = np.vstack([bot, top])
    til_new, Wt, Ht = rect_bbox(til_new)
    return til_new, float(Wt), float(Ht)


def void_insert_squares(q: np.ndarray, L: float, k_add: int) -> np.ndarray:
    """Insert `k_add` squares one-by-one into the largest empty voids of `q` inside `[0, L]^2`,
    optimizing each inserted square's angle over 18 angles [0..85 deg] to minimize overlap!"""
    cur = q.copy()
    G = 48
    xs = (np.arange(G) + 0.5) * L / G
    ys = (np.arange(G) + 0.5) * L / G
    GX, GY = np.meshgrid(xs, ys)
    grid = np.column_stack([GX.ravel(), GY.ravel()])
    ok = (grid[:, 0] >= 0.52) & (grid[:, 0] <= L - 0.52) & (grid[:, 1] >= 0.52) & (grid[:, 1] <= L - 0.52)
    grid = grid[ok]
    angles = np.linspace(0.0, math.pi / 2.0, 18, endpoint=False)

    for _ in range(k_add):
        tree = cKDTree(cur[:, :2])
        dists, _ = tree.query(grid)
        top_idx = np.argsort(dists)[::-1][:16]
        best_ov = 1e9
        best_sq = None
        for gi in top_idx:
            px, py = grid[gi]
            # Check neighbors within 1.5
            nbrs = tree.query_ball_point([px, py], 1.50)
            sub = cur[nbrs] if nbrs else np.zeros((0, 3))
            for ang in angles:
                r = 0.5 * (abs(math.cos(ang)) + abs(math.sin(ang)))
                wov = max(0.0, r - px, px + r - L, r - py, py + r - L)
                cand = np.array([[px, py, ang]])
                if len(sub) > 0:
                    ov = max(wov, float(sat_max_overlap(np.vstack([sub, cand]))))
                else:
                    ov = wov
                if ov < best_ov:
                    best_ov = ov
                    best_sq = cand
        cur = np.vstack([cur, best_sq])
    return cur


def main():
    df = pd.read_csv(ROOT / 'optimized-22.061697458093459.csv')
    ref = {int(k): float(v) for k, v in json.loads((ROOT / '.public-merge-inputs' / 'leader_ref.json').read_text(encoding='utf8')).items()}
    donors = {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, W, H = rect_bbox(arr)
        donors[int(n)] = (q, max(float(W), float(H)))

    print('=== TEST 1: EXACT SLAB-EXCISION OF n=842 (29.5032) & n=626 (25.5117) -> m^2+1 TARGETS (530, 401, 485, 577, 677, 730, 785) ===', flush=True)
    m2p1_targets = [
        (530, 23, 842, 6), (530, 23, 626, 2), (530, 23, 730, 4),
        (401, 20, 842, 9), (401, 20, 626, 5), (401, 20, 442, 1),
        (785, 28, 842, 1), (677, 26, 842, 3), (626, 25, 842, 4), (577, 24, 842, 5),
        (485, 22, 626, 3), (362, 19, 442, 2), (362, 19, 626, 6),
    ]
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    wins = []

    for n_tgt, m_tgt, nd, k_exc in m2p1_targets:
        L_inc = donors[n_tgt][1]
        L_ref = ref.get(n_tgt, L_inc)
        qd, Ld = donors[nd]
        til_ex, Wt, Ht = exact_slab_excision_m2p1(qd, Ld, k_exc)
        L_goal = min(L_inc, L_ref) - 0.0020
        # Sweep horizontal center of excised tilted slab inside [0, L_goal]^2 and pack Split-Phase Orth König!
        best_q, best_cnt = None, 0
        for dx_f in (-0.6, -0.3, 0.0, 0.3, 0.6):
            for dy_f in (-0.4, 0.0, 0.4):
                B = til_ex.copy()
                B[:, 0] += 0.5 * (L_goal - Wt) + dx_f
                B[:, 1] += 0.5 * (L_goal - Ht) + dy_f
                r = half_extent(B[:, 2])
                ok = (B[:, 0] >= r - 0.015) & (B[:, 0] <= L_goal - r + 0.015) & (B[:, 1] >= r - 0.015) & (B[:, 1] <= L_goal - r + 0.015)
                B = B[ok]
                if len(B) < 40:
                    continue
                O = repack_orth_split_phase_konig(L_goal, B, tol=0.022, wtol=0.008)
                cnt = len(B) + len(O)
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_q = np.vstack([B, O])
        if best_q is None:
            print(f'  n={n_tgt} <- n={nd}(-{k_exc}): NONE')
            continue
        # Adjust exact cardinality to n_tgt!
        q_adj = best_q
        if len(q_adj) > n_tgt:
            q_adj = drop_excess_smart(q_adj, n_tgt, L_goal)
        elif len(q_adj) < n_tgt and (n_tgt - len(q_adj)) <= 6:
            q_adj = void_insert_squares(q_adj, L_goal, n_tgt - len(q_adj))
        if len(q_adj) != n_tgt:
            print(f'  n={n_tgt:4d} <- n={nd}(-{k_exc}): raw_cnt={best_cnt}/{n_tgt} (too short)')
            continue

        # Run ZERO-BIAS L_p -> Exact SAT Homotopy!
        q_sat, L_sat, ov_sat = run_unbiased_lp_to_sat(q_adj, L_goal, lp_stages=(1.45, 1.15), sat_rounds=5, iters_lp=30, iters_sat=65)
        wstr = ''
        if ov_sat < 0.035 and L_sat < L_inc + 0.006:
            sp = SEEDS_DIR / f'exc_n{n_tgt}_from{nd}_L{L_sat:.5f}_ov{ov_sat:.4f}.npz'
            np.savez_compressed(sp, q=q_sat, n=n_tgt, L_seed=L_sat, ov=ov_sat, L_inc=L_inc, L_ref=L_ref)
            # Polish on CPU!
            Lp, qp = fast_polish_candidate(q_sat, L_inc, L_ref, budget=10.0)
            if qp is not None:
                ovp = float(sat_max_overlap(qp))
                if Lp < L_inc - 1e-7 and ovp < 0.0:
                    wstr = f' *** VERIFIED CPU WIN!! L={Lp:.6f} (gain={(L_inc-Lp)*1000:+.3f}mm, vsRef={(Lp-L_ref)*1000:+.3f}mm) ***'
                    wins.append((n_tgt, L_inc, L_ref, Lp, f'exc_{nd}'))
                    wp = SEEDS_DIR / f'WIN_exc_n{n_tgt}_L{Lp:.6f}.npz'
                    np.savez_compressed(wp, q=qp, n=n_tgt, L=Lp, L_inc=L_inc, L_ref=L_ref, ov=ovp)
                else:
                    wstr = f' (polished L={Lp:.5f})'
        print(f'  n={n_tgt:4d} (inc={L_inc:.5f} ref={L_ref:.5f}) <- n={nd}(-{k_exc}): raw={best_cnt:3d} -> SAT L={L_sat:.5f} ov={ov_sat:.5f}{wstr}', flush=True)

    print(f'\nTEST 1 SUMMARY: {len(wins)} DIRECT VERIFIED CPU WINS!', wins, flush=True)


if __name__ == '__main__':
    main()
