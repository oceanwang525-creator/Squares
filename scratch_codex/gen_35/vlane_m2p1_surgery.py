"""Gen 35 Breakthrough Weapon: Analytical Brick-Wall Interior v-Lane Excision/Insertion Surgery
for the m^2+1 Continuum Family (n=401, 530, 577, 626, 677, 785, 842, 901, 962)!

Mathematical Discovery:
  Real world-record m^2+1 solutions (442, 577, 626, 730, 842) consist of a vertical tilted
  crystal slab of width w_s in 14..18 at ~21.0..21.9 deg made of parallel brick-wall v-lanes
  (v_res = 0.003, u_res = 0.25) with periodic lengths [..., 11, 11, 12, 12, ...].
  A brick-wall half-step shift (du = -0.5*s, dv = -1*s) produces:
    dx = -0.093 (keeps vertical slab walls aligned!)
    dy = -1.114 (exceeds -1.000, giving +0.114 slack to tune theta and shrink L by 3-6mm!)

Constructs exact-cardinality m_tgt^2 + 1 seeds from ALL donor slabs via (du, dv) v-lane
excision/insertion + slight angle tuning dtheta -> RTX 5090 B=512 Masked-Seam Melt + Crush +
2-Stage FP64 varL -> Parallel CPU Exact infeasible_corner_sqp / IPM / Sparse SOC ->
Official 1000x2 Dual Certification & L-Shell Cascade!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
sys.path[:0] = [str(HERE), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, rect_bbox, half_extent, sat_max_overlap, sat_total_penalty, make_brick
from fault_dp_engine import _greedy_delete_overlaps
from cert_publish import CertifiedBookManager


def _center_rect(arr: np.ndarray) -> Tuple[np.ndarray, float, float]:
    q = np.asarray(arr, dtype=np.float64).copy()
    h = half_extent(q[:, 2])
    xmin, xmax = float((q[:, 0] - h).min()), float((q[:, 0] + h).max())
    ymin, ymax = float((q[:, 1] - h).min()), float((q[:, 1] + h).max())
    q[:, 0] -= 0.5 * (xmin + xmax)
    q[:, 1] -= 0.5 * (ymin + ymax)
    q[:, 2] = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    return q, xmax - xmin, ymax - ymin


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [str(HERE), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]
    import warnings as _wmod
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wmod.catch_warnings():
        _wmod.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success


def _polish_worker(task: Tuple[int, np.ndarray, float, float, str]) -> Tuple[int, float, Optional[np.ndarray], str]:
    n, q_in, L_inc, L_ref, tag = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from infeasible_corner_sqp import solve_infeasible_sqp
        from family_bricks import sat_max_overlap as _smo

        best_q, best_L = None, 1e9
        q = q_in.copy()
        ov0 = float(_smo(q))
        if ov0 > 1e-10 and ov0 < 0.045:
            q_sqp = solve_infeasible_sqp(
                q, max(L_ref, L_inc - 0.002), steps=40, budget=18.0,
                max_rad=0.002, initial_radius=0.001, finish=True,
            )
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                qc, Lc = _precision_clearance(q_sqp)
                if float(_smo(qc)) < 0.0 and Lc < best_L:
                    best_q, best_L = qc, float(Lc)
                    q = qc

        qc0, Lc0 = _precision_clearance(q)
        if float(_smo(qc0)) < 0.0 and Lc0 < best_L:
            best_q, best_L = qc0, float(Lc0)

        if best_q is not None and best_L < L_inc + 0.0045:
            fp, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
            if qp is not None:
                qc2, Lc2 = _precision_clearance(qp)
                if float(_smo(qc2)) < 0.0 and Lc2 < best_L:
                    best_q, best_L = qc2, float(Lc2)

        if best_q is not None and best_L < L_inc + 0.0025:
            qs = run_sparse_soc(best_q, steps=40, budget=20.0, initial_radius=0.0004, max_rad=0.0012, finish=True)
            if qs is not None:
                qsc, Lsc = _precision_clearance(qs)
                if float(_smo(qsc)) < 0.0 and Lsc < best_L:
                    best_q, best_L = qsc, float(Lsc)
            if best_L < L_inc - 1e-9:
                qs2 = run_sparse_soc(best_q, steps=48, budget=25.0, initial_radius=0.0005, max_rad=0.0016, finish=True)
                if qs2 is not None:
                    qsc2, Lsc2 = _precision_clearance(qs2)
                    if float(_smo(qsc2)) < 0.0 and Lsc2 < best_L:
                        best_q, best_L = qsc2, float(Lsc2)
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def standardize_vertical_slab(arr: np.ndarray) -> Tuple[np.ndarray, float, float, int, int, int]:
    """Orient an m^2+1 packing so the tilted slab spans vertically along y, with median tilt th > 0.
    Returns (q [0,L]x[0,L], L, th_pos, m, L_cols, R_cols).
    """
    q, W, H = rect_bbox(arr)
    q[:, 2] = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    L = max(W, H)
    m = int(math.floor(L))
    a = q[:, 2]
    tilt = np.abs(a) >= 0.035
    he = half_extent(a)
    xw = float((q[tilt, 0] + he[tilt]).max() - (q[tilt, 0] - he[tilt]).min())
    yw = float((q[tilt, 1] + he[tilt]).max() - (q[tilt, 1] - he[tilt]).min())
    if xw > yw:
        # Transpose so tall dimension is along y!
        q = q[:, [1, 0, 2]].copy()
        q[:, 2] = -q[:, 2]
        q, W, H = rect_bbox(q)
    a = q[:, 2]
    tilt = np.abs(a) >= 0.035
    th = float(np.median(a[tilt]))
    if th < 0:
        q[:, 0] = L - q[:, 0]
        q[:, 2] = -q[:, 2]
        q, W, H = rect_bbox(q)
        th = -th
    he = half_extent(q[:, 2])
    x0 = float((q[tilt, 0] - he[tilt]).min())
    x1 = float((q[tilt, 0] + he[tilt]).max())
    L_cols = int(math.floor(x0 + 1e-4))
    R_cols = int(math.floor(L - x1 + 1e-4))
    return q, L, th, m, L_cols, R_cols


def build_vlane_surgery_seeds(
    q_src_raw: np.ndarray,
    m_src: int,
    m_tgt: int,
    L_tgt: float,
    rng: np.random.Generator,
) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    """Construct exact-cardinality (m_tgt^2 + 1) seeds by excising/inserting |dm| brick-wall v-lanes
    from a real m_src^2 + 1 packing!
    """
    dm = m_tgt - m_src  # negative = shrink (excise lanes), positive = grow (insert lanes)
    if dm == 0 or abs(dm) > 4:
        return []
    n_tgt = m_tgt * m_tgt + 1
    q, L_src, th, m_chk, L_cols, R_cols = standardize_vertical_slab(q_src_raw)
    assert m_chk == m_src
    w_slab = m_src - L_cols - R_cols
    if w_slab > m_tgt:
        return []

    a = q[:, 2]
    tilt_mask = np.abs(a) >= 0.035
    # Pure orthogonal flanking columns (outside [L_cols, L_src - R_cols])
    in_slab_x = (q[:, 0] >= L_cols + 0.01) & (q[:, 0] <= L_src - R_cols - 0.01)
    slab_all = q[in_slab_x].copy()
    slab_all[:, 0] -= float(L_cols)  # slab now lives in [0, w_slab + f_src] x [0, L_src]
    W_slab_src = L_src - L_cols - R_cols

    s_tilt = np.abs(slab_all[:, 2]) >= 0.035
    qt = slab_all[s_tilt]
    qo = slab_all[~s_tilt]
    c, s = math.cos(th), math.sin(th)
    u = qt[:, 0] * c + qt[:, 1] * s
    v = -qt[:, 0] * s + qt[:, 1] * c
    v_min = float(v.min())
    v_idx = np.round(v - v_min).astype(int)
    n_lanes = int(v_idx.max()) + 1

    # Also compute v coordinate of orth squares inside the slab so we split them cleanly at the same cut!
    vo = -qo[:, 0] * s + qo[:, 1] * c - v_min

    # Number of lanes to remove/insert: try dk = |dm| and |dm|+1 (or |dm|-1 if |dm|>=2)
    dk_opts = sorted(set([max(1, abs(dm)), abs(dm) + 1]))
    f_tgt = L_tgt - m_tgt
    W_slab_tgt = w_slab + f_tgt

    seeds = []
    # Pick interior cut lanes (well away from top/bottom tapered caps)
    cut_positions = sorted(set([
        max(5, n_lanes // 2 - 2),
        max(5, n_lanes // 2),
        min(n_lanes - 6, n_lanes // 2 + 2),
    ]))

    for dk in dk_opts:
        if dk >= n_lanes - 8:
            continue
        # Brick-wall shift options along u: half-step and integer-step!
        du_opts = (-0.5 * dk, 0.0, -1.0 * dk) if dm < 0 else (0.5 * dk, 0.0, 1.0 * dk)
        for k_cut in cut_positions:
            for du in du_opts:
                # Vector shift of upper crystal half in (x, y)
                dv_s = -float(dk) if dm < 0 else float(dk)
                dx_sh = du * c - dv_s * s
                dy_sh = du * s + dv_s * c

                if dm < 0:
                    # EXCISE lanes k_cut .. k_cut + dk - 1
                    keep_t = (v_idx < k_cut) | (v_idx >= k_cut + dk)
                    qt_new = qt[keep_t].copy()
                    above_t = v_idx[keep_t] >= k_cut + dk
                    qt_new[above_t, 0] += dx_sh
                    qt_new[above_t, 1] += dy_sh
                    # Cut y coordinate for interior orth triangles
                    y_cut = float(np.median(qt[(v_idx >= k_cut) & (v_idx < k_cut + dk), 1]))
                    qo_new = qo.copy()
                    # Drop orth squares inside the excised band [y_cut - 0.5*|dm|, y_cut + 0.5*|dm|]
                    in_band = np.abs(qo_new[:, 1] - y_cut) < 0.5 * abs(dm)
                    qo_new = qo_new[~in_band]
                    above_o = qo_new[:, 1] >= y_cut
                    qo_new[above_o, 1] += float(dm)  # exact integer row shift for orth squares!
                else:
                    # INSERT dk cloned lanes from k_cut .. k_cut + dk - 1!
                    clone_mask = (v_idx >= k_cut) & (v_idx < k_cut + dk)
                    if not np.any(clone_mask):
                        continue
                    qt_above = qt[v_idx >= k_cut].copy()
                    qt_below = qt[v_idx < k_cut].copy()
                    qt_clone = qt[clone_mask].copy()
                    # Shift upper half by (dx_sh, dy_sh)
                    qt_above[:, 0] += dx_sh
                    qt_above[:, 1] += dy_sh
                    # Shift clone halfway if needed? Wait: clone sits right at k_cut..k_cut+dk-1, above starts at k_cut+dk!
                    qt_new = np.vstack([qt_below, qt_clone, qt_above])
                    y_cut = float(np.median(qt[clone_mask, 1]))
                    qo_above = qo[qo[:, 1] >= y_cut].copy()
                    qo_below = qo[qo[:, 1] < y_cut].copy()
                    qo_above[:, 1] += float(dm)
                    qo_new = np.vstack([qo_below, qo_above])

                slab_comb = np.vstack([qt_new, qo_new]) if len(qo_new) else qt_new
                # Re-center slab vertically inside [0, L_tgt] and horizontally inside [0, W_slab_tgt]
                he_s = half_extent(slab_comb[:, 2])
                xmin, xmax = float((slab_comb[:, 0] - he_s).min()), float((slab_comb[:, 0] + he_s).max())
                ymin, ymax = float((slab_comb[:, 1] - he_s).min()), float((slab_comb[:, 1] + he_s).max())
                slab_comb[:, 0] -= xmin
                slab_comb[:, 1] -= ymin
                W_cur, H_cur = xmax - xmin, ymax - ymin
                # Gentle affine fit if slightly oversized (so wall violations start small)
                if W_cur > W_slab_tgt:
                    slab_comb[:, 0] *= (W_slab_tgt - 1.0) / max(1.0, W_cur - 1.0)
                    slab_comb[:, 0] -= float((slab_comb[:, 0] - he_s).min())
                if H_cur > L_tgt:
                    slab_comb[:, 1] *= (L_tgt - 1.0) / max(1.0, H_cur - 1.0)
                    slab_comb[:, 1] -= float((slab_comb[:, 1] - he_s).min())

                # Exact slab target cardinality = w_slab * m_tgt + 1!
                n_slab_tgt = w_slab * m_tgt + 1
                diff = len(slab_comb) - n_slab_tgt
                if abs(diff) > 10:
                    continue
                if diff > 0:
                    slab_comb = _greedy_delete_overlaps(slab_comb, diff, focus_xy=(0.5 * W_slab_tgt, 0.5 * L_tgt))
                elif diff < 0:
                    # Insert |diff| orthogonal squares at maximum-clearance void spots inside slab!
                    need = -diff
                    gx = np.linspace(0.55, W_slab_tgt - 0.55, 40)
                    gy = np.linspace(0.55, L_tgt - 0.55, 60)
                    XX, YY = np.meshgrid(gx, gy)
                    pts_g = np.column_stack([XX.ravel(), YY.ravel()])
                    cur_s = slab_comb.copy()
                    for _ in range(need):
                        d_v, _ = cKDTree(cur_s[:, :2]).query(pts_g, k=1)
                        bi = int(np.argmax(d_v))
                        ang_i = 0.0 if (pts_g[bi, 0] < 2.2 or pts_g[bi, 0] > W_slab_tgt - 2.2) else th
                        cur_s = np.vstack([cur_s, [[pts_g[bi, 0], pts_g[bi, 1], ang_i]]])
                    slab_comb = cur_s

                assert len(slab_comb) == n_slab_tgt
                # Pad with (m_tgt - w_slab) pure orthogonal flanking columns on left & right!
                n_flank = m_tgt - w_slab
                n_flank_L = min(L_cols, n_flank)
                n_flank_R = n_flank - n_flank_L
                slab_placed = slab_comb.copy()
                slab_placed[:, 0] += float(n_flank_L)
                parts = [slab_placed]
                if n_flank_L > 0:
                    fl = [(i + 0.5, j + 0.5 + 0.5 * f_tgt, 0.0) for i in range(n_flank_L) for j in range(m_tgt)]
                    parts.append(np.asarray(fl, dtype=np.float64))
                if n_flank_R > 0:
                    fr = [(L_tgt - 0.5 - i, j + 0.5 + 0.5 * f_tgt, 0.0) for i in range(n_flank_R) for j in range(m_tgt)]
                    parts.append(np.asarray(fr, dtype=np.float64))
                full = np.vstack(parts)
                assert len(full) == n_tgt
                full, _, _ = _center_rect(full)

                # Melt mask: freeze pure flanking orth columns (except border 1.5), melt seam + slab borders!
                x_s0 = -0.5 * L_tgt + n_flank_L
                x_s1 = x_s0 + W_slab_tgt
                y_cut_c = y_cut - 0.5 * L_src
                msk = np.zeros(n_tgt, dtype=np.uint8)
                in_slab_m = (full[:, 0] >= x_s0 - 1.2) & (full[:, 0] <= x_s1 + 1.2)
                near_cut = np.abs(full[:, 1] - y_cut_c) < 4.5
                near_edge = (np.abs(full[:, 0] - x_s0) < 2.2) | (np.abs(full[:, 0] - x_s1) < 2.2) | (np.abs(full[:, 1]) > 0.5 * L_tgt - 2.5)
                msk[in_slab_m & (near_cut | near_edge)] = 1
                if int(msk.sum()) < 40:
                    msk[in_slab_m] = 1

                p0 = float(sat_total_penalty(full))
                ov_m = float(sat_max_overlap(full))
                tag = f'VL_m{m_src}to{m_tgt}_dk{dk}_k{k_cut}_du{du:+.1f}_d{diff:+d}'
                seeds.append((p0 + 0.5 * ov_m, full, msk, th, tag))

    seeds.sort(key=lambda x: x[0])
    return [(x[1], x[2], x[3], x[4]) for x in seeds[:16]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true', help='CPU-only seed generation test (no GPU)')
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()

    t0 = time.monotonic()
    mgr = CertifiedBookManager()
    rng = np.random.default_rng(3501)

    # Target m^2+1 groups & their best adjacent donor m_src!
    attack_plan = [
        (20, [21, 24]),          # #4 n=401 (20.5322 -> ref 20.5261, -6.09mm!)
        (23, [24, 25, 21, 27]),  # #9 n=530 (23.5231 -> ref 23.5173, -5.84mm! + cascades to 577!)
        (28, [29, 27, 25]),      # n=785 (28.5091 -> ref 28.5059, -3.18mm!)
        (26, [27, 25, 24, 29]),  # n=677 (26.5117 -> ref 26.5103, -1.42mm!)
        (29, [27, 28, 25]),      # n=842 (29.5032 -> ref 29.5021, -1.10mm! + cascades to 901, 962!)
        (25, [24, 27, 28]),      # n=626 (25.5117 -> ref 25.5111, -0.64mm!)
        (24, [25, 27, 21]),      # n=577 (24.5183 -> ref 24.5173, -0.97mm!)
    ]

    all_seeds: Dict[int, List[Tuple[np.ndarray, np.ndarray, float, str]]] = {}
    for m_tgt, donor_ms in attack_plan:
        n_tgt = m_tgt * m_tgt + 1
        L_inc = mgr.Ls[n_tgt]
        L_ref = mgr.ref[n_tgt]
        bag = []
        for m_src in donor_ms:
            n_src = m_src * m_src + 1
            bag.extend(build_vlane_surgery_seeds(mgr.gs[n_src], m_src, m_tgt, L_ref + 0.001, rng))
        # Sort by initial SAT penalty + max overlap
        bag.sort(key=lambda x: sat_total_penalty(x[0]) + sat_max_overlap(x[0]))
        all_seeds[m_tgt] = bag[:24]
        best_info = f'pen0={sat_total_penalty(bag[0][0]):.4f} ov={sat_max_overlap(bag[0][0]):.4f} [{bag[0][3]}]' if bag else 'NONE'
        print(f'm={m_tgt} (n={n_tgt:3d}, inc={L_inc:.6f}, ref={L_ref:.6f}): {len(all_seeds[m_tgt]):2d} v-lane seeds | best: {best_info}', flush=True)

    if args.dry:
        print('Dry run complete.')
        return

    from family_gpu import FamilyGPUEngine
    from gpu_engine import normalize_pose
    feng = FamilyGPUEngine()
    from dp_melt_5090 import gpu_deep_melt_and_screen
    wins_log = []

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for m_tgt, _ in attack_plan:
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            n = m_tgt * m_tgt + 1
            seeds = all_seeds[m_tgt]
            if not seeds:
                continue
            L_inc = mgr.Ls[n]
            L_ref = mgr.ref[n]
            p_inc = normalize_pose(mgr.gs[n])

            print(f'\n=== V-LANE SURGERY ASSAULT n={n} ({m_tgt}^2+1) | inc={L_inc:.6f} ref={L_ref:.6f} ===', flush=True)
            t_g = time.monotonic()
            gpu_res = gpu_deep_melt_and_screen(feng, seeds, p_inc, L_inc, L_ref, B=512)
            best_gL = gpu_res[0][0] if gpu_res else 1e9
            print(f'  GPU ({time.monotonic()-t_g:.1f}s) best_L={best_gL:.6f} (dL={L_inc-best_gL:+.6f}) [{gpu_res[0][2] if gpu_res else "NONE"}]', flush=True)

            cpu_jobs = []
            for Lg, qg, tg in gpu_res[:12]:
                if Lg < L_inc + 0.005:
                    cpu_jobs.append((n, qg, L_inc, L_ref, tg))
            # Also try direct infeasible_corner_sqp on cleanest raw v-lane seeds!
            for arr_s, _, _, tg_s in seeds[:4]:
                if sat_max_overlap(arr_s) < 0.045:
                    cpu_jobs.append((n, arr_s, L_inc, L_ref, f'raw_{tg_s}'))

            if not cpu_jobs:
                continue
            t_c = time.monotonic()
            res_c = list(pool.map(_polish_worker, cpu_jobs))
            win_cands = []
            best_cL = 1e9
            best_ct = ''
            for rn, rL, rq, rtg in res_c:
                if rq is None:
                    continue
                if rL < best_cL:
                    best_cL, best_ct = rL, rtg
                if rL < L_inc - 1e-11:
                    win_cands.append((rn, rq, rtg))
            print(f'  CPU ({len(cpu_jobs)} jobs, {time.monotonic()-t_c:.1f}s) best_L={best_cL:.6f} (dL={L_inc-best_cL:+.6f}) wins={len(win_cands)} [{best_ct}]', flush=True)
            if win_cands:
                win_cands.sort(key=lambda x: float(rect_bbox(x[1])[1]))
                rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen35vl', cascade_lshell=True, polish_cascade=True)
                if rep:
                    wins_log.append(rep)

    out = HERE / 'campaign35_vlane_summary.json'
    out.write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nV-Lane Surgery DONE in {time.monotonic()-t0:.1f}s | best={mgr.path.name} ({mgr.worse_score})', flush=True)


if __name__ == '__main__':
    main()
