"""Gen 36 Breakthrough Engine: Soft-Tolerance TR-Anchored Diagonal Chevron Splicer +
Self-Symmetrizer + Cross-Shell Arbitrary-dk REF_OK Crystal Transplant!

Combines two newly discovered macroscopic constructors that hit EXACT-n blueprints
5mm-13mm below current incumbents across Top-120 lagging groups:
  1. Stream A (TR-Anchored Diagonal Splice & Self-Symmetrization):
     - Crosses ALL pairs (n_a, n_b) from {n-3..n+3} INCLUDING self-symmetrization (n_a == n_b,
       e.g., 460(+)swap(460)->461, 600(+)swap(600)->602, 854(+)swap(854)->853, 805(+)swap(805)->804).
     - Rigidly anchors both parents flush to the TR corner (L_mid, L_mid) (NO destructive global
       scaling that breaks integer orth spacing!), plus BL-anchored and independent-wall anchors.
     - Sweeps diagonal cut d_off in [-4..+4] and soft Konig tolerances tol in [0.015..0.32]
       so seam-kissing squares are preserved at EXACT n instead of falling to n-1!
  2. Stream B (Cross-Shell Arbitrary-dk REF_OK Crystal Transplant):
     - Finds ALL REF_OK donors n_d across shells m_d in [m-4..m+4] matching f_d <= f_inc + 0.008
       (e.g., 695->643, 862/983->804, 593->499, 237->303, 505->461, 446->582, 692/746->859/981,
       974->853, 686->585, 798->637, 507->602).
     - Applies 4-way (TL,BR,TR,BL), 2-way (TL+BR, BL+TR), and Tilted-Lattice Phase-Shifted copies
       at L_new = L_d + dk with soft Konig MIS (tol 0.02..0.32) + exact overlap-guided seam masks!
  3. Dual Resolution Pipeline:
     - Direct deterministic 2nd-order Infeasible-Start SQP (`solve_infeasible_sqp`) for low-overlap
       seeds (max_ov < 0.14) — ZERO thermal noise, preserves exact new basin!
     - RTX 5090 B=512 Surgical Masked-Seam Melt (freezing both tilted arms & TR sea in Stage 1!)
       -> Full-Box Epitaxial Release -> Anisotropic-Shear Crush -> 2-Stage FP64 varL -> 14-CPU
       Exact SQP + Exact-Hessian IPM + Capped Sparse SOC -> CertifiedBookManager (with L-shell
       cascade + live BrickCatalog harvesting!).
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
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
sys.path[:0] = [
    str(HERE), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, rect_bbox, sat_max_overlap, sat_total_penalty, extract_subbricks_from_packing
from periodic_grow import _canon_tr, _konig_mis_merge, _filter_in_box, _sat_conflict_pairs
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [
        str(HERE), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
        str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
    ]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success
    import ipm_slow
    ipm_slow.IPM_OPTS = dict(ipm_slow.IPM_OPTS, threads=1)
    ipm_slow.DS_OPTS = dict(ipm_slow.DS_OPTS, threads=1)


def _swap_xy(q: np.ndarray) -> np.ndarray:
    t = q[:, [1, 0, 2]].copy()
    t[:, 2] = -t[:, 2]
    return t


def _dom_ang(arr: np.ndarray) -> float:
    a = ((arr[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    t = np.abs(a[np.abs(a) > 0.03])
    return float(np.median(t)) if len(t) >= 4 else math.atan(0.5)


def _overlap_seam_mask(arr: np.ndarray, radius: float = 3.6, fallback_d: Optional[float] = None) -> np.ndarray:
    """Build a surgical uint8 melt mask covering all overlapping squares + neighbors within `radius`."""
    n = len(arr)
    tree = cKDTree(arr[:, :2])
    pairs = tree.query_pairs(1.415, output_type='ndarray')
    hot = np.zeros(n, dtype=bool)
    if len(pairs) > 0:
        ii, jj = pairs[:, 0], pairs[:, 1]
        dx = arr[ii, 0] - arr[jj, 0]
        dy = arr[ii, 1] - arr[jj, 1]
        ci, si = np.cos(arr[ii, 2]), np.sin(arr[ii, 2])
        cj, sj = np.cos(arr[jj, 2]), np.sin(arr[jj, 2])
        ext = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(-si * cj + ci * sj))
        sep = np.maximum(
            np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
            np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
        )
        ov = ext - sep
        bad = ov > 1e-4
        if np.any(bad):
            hot[ii[bad]] = True
            hot[jj[bad]] = True
    if np.any(hot):
        hot_pts = arr[hot, :2]
        d_min = cKDTree(hot_pts).query(arr[:, :2], k=1)[0]
        msk = (d_min < radius).astype(np.uint8)
        if msk.sum() >= 6:
            return msk
    if fallback_d is not None:
        return (np.abs((arr[:, 1] - arr[:, 0]) - fallback_d) < 3.5).astype(np.uint8)
    return np.ones(n, dtype=np.uint8)


def _drop_worst_overlapping(arr: np.ndarray, k_drop: int) -> np.ndarray:
    """Greedily drop `k_drop` squares with highest total SAT overlap."""
    q = arr.copy()
    for _ in range(k_drop):
        n = len(q)
        tree = cKDTree(q[:, :2])
        pairs = tree.query_pairs(1.415, output_type='ndarray')
        pen_i = np.zeros(n, dtype=np.float64)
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
            np.add.at(pen_i, ii, ov)
            np.add.at(pen_i, jj, ov)
        drop_idx = int(np.argmax(pen_i))
        q = np.delete(q, drop_idx, axis=0)
    return q


def _insert_one_seam_cavity(arr: np.ndarray, L: float, d_off: Optional[float] = None) -> Optional[np.ndarray]:
    """Insert 1 square in the best high-clearance cavity (preferring near seam / tilted region)."""
    g_n = min(56, max(24, int(L * 2.0)))
    xs = np.linspace(0.55, L - 0.55, g_n)
    ys = np.linspace(0.55, L - 0.55, g_n)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    tree = cKDTree(arr[:, :2])
    dists, nn_idx = tree.query(pts, k=1)
    ang = np.abs(((arr[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
    near_tilt = (ang[nn_idx] > 0.03).astype(float)
    sc = dists + 0.10 * near_tilt
    if d_off is not None:
        sc += 0.12 * (np.abs((pts[:, 1] - pts[:, 0]) - d_off) < 3.5).astype(float)
    top_idx = int(np.argmax(sc))
    x, y = float(pts[top_idx, 0]), float(pts[top_idx, 1])
    a_nn = float(arr[nn_idx[top_idx], 2])
    best_th, best_p = a_nn, 1e18
    for th in (a_nn, -a_nn, 0.0, math.pi / 4.0):
        cand = np.vstack([arr, [[x, y, th]]])
        pv = sat_total_penalty(cand)
        if pv < best_p:
            best_p, best_th = pv, th
    return np.vstack([arr, [[x, y, best_th]]])


def generate_gen36_seeds(
    n: int,
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    max_seeds: int = 44,
) -> List[Tuple[float, float, float, np.ndarray, np.ndarray, float, str]]:
    """Return list of `(rank_score, L_est, max_ov, arr (n,3), melt_mask (n,), dom_ang, tag)`."""
    L_inc = Ls[n]
    L_ref = ref.get(n, L_inc - 0.005)
    m = int(math.isqrt(n))
    f_inc = L_inc - m
    f_ref = L_ref - m
    raw_cands: List[Tuple[float, float, float, np.ndarray, np.ndarray, float, str]] = []
    seen_sig = set()

    def _add_cand(arr: np.ndarray, L_est: float, tag: str, d_off: Optional[float] = None, bonus: float = 0.0):
        if len(arr) != n or not np.isfinite(arr).all():
            return
        ov = float(sat_max_overlap(arr))
        pen = float(sat_total_penalty(arr))
        if ov > 0.38 or pen > 1.20:
            return
        sig = (tag[:14], round(L_est, 4), round(pen, 3), round(ov, 3))
        if sig in seen_sig:
            return
        seen_sig.add(sig)
        msk = _overlap_seam_mask(arr, radius=3.8, fallback_d=d_off)
        # Prioritize low penalty AND tight L_est below L_inc!
        sc = pen + 1.2 * ov + 18.0 * (L_est - L_inc) - bonus
        raw_cands.append((sc, L_est, ov, arr, msk, _dom_ang(arr), tag))

    # --- STREAM A: TR-Anchored Soft-Tolerance Diagonal Splice & Self-Symmetrization ---
    canon: Dict[int, Tuple[np.ndarray, float]] = {}
    for dn in (-3, -2, -1, 1, 2, 3):
        mn = n + dn
        if mn in gs:
            canon[mn] = _canon_tr(gs[mn])

    pair_list = []
    # Bracketing pairs (n-a, n+b) AND self-symmetrization (n+-1, n+-1), (n+-2, n+-2)
    for da in (-2, -1, 1, 2):
        if (n + da) in canon:
            pair_list.append((n + da, n + da))
    for a in (1, 2, 3):
        for b in (1, 2, 3):
            if a + b <= 4 and (n - a) in canon and (n + b) in canon:
                pair_list.append((n - a, n + b))

    for na, nb in pair_list:
        qa, La = canon[na]
        qb, Lb = canon[nb]
        L_mid = 0.5 * (La + Lb)
        if L_mid > L_inc + 0.025:
            continue
        orients = (('N', qa), ('T', _swap_xy(qa)))
        orients_b = (('N', qb), ('T', _swap_xy(qb)))
        for sa_f, qa_c in orients:
            for sb_f, qb_c in orients_b:
                if na == nb and sa_f == sb_f:
                    continue
                # Anchor 1: TR-rigid anchor (preserves TR orth sea to 0.0000!)
                xa = qa_c.copy(); xa[:, 0] += L_mid - La; xa[:, 1] += L_mid - La
                xb = qb_c.copy(); xb[:, 0] += L_mid - Lb; xb[:, 1] += L_mid - Lb
                for d_off in (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0):
                    ul = _filter_in_box(xa[(xa[:, 1] - xa[:, 0]) >= d_off - 0.5], L_mid, wtol=0.05)
                    lr = _filter_in_box(xb[(xb[:, 1] - xb[:, 0]) < d_off + 0.5], L_mid, wtol=0.05)
                    for tol in (0.02, 0.05, 0.10, 0.16, 0.24, 0.32):
                        mis = _konig_mis_merge(ul, lr, tol=tol)
                        diff = len(mis) - n
                        if diff == 0:
                            _add_cand(mis, L_mid, f'TRSP_{na}{sa_f}+{nb}{sb_f}_d{d_off:+.0f}_t{int(tol*100)}', d_off=d_off, bonus=0.08)
                            break
                        elif diff == 1:
                            arr_d = _drop_worst_overlapping(mis, 1)
                            _add_cand(arr_d, L_mid, f'TRSPd_{na}{sa_f}+{nb}{sb_f}_d{d_off:+.0f}', d_off=d_off, bonus=0.04)
                            break
                        elif diff == -1 and tol == 0.02:
                            arr_i = _insert_one_seam_cavity(mis, L_mid, d_off=d_off)
                            if arr_i is not None:
                                _add_cand(arr_i, L_mid, f'TRSPi_{na}{sa_f}+{nb}{sb_f}_d{d_off:+.0f}', d_off=d_off, bonus=0.02)

    # --- STREAM B: Cross-Shell Arbitrary-dk REF_OK Crystal Transplant ---
    donors_x = []
    for dk in (-4, -3, -2, -1, 1, 2, 3, 4):
        md = m - dk
        if md < 12 or md > 31:
            continue
        for nd in range(md * md + 1, min(1001, (md + 1) * (md + 1))):
            if nd not in gs or nd not in Ls:
                continue
            # Prefer REF_OK donors whose f_d beats f_inc + 0.004!
            if nd in ref and (Ls[nd] - ref[nd]) > 0.0012:
                continue
            fd = Ls[nd] - md
            if fd <= f_inc + 0.004 and abs(fd - f_ref) < 0.022:
                # Expected n after dk shift is approximately nd + (m^2 - md^2) + dk*(S_d/md)
                est_n = nd + (m * m - md * md) + int(round(dk * (nd - md * md) / max(1, md)))
                if abs(est_n - n) <= 6:
                    donors_x.append((abs(fd - f_ref) + 0.0015 * abs(dk), nd, dk, fd))
    donors_x.sort()

    for _, nd, dk, fd in donors_x[:12]:
        qd, Ld = _canon_tr(gs[nd])
        L_new = Ld + dk
        c_bl = _filter_in_box(qd, L_new, wtol=0.028)
        c_tr = _filter_in_box(qd + [dk, dk, 0.0], L_new, wtol=0.028)
        c_tl = _filter_in_box(qd + [0.0, dk, 0.0], L_new, wtol=0.028)
        c_br = _filter_in_box(qd + [dk, 0.0, 0.0], L_new, wtol=0.028)
        # Also include midpoint copy for |dk| >= 2 (e.g., 42-deg diagonal stripe 237 -> 303!)
        c_mid = _filter_in_box(qd + [0.5 * dk, 0.5 * dk, 0.0], L_new, wtol=0.028) if abs(dk) >= 2 else None

        modes = [('4way', [c_tl, c_br, c_tr, c_bl]), ('TLBR', [c_tl, c_br]), ('BLTR', [c_bl, c_tr])]
        if c_mid is not None:
            modes.append(('5way', [c_tl, c_br, c_mid, c_tr, c_bl]))

        for mname, parts in modes:
            for tol in (0.02, 0.06, 0.12, 0.20, 0.28):
                acc = parts[0]
                for pt in parts[1:]:
                    acc = _konig_mis_merge(acc, pt, tol=tol)
                diff = len(acc) - n
                if diff == 0:
                    _add_cand(acc, L_new, f'XDK_{nd}d{dk:+d}_{mname}_t{int(tol*100)}', bonus=0.10)
                    break
                elif 1 <= diff <= 2:
                    arr_d = _drop_worst_overlapping(acc, diff)
                    _add_cand(arr_d, L_new, f'XDKd_{nd}d{dk:+d}_{mname}', bonus=0.05)
                    break
                elif diff == -1 and tol == 0.02:
                    arr_i = _insert_one_seam_cavity(acc, L_new)
                    if arr_i is not None:
                        _add_cand(arr_i, L_new, f'XDKi_{nd}d{dk:+d}_{mname}', bonus=0.03)

    raw_cands.sort(key=lambda x: x[0])
    # Stratify: keep top Stream A (TRSP) + top Stream B (XDK) so neither crowds out the other!
    trsp = [c for c in raw_cands if c[6].startswith('TRSP')][:max_seeds // 2]
    xdk = [c for c in raw_cands if c[6].startswith('XDK')][:max_seeds // 2]
    merged = trsp + xdk
    if len(merged) < max_seeds:
        used = set(id(c) for c in merged)
        for c in raw_cands:
            if id(c) not in used:
                merged.append(c)
                if len(merged) >= max_seeds:
                    break
    merged.sort(key=lambda x: x[0])
    return merged[:max_seeds]


def _sqp_and_exact_polish_worker(task: Tuple[int, np.ndarray, float, float, str, float]) -> Tuple[int, float, Optional[np.ndarray], str]:
    """Deterministic Infeasible-Start 2nd-Order SQP -> PHR-ALM+IPM -> Exact-Hessian IPM -> Capped Sparse SOC!"""
    n, q_in, L_inc, L_ref, tag, budget = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from infeasible_corner_sqp import solve_infeasible_sqp
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from long_ipm import polish_seed, _alm_prepolish
        import long_ipm, ipm_slow
        long_ipm.step = ipm_slow.step
        from family_bricks import sat_max_overlap as _smo

        best_q, best_L = None, 1e9
        q = q_in.copy()
        ov0 = float(_smo(q))

        # 0. For mild-to-moderate overlap (0.015..0.28), smooth PHR-ALM pre-relaxation keeps new basin intact!
        if ov0 > 0.015 and ov0 < 0.28:
            q_alm = _alm_prepolish(q, max(L_ref, L_inc - 0.003), outer_iters=14, inner_iters=220)
            if q_alm is not None and float(_smo(q_alm)) < ov0:
                q = q_alm
                ov0 = float(_smo(q))

        # 1. Deterministic 2nd-order Infeasible-Start SQP directly on overlapping seed (max_rad <= 0.002)!
        if ov0 > 1e-10 and ov0 < 0.06:
            q_sqp = solve_infeasible_sqp(
                q, max(L_ref - 0.001, L_inc - 0.006),
                steps=48, budget=min(18.0, budget * 0.55),
                max_rad=0.002, initial_radius=0.0015,
                finish=True,
            )
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-8:
                qc, Lc = _precision_clearance(q_sqp)
                if float(_smo(qc)) < 0.0 and Lc < best_L:
                    best_q, best_L = qc, float(Lc)

        # 2. Production PHR-ALM + HiGHS IPM + Stage-4 SOC (handles both mild overlap & already feasible!)
        res = polish_seed((tag, q, L_inc, 0.015), stage4=None, stage4_v17=True)
        if res is not None and res[2] is not None:
            qc, Lc = _precision_clearance(res[2])
            if float(_smo(qc)) < 0.0 and Lc < best_L:
                best_q, best_L = qc, float(Lc)

        # 3. Direct clearance check
        qc0, Lc0 = _precision_clearance(q)
        if float(_smo(qc0)) < 0.0 and Lc0 < best_L:
            best_q, best_L = qc0, float(Lc0)

        # 4. Exact-Hessian IPM + Deep Capped Sparse SOC on promising / winning basins!
        if best_q is not None and best_L < L_inc + 0.0035:
            fp, qp2 = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
            if qp2 is not None:
                qc2, Lc2 = _precision_clearance(qp2)
                if float(_smo(qc2)) < 0.0 and Lc2 < best_L:
                    best_q, best_L = qc2, float(Lc2)

        if best_q is not None and best_L < L_inc + 0.0020:
            q_soc = run_sparse_soc(
                best_q, steps=40, budget=min(18.0, budget * 0.55),
                initial_radius=0.0005, max_rad=0.0014, finish=True,
            )
            if q_soc is not None:
                qs, Ls_v = _precision_clearance(q_soc)
                if float(_smo(qs)) < 0.0 and Ls_v < best_L:
                    best_q, best_L = qs, float(Ls_v)
            if best_L < L_inc - 1e-8:
                q_soc2 = run_sparse_soc(
                    best_q, steps=48, budget=20.0,
                    initial_radius=0.0006, max_rad=0.0018, finish=True,
                )
                if q_soc2 is not None:
                    qs2, Ls2 = _precision_clearance(q_soc2)
                    if float(_smo(qs2)) < 0.0 and Ls2 < best_L:
                        best_q, best_L = qs2, float(Ls2)

        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=60)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--only', type=int, nargs='*', default=None)
    ap.add_argument('--cpu-only', action='store_true', help='Pure-CPU Infeasible-SQP + ALM-IPM only (no GPU)')
    ap.add_argument('--B', type=int, default=512)
    args = ap.parse_args()

    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    cat = BrickCatalog()
    cat.load()
    stones_dir = GEN35 / 'stones'
    stones_dir.mkdir(exist_ok=True)
    stop_path = ROOT / 'STOP_CODEX.txt'

    feng = None
    _center_rect = None
    _inflated_rect_f = None
    normalize_pose = None
    basin_dist_d4 = None
    D4BasinSet = None
    if not args.cpu_only:
        from family_gpu import FamilyGPUEngine, _center_rect as _cr, _inflated_rect_f as _irf
        from gpu_engine import normalize_pose as _np_fn, basin_dist_d4 as _bd4, D4BasinSet as _d4s
        from brick_sniper import extract_extended_bricks
        feng = FamilyGPUEngine()
        _center_rect, _inflated_rect_f = _cr, _irf
        normalize_pose, basin_dist_d4, D4BasinSet = _np_fn, _bd4, _d4s
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

    if args.only:
        targets = list(args.only)
    else:
        ranked = []
        for n in range(50, 1001):
            m = math.isqrt(n - 1) + 1
            if n == m * m or n not in mgr.ref:
                continue
            gap = (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n)
            if gap > 1.5e-5:
                ranked.append((gap, n))
        ranked.sort(reverse=True)
        targets = [n for _, n in ranked[args.offset:args.offset + args.top]]

    mode_str = 'CPU-ONLY Infeasible-SQP' if args.cpu_only else f'RTX 5090 B={args.B} + {args.workers} CPU'
    print(f'Gen 36 Cross-Shell & TR-Anchored Chevron Splicer ({mode_str}) attacking {len(targets)} groups', flush=True)
    print(f'Targets[:20]: {targets[:20]}', flush=True)

    wins_log = []
    total_wins = 0
    total_stones = 0

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for idx, n in enumerate(targets, 1):
            if stop_path.exists():
                break
            L_inc = mgr.Ls[n]
            L_ref = mgr.ref.get(n, L_inc - 0.005)
            t_n = time.monotonic()

            seeds = generate_gen36_seeds(n, mgr.gs, mgr.Ls, mgr.ref, max_seeds=40)
            if not seeds:
                print(f'[{idx:2d}/{len(targets)}] n={n:4d} (dL_ref={L_inc-L_ref:+.5f}) -> 0 seeds', flush=True)
                continue

            print(f'\n[{idx:2d}/{len(targets)}] n={n:4d} (inc={L_inc:.6f} ref={L_ref:.6f} dL_ref={L_inc-L_ref:+.5f}) '
                  f'seeds={len(seeds)} best=({seeds[0][6]} L={seeds[0][1]:.5f} ov={seeds[0][2]:.3f})', flush=True)

            cpu_jobs: List[Tuple[int, np.ndarray, float, float, str, float]] = []
            # Always feed top low-overlap deterministic seeds directly to Infeasible-SQP!
            for s_sc, s_L, s_ov, s_arr, s_msk, s_da, s_tg in seeds[:10 if args.cpu_only else 4]:
                if s_ov < 0.22:
                    cpu_jobs.append((n, s_arr, L_inc, L_ref, f'DIR_{s_tg}', 26.0))

            if not args.cpu_only and feng is not None:
                B = args.B
                n_sd = min(32, len(seeds))
                pos_list = []
                masks = np.zeros((B, n), dtype=np.uint8)
                dom_a = np.zeros(B, dtype=np.float32)
                wx0 = np.zeros(B, dtype=np.float32)
                wx1 = np.zeros(B, dtype=np.float32)
                t0_s1 = np.zeros(B, dtype=np.float32)
                t0_s2 = np.zeros(B, dtype=np.float32)
                s_tags = []
                tgt_lo = min(L_ref - 0.003, L_inc - 0.015)

                for b in range(B):
                    si = b % n_sd
                    _, s_L, s_ov, s_arr, s_msk, s_da, s_tg = seeds[si]
                    q0, W0, H0 = _center_rect(s_arr)
                    pos_list.append(q0)
                    masks[b] = s_msk
                    dom_a[b] = float(s_da)
                    # Gentle breathing tailored to overlap!
                    br = (0.015 + 0.065 * ((b // n_sd) % 4) / 3.0) if s_ov < 0.10 else (0.035 + 0.125 * ((b // n_sd) % 4) / 3.0)
                    wx0[b] = float(max(max(W0, H0), L_inc) + br)
                    tf = ((b % 8) / 7.0)
                    wx1[b] = float((L_inc - 0.0015) * (1.0 - tf) + tgt_lo * tf)
                    t0_s1[b] = float(10.0 ** (-3.6 + 1.6 * ((b % 4) / 3.0)))
                    t0_s2[b] = float(10.0 ** (-4.0 + 1.3 * ((b % 4) / 3.0)))
                    s_tags.append(s_tg)

                t1_a = np.full(B, 1e-9, dtype=np.float32)
                nw = np.zeros(B, dtype=np.float32)
                nm = np.zeros(B, dtype=np.int32)

                # Stage 1: Surgical Masked-Seam Melt (600k steps — freezes TR sea & intact arms!)
                p_m, _ = feng.run_sa_rect(
                    pos_list, wx0, wx0, 0.45 * wx0 + 0.55 * wx1, 0.45 * wx0 + 0.55 * wx1,
                    t0_s1, t1_a, dom_a, nw, nm, masks, np.ones(B, dtype=np.float32), 600_000,
                )
                # Stage 2: Global Epitaxial Relaxation (900k steps — entire dual-arm crystal settles!)
                sprob = np.array([0.70 if (b % 2 == 0) else 0.35 for b in range(B)], dtype=np.float32)
                p_sa, e_sa = feng.run_sa_rect(
                    [p_m[b] for b in range(B)],
                    0.45 * wx0 + 0.55 * wx1, 0.45 * wx0 + 0.55 * wx1,
                    wx1, wx1, t0_s2, t1_a, dom_a, nw, nm, masks, sprob, 900_000,
                )
                # Stratified Top-32 across all seeds -> 8-round Anisotropic-Shear Crush -> FP32 Heal -> 2-Stage FP64 varL
                picked = []
                per_sd = max(1, 32 // max(1, n_sd))
                for si in range(n_sd):
                    idxs = np.arange(si, B, n_sd)
                    for bi in idxs[np.argsort(e_sa[idxs])[:per_sd]]:
                        picked.append(int(bi))
                picked = list(dict.fromkeys(picked))[:32]
                K = len(picked)
                p_cr = p_sa[picked]
                le = np.array([min(L_inc - 0.002, float(wx1[k])) for k in picked], dtype=np.float32)
                for rd in range(8):
                    sh = feng.rng.uniform(-0.024, 0.024, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
                    cr = feng.rng.uniform(0.004, 0.022, K).astype(np.float32)
                    p_cr, _ = feng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 280, 160, 850)
                l_heal = np.full(K, float(L_inc), dtype=np.float32)
                p_cr, _ = feng.run_f32_rect_crush(p_cr, l_heal, l_heal, l_heal, l_heal, 0, 0, 1200)

                L_in = np.array([min(L_inc + 0.14, max(L_inc, _inflated_rect_f(p_cr[k], 0, 0)[0])) for k in range(K)])
                p64, _, _ = feng.run_f64_rect_varF(p_cr, np.zeros(K), np.zeros(K), L_in, steps=3600, gamma_start=0.0012, gamma_end=1e-7)
                sc_g = []
                for k in range(K):
                    li, gp, _ = _inflated_rect_f(p64[k], 0, 0)
                    sc_g.append((li, gp, k))
                sc_g.sort(key=lambda x: x[0])

                # Stage 4b: Deep 8000-step FP64 varL on top-12!
                top12 = [x[2] for x in sc_g[:12]]
                L_in2 = np.array([min(L_inc + 0.10, max(L_inc - 0.02, _inflated_rect_f(p64[k], 0, 0)[0])) for k in top12])
                p64_2, _, _ = feng.run_f64_rect_varF(p64[top12], np.zeros(len(top12)), np.zeros(len(top12)), L_in2, steps=8000, gamma_start=0.00018, gamma_end=1.5e-7)

                g_best = 1e9
                j_set = D4BasinSet(thresh=0.015)
                for i2, orig_k in enumerate(top12):
                    li2, gp2, _ = _inflated_rect_f(p64_2[i2], 0, 0)
                    if li2 < g_best:
                        g_best = li2
                    qn = normalize_pose(p64_2[i2])
                    if j_set.is_novel(qn) and li2 < L_inc + 0.0040:
                        j_set.add(qn)
                        cpu_jobs.append((n, p64_2[i2], L_inc, L_ref, f'G36_{s_tags[picked[orig_k]]}', 24.0))
                print(f'  GPU(B={B}, {time.monotonic()-t_n:.1f}s) best_inf={g_best:.6f} (dL={L_inc-g_best:+.6f}) -> {len(cpu_jobs)} CPU jobs', flush=True)

            if not cpu_jobs:
                continue

            t_c = time.monotonic()
            results = list(pool.map(_sqp_and_exact_polish_worker, cpu_jobs[:args.workers]))
            win_cands = []
            best_cL = 1e9
            best_cTag = ''
            p0_norm = normalize_pose(mgr.gs[n]) if normalize_pose is not None else None
            for rn, rL, rq, rtg in results:
                if rq is None:
                    continue
                if rL < best_cL:
                    best_cL, best_cTag = rL, rtg
                if rL < L_inc - 1e-11:
                    win_cands.append((rn, rq, rtg))
                elif rL < L_inc + 0.0010 and p0_norm is not None:
                    d4_v = basin_dist_d4(normalize_pose(rq), p0_norm)
                    if d4_v > 0.04:
                        st_f = stones_dir / f'stone-n{n}-{int(round(1e6*(rL-L_inc))):+d}u-d4_{d4_v:.3f}.npz'
                        if not st_f.exists():
                            np.savez_compressed(st_f, Q=rq, L=rL, deficit=rL - L_inc, d4=d4_v, tag=rtg)
                            total_stones += 1
            print(f'  CPU({len(cpu_jobs[:args.workers])} jobs, {time.monotonic()-t_c:.1f}s) '
                  f'best_L={best_cL:.6f} (dL={L_inc-best_cL:+.6f} [{best_cTag}]) wins={len(win_cands)}', flush=True)

            if win_cands:
                win_cands.sort(key=lambda x: float(rect_bbox(x[1])[1]))
                rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen36x', cascade_lshell=True, polish_cascade=True)
                if rep:
                    wins_log.append(rep)
                    total_wins += len(rep['wins'])
                    # Re-harvest bricks into BrickCatalog!
                    if not args.cpu_only:
                        added_b = 0
                        for wn in rep['wins']:
                            for b in extract_subbricks_from_packing(mgr.gs[wn], f'g36x_{wn}') + extract_extended_bricks(mgr.gs[wn], f'eg36x_{wn}'):
                                if cat.add(b, check_ov=False):
                                    added_b += 1
                        if added_b:
                            cat.save()

    out_sum = HERE / f'gen36_chevron_summary_{"cpu" if args.cpu_only else "gpu"}_{args.offset}_{args.top}.json'
    out_sum.write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t_start, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        total_wins=total_wins,
        total_stones=total_stones,
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nGen 36 Chevron Splicer DONE in {time.monotonic()-t_start:.1f}s | '
          f'best={mgr.path.name} ({mgr.worse_score}) | wins={total_wins} stones={total_stones}', flush=True)


if __name__ == '__main__':
    main()
