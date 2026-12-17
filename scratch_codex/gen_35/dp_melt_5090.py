"""Campaign 35B: Multi-Decomposition Exhaustive Fault-DP + Bracketed Neighbor König +
RTX 5090 B=512 Deep Masked-Seam Melt + Parallel CPU Exact SQP/IPM/SOC + Live Brick Flywheel!

Attacks the Top-60 lagging groups (78.4% of total gap to 22.05) with:
  1. Live full refresh of BrickCatalog from latest dual-certified CSV.
  2. Multi-split Fault-DP enumeration (top-K distinct splits across K=0,1,2, Overhang, DiagKiss,
     extended soft_slacks up to f_inc + 0.025 so interlocking bricks that shed 10-20mm aren't missed!).
  3. All 6 macro families (DK, LBND, 3B/Pinwheel, DiagRibbon, Cross/BentL, Slab) + Bracketed Neighbor
     Phase-Locked König Splicing ((n-1)x(n+1), (n-2)x(n+2)) to shatter single-sign wrong-chirality traps!
  4. RTX 5090 B=512 Masked-Seam SA -> Whole-Box Release SA -> 14-round FP32 Aniso-Shear Crush ->
     Unbiased FP32 Heal -> Two-Stage FP64 varL (D4-deduplicated top 20).
  5. 12-worker Parallel CPU Exact Polish (infeasible_corner_sqp + ipm_exact_hessian_polish +
     v17 capped run_sparse_soc) -> Official 1000x2 Dual Certification + L-Shell Cascade + Live Brick Re-Harvest!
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

from family_bricks import (
    BrickCatalog, d4_brick, half_extent, rect_bbox,
    sat_max_overlap, sat_total_penalty, extract_subbricks_from_packing,
)
from brick_sniper import extract_extended_bricks
from fault_dp_engine import FaultDPEngine, _greedy_delete_overlaps
from family_search import generate_all_families_for_n
from cert_publish import CertifiedBookManager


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


def _polish_candidate_worker(task: Tuple[int, np.ndarray, float, float, str, float]) -> Tuple[int, float, Optional[np.ndarray], str]:
    """Single-worker exact CPU polish: infeasible_corner_sqp (if needed) -> ipm_exact_hessian -> run_sparse_soc."""
    n, q_in, L_inc, L_ref, tag, budget = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from infeasible_corner_sqp import solve_infeasible_sqp
        from family_bricks import sat_max_overlap as _smo

        q = q_in.copy()
        ov0 = float(_smo(q))
        best_q, best_L = None, 1e9

        # If starting with small overlap (raw DP/König seed), run deterministic infeasible SQP first!
        if ov0 > 1e-10 and ov0 < 0.04:
            L_tgt = max(L_ref, L_inc - 0.0015)
            tr = {}
            q_sqp = solve_infeasible_sqp(
                q, L_tgt, steps=36, budget=min(16.0, budget * 0.55),
                max_rad=0.002, initial_radius=0.001, finish=True, trace=tr,
            )
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                q_c, L_c = _precision_clearance(q_sqp)
                if float(_smo(q_c)) < 0.0 and L_c < best_L:
                    best_q, best_L = q_c, float(L_c)
                    q = q_c

        # Exact-Hessian IPM polish from current feasible or near-feasible point
        q_cur, L_cur = _precision_clearance(q)
        if float(_smo(q_cur)) < 0.0 and L_cur < best_L:
            best_q, best_L = q_cur, float(L_cur)

        if L_cur < L_inc + 0.0035:
            fp, qp = ipm_exact_hessian_polish(q_cur, w_base=0.0, h_base=0.0, max_iters=28, do_buckling=True)
            if qp is not None:
                qp_c, Lp_c = _precision_clearance(qp)
                if float(_smo(qp_c)) < 0.0 and Lp_c < best_L:
                    best_q, best_L = qp_c, float(Lp_c)

        # Stage-3 v17 Capped Sparse SOC-IPM finish!
        if best_q is not None and best_L < L_inc + 0.0020:
            rem_b = min(16.0, budget * 0.55)
            q_soc = run_sparse_soc(
                best_q, steps=36, budget=rem_b,
                initial_radius=0.0004, max_rad=0.0012, finish=True,
            )
            if q_soc is not None:
                qs_c, Ls_c = _precision_clearance(q_soc)
                if float(_smo(qs_c)) < 0.0 and Ls_c < best_L:
                    best_q, best_L = qs_c, float(Ls_c)
            # If we ALREADY beat L_inc, give it a second deep continuation pass!
            if best_L < L_inc - 1e-9:
                q_soc2 = run_sparse_soc(
                    best_q, steps=44, budget=18.0,
                    initial_radius=0.0005, max_rad=0.0016, finish=True,
                )
                if q_soc2 is not None:
                    qs2, Ls2 = _precision_clearance(q_soc2)
                    if float(_smo(qs2)) < 0.0 and Ls2 < best_L:
                        best_q, best_L = qs2, float(Ls2)
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def enumerate_multi_split_dp_seeds(
    dp_eng: FaultDPEngine,
    n: int,
    L_inc: float,
    L_ref: float,
    max_seeds: int = 24,
) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    """Enumerate TOP-K DISTINCT (w1,h1)+(w2,h2) multi-brick splits (not just single argmax!)
    across extended f_cap slacks up to f_inc + 0.025 (letting flat-wall bricks interlock!).
    """
    m = int(math.isqrt(n))
    S = n - m * m
    if S <= 0 or m < 8 or m > 31:
        return []
    f_inc = L_inc - m
    f_ref = L_ref - m
    slacks = sorted(set([
        max(0.50, min(0.992, f_ref + 0.001)),
        max(0.50, min(0.992, f_inc - 0.0005)),
        max(0.50, min(0.992, f_inc + 0.006)),
        max(0.50, min(0.992, f_inc + 0.015)),
        max(0.50, min(0.992, f_inc + 0.025)),
    ]))
    scored = []
    seen = set()

    def _add(arr: np.ndarray, msk: np.ndarray, tag: str, f_used: float, kiss_k: int):
        if len(arr) < n:
            return
        if len(arr) > n:
            arr = _greedy_delete_overlaps(arr, len(arr) - n)
            msk = np.ones(len(arr), dtype=np.uint8)
        if len(arr) != n:
            return
        q, W, H = rect_bbox(arr)
        L0 = max(W, H)
        if L0 > L_inc + 0.035:
            return
        p0 = float(sat_total_penalty(q))
        if p0 > 2.6:
            return
        sig = (tag[:26], round(p0, 2))
        if sig in seen:
            return
        seen.add(sig)
        ang = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        ta = np.abs(ang[np.abs(ang) > 0.04])
        da = float(np.median(ta)) if len(ta) >= 6 else math.atan2(2, 5)
        sc = p0 + 14.0 * max(0.0, L0 - L_ref) + 0.06 * kiss_k
        scored.append((sc, q, msk.astype(np.uint8), da, tag))

    for f_cap in slacks:
        if f_cap <= 0.50 or f_cap >= 0.995:
            continue
        dp, par, A_ref = dp_eng.solve_table(m, f_cap, exclude_wh=(m, m))

        # A. Standard DP optimal trees at k=0, 1, 2
        for k in range(dp_eng.K_max + 1):
            g_best = int(dp[k, m, m, 1, 1])
            if S <= g_best <= S + 2:
                for ch in (0, 1, 2, 3):
                    arr, msk, tg = dp_eng._reconstruct_node(k, m, m, 1, 1, f_cap, par, A_ref, alt_chirality=ch)
                    _add(arr, msk, f'DP{k}s{int(round(1000*(f_cap-f_inc))):+d}_{tg[:20]}', f_cap, k)

        # B. Exhaustive ALL distinct (w1, h1) + (w2, h2) pairs for K=0 Fault-X/Y, K=1 Corner-Kiss, & 1-Axis Overhang!
        split_cands = []
        # Corner-Kiss: w1+w2 = m, h1+h2 = m
        for w1 in range(4, m - 3):
            w2 = m - w1
            for h1 in range(4, m - 3):
                h2 = m - h1
                g_sum = int(dp[0, w1, h1, 1, 1]) + int(dp[0, w2, h2, 1, 1])
                if S <= g_sum <= S + 2:
                    # Prefer balanced splits (avoiding tiny slivers)
                    bal = abs(w1 - w2) + abs(h1 - h2)
                    split_cands.append((g_sum - S, 0, bal, w1, h1, w2, h2))
        # Anti-diag fault-X (w1+w2 = m-1, h1+h2 = m) & fault-Y (w1+w2 = m, h1+h2 = m-1) -> ZERO OVERLAP K=0!
        for dx_m, dy_m in ((1, 0), (0, 1)):
            for w1 in range(4, m - 3 - dx_m):
                w2 = m - dx_m - w1
                for h1 in range(4, m - 3 - dy_m):
                    h2 = m - dy_m - h1
                    g_sum = int(dp[0, w1, h1, 1, 1]) + int(dp[0, w2, h2, 1, 1])
                    if S <= g_sum <= S + 1:
                        bal = abs(w1 - w2) + abs(h1 - h2)
                        split_cands.append((g_sum - S, -1, bal, w1, h1, w2, h2))
        # Overhang-1: w1+w2 = m+1, h1+h2 = m
        for w1 in range(5, m - 2):
            w2 = m + 1 - w1
            if w2 < 5 or w2 > m - 2:
                continue
            for h1 in range(5, m - 3):
                h2 = m - h1
                g_sum = int(dp[0, w1, h1, 1, 1]) + int(dp[0, w2, h2, 1, 1])
                if S <= g_sum <= S + 2:
                    bal = abs(w1 - w2) + abs(h1 - h2)
                    split_cands.append((g_sum - S, 1, bal, w1, h1, w2, h2))

        split_cands.sort()
        # Sample diverse distinct (w1, h1) dimensions!
        used_dims = set()
        kept_splits = 0
        for ct, kind, _, w1, h1, w2, h2 in split_cands:
            dk = (kind, min(w1, w2), min(h1, h2))
            if dk in used_dims:
                continue
            used_dims.add(dk)
            # Reconstruct both children and test 4x4 chiralities for lowest pen0!
            aa_pts = []
            for i in range(m):
                for j in range(m):
                    if (i < w1 and j >= m - h1) or (i >= m - w2 and j < h2):
                        continue
                    if i < m - w2 and j < m - h1:
                        aa_pts.append((i + 0.5, j + 0.5, 0.0))
                    else:
                        aa_pts.append((i + f_cap + 0.5, j + f_cap + 0.5, 0.0))
            aa_arr = np.asarray(aa_pts, dtype=np.float64) if aa_pts else np.zeros((0, 3))
            best_c = None
            for c1 in range(4):
                a1, m1, t1 = dp_eng._reconstruct_node(0, w1, h1, 1, 1, f_cap, par, A_ref, c1)
                a1_s = a1.copy(); a1_s[:, 1] += float(m - h1)
                for c2 in range(4):
                    a2, m2, t2 = dp_eng._reconstruct_node(0, w2, h2, 1, 1, f_cap, par, A_ref, c2)
                    a2_s = a2.copy(); a2_s[:, 0] += float(m - w2)
                    arr_c = np.vstack([a1_s, a2_s, aa_arr]) if len(aa_arr) else np.vstack([a1_s, a2_s])
                    if len(arr_c) < n:
                        continue
                    if len(arr_c) > n:
                        arr_c = _greedy_delete_overlaps(arr_c, len(arr_c) - n, focus_xy=(float(w1), float(m - h1)))
                    p0_c = float(sat_total_penalty(arr_c))
                    if best_c is None or p0_c < best_c[0]:
                        msk_c = np.zeros(len(arr_c), dtype=np.uint8)
                        jx, jy = float(w1) + 0.5 * f_cap, float(m - h1) + 0.5 * f_cap
                        d_j = np.hypot(arr_c[:, 0] - jx, arr_c[:, 1] - jy)
                        msk_c[d_j < 4.5] = 1
                        near_b = (
                            (np.abs(arr_c[:, 0] - (w1 + f_cap)) < 1.35) |
                            (np.abs(arr_c[:, 1] - (m - h1)) < 1.35) |
                            (np.abs(arr_c[:, 0] - (m - w2)) < 1.35) |
                            (np.abs(arr_c[:, 1] - (h2 + f_cap)) < 1.35)
                        )
                        msk_c[near_b] = 1
                        ktag = 'F0' if kind == -1 else ('KS' if kind == 0 else 'OV')
                        best_c = (p0_c, arr_c, msk_c, f'{ktag}s{int(round(1000*(f_cap-f_inc))):+d}_{w1}x{h1}+{w2}x{h2}')
                    if best_c[0] < 0.01:
                        break
                if best_c is not None and best_c[0] < 0.01:
                    break
            if best_c is not None:
                _add(best_c[1], best_c[2], best_c[3], f_cap, max(0, kind + 1))
                kept_splits += 1
                if kept_splits >= 10:
                    break

    scored.sort(key=lambda x: x[0])
    return [(x[1], x[2], x[3], x[4]) for x in scored[:max_seeds]]


def generate_bracketed_neighbor_seeds(
    n: int,
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    rng: np.random.Generator,
    max_seeds: int = 8,
) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    """Bracketed Neighbor Phase-Locked König Splicing ((n-1)x(n+1), (n-2)x(n+2), (n+1)xD4(n+1), (n+1)-del1)
    to directly inject dual-sign neighbor topologies into single-sign wrong-basin incumbents!
    """
    L_n = Ls[n]
    L_try = L_n + 0.0025
    out = []
    bset = D4BasinSet(thresh=0.045)
    bset.add(normalize_pose(gs[n]))

    pairs_to_try = []
    for a, b in ((n - 1, n + 1), (n + 1, n - 1), (n + 1, n + 1), (n - 2, n + 2), (n - 1, n + 2), (n + 1, n + 2)):
        if a in gs and b in gs:
            pairs_to_try.append((a, b))

    for a, b in pairs_to_try:
        pa = normalize_pose(gs[a])
        pb = normalize_pose(gs[b])
        qa = _pose_in_box(pa, L_try, 0, 1, 1, 0.0, 0.0, wall_tol=0.045)
        px_a, py_a = _orth_phase(qa)
        fa_a = _dominant_tilt_frame(qa)
        ta = cKDTree(qa[:, :2])
        ca_a, sa_a = np.cos(qa[:, 2]), np.sin(qa[:, 2])
        for rot in (0, 1, 2, 3):
            for sx, sy in ((1, 1), (-1, 1)):
                if a == b and rot == 0 and sx == 1 and sy == 1:
                    continue
                if rng.random() < 0.5 and fa_a is not None:
                    qb = _tilt_phase_lock_pose(pb, L_try, fa_a, rot, sx, sy, 0.0, 0.0, wall_tol=0.045)
                else:
                    qb = _phase_lock_pose(pb, L_try, px_a, py_a, rot, sx, sy, 0.0, 0.0, wall_tol=0.045)
                if len(qa) + len(qb) < n:
                    continue
                for comb, _, _ in konig_scc_sample(qa, qb, n, tol=0.018, n_samples=2, rng=rng, tree_a=ta, ca=ca_a, sa=sa_a):
                    if len(comb) != n:
                        continue
                    qh = normalize_pose(comb)
                    if bset.is_novel(qh):
                        bset.add(qh)
                        ang = ((qh[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
                        t_idx = np.where(np.abs(ang) > 0.04)[0]
                        if len(t_idx) >= 6:
                            d_t = cKDTree(qh[t_idx, :2]).query(qh[:, :2], k=1)[0]
                            msk = (d_t < 2.2).astype(np.uint8)
                            da = float(np.median(np.abs(ang[t_idx])))
                        else:
                            msk = np.ones(n, dtype=np.uint8)
                            da = math.atan2(2, 5)
                        out.append((qh, msk, da, f'KN_{a}x{b}'))
                        if len(out) >= max_seeds:
                            return out
    return out


def gpu_deep_melt_and_screen(
    feng,
    seeds: List[Tuple[np.ndarray, np.ndarray, float, str]],
    p_inc: np.ndarray,
    L_inc: float,
    L_ref: float,
    B: int = 512,
) -> List[Tuple[float, np.ndarray, str]]:
    from family_gpu import _center_rect, _inflated_rect_f
    from gpu_engine import D4BasinSet
    """RTX 5090 B=512 Two-Stage Masked-Seam SA -> Whole-Box Release SA -> 14r FP32 Aniso Crush ->
    Unbiased FP32 Heal -> Two-Stage FP64 varL (D4-deduplicated top 20).
    """
    if not seeds:
        return []
    n = len(seeds[0][0])
    n_sd = len(seeds)
    rng = feng.rng

    pos_list = []
    masks = np.zeros((B, n), dtype=np.uint8)
    dom_a = np.zeros(B, dtype=np.float32)
    wx0 = np.zeros(B, dtype=np.float32)
    wx1 = np.zeros(B, dtype=np.float32)
    t0_a = np.zeros(B, dtype=np.float32)
    t1_a = np.full(B, 1e-9, dtype=np.float32)
    nw = np.zeros(B, dtype=np.float32)
    nm = np.zeros(B, dtype=np.int32)
    tags = []

    gap = max(0.002, L_inc - L_ref)
    for b in range(B):
        si = b % n_sd
        rep = b // n_sd
        arr_s, msk_s, da_s, tg_s = seeds[si]
        q, _, _ = _center_rect(arr_s)
        pos_list.append(q)
        masks[b] = np.asarray(msk_s, dtype=np.uint8)
        dom_a[b] = float(da_s)
        tags.append(tg_s)
        wx0[b] = float(L_inc + 0.006 + 0.048 * ((rep % 4) / 3.0))
        wx1[b] = float(L_inc - 0.0005 - min(gap * 1.1, 0.012) * (((rep // 4) % 4) / 3.0))
        t0_a[b] = float(10.0 ** (-3.8 + 1.8 * ((rep % 4) / 3.0)))

    # Stage 1: Strict Masked-Seam Warp-SA (melts kiss/seam cleanly while protecting crystal cores!)
    n_act = max(32, int(np.median(masks.sum(axis=1))))
    steps_m = max(140_000, min(550_000, 1400 * n_act))
    p_m, _ = feng.run_sa_rect(
        pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a, dom_a, nw, nm, masks,
        np.ones(B, dtype=np.float32), steps_m,
    )

    # Stage 2: Whole-Box Seam-Biased Release Warp-SA (interlocks bricks & AA seas globally!)
    steps_f = max(250_000, min(850_000, 900 * n))
    p_sa, e_sa = feng.run_sa_rect(
        [p_m[b] for b in range(B)], 0.5 * (wx0 + wx1), 0.5 * (wx0 + wx1), wx1, wx1,
        t0_a * 0.55, t1_a, dom_a, nw, nm, masks, np.full(B, 0.68, dtype=np.float32), steps_f,
    )

    # Stratified top-K across ALL n_sd seeds (K <= 64)
    picked = []
    per_seed = max(2, min(4, 64 // max(1, n_sd)))
    for si in range(n_sd):
        idxs = np.arange(si, B, n_sd)
        ord_s = idxs[np.argsort(e_sa[idxs])[:per_seed]]
        picked.extend(ord_s.tolist())
    top_k = np.asarray(picked[:64], dtype=np.int64)
    K = len(top_k)
    p_cr = p_sa[top_k]
    p_tags = [tags[int(i)] for i in top_k]

    # Stage 3: 14-round Verlet-FP32 Aniso-Shear Crush + Unbiased Heal at L_inc!
    le = np.full(K, float(L_inc - 0.0025), dtype=np.float32)
    for rd in range(14):
        sh = rng.uniform(-0.028, 0.028, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
        cr = rng.uniform(0.004, 0.024, K).astype(np.float32)
        p_cr, _ = feng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 300, 200, 900)
    le_h = np.full(K, float(L_inc), dtype=np.float32)
    p_cr, _ = feng.run_f32_rect_crush(p_cr, le_h, le_h, le_h, le_h, 0, 0, 1400)

    # Stage 4a: Exact IEEE FP64 varL broad screen (K <= 64)
    wb = np.zeros(K, dtype=np.float64)
    hb = np.zeros(K, dtype=np.float64)
    L_init = np.array([min(L_inc + 0.08, _inflated_rect_f(p_cr[k], 0, 0)[0]) for k in range(K)], dtype=np.float64)
    p64, _, _ = feng.run_f64_rect_varF(p_cr, wb, hb, L_init, steps=3200, gamma_start=0.0012, gamma_end=2e-7)

    scored = []
    for k in range(K):
        L_inf, _, q_inf = _inflated_rect_f(p64[k], 0, 0)
        scored.append((L_inf, k, q_inf))
    scored.sort(key=lambda x: x[0])

    # D4-deduplicate before Stage 4b so we deep-polish up to 18 DISTINCT global topologies!
    d4_set = D4BasinSet(thresh=0.025)
    top_idx = []
    top_L0 = []
    for L_inf, k, q_inf in scored:
        if d4_set.is_novel(q_inf):
            d4_set.add(q_inf)
            top_idx.append(k)
            top_L0.append(L_inf)
            if len(top_idx) >= 18:
                break
    if not top_idx:
        return []

    # Stage 4b: 9000-step laser-precision FP64 varL!
    p_top = p64[top_idx]
    p_deep, _, _ = feng.run_f64_rect_varF(
        p_top, np.zeros(len(top_idx)), np.zeros(len(top_idx)),
        np.asarray(top_L0, dtype=np.float64),
        steps=9000, gamma_start=1.0e-4, gamma_end=1.5e-7,
    )
    out = []
    for i, orig_k in enumerate(top_idx):
        L_inf, _, q_inf = _inflated_rect_f(p_deep[i], 0, 0)
        out.append((L_inf, q_inf, p_tags[orig_k]))
    out.sort(key=lambda x: x[0])
    return out


def refresh_brick_catalog(mgr: CertifiedBookManager, cat: BrickCatalog, target_ns: Optional[List[int]] = None) -> int:
    """Harvest any new bricks from current best book into BrickCatalog."""
    added = 0
    ns = target_ns if target_ns is not None else list(range(50, 1001))
    for n in ns:
        if n not in mgr.gs:
            continue
        arr = mgr.gs[n]
        for b in extract_subbricks_from_packing(arr, f'g35_{n}'):
            if cat.add(b, check_ov=False):
                added += 1
        for b in extract_extended_bricks(arr, f'eg35_{n}'):
            if cat.add(b, check_ov=False):
                added += 1
    return added


def main():
    from family_gpu import FamilyGPUEngine, _center_rect, _inflated_rect_f
    from gpu_engine import (
        D4BasinSet, normalize_pose, basin_dist_d4, topo_sig,
        _pose_in_box, _orth_phase, _dominant_tilt_frame,
        _phase_lock_pose, _tilt_phase_lock_pose, konig_scc_sample,
    )
    globals().update(
        FamilyGPUEngine=FamilyGPUEngine, _center_rect=_center_rect, _inflated_rect_f=_inflated_rect_f,
        D4BasinSet=D4BasinSet, normalize_pose=normalize_pose, basin_dist_d4=basin_dist_d4, topo_sig=topo_sig,
        _pose_in_box=_pose_in_box, _orth_phase=_orth_phase, _dominant_tilt_frame=_dominant_tilt_frame,
        _phase_lock_pose=_phase_lock_pose, _tilt_phase_lock_pose=_tilt_phase_lock_pose, konig_scc_sample=konig_scc_sample,
    )
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=45, help='Number of top lagging groups to attack')
    ap.add_argument('--offset', type=int, default=0, help='Start rank offset')
    ap.add_argument('--workers', type=int, default=12, help='Parallel CPU polish workers')
    ap.add_argument('--only', type=int, nargs='*', default=None, help='Explicit list of n targets')
    args = ap.parse_args()

    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    cat = BrickCatalog()
    cat.load()
    n_new_b = refresh_brick_catalog(mgr, cat)
    if n_new_b > 0:
        cat.save()
    print(f'Catalog ready: {len(cat.by_shape)} shapes, {sum(len(v) for v in cat.by_shape.values())} bricks (+{n_new_b} freshly harvested)', flush=True)

    dp_eng = FaultDPEngine(cat, K_max=2)
    by_g = cat.oriented_pareto_by_g(include_secondary=True)
    feng = FamilyGPUEngine()
    stones_dir = HERE / 'stones'
    stones_dir.mkdir(exist_ok=True)

    if args.only:
        target_ns = list(args.only)
    else:
        ranked = []
        for n in range(30, 1001):
            m = math.isqrt(n - 1) + 1
            if n == m * m or n not in mgr.ref:
                continue
            gap = (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n)
            if gap > 1e-5:
                ranked.append((gap, n))
        ranked.sort(reverse=True)
        target_ns = [n for _, n in ranked[args.offset:args.offset + args.top]]

    print(f'Campaign 35B attacking {len(target_ns)} lagging groups with RTX 5090 (B=512) + {args.workers} CPU workers', flush=True)
    print(f'Targets: {target_ns}', flush=True)

    wins_log = []
    stones_saved = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for idx, n in enumerate(target_ns, 1):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            t0 = time.monotonic()
            L_inc = mgr.Ls[n]
            L_ref = mgr.ref.get(n, L_inc - 0.005)
            p_inc = normalize_pose(mgr.gs[n])
            inc_sig = topo_sig(p_inc)

            # 1. Build diverse macro-seed portfolio (Multi-split DP + All 6 Families + Bracketed Neighbor König)
            dp_seeds = enumerate_multi_split_dp_seeds(dp_eng, n, L_inc, L_ref, max_seeds=18)
            fam_seeds = generate_all_families_for_n(n, L_inc, by_g, max_total=16)
            kn_seeds = generate_bracketed_neighbor_seeds(n, mgr.gs, mgr.Ls, feng.rng, max_seeds=8)

            # Deduplicate combined seeds and balance across sources (up to 32 seeds -> 16 GPU replicas each!)
            combined = []
            for src_lst, cap in ((dp_seeds, 14), (fam_seeds, 10), (kn_seeds, 8)):
                combined.extend(src_lst[:cap])
            if not combined:
                print(f'[{idx}/{len(target_ns)}] n={n:4d} NO SEEDS, skipping', flush=True)
                continue

            # 2. RTX 5090 B=512 Deep Masked-Seam Melt + Crush + 2-Stage FP64 varL!
            t_gpu0 = time.monotonic()
            gpu_res = gpu_deep_melt_and_screen(feng, combined, p_inc, L_inc, L_ref, B=512)
            dt_gpu = time.monotonic() - t_gpu0
            best_gpu_L = gpu_res[0][0] if gpu_res else 1e9
            best_gpu_dL = L_inc - best_gpu_L
            best_gpu_tag = gpu_res[0][2] if gpu_res else 'NONE'
            print(f'[{idx:2d}/{len(target_ns)}] n={n:4d} (inc={L_inc:.6f} ref={L_ref:.6f} topo={inc_sig}) | '
                  f'seeds={len(combined)}({len(dp_seeds)}dp/{len(fam_seeds)}f/{len(kn_seeds)}kn) | '
                  f'GPU={dt_gpu:.1f}s best_dL={best_gpu_dL:+.6f} [{best_gpu_tag}]', flush=True)

            # 3. Parallel CPU Exact Polish on promising GPU outputs AND raw low-overlap DP/König seeds!
            cpu_jobs = []
            for L_g, q_g, tg_g in gpu_res[:12]:
                if L_g < L_inc + 0.0040:
                    cpu_jobs.append((n, q_g, L_inc, L_ref, tg_g, 24.0))
            # Also add up to 4 raw low-overlap seeds directly to infeasible_corner_sqp!
            raw_low = []
            for arr_s, _, _, tg_s in combined:
                ov = float(sat_max_overlap(arr_s))
                if ov < 0.025:
                    raw_low.append((ov, arr_s, tg_s))
            raw_low.sort(key=lambda x: x[0])
            for ov, arr_s, tg_s in raw_low[:4]:
                cpu_jobs.append((n, arr_s, L_inc, L_ref, f'rawSQP_{tg_s}', 24.0))

            if not cpu_jobs:
                continue

            t_cpu0 = time.monotonic()
            results = list(pool.map(_polish_candidate_worker, cpu_jobs))
            dt_cpu = time.monotonic() - t_cpu0

            win_cands = []
            best_cpu_L = 1e9
            best_cpu_tag = ''
            for rn, rL, rq, rtg in results:
                if rq is None:
                    continue
                if rL < best_cpu_L:
                    best_cpu_L = rL
                    best_cpu_tag = rtg
                if rL < L_inc - 1e-11:
                    win_cands.append((rn, rq, rtg))
                elif rL < L_inc + 0.0008:
                    # Check if high-heterogeneity stepping stone (D4 > 0.04)
                    d4_v = basin_dist_d4(normalize_pose(rq), p_inc)
                    if d4_v > 0.04:
                        st_f = stones_dir / f'stone-n{n}-{int(round(1e6*(rL-L_inc))):+d}u-d4_{d4_v:.3f}.npz'
                        if not st_f.exists():
                            np.savez_compressed(st_f, Q=rq, L=rL, deficit=rL - L_inc, d4=d4_v, tag=rtg)
                            stones_saved += 1

            print(f'    CPU({len(cpu_jobs)} jobs, {dt_cpu:.1f}s) best_dL={L_inc - best_cpu_L:+.6f} '
                  f'wins={len(win_cands)} [{best_cpu_tag}] (tot {time.monotonic()-t0:.1f}s)', flush=True)

            if win_cands:
                # Sort best first so CertifiedBookManager picks strongest
                win_cands.sort(key=lambda x: float(rect_bbox(x[1])[1]))
                rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen35b', cascade_lshell=True, polish_cascade=True)
                if rep:
                    wins_log.append(rep)
                    # LIVE FLYWHEEL: harvest newly won groups into BrickCatalog & refresh Fault-DP!
                    added = refresh_brick_catalog(mgr, cat, target_ns=rep['wins'])
                    if added > 0:
                        cat.save()
                        dp_eng.refresh_catalog()
                        by_g = cat.oriented_pareto_by_g(include_secondary=True)
                        print(f'    + LIVE FLYWHEEL: harvested +{added} new Pareto bricks from {rep["wins"]}!', flush=True)

    out_sum = HERE / f'campaign35b_summary_{args.offset}_{args.top}.json'
    out_sum.write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t_start, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        n_publish_events=len(wins_log),
        stones_saved=stones_saved,
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nCampaign 35B DONE in {time.monotonic()-t_start:.1f}s | best={mgr.path.name} ({mgr.worse_score}) | stones={stones_saved}', flush=True)


if __name__ == '__main__':
    main()
