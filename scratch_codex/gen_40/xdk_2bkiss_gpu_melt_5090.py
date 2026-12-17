"""Gen 40B Master RTX 5090 Engine: XDK-GPU-MELT + 2-Brick Corner-Kiss Melt + Fresh-Catalog Multi-Split DP!

Combines our three highest-leverage overnight discoveries into one unified RTX 5090 B=512 engine:
  1. 2-Brick Corner-Kiss (`2BKISS`): Assembles exact-n (a+f)x(b+f) + (b+f)x(a+f) + a^2 + b^2
     tilings from our freshly re-harvested .brick_catalog/ across all 16 flip orientations
     (including 582 -18.7mm, 853 -7.2mm, 449 -7.9mm, 553 -6.0mm, 698 -5.2mm, 635 -4.8mm, etc.)
     with exact corner-localized seam masks (r=3.8 & r=5.8).
  2. High-Overlap Cross-Shell XDK (`XDK-MELT`): Unlocks Gen 37/38 PCOMP, IEXC, IEXCS, SPER, DDCS
     seeds up to `ov <= 0.38` (previously discarded on CPU at `ov > 0.068`!) with exact overlap-seam
     masks so the RTX 5090 melts ONLY the 15-40 jammed seam squares while locking the golden crystal!
  3. Fresh-Catalog Multi-Split Fault-DP (`DP`): K=0/K=1/K=2 decompositions using all 9 newly
     compressed Pareto bricks + all subbricks re-harvested from our 29 overnight winners.

Runs Dual-Regime RTX 5090 B=512 Masked-Seam SA -> Whole-Box Release SA -> 14-round FP32 Aniso-Shear
Crush -> Two-Stage FP64 varL (D4-deduplicated top 18) -> 12-worker CPU Exact SQP/IPM/SOC ->
Official 1000x2 Dual Certification + L-Shell Cascade + Stepping-Stone Banking!

Strict Windows CUDA hygiene: ALL GPU modules are lazy-imported ONLY inside `main()`!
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
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN37 = ROOT / 'scratch_codex' / 'gen_37'
GEN38 = ROOT / 'scratch_codex' / 'gen_38'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
OUT_DIR = Path(__file__).resolve().parent
STONE_DIR = GEN35 / 'stones'
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN37), str(GEN38), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, rect_bbox, sat_max_overlap, sat_total_penalty
from fault_dp_engine import FaultDPEngine
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN37), str(GEN38), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success


def _polish_worker(task: Tuple[int, np.ndarray, float, float, str, float]) -> Tuple[int, float, Optional[np.ndarray], str]:
    """Exact CPU finisher: infeasible SQP (if needed) -> Exact-Hessian IPM -> Capped Sparse SOC."""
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

        if ov0 > 1e-10 and ov0 < 0.045:
            L_tgt = max(L_ref - 0.0005, L_inc - 0.0025)
            q_sqp = solve_infeasible_sqp(
                q, L_tgt, steps=36, budget=min(16.0, budget * 0.5),
                max_rad=0.002, initial_radius=0.0011, finish=True,
            )
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                q_c, L_c = _precision_clearance(q_sqp)
                if float(_smo(q_c)) < 0.0 and L_c < best_L:
                    best_q, best_L = q_c, float(L_c)
                    q = q_c

        q_c, L_c = _precision_clearance(q)
        if float(_smo(q_c)) < 0.0 and L_c < best_L:
            best_q, best_L = q_c, float(L_c)

        if best_q is not None and best_L < L_inc + 0.0045:
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=30, do_buckling=True)
            if qp is not None:
                qp_c, Lp_c = _precision_clearance(qp)
                if float(_smo(qp_c)) < 0.0 and Lp_c < best_L:
                    best_q, best_L = qp_c, float(Lp_c)

        if best_q is not None and best_L < L_inc + 0.0025:
            q_soc = run_sparse_soc(
                best_q, steps=38, budget=min(16.0, budget * 0.55),
                initial_radius=0.00045, max_rad=0.0012, finish=True,
            )
            if q_soc is not None:
                qs_c, Ls_c = _precision_clearance(q_soc)
                if float(_smo(qs_c)) < 0.0 and Ls_c < best_L:
                    best_q, best_L = qs_c, float(Ls_c)
            if best_L < L_inc - 1e-9:
                q_soc2 = run_sparse_soc(
                    best_q, steps=46, budget=18.0,
                    initial_radius=0.0005, max_rad=0.0016, finish=True,
                )
                if q_soc2 is not None:
                    qs2, Ls2 = _precision_clearance(q_soc2)
                    if float(_smo(qs2)) < 0.0 and Ls2 < best_L:
                        best_q, best_L = qs2, float(Ls2)

        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def _overlap_seam_mask(arr: np.ndarray, radius: float = 4.2, min_active: int = 36) -> np.ndarray:
    """Identify every square participating in close/overlapping contacts and expand by `radius`."""
    n = len(arr)
    xy = arr[:, :2]
    tree = cKDTree(xy)
    pairs = tree.query_pairs(1.42)
    hot = set()
    c = np.cos(arr[:, 2])
    s = np.sin(arr[:, 2])
    for i, j in pairs:
        dx = xy[j, 0] - xy[i, 0]
        dy = xy[j, 1] - xy[i, 1]
        # Fast SAT test on 4 axes
        ci, si = c[i], s[i]
        cj, sj = c[j], s[j]
        # axis 1: (ci, si), axis 2: (-si, ci), axis 3: (cj, sj), axis 4: (-sj, cj)
        c12 = abs(ci * cj + si * sj)
        s12 = abs(-si * cj + ci * sj)
        ex = 0.5 * (1.0 + c12 + s12)
        p1 = abs(dx * ci + dy * si) - ex
        if p1 > 0.015:
            continue
        p2 = abs(-dx * si + dy * ci) - ex
        if p2 > 0.015:
            continue
        p3 = abs(dx * cj + dy * sj) - ex
        if p3 > 0.015:
            continue
        p4 = abs(-dx * sj + dy * cj) - ex
        if p4 > 0.015:
            continue
        if max(p1, p2, p3, p4) < 0.012:
            hot.add(i)
            hot.add(j)

    msk = np.zeros(n, dtype=np.uint8)
    if hot:
        h_xy = xy[list(hot)]
        d, _ = cKDTree(h_xy).query(xy, k=1)
        msk[d <= radius] = 1
    if int(msk.sum()) < min_active:
        # Also include tilted-to-orth seam squares
        ang = np.mod(arr[:, 2], math.pi / 2.0)
        t_idx = np.where((ang > 0.06) & (ang < math.pi / 2.0 - 0.06))[0]
        if len(t_idx) >= 4:
            d_t, _ = cKDTree(xy[t_idx]).query(xy, k=1)
            msk[d_t <= 2.4] = 1
        else:
            msk[:] = 1
    return msk


def _dominant_tilt_angle(arr: np.ndarray) -> float:
    ang = np.mod(arr[:, 2], math.pi / 2.0)
    a_fold = np.minimum(ang, math.pi / 2.0 - ang)
    t = a_fold[a_fold > 0.06]
    return float(np.median(t)) if len(t) >= 4 else math.atan2(2, 5)


def build_2bkiss_seeds(
    n: int, L_inc: float, by_key: Dict[Tuple[int, int, int], List[Tuple[float, np.ndarray, bool, str]]],
    max_seeds: int = 8,
) -> List[Tuple[np.ndarray, np.ndarray, float, str, int]]:
    """Build exact-n 2-brick corner-kiss seeds with tight & wide corner masks."""
    from reharvest_and_kiss_sqp_cpu import _get_brick_oriented, assemble_2brick_kiss
    m = int(math.isqrt(n))
    S = n - m * m
    if S <= 1:
        return []
    f_inc = L_inc - m
    cands = []
    for a in range(4, m - 3):
        b = m - a
        for g1 in range(1, S):
            g2 = S - g1
            L1 = by_key.get((a, b, g1), [])[:2]
            L2 = by_key.get((b, a, g2), [])[:2]
            if not L1 or not L2:
                continue
            for (f1, arr1, t1, _) in L1:
                for (f2, arr2, t2, _) in L2:
                    f = max(f1, f2)
                    if f >= f_inc + 0.0045:
                        continue
                    L_est = m + f
                    dL = L_inc - L_est
                    best_fl = None
                    for fx1 in (False, True):
                        for fy1 in (False, True):
                            b1, W1, H1 = _get_brick_oriented(arr1, t1, fx1, fy1)
                            b1p = b1.copy(); b1p[:, 0] += L_est - W1
                            c1 = b1p[(b1p[:, 0] < b + f + 1.5) & (b1p[:, 1] > b - 1.5)]
                            for fx2 in (False, True):
                                for fy2 in (False, True):
                                    b2, W2, H2 = _get_brick_oriented(arr2, t2, fx2, fy2)
                                    b2p = b2.copy(); b2p[:, 1] += L_est - H2
                                    c2 = b2p[(b2p[:, 0] > b - 1.5) & (b2p[:, 1] < b + f + 1.5)]
                                    ov = float(sat_max_overlap(np.vstack([c1, c2]))) if (len(c1) and len(c2)) else 0.0
                                    if best_fl is None or ov < best_fl[0]:
                                        best_fl = (ov, fx1, fy1, fx2, fy2)
                    ov, fx1, fy1, fx2, fy2 = best_fl
                    if ov <= 0.90:
                        score = ov - 24.0 * dL
                        cands.append((score, ov, L_est, a, b, g1, g2, arr1, t1, arr2, t2, fx1, fy1, fx2, fy2))

    cands.sort(key=lambda x: x[0])
    out = []
    seen_split = set()
    for _, ov, L_est, a, b, g1, g2, arr1, t1, arr2, t2, fx1, fy1, fx2, fy2 in cands:
        key = (min(a, b), max(a, b), min(g1, g2))
        if key in seen_split:
            continue
        seen_split.add(key)
        full, full_ov = assemble_2brick_kiss(a, b, arr1, t1, arr2, t2, fx1, fy1, fx2, fy2, L_est)
        if len(full) != n:
            continue
        da = _dominant_tilt_angle(full)
        f = L_est - m
        # Build BOTH tight (r=3.8) and wide (r=6.0) corner-kiss masks around [b, b+f]^2!
        cx, cy = float(b) + 0.5 * f, float(b) + 0.5 * f
        d_c = np.hypot(full[:, 0] - cx, full[:, 1] - cy)
        m_tight = (d_c <= 4.0).astype(np.uint8)
        m_wide = (d_c <= 6.2).astype(np.uint8)
        # Also include brick-to-orth seams on wide mask
        near_seam = (
            ((full[:, 0] >= b - 1.2) & (full[:, 0] <= b + f + 1.2) & (full[:, 1] <= b + f + 1.5)) |
            ((full[:, 1] >= b - 1.2) & (full[:, 1] <= b + f + 1.2) & (full[:, 0] <= b + f + 1.5))
        )
        m_wide[near_seam] = 1
        out.append((full, m_tight, da, f'2BKt_{a}x{b}g{g1}+{g2}', 1))
        if len(out) < max_seeds:
            out.append((full.copy(), m_wide, da, f'2BKw_{a}x{b}g{g1}+{g2}', 1))
        if len(out) >= max_seeds:
            break
    return out


def build_xdk_melt_seeds(
    n: int, gs: Dict[int, np.ndarray], Ls: Dict[int, float], ref: Dict[int, float],
    max_seeds: int = 12, max_dk: int = 14, max_ov: float = 0.36,
) -> List[Tuple[np.ndarray, np.ndarray, float, str, int]]:
    """Build Gen 37/38 cross-shell XDK seeds (ACH1/DCH/PER/IEXC/IEXCS/SPER/PCOMP/DDCS) up to ov <= 0.36
    using the exact linear surplus-scaling filter `est_s = sd * (m / md)`!"""
    from asymmetric_xdk_hybrid_cpu import _scan_gen38_target
    from xdk_clean_laser_cpu import _scan_clean_target
    from periodic_grow import _canon_tr
    L_inc = Ls[n]
    rL = ref[n]
    m_t = int(math.isqrt(n))
    S_t = n - m_t * m_t
    f_inc = L_inc - m_t
    f_ref = rL - m_t
    donors = []
    for m_d in range(max(7, m_t - max_dk), min(32, m_t + max_dk + 1)):
        dk = m_t - m_d
        if dk == 0:
            continue
        for nd in range(m_d * m_d + 1, min(1001, (m_d + 1) * (m_d + 1))):
            if nd not in gs or nd not in Ls:
                continue
            fd = Ls[nd] - m_d
            if fd > f_inc + 0.0065:
                continue
            if nd in ref and (Ls[nd] - ref[nd]) > 0.0050:
                continue
            sd = nd - m_d * m_d
            est_s = sd * (m_t / m_d)
            if abs(est_s - S_t) > max(5.0, 0.42 * abs(dk) + 2.5):
                continue
            donors.append((abs(fd - f_ref) + 0.0004 * abs(dk), nd, dk))
    donors.sort(key=lambda x: x[0])
    donor_list = []
    for _, nd, dk in donors[:32]:
        qd, Ld = _canon_tr(gs[nd])
        donor_list.append((nd, dk, float(Ld), qd))
    if not donor_list:
        return []
    _, raw38 = _scan_gen38_target((n, L_inc, rL, donor_list, max_ov, max_seeds))
    raw37 = []
    try:
        _, raw37 = _scan_clean_target((n, L_inc, rL, donor_list[:24], max_ov, max_seeds // 2))
    except Exception:
        pass
    combined = list(raw38) + list(raw37)
    combined.sort(key=lambda x: x[0])
    out = []
    seen_t = set()
    for item in combined:
        score, L0, ov, q, tag = item[:5]
        if len(q) != n:
            continue
        tkey = (tag.split('_')[0], tag.split('_')[1] if '_' in tag else tag, round(ov, 2))
        if tkey in seen_t:
            continue
        seen_t.add(tkey)
        da = _dominant_tilt_angle(q)
        rad = 3.6 if ov < 0.08 else 5.2
        msk = _overlap_seam_mask(q, radius=rad, min_active=32)
        regime = 0 if ov < 0.08 else 1  # 0=gentle tight-seam melt, 1=deeper seam melt
        out.append((q, msk, da, f'XM_{tag[:22]}', regime))
        if len(out) >= max_seeds:
            break
    return out


def gpu_dual_regime_melt(
    feng,
    seeds: List[Tuple[np.ndarray, np.ndarray, float, str, int]],
    L_inc: float,
    L_ref: float,
    B: int = 512,
) -> List[Tuple[float, np.ndarray, str]]:
    """RTX 5090 B=512 Dual-Regime Masked-Seam SA -> Whole-Box Release -> 14r Aniso Crush -> 2-Stage FP64 varL."""
    from family_gpu import _center_rect, _inflated_rect_f
    from gpu_engine import D4BasinSet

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

    gap = max(0.0025, L_inc - L_ref)
    for b in range(B):
        si = b % n_sd
        rep = b // n_sd
        arr_s, msk_s, da_s, tg_s, regime = seeds[si]
        q, _, _ = _center_rect(arr_s)
        pos_list.append(q)
        masks[b] = np.asarray(msk_s, dtype=np.uint8)
        dom_a[b] = float(da_s)
        tags.append(tg_s)
        r4 = (rep % 4) / 3.0
        r4b = ((rep // 4) % 4) / 3.0
        if regime == 0:
            # Gentle crystal-preserving regime for low-overlap XDK PCOMP/IEXCS seeds!
            wx0[b] = float(L_inc - 0.001 + 0.018 * r4)
            wx1[b] = float(L_inc - 0.0005 - min(gap * 1.15, 0.012) * r4b)
            t0_a[b] = float(10.0 ** (-4.6 + 1.6 * r4))
        else:
            # Heavy seam/corner-melting regime for 2BKISS & moderate-overlap XDK!
            wx0[b] = float(L_inc + 0.008 + 0.052 * r4)
            wx1[b] = float(L_inc - 0.0005 - min(gap * 1.15, 0.015) * r4b)
            t0_a[b] = float(10.0 ** (-3.6 + 1.9 * r4))

    # Stage 1: Strict Masked-Seam Warp-SA
    n_act = max(36, int(np.median(masks.sum(axis=1))))
    steps_m = max(160_000, min(580_000, 1500 * n_act))
    p_m, _ = feng.run_sa_rect(
        pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a, dom_a, nw, nm, masks,
        np.ones(B, dtype=np.float32), steps_m,
    )

    # Stage 2: Whole-Box Seam-Biased Release Warp-SA
    steps_f = max(260_000, min(880_000, 920 * n))
    p_sa, e_sa = feng.run_sa_rect(
        [p_m[b] for b in range(B)], 0.5 * (wx0 + wx1), 0.5 * (wx0 + wx1), wx1, wx1,
        t0_a * 0.50, t1_a, dom_a, nw, nm, masks, np.full(B, 0.65, dtype=np.float32), steps_f,
    )

    # Stratified top-K across ALL n_sd seeds (K <= 64)
    picked = []
    per_seed = max(2, min(5, 64 // max(1, n_sd)))
    for si in range(n_sd):
        idxs = np.arange(si, B, n_sd)
        ord_s = idxs[np.argsort(e_sa[idxs])[:per_seed]]
        picked.extend(ord_s.tolist())
    top_k = np.asarray(picked[:64], dtype=np.int64)
    K = len(top_k)
    p_cr = p_sa[top_k]
    p_tags = [tags[int(i)] for i in top_k]

    # Stage 3: 14-round Verlet-FP32 Aniso-Shear Crush + Unbiased Heal
    le = np.full(K, float(L_inc - 0.0025), dtype=np.float32)
    for rd in range(14):
        sh = rng.uniform(-0.028, 0.028, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
        cr = rng.uniform(0.004, 0.024, K).astype(np.float32)
        p_cr, _ = feng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 300, 200, 900)
    le_h = np.full(K, float(L_inc), dtype=np.float32)
    p_cr, _ = feng.run_f32_rect_crush(p_cr, le_h, le_h, le_h, le_h, 0, 0, 1400)

    # Stage 4a: Exact IEEE FP64 varL broad screen
    wb = np.zeros(K, dtype=np.float64)
    hb = np.zeros(K, dtype=np.float64)
    L_init = np.array([min(L_inc + 0.08, _inflated_rect_f(p_cr[k], 0, 0)[0]) for k in range(K)], dtype=np.float64)
    p64, _, _ = feng.run_f64_rect_varF(p_cr, wb, hb, L_init, steps=3400, gamma_start=0.0012, gamma_end=2e-7)

    scored = []
    for k in range(K):
        L_inf, _, q_inf = _inflated_rect_f(p64[k], 0, 0)
        scored.append((L_inf, k, q_inf))
    scored.sort(key=lambda x: x[0])

    # D4-deduplicate top 16 distinct topologies
    d4_set = D4BasinSet(thresh=0.025)
    top_idx, top_L0 = [], []
    for L_inf, k, q_inf in scored:
        if d4_set.is_novel(q_inf):
            d4_set.add(q_inf)
            top_idx.append(k)
            top_L0.append(L_inf)
            if len(top_idx) >= 16:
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


def main():
    # Lazy-import ALL GPU/CUDA modules ONLY in main()!
    from family_gpu import FamilyGPUEngine
    from gpu_engine import basin_dist_d4, normalize_pose
    from thermal_guard import gpu_guard

    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=65)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--only', type=int, nargs='*', default=None)
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--max-ov', type=float, default=0.36)
    args = ap.parse_args()

    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()}

    cat = BrickCatalog()
    cat.load()
    dp_eng = FaultDPEngine(cat, K_max=2)
    by_key: Dict[Tuple[int, int, int], List[Tuple[float, np.ndarray, bool, str]]] = {}
    for (w, h, g), blist in cat.by_shape.items():
        for b in blist[:2]:
            f = float(b['f'])
            arr = b['arr']
            tag = str(b.get('tag', ''))
            by_key.setdefault((w, h, g), []).append((f, arr, False, tag))
            if w != h:
                by_key.setdefault((h, w, g), []).append((f, arr, True, tag))
    for k in by_key:
        by_key[k].sort(key=lambda x: x[0])

    # Build target list sorted by remaining gap_score vs leader_ref
    if args.only:
        targets = list(args.only)
    else:
        ranked = []
        for n in range(100, 1001):
            gap = (mgr.Ls[n] - ref[n]) / math.sqrt(n)
            if gap > 2e-5:
                ranked.append((gap, n))
        ranked.sort(reverse=True)
        targets = [n for _, n in ranked[args.offset: args.offset + args.top]]

    print(f'=== GEN 40B XDK+2BKISS+DP RTX 5090 MELT | targets={len(targets)} B={args.B} workers={args.workers} book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)
    feng = FamilyGPUEngine()

    total_wins = 0
    total_stones = 0
    t_all = time.time()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for idx, n in enumerate(targets, 1):
            if (ROOT / 'STOP_CODEX.txt').exists():
                print('[STOP_CODEX] Halting cleanly.', flush=True)
                break
            mgr.reload()
            L_inc = float(mgr.Ls[n])
            rL = float(ref[n])
            if L_inc - rL < 5e-5:
                continue

            # Thermal check before GPU burst
            gpu_guard.check()

            t0 = time.time()
            # 1) 2-Brick Corner-Kiss seeds
            s_2b = build_2bkiss_seeds(n, L_inc, by_key, max_seeds=8)
            # 2) High-overlap XDK cross-shell seeds (PCOMP, IEXCS, SPER, DDCS up to ov <= max_ov!)
            s_xm = build_xdk_melt_seeds(n, mgr.gs, mgr.Ls, ref, max_seeds=10, max_dk=12, max_ov=args.max_ov)
            # 3) Fresh-Catalog Multi-Split Fault-DP seeds (up to 6!)
            s_dp = []
            try:
                from dp_melt_5090 import enumerate_multi_split_dp_seeds
                raw_dp = enumerate_multi_split_dp_seeds(dp_eng, n, L_inc, rL, max_seeds=6)
                for arr_d, msk_d, da_d, tg_d in raw_dp:
                    if len(arr_d) == n:
                        s_dp.append((arr_d, msk_d, float(da_d), f'DP_{tg_d[:18]}', 1))
            except Exception:
                pass

            seeds = s_2b + s_xm + s_dp
            if not seeds:
                print(f'[{idx:2d}/{len(targets)}] n={n:4d} inc={L_inc:.6f} ref={rL:.6f} -> 0 seeds, skipping', flush=True)
                continue

            t_seed = time.time() - t0
            t1 = time.time()
            gpu_out = gpu_dual_regime_melt(feng, seeds, L_inc, rL, B=args.B)
            t_gpu = time.time() - t1

            best_gpu_L = gpu_out[0][0] if gpu_out else 1e9
            print(
                f'[{idx:2d}/{len(targets)}] n={n:4d} inc={L_inc:.6f} ref={rL:.6f} (dL_ref={(L_inc-rL)*1000:+.2f}mm) '
                f'| seeds={len(seeds)} (2B={len(s_2b)},XM={len(s_xm)},DP={len(s_dp)}) [{t_seed:.1f}s] '
                f'| GPU[{t_gpu:.1f}s] best_L={best_gpu_L:.6f} (dL={(L_inc-best_gpu_L)*1000:+.3f}mm)',
                flush=True,
            )

            # Send top 12 distinct GPU outputs to exact CPU SQP/IPM/SOC polish!
            jobs = []
            for L_g, q_g, tg_g in gpu_out[:12]:
                if L_g < L_inc + 0.012:
                    jobs.append((n, q_g, L_inc, rL, tg_g, 24.0))
            if not jobs:
                continue

            t2 = time.time()
            wins = []
            p_inc_norm = normalize_pose(mgr.gs[n])
            best_cpu_L = 1e9
            for rn, bL, bq, btg in ex.map(_polish_worker, jobs):
                if bq is not None and bL < best_cpu_L:
                    best_cpu_L = bL
                if bq is not None and bL < L_inc - 1e-6:
                    print(f'  *** G40B WIN n={rn:4d} ({btg}) L={bL:.6f} (dL={(L_inc-bL)*1000:+.3f}mm)', flush=True)
                    wins.append((rn, bq, f'G40B_{btg}'))
                elif bq is not None and bL < L_inc + 0.0025:
                    # Bank novel stepping stone if D4 > 0.04!
                    try:
                        d4 = float(basin_dist_d4(normalize_pose(bq), p_inc_norm))
                        if d4 > 0.04:
                            sp = STONE_DIR / f'g40b_n{rn}_{int(round((bL-L_inc)*1e6)):+d}u_d4{int(d4*1000)}_{btg[:16]}.npz'
                            if not sp.exists():
                                np.savez_compressed(sp, arr=bq, L=bL, d4=d4, tag=btg)
                                total_stones += 1
                    except Exception:
                        pass

            t_cpu = time.time() - t2
            print(f'  CPU({len(jobs)} jobs, {t_cpu:.1f}s) best_dL={(L_inc-best_cpu_L)*1000:+.3f}mm wins={len(wins)}', flush=True)

            if wins:
                wins.sort(key=lambda x: float(rect_bbox(x[1])[1]))
                mgr.reload()
                rep = mgr.try_certify_and_publish(wins[:3], gen_tag='gen40b-gpu-melt', cascade_lshell=True, polish_cascade=True)
                if rep is not None:
                    total_wins += 1

    print(f'=== GEN 40B DONE in {(time.time()-t_all)/60:.1f}m | certified_groups={total_wins} | new_stones={total_stones} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)


if __name__ == '__main__':
    main()
