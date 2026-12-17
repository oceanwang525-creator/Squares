"""Gen 40D RTX 5090 Engine: m^2+1 Slab-Slice & End-Cap Masked-Seam Melt (401, 530, 677, 785, 842, 577, 626)!

Key mathematical discovery from inspecting all m^2+1 solutions in the current book:
  - 442 (21^2+1, f=0.5231) sits -9.09mm below #3 n=401 (20^2+1, f_inc=0.5322, f_ref=0.5261)
  - 577 (24^2+1, f=0.5183) sits -4.86mm below #8 n=530 (23^2+1, f_inc=0.5231, f_ref=0.5173)
  - 730 (27^2+1, f=0.5092) sits -2.47mm below    n=677 (26^2+1, f_inc=0.5117, f_ref=0.5103)
  - 842 (29^2+1, f=0.5032) sits -5.88mm below    n=785 (28^2+1, f_inc=0.5091, f_ref=0.5060)
  - Compressing 842 by -1.10mm simultaneously cascades via L-shell to 901 and 962 (-3.3mm total)!

For each target m^2+1 (m_t) and donor (m_d = m_t + 1 or m_t + 2 or m_t - 1 or m_t):
  1. Orient donor so its tilted slab runs vertically along Y (width w_slab < L, height ~ L).
  2. Excision mode (m_d > m_t):
     - Delete (m_d - m_t) orthogonal columns outside the tilted slab (exact vertical drop).
     - Delete a horizontal strip of height (m_d - m_t) at y_cut in {top end-cap, bottom end-cap,
       middle y=L/2, quarter y=L/4} inside the slab + orth columns, shift the upper half down by
       (m_d - m_t), and use König/greedy overlap trimming to hit EXACT n = m_t^2 + 1!
     - Mask ONLY the band |y - y_cut| <= r_mask (r=3.2 and r=5.2) so the tilted crystal lattice
       outside the slice stays 100% locked while RTX 5090 B=512 heals the single cut seam/end-cap!
  3. Direct-slab compression mode (m_d == m_t, e.g. 842, 577, 626, 442):
     - Warm-start directly from incumbent with end-cap masks (top/bottom 4.5 units of tilted slab)
       + full-slab low-T aniso-shear breathing at target L_ref!
  4. Finish top-16 D4-distinct GPU lanes with 12-worker Exact SQP -> IPM -> Sparse SOC + L-shell cascade!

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
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
OUT_DIR = Path(__file__).resolve().parent
STONE_DIR = GEN35 / 'stones'
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import rect_bbox, sat_max_overlap, sat_total_penalty
from fault_dp_engine import _greedy_delete_overlaps
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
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

        q = q_in.copy()
        ov0 = float(_smo(q))
        best_q, best_L = None, 1e9

        if ov0 > 1e-10 and ov0 < 0.045:
            q_sqp = solve_infeasible_sqp(
                q, max(L_ref - 0.0005, L_inc - 0.004), steps=38, budget=18.0,
                max_rad=0.002, initial_radius=0.0012, finish=True,
            )
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                q_c, L_c = _precision_clearance(q_sqp)
                if float(_smo(q_c)) < 0.0 and L_c < best_L:
                    best_q, best_L = q_c, float(L_c)
                    q = q_c

        q_c, L_c = _precision_clearance(q)
        if float(_smo(q_c)) < 0.0 and L_c < best_L:
            best_q, best_L = q_c, float(L_c)

        if best_q is not None and best_L < L_inc + 0.005:
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=36, do_buckling=True)
            if qp is not None:
                qp_c, Lp_c = _precision_clearance(qp)
                if float(_smo(qp_c)) < 0.0 and Lp_c < best_L:
                    best_q, best_L = qp_c, float(Lp_c)

        if best_q is not None and best_L < L_inc + 0.003:
            q_soc = run_sparse_soc(
                best_q, steps=44, budget=18.0,
                initial_radius=0.00045, max_rad=0.0012, finish=True,
            )
            if q_soc is not None:
                qs_c, Ls_c = _precision_clearance(q_soc)
                if float(_smo(qs_c)) < 0.0 and Ls_c < best_L:
                    best_q, best_L = qs_c, float(Ls_c)
            if best_L < L_inc - 1e-9:
                q_soc2 = run_sparse_soc(
                    best_q, steps=54, budget=22.0,
                    initial_radius=0.0005, max_rad=0.0016, finish=True,
                )
                if q_soc2 is not None:
                    qs2, Ls2 = _precision_clearance(q_soc2)
                    if float(_smo(qs2)) < 0.0 and Ls2 < best_L:
                        best_q, best_L = qs2, float(Ls2)
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def _orient_slab_vertical(arr0: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    """Shift to [0, L]^2 and rotate 90deg if needed so tilted slab spans Y (tall) and orth sea sits on X>=x_slab_max."""
    q = arr0.copy()
    c = np.abs(np.cos(q[:, 2])); s = np.abs(np.sin(q[:, 2])); hw = 0.5 * (c + s)
    q[:, 0] -= float((q[:, 0] - hw).min())
    q[:, 1] -= float((q[:, 1] - hw).min())
    L = float(max((q[:, 0] + hw).max(), (q[:, 1] + hw).max()))
    ang = np.mod(q[:, 2], math.pi / 2.0)
    tilt = q[(ang > 0.06) & (ang < math.pi / 2.0 - 0.06)]
    if len(tilt) >= 8:
        tw = float(tilt[:, 0].max() - tilt[:, 0].min())
        th = float(tilt[:, 1].max() - tilt[:, 1].min())
        if tw > th:
            q = np.column_stack([q[:, 1], q[:, 0], math.pi / 2.0 - q[:, 2]])
            c = np.abs(np.cos(q[:, 2])); s = np.abs(np.sin(q[:, 2])); hw = 0.5 * (c + s)
            q[:, 0] -= float((q[:, 0] - hw).min())
            q[:, 1] -= float((q[:, 1] - hw).min())
            tilt = q[(np.mod(q[:, 2], math.pi / 2.0) > 0.06) & (np.mod(q[:, 2], math.pi / 2.0) < math.pi / 2.0 - 0.06)]
        # Flip X if slab is closer to right wall than left wall so orth sea sits on the right!
        if float(tilt[:, 0].mean()) > 0.5 * L:
            q[:, 0] = L - q[:, 0]
            q[:, 2] = -q[:, 2]
            tilt = q[(np.mod(q[:, 2], math.pi / 2.0) > 0.06) & (np.mod(q[:, 2], math.pi / 2.0) < math.pi / 2.0 - 0.06)]
        x_t0, x_t1 = float(tilt[:, 0].min()), float(tilt[:, 0].max())
    else:
        x_t0, x_t1 = 0.0, L
    return q, L, x_t0, x_t1


def build_m2p1_slice_seeds(
    n_t: int, gs: Dict[int, np.ndarray], Ls: Dict[int, float],
) -> List[Tuple[np.ndarray, np.ndarray, float, str, int]]:
    """Build targeted slab-slice, end-cap-shave, and warm-compression seeds for m_t^2 + 1."""
    m_t = int(math.isqrt(n_t))
    assert n_t == m_t * m_t + 1
    out = []

    # 1. Excision from strictly taller m^2+1 donors (m_d = m_t + 1, m_t + 2, m_t + 3, m_t + 4)
    for dm in (1, 2, 3, 4):
        m_d = m_t + dm
        n_d = m_d * m_d + 1
        if n_d not in gs:
            continue
        f_d = Ls[n_d] - m_d
        f_t = Ls[n_t] - m_t
        if f_d >= f_t + 0.001:
            continue
        qd, L_d, x_t0, x_t1 = _orient_slab_vertical(gs[n_d])
        L_new = L_d - float(dm)
        ang = np.mod(qd[:, 2], math.pi / 2.0)
        a_fold = np.minimum(ang, math.pi / 2.0 - ang)
        da = float(np.median(a_fold[a_fold > 0.06])) if np.any(a_fold > 0.06) else math.radians(21.5)

        # First remove dm pure orthogonal columns from the right sea (x > L_new - 0.1)!
        # Check whether right side has >= dm orthogonal columns:
        right_free = L_d - (x_t1 + 0.65)
        if right_free < dm - 0.2:
            # Instead shift from left if left has free columns, or take interior x-cut
            x_cut_pos = L_new - 0.05
        else:
            x_cut_pos = L_new - 0.05

        # Filter X <= L_new - 0.35 (keeps all tilted slab + (orth_cols - dm) columns!)
        q_x = qd[qd[:, 0] <= x_cut_pos].copy()

        # Now slice dm units horizontally at several y_cut locations:
        #   - top end-cap (y_cut = L_new - 1.5, L_new - 2.5)
        #   - bottom end-cap (y_cut = 1.5, 2.5)
        #   - interior mid-slab (y_cut = 0.5*L_new, 0.35*L_new, 0.65*L_new)
        y_cuts = [
            ('TOP', L_new - 1.8),
            ('BOT', 1.8),
            ('MID', 0.5 * L_new),
            ('Q1', 0.32 * L_new),
            ('Q3', 0.68 * L_new),
        ]
        for ytag, yc in y_cuts:
            # Keep squares below yc + 0.38 and squares above yc + dm - 0.38 (shifted down by dm!)
            low = q_x[q_x[:, 1] <= yc + 0.38].copy()
            high = q_x[q_x[:, 1] >= yc + dm - 0.38].copy()
            high[:, 1] -= float(dm)
            comb = np.vstack([low, high])
            # Clip cleanly to [0, L_new]^2
            c = np.abs(np.cos(comb[:, 2])); s = np.abs(np.sin(comb[:, 2])); hw = 0.5 * (c + s)
            comb[:, 0] = np.clip(comb[:, 0], hw, L_new - hw)
            comb[:, 1] = np.clip(comb[:, 1], hw, L_new - hw)

            # Adjust count to exact n_t!
            if len(comb) > n_t:
                comb = _greedy_delete_overlaps(comb, len(comb) - n_t, focus_xy=(0.5 * (x_t0 + x_t1), yc))
            elif len(comb) < n_t:
                # Pad missing squares right inside the cut seam band at median tilt angle
                need = n_t - len(comb)
                rng = np.random.default_rng(n_t * 31 + dm * 7 + len(ytag))
                pads = []
                for pi in range(need):
                    px = float(x_t0 + (x_t1 - x_t0) * ((pi + 0.5) / max(1, need)))
                    py = float(np.clip(yc + rng.uniform(-0.5, 0.5), 0.6, L_new - 0.6))
                    pads.append((px, py, da))
                comb = np.vstack([comb, np.asarray(pads, dtype=np.float64)])

            if len(comb) != n_t:
                continue
            for rtag, r_m in (('t', 3.4), ('w', 5.6)):
                msk = (np.abs(comb[:, 1] - yc) <= r_m).astype(np.uint8)
                # Always allow top & bottom end-cap rows to bend slightly when slicing!
                if ytag in ('TOP', 'BOT'):
                    msk[(comb[:, 1] <= 3.5) | (comb[:, 1] >= L_new - 3.5)] = 1
                out.append((comb.copy(), msk, da, f'SL_{n_d}d-{dm}_{ytag}{rtag}', 1))

    # 2. Warm direct-slab compression on incumbent itself (end-cap melt + tilted-slab shear!)
    qi, L_i, x0_i, x1_i = _orient_slab_vertical(gs[n_t])
    ang = np.mod(qi[:, 2], math.pi / 2.0)
    a_fold = np.minimum(ang, math.pi / 2.0 - ang)
    da_i = float(np.median(a_fold[a_fold > 0.06])) if np.any(a_fold > 0.06) else math.radians(21.5)
    # Mask A: Top & Bottom 4.5-unit end-caps of tilted slab (re-optimizes end-cap bending!)
    m_ec = (((qi[:, 1] <= 4.5) | (qi[:, 1] >= L_i - 4.5)) & (qi[:, 0] <= x1_i + 1.8)).astype(np.uint8)
    out.append((qi.copy(), m_ec, da_i, f'ECAP_{n_t}', 0))
    # Mask B: Entire tilted slab + 1 orth seam column (lets whole tilted angle shift by +-1.5 deg!)
    m_sl = ((qi[:, 0] <= x1_i + 1.5)).astype(np.uint8)
    out.append((qi.copy(), m_sl, da_i, f'SLAB_{n_t}', 0))
    # Mask C: Whole box gentle deep crush
    out.append((qi.copy(), np.ones(n_t, dtype=np.uint8), da_i, f'FULL_{n_t}', 0))

    return out


def gpu_m2p1_deep_melt(
    feng,
    seeds: List[Tuple[np.ndarray, np.ndarray, float, str, int]],
    L_inc: float,
    L_ref: float,
    B: int = 512,
    deep_mult: float = 1.6,
) -> List[Tuple[float, np.ndarray, str]]:
    from family_gpu import _center_rect, _inflated_rect_f
    from gpu_engine import D4BasinSet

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
        arr_s, msk_s, da_s, tg_s, regime = seeds[si]
        q, _, _ = _center_rect(arr_s)
        pos_list.append(q)
        masks[b] = np.asarray(msk_s, dtype=np.uint8)
        dom_a[b] = float(da_s)
        tags.append(tg_s)
        r4 = (rep % 4) / 3.0
        r4b = ((rep // 4) % 4) / 3.0
        if regime == 0:
            wx0[b] = float(L_inc + 0.001 + 0.015 * r4)
            wx1[b] = float(L_ref - 0.0005 + 0.0015 * r4b)
            t0_a[b] = float(10.0 ** (-4.4 + 1.5 * r4))
        else:
            wx0[b] = float(L_inc + 0.008 + 0.055 * r4)
            wx1[b] = float(L_ref - 0.0005 + min(gap * 0.4, 0.003) * r4b)
            t0_a[b] = float(10.0 ** (-3.4 + 1.9 * r4))

    # Stage 1: Extra-Deep Masked-Seam / End-Cap SA
    n_act = max(48, int(np.median(masks.sum(axis=1))))
    steps_m = int(deep_mult * max(200_000, min(680_000, 1800 * n_act)))
    p_m, _ = feng.run_sa_rect(
        pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a, dom_a, nw, nm, masks,
        np.ones(B, dtype=np.float32), steps_m,
    )

    # Stage 2: Extra-Deep Whole-Box Release SA
    steps_f = int(deep_mult * max(320_000, min(980_000, 1100 * n)))
    p_sa, e_sa = feng.run_sa_rect(
        [p_m[b] for b in range(B)], 0.5 * (wx0 + wx1), 0.5 * (wx0 + wx1), wx1, wx1,
        t0_a * 0.50, t1_a, dom_a, nw, nm, masks, np.full(B, 0.65, dtype=np.float32), steps_f,
    )

    picked = []
    per_seed = max(2, min(6, 64 // max(1, n_sd)))
    for si in range(n_sd):
        idxs = np.arange(si, B, n_sd)
        ord_s = idxs[np.argsort(e_sa[idxs])[:per_seed]]
        picked.extend(ord_s.tolist())
    top_k = np.asarray(picked[:64], dtype=np.int64)
    K = len(top_k)
    p_cr = p_sa[top_k]
    p_tags = [tags[int(i)] for i in top_k]

    # Stage 3: 18-round Verlet-FP32 Aniso-Shear Crush + Unbiased Heal
    le = np.full(K, float(L_ref), dtype=np.float32)
    for rd in range(18):
        sh = rng.uniform(-0.025, 0.025, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
        cr = rng.uniform(0.003, 0.022, K).astype(np.float32)
        p_cr, _ = feng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 350, 220, 950)
    le_h = np.full(K, float(L_inc), dtype=np.float32)
    p_cr, _ = feng.run_f32_rect_crush(p_cr, le_h, le_h, le_h, le_h, 0, 0, 1600)

    # Stage 4a + 4b: Exact FP64 varF (D4-dedup top 16)
    L_init = np.array([min(L_inc + 0.08, _inflated_rect_f(p_cr[k], 0, 0)[0]) for k in range(K)], dtype=np.float64)
    p64, _, _ = feng.run_f64_rect_varF(p_cr, np.zeros(K), np.zeros(K), L_init, steps=4000, gamma_start=0.0012, gamma_end=2e-7)

    scored = sorted([(_inflated_rect_f(p64[k], 0, 0)[0], k, _inflated_rect_f(p64[k], 0, 0)[2]) for k in range(K)], key=lambda x: x[0])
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
    p_deep, _, _ = feng.run_f64_rect_varF(
        p64[top_idx], np.zeros(len(top_idx)), np.zeros(len(top_idx)),
        np.asarray(top_L0, dtype=np.float64),
        steps=10000, gamma_start=1.0e-4, gamma_end=1.2e-7,
    )
    out = [(_inflated_rect_f(p_deep[i], 0, 0)[0], _inflated_rect_f(p_deep[i], 0, 0)[2], p_tags[orig_k]) for i, orig_k in enumerate(top_idx)]
    out.sort(key=lambda x: x[0])
    return out


def main():
    from family_gpu import FamilyGPUEngine
    from gpu_engine import basin_dist_d4, normalize_pose
    from thermal_guard import gpu_guard

    ap = argparse.ArgumentParser()
    ap.add_argument('--only', type=int, nargs='*', default=[401, 530, 842, 785, 677, 577, 626, 442, 485])
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--deep', type=float, default=1.6)
    args = ap.parse_args()

    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()}
    feng = FamilyGPUEngine()

    print(f'=== GEN 40D m^2+1 SLAB-SLICE & ENDCAP RTX 5090 MELT | targets={args.only} B={args.B} book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)
    total_wins = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for n in args.only:
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            mgr.reload()
            L_inc = float(mgr.Ls[n])
            rL = float(ref[n])
            gpu_guard.check()
            seeds = build_m2p1_slice_seeds(n, mgr.gs, mgr.Ls)
            t0 = time.time()
            gpu_out = gpu_m2p1_deep_melt(feng, seeds, L_inc, rL, B=args.B, deep_mult=args.deep)
            dt_g = time.time() - t0
            best_g = gpu_out[0][0] if gpu_out else 1e9
            print(f'[m^2+1] n={n:4d} inc={L_inc:.6f} ref={rL:.6f} | seeds={len(seeds)} | GPU[{dt_g:.1f}s] best_L={best_g:.6f} (dL={(L_inc-best_g)*1000:+.3f}mm)', flush=True)

            jobs = [(n, qg, L_inc, rL, tgg) for (Lg, qg, tgg) in gpu_out[:12] if Lg < L_inc + 0.015]
            if not jobs:
                continue
            wins = []
            p_inc_n = normalize_pose(mgr.gs[n])
            for rn, bL, bq, btg in ex.map(_polish_worker, jobs):
                if bq is not None and bL < L_inc - 1e-6:
                    print(f'  *** m^2+1 WIN n={rn:4d} ({btg}) L={bL:.6f} (dL={(L_inc-bL)*1000:+.3f}mm)', flush=True)
                    wins.append((rn, bq, f'G40D_{btg}'))
                elif bq is not None and bL < L_inc + 0.003:
                    d4 = float(basin_dist_d4(normalize_pose(bq), p_inc_n))
                    if d4 > 0.04:
                        sp = STONE_DIR / f'g40d_n{rn}_{int(round((bL-L_inc)*1e6)):+d}u_d4{int(d4*1000)}_{btg[:16]}.npz'
                        if not sp.exists():
                            np.savez_compressed(sp, arr=bq, L=bL, d4=d4, tag=btg)
            if wins:
                mgr.reload()
                rep = mgr.try_certify_and_publish(wins[:3], gen_tag='gen40d-m2p1-melt', cascade_lshell=True, polish_cascade=True)
                if rep is not None:
                    total_wins += 1
    print(f'=== GEN 40D m^2+1 DONE | wins={total_wins} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)


if __name__ == '__main__':
    main()
