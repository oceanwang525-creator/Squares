"""Gen 41C RTX 5090 Engine: Ultra-Deep (4M-Move!) Masked Cut-Seam Melt for Full-Interior Mid-Body Excision Seeds!

Loads the high-leverage moderate-overlap seeds (`ov in (0.06, 0.28)`, `L_new <= L_inc - 3mm`, e.g.
973->853 -32mm, 741->637 -36mm, 973->912 -22mm, 972->636/795/687, 544->499) saved by Gen 41B
`midbody_excise_cpu.py`, and melts ONLY the exact `(xc, yc)` cut-cross seam (`|x-xc| <= r` or
`|y-yc| <= r`) with 10x deeper RTX 5090 B=512 annealing (3M-5M moves, ~18s per group!) while
locking 100% of the donor's golden beveled kiss-corners & outer crystal lattices!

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
GPU_Q_DIR = OUT_DIR / 'midbody_gpu_queue'
STONE_DIR = GEN35 / 'stones'
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import sat_max_overlap, rect_bbox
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
            q_sqp = solve_infeasible_sqp(q, max(L_ref - 0.0005, L_inc - 0.004), steps=38, budget=18.0, max_rad=0.002, initial_radius=0.0012, finish=True)
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                q_c, L_c = _precision_clearance(q_sqp)
                if float(_smo(q_c)) < 0.0 and L_c < best_L:
                    best_q, best_L = q_c, float(L_c); q = q_c
        q_c, L_c = _precision_clearance(q)
        if float(_smo(q_c)) < 0.0 and L_c < best_L:
            best_q, best_L = q_c, float(L_c)
        if best_q is not None and best_L < L_inc + 0.005:
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=36, do_buckling=True)
            if qp is not None:
                qp_c, Lp_c = _precision_clearance(qp)
                if float(_smo(qp_c)) < 0.0 and Lp_c < best_L:
                    best_q, best_L = qp_c, float(Lp_c)
        if best_q is not None and best_L < L_inc + 0.0025:
            qs = run_sparse_soc(best_q, steps=44, budget=18.0, initial_radius=0.00045, max_rad=0.0012, finish=True)
            if qs is not None:
                qs_c, Ls_c = _precision_clearance(qs)
                if float(_smo(qs_c)) < 0.0 and Ls_c < best_L:
                    best_q, best_L = qs_c, float(Ls_c)
            if best_L < L_inc - 1e-9:
                qs2 = run_sparse_soc(best_q, steps=54, budget=22.0, initial_radius=0.0005, max_rad=0.0016, finish=True)
                if qs2 is not None:
                    q2_c, L2_c = _precision_clearance(qs2)
                    if float(_smo(q2_c)) < 0.0 and L2_c < best_L:
                        best_q, best_L = q2_c, float(L2_c)
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def ultradeep_gpu_cut_melt(feng, seeds: List[Tuple[np.ndarray, np.ndarray, float, str]], L_inc: float, L_ref: float, B: int = 512) -> List[Tuple[float, np.ndarray, str]]:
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

    gap = max(0.003, L_inc - L_ref)
    for b in range(B):
        si = b % n_sd
        rep = b // n_sd
        arr_s, msk_s, da_s, tg_s = seeds[si]
        q, _, _ = _center_rect(arr_s)
        pos_list.append(q)
        masks[b] = np.asarray(msk_s, dtype=np.uint8)
        dom_a[b] = float(da_s)
        tags.append(tg_s)
        r4 = (rep % 4) / 3.0
        r4b = ((rep // 4) % 4) / 3.0
        # Let cut seam breathe slightly above L_inc during melt, then slam shut below L_ref!
        wx0[b] = float(L_inc + 0.012 + 0.065 * r4)
        wx1[b] = float(L_ref - 0.0005 + min(gap * 0.5, 0.003) * r4b)
        t0_a[b] = float(10.0 ** (-3.2 + 1.8 * r4))

    # Stage 1: ULTRA-DEEP Masked Cut-Seam Melt (1.5M - 2.2M moves!)
    steps_m = max(900_000, min(2_200_000, 3200 * n))
    p_m, _ = feng.run_sa_rect(
        pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a, dom_a, nw, nm, masks,
        np.ones(B, dtype=np.float32), steps_m,
    )

    # Stage 2: ULTRA-DEEP Whole-Box Release (1.5M - 2.5M moves!)
    steps_f = max(1_000_000, min(2_500_000, 3400 * n))
    p_sa, e_sa = feng.run_sa_rect(
        [p_m[b] for b in range(B)], 0.5 * (wx0 + wx1), 0.5 * (wx0 + wx1), wx1, wx1,
        t0_a * 0.45, t1_a, dom_a, nw, nm, masks, np.full(B, 0.62, dtype=np.float32), steps_f,
    )

    picked = []
    per_seed = max(4, min(16, 64 // max(1, n_sd)))
    for si in range(n_sd):
        idxs = np.arange(si, B, n_sd)
        ord_s = idxs[np.argsort(e_sa[idxs])[:per_seed]]
        picked.extend(ord_s.tolist())
    top_k = np.asarray(picked[:64], dtype=np.int64)
    K = len(top_k)
    p_cr = p_sa[top_k]
    p_tags = [tags[int(i)] for i in top_k]

    # Stage 3: 20-round Verlet-FP32 Aniso-Shear Crush + Heal
    le = np.full(K, float(L_ref), dtype=np.float32)
    for rd in range(20):
        sh = rng.uniform(-0.028, 0.028, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
        cr = rng.uniform(0.004, 0.024, K).astype(np.float32)
        p_cr, _ = feng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 350, 220, 950)
    le_h = np.full(K, float(L_inc), dtype=np.float32)
    p_cr, _ = feng.run_f32_rect_crush(p_cr, le_h, le_h, le_h, le_h, 0, 0, 1600)

    # Stage 4: Two-Stage FP64 varF (D4-dedup top 16)
    L_init = np.array([min(L_inc + 0.08, _inflated_rect_f(p_cr[k], 0, 0)[0]) for k in range(K)], dtype=np.float64)
    p64, _, _ = feng.run_f64_rect_varF(p_cr, np.zeros(K), np.zeros(K), L_init, steps=4000, gamma_start=0.0012, gamma_end=2e-7)

    scored = sorted([(_inflated_rect_f(p64[k], 0, 0)[0], k, _inflated_rect_f(p64[k], 0, 0)[2]) for k in range(K)], key=lambda x: x[0])
    d4_set = D4BasinSet(thresh=0.025)
    top_idx, top_L0 = [], []
    for L_inf, k, q_inf in scored:
        if d4_set.is_novel(q_inf):
            d4_set.add(q_inf); top_idx.append(k); top_L0.append(L_inf)
            if len(top_idx) >= 16:
                break
    if not top_idx:
        return []
    p_deep, _, _ = feng.run_f64_rect_varF(
        p64[top_idx], np.zeros(len(top_idx)), np.zeros(len(top_idx)),
        np.asarray(top_L0, dtype=np.float64), steps=10000, gamma_start=1e-4, gamma_end=1.2e-7,
    )
    out = [(_inflated_rect_f(p_deep[i], 0, 0)[0], _inflated_rect_f(p_deep[i], 0, 0)[2], p_tags[orig_k]) for i, orig_k in enumerate(top_idx)]
    out.sort(key=lambda x: x[0])
    return out


def main():
    from family_gpu import FamilyGPUEngine
    from gpu_engine import basin_dist_d4, normalize_pose
    from thermal_guard import gpu_guard

    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=45)
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()

    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()
    by_n: Dict[int, List[Path]] = {}
    for sp in sorted(GPU_Q_DIR.glob('mid_n*.npz')):
        with np.load(sp, allow_pickle=False) as z:
            n = int(z['n'])
            by_n.setdefault(n, []).append(sp)

    ranked = sorted([((mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n), n) for n in by_n if n in mgr.ref and (mgr.Ls[n] - mgr.ref[n]) > 2e-4], reverse=True)
    targets = [n for _, n in ranked[:args.top]]
    print(f'=== GEN 41C ULTRA-DEEP MID-BODY CUT-SEAM GPU MELT | targets={len(targets)} B={args.B} book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)

    feng = FamilyGPUEngine()
    total_wins = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for idx, n in enumerate(targets, 1):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            mgr.reload()
            L_inc = float(mgr.Ls[n]); rL = float(mgr.ref[n])
            if L_inc - rL < 1e-4:
                continue
            gpu_guard.check()

            seeds = []
            for sp in by_n[n][:4]:
                with np.load(sp, allow_pickle=False) as z:
                    arr = z['arr'].astype(np.float64)
                    xc, yc = float(z['xc']), float(z['yc'])
                    tg = str(z['tag'])
                ang = np.minimum(np.mod(arr[:, 2], math.pi / 2), math.pi / 2 - np.mod(arr[:, 2], math.pi / 2))
                ta = ang[ang > 0.06]
                da = float(np.median(ta)) if len(ta) >= 4 else math.radians(22.0)
                for rtag, rad in (('t', 3.2), ('w', 5.4)):
                    msk = ((np.abs(arr[:, 0] - xc) <= rad) | (np.abs(arr[:, 1] - yc) <= rad)).astype(np.uint8)
                    seeds.append((arr.copy(), msk, da, f'{tg[:20]}_{rtag}'))
            if not seeds:
                continue

            t0 = time.time()
            gpu_out = ultradeep_gpu_cut_melt(feng, seeds, L_inc, rL, B=args.B)
            dt_g = time.time() - t0
            best_g = gpu_out[0][0] if gpu_out else 1e9
            print(f'[{idx:2d}/{len(targets)}] n={n:4d} inc={L_inc:.6f} ref={rL:.6f} | seeds={len(seeds)} | GPU[{dt_g:.1f}s] best_L={best_g:.6f} (dL={(L_inc-best_g)*1000:+.3f}mm)', flush=True)

            jobs = [(n, qg, L_inc, rL, tgg) for (Lg, qg, tgg) in gpu_out[:12] if Lg < L_inc + 0.012]
            if not jobs:
                continue
            wins = []
            p_inc_n = normalize_pose(mgr.gs[n])
            for rn, bL, bq, btg in ex.map(_polish_worker, jobs):
                if bq is not None and bL < L_inc - 1e-6:
                    print(f'  *** GEN41C ULTRADEEP WIN n={rn:4d} ({btg}) L={bL:.6f} (dL={(L_inc-bL)*1000:+.3f}mm)', flush=True)
                    wins.append((rn, bq, f'G41C_{btg}'))
                elif bq is not None and bL < L_inc + 0.0025:
                    d4 = float(basin_dist_d4(normalize_pose(bq), p_inc_n))
                    if d4 > 0.04:
                        sp = STONE_DIR / f'g41c_n{rn}_{int(round((bL-L_inc)*1e6)):+d}u_d4{int(d4*1000)}_{btg[:16]}.npz'
                        if not sp.exists():
                            np.savez_compressed(sp, arr=bq, L=bL, d4=d4, tag=btg)
            if wins:
                mgr.reload()
                rep = mgr.try_certify_and_publish(wins[:3], gen_tag='gen41c-ultradeep', cascade_lshell=True, polish_cascade=True)
                if rep is not None:
                    total_wins += 1
    print(f'=== GEN 41C ULTRADEEP DONE | wins={total_wins} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)


if __name__ == '__main__':
    main()
