"""Gen 40A-1: Live Full Re-Harvest of .brick_catalog/ from all 29+ new overnight winners
+ Exhaustive Low-Overlap 2-Brick Corner-Kiss (DK(0,0) / K=0 / K=1) & 1-Slab CPU SQP/IPM/SOC Harvester!

Runs purely on CPU (safe to run alongside RTX 5090 tasks; zero CUDA import!).
Also exports a ranked JSON target queue (`gen40_gpu_melt_targets.json`) of high-value
2-Brick Corner-Kiss & Cross-Shell XDK (ov=0.05..0.55) seeds for our RTX 5090 B=512 GPU Melt engine!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
OUT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import (
    BrickCatalog, extract_subbricks_from_packing, make_brick, rect_bbox,
    sat_max_overlap, sat_total_penalty,
)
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


def _get_brick_oriented(arr0: np.ndarray, trans: bool, fx_flip: bool, fy_flip: bool) -> Tuple[np.ndarray, float, float]:
    arr = arr0.copy()
    if trans:
        arr = np.column_stack([arr[:, 1], arr[:, 0], math.pi / 2.0 - arr[:, 2]])
    c = np.abs(np.cos(arr[:, 2]))
    s = np.abs(np.sin(arr[:, 2]))
    hw = 0.5 * (c + s)
    x0, x1 = float((arr[:, 0] - hw).min()), float((arr[:, 0] + hw).max())
    y0, y1 = float((arr[:, 1] - hw).min()), float((arr[:, 1] + hw).max())
    arr[:, 0] -= x0
    arr[:, 1] -= y0
    W, H = x1 - x0, y1 - y0
    if fx_flip:
        arr[:, 0] = W - arr[:, 0]
        arr[:, 2] = -arr[:, 2]
    if fy_flip:
        arr[:, 1] = H - arr[:, 1]
        arr[:, 2] = -arr[:, 2]
    return arr, W, H


def _make_orth(nx: int, ny: int, x0: float, y0: float) -> np.ndarray:
    if nx <= 0 or ny <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    xs = np.arange(nx, dtype=np.float64) + 0.5 + x0
    ys = np.arange(ny, dtype=np.float64) + 0.5 + y0
    xx, yy = np.meshgrid(xs, ys)
    return np.column_stack([xx.ravel(), yy.ravel(), np.zeros(nx * ny, dtype=np.float64)])


def assemble_2brick_kiss(
    a: int, b: int, arr1: np.ndarray, t1: bool, arr2: np.ndarray, t2: bool,
    fx1: bool, fy1: bool, fx2: bool, fy2: bool, L_box: float,
) -> Tuple[np.ndarray, float]:
    """Assemble exact-n 2-brick corner-kissing layout in [0, L_box]^2:
      BL = b x b orth at [0, b] x [0, b]
      TR = a x a orth at [L_box - a, L_box] x [L_box - a, L_box]
      BR = (a+f) x (b+f) brick1 flush at right & bottom: [L_box - W1, L_box] x [0, H1]
      TL = (b+f) x (a+f) brick2 flush at left & top:    [0, W2] x [L_box - H2, L_box]
    """
    b1, W1, H1 = _get_brick_oriented(arr1, t1, fx1, fy1)
    b2, W2, H2 = _get_brick_oriented(arr2, t2, fx2, fy2)
    L_use = max(L_box, b + W1, a + W2, a + H1, b + H2)
    b1p = b1.copy()
    b1p[:, 0] += L_use - W1
    b2p = b2.copy()
    b2p[:, 1] += L_use - H2
    bl = _make_orth(b, b, 0.0, 0.0)
    tr = _make_orth(a, a, L_use - a, L_use - a)
    full = np.vstack([bl, tr, b1p, b2p])
    # Center to [0, L]^2
    c = np.abs(np.cos(full[:, 2]))
    s = np.abs(np.sin(full[:, 2]))
    hw = 0.5 * (c + s)
    full[:, 0] -= float((full[:, 0] - hw).min())
    full[:, 1] -= float((full[:, 1] - hw).min())
    ov = float(sat_max_overlap(full))
    return full, ov


def _polish_worker(job: Tuple[int, np.ndarray, float, float, str]) -> Tuple[int, float, Optional[np.ndarray], str]:
    n, q_in, L_inc, L_ref, tag = job
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from long_ipm import _alm_prepolish
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from infeasible_corner_sqp import solve_infeasible_sqp
        from family_bricks import sat_max_overlap as _smo

        q = q_in.copy()
        ov0 = float(_smo(q))
        best_q, best_L = None, 1e9

        if ov0 > 0.015:
            qh = _alm_prepolish(q, L_inc - 0.0002, outer_iters=14, inner_iters=220)
            if qh is not None and float(_smo(qh)) < ov0:
                q = qh
                ov0 = float(_smo(q))

        if ov0 > 1e-10 and ov0 < 0.08:
            L_tgt = max(L_ref - 0.001, L_inc - 0.003)
            q_sqp = solve_infeasible_sqp(
                q, L_tgt, steps=40, budget=22.0,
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

        if best_q is not None and best_L < L_inc + 0.004:
            fp, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
            if qp is not None:
                qp_c, Lp_c = _precision_clearance(qp)
                if float(_smo(qp_c)) < 0.0 and Lp_c < best_L:
                    best_q, best_L = qp_c, float(Lp_c)

        if best_q is not None and best_L < L_inc + 0.0025:
            q_soc = run_sparse_soc(
                best_q, steps=40, budget=18.0,
                initial_radius=0.00045, max_rad=0.0012, finish=True,
            )
            if q_soc is not None:
                qs_c, Ls_c = _precision_clearance(q_soc)
                if float(_smo(qs_c)) < 0.0 and Ls_c < best_L:
                    best_q, best_L = qs_c, float(Ls_c)
            if best_L < L_inc - 1e-9:
                q_soc2 = run_sparse_soc(
                    best_q, steps=48, budget=20.0,
                    initial_radius=0.0005, max_rad=0.0016, finish=True,
                )
                if q_soc2 is not None:
                    qs2, Ls2 = _precision_clearance(q_soc2)
                    if float(_smo(qs2)) < 0.0 and Ls2 < best_L:
                        best_q, best_L = qs2, float(Ls2)

        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def reharvest_catalog_from_book(mgr: CertifiedBookManager) -> Tuple[BrickCatalog, int]:
    """Re-harvest subbricks across ALL groups n=5..1000 (especially our 29+ new overnight winners!)."""
    cat = BrickCatalog()
    cat.load()
    added = 0
    t0 = time.time()
    for n in range(10, 1001):
        arr = mgr.gs[n]
        L = mgr.Ls[n]
        subs = extract_subbricks_from_packing(arr, tag_prefix=f'g40_n{n}')
        for b in subs:
            if cat.add(b):
                added += 1
        # Also add whole packing as a brick if S > 0
        m = int(math.isqrt(n))
        S = n - m * m
        if S > 0 and L < m + 0.995:
            wb = make_brick(m, m, S, arr, tag=f'g40_whole_n{n}')
            if wb is not None and cat.add(wb):
                added += 1
    if added > 0:
        cat.save()
    print(f'[reharvest] Scanned n=10..1000 in {time.time()-t0:.1f}s -> +{added} NEW Pareto bricks in .brick_catalog/ (total shapes={len(cat.by_shape)})', flush=True)
    return cat, added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--max-cpu-ov', type=float, default=0.22)
    args = ap.parse_args()

    mgr = CertifiedBookManager()
    ref = json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8'))
    cat, n_added = reharvest_catalog_from_book(mgr)

    # Build fast lookup by (a, b, g) -> top 2 bricks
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

    cpu_jobs = []
    gpu_queue = []

    for n in range(100, 1001):
        rL = float(ref[str(n)])
        L_inc = float(mgr.Ls[n])
        if L_inc - rL < 1e-4:
            continue
        m = int(math.isqrt(n))
        S = n - m * m
        if S <= 0:
            continue
        f_inc = L_inc - m

        # 1. Check 1-slab (w, m, S) exact zero-overlap wins!
        for w in range(4, m):
            for (f1, a1, t1, tg1) in by_key.get((w, m, S), [])[:1]:
                if f1 < f_inc - 2e-4:
                    b1, W1, H1 = _get_brick_oriented(a1, t1, False, False)
                    L_use = max(m + f1, (m - w) + W1, H1)
                    if L_use < L_inc - 2e-4:
                        orth = _make_orth(m - w, m, 0.0, 0.0)
                        b1p = b1.copy()
                        b1p[:, 0] += m - w
                        full = np.vstack([orth, b1p])
                        ov = float(sat_max_overlap(full))
                        if ov < 0.05 and len(full) == n:
                            cpu_jobs.append((n, full, L_inc, rL, f'G40_1SLAB_{w}x{m}g{S}'))

        # 2. Check 2-brick corner-kissing across all (a, b, g1, g2)
        best_low = None
        best_gpu = None
        for a in range(4, m - 3):
            b = m - a
            for g1 in range(1, S):
                g2 = S - g1
                L1 = by_key.get((a, b, g1), [])[:2]
                L2 = by_key.get((b, a, g2), [])[:2]
                if not L1 or not L2:
                    continue
                for (f1, arr1, t1, tg1) in L1:
                    for (f2, arr2, t2, tg2) in L2:
                        f = max(f1, f2)
                        if f >= f_inc - 3e-4:
                            continue
                        L_est = m + f
                        # Quick check all 16 flips using only corner squares first!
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
                        dL_est = L_inc - L_est
                        if ov <= args.max_cpu_ov:
                            if best_low is None or (ov < 0.05 and L_est < best_low[1]) or (best_low[0] >= 0.05 and ov < best_low[0]):
                                best_low = (ov, L_est, a, b, g1, g2, arr1, t1, arr2, t2, fx1, fy1, fx2, fy2)
                        if ov <= 0.92 and dL_est >= 0.0006:
                            score_est = dL_est / math.sqrt(n)
                            if best_gpu is None or (dL_est - 0.015 * ov > best_gpu[0]):
                                best_gpu = (dL_est - 0.015 * ov, ov, L_est, dL_est, score_est, a, b, g1, g2, tg1, tg2)

        if best_low is not None:
            ov, L_est, a, b, g1, g2, arr1, t1, arr2, t2, fx1, fy1, fx2, fy2 = best_low
            full, full_ov = assemble_2brick_kiss(a, b, arr1, t1, arr2, t2, fx1, fy1, fx2, fy2, L_est)
            if len(full) == n and full_ov <= args.max_cpu_ov + 0.02:
                cpu_jobs.append((n, full, L_inc, rL, f'G40_2BKISS_{a}x{b}_g{g1}+{g2}_ov{full_ov:.3f}'))
                print(f'  [CPU-SEED] n={n:4d} inc={L_inc:.5f} L0={L_est:.5f} (dL={(L_inc-L_est)*1000:+6.2f}mm) ov={full_ov:.4f} ({a}x{b} g={g1}+{g2})', flush=True)

        if best_gpu is not None:
            _, ov, L_est, dL_est, score_est, a, b, g1, g2, tg1, tg2 = best_gpu
            gpu_queue.append({
                'n': n, 'm': m, 'S': S, 'L_inc': L_inc, 'L_ref': rL,
                'L_est': L_est, 'dL_mm': round(dL_est * 1000, 3), 'score_est': round(score_est, 7),
                'ov': round(ov, 5), 'a': a, 'b': b, 'g1': g1, 'g2': g2, 'tg1': tg1, 'tg2': tg2,
            })

    gpu_queue.sort(key=lambda d: -d['score_est'])
    qpath = OUT_DIR / 'gen40_2bkiss_gpu_queue.json'
    qpath.write_text(json.dumps(gpu_queue, indent=2), encoding='utf8')
    print(f'[scan] Found {len(cpu_jobs)} low-overlap CPU 2B-kiss/1-slab seeds & {len(gpu_queue)} GPU 2B-kiss melt targets (saved -> {qpath.name})', flush=True)

    if not cpu_jobs:
        return

    wins = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for n, best_L, best_q, tag in ex.map(_polish_worker, cpu_jobs):
            L_inc = float(mgr.Ls[n])
            if best_q is not None and best_L < L_inc - 1e-6:
                print(f'  *** G40 2BKISS WIN n={n:4d} ({tag}) L={best_L:.6f} (dL={(L_inc-best_L)*1000:+.3f}mm)', flush=True)
                wins.append((n, best_q, tag))

    if wins:
        mgr.reload_if_newer()
        mgr.try_certify_and_publish(wins, gen_tag='gen40-2bkiss-cpu', cascade_lshell=True, polish_cascade=True)


if __name__ == '__main__':
    main()
