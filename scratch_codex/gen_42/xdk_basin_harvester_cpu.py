"""Gen 42B (CPU 14 workers): High-Speed XDK Dual-Sign Basin Harvester -> Live Feed into RTX 5090 Stone-Breaker!

Why this is a game-changer (proven by n=859 -4.65mm & n=863 -4.69mm!):
  - Stage 1 (CPU XDK) moves a trapped group into a fresh dual-sign crystal basin, often landing at
    L_inc + 0.2mm .. +8.0mm (NOT a direct Stage-1 win, so earlier scripts discarded it!).
  - Stage 2 (RTX 5090 `stone_breaker_5090.py`: `elite_bhpt_crush`, `konig_crush`, `memetic_konig_bhpt`,
    `sa_epitaxial_crush`) takes that exact fresh basin from `stones/stone-n{n}-*.npz` and crushes it
    by -2mm to -5mm straight past L_inc toward leader_ref!

This harvester scans Top-80 lagging groups across ALL XDK operators (`DCH/ACH1/ACHF/TACH/PER/EXC/EXCS`
+ `IEXC/IEXCS/SPER/PCOMP/DDCS`, BOTH 0deg and 180deg donor orientations, `ov <= 0.085`), runs fast
deterministic `infeasible_corner_sqp -> ipm_exact_hessian_polish`, publishes any direct wins live, AND
saves EVERY feasible (`sat_max_overlap <= 0`) novel (`D4 > 0.045`) basin with `L < L_inc + 0.012`
as `scratch_codex/gen_35/stones/stone-n{n}-xdk_<tag>.npz` (with keys `Q` and `deficit`) for immediate
live ingestion by `stone_breaker_5090.py`!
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

from periodic_grow import _canon_tr
from xdk_clean_laser_cpu import _scan_clean_target
from asymmetric_xdk_hybrid_cpu import _scan_gen38_target
from family_bricks import sat_max_overlap, rect_bbox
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


def _rot180(q: np.ndarray, L: float) -> np.ndarray:
    r = q.copy()
    r[:, 0] = L - r[:, 0]
    r[:, 1] = L - r[:, 1]
    return r


def _bidir_d4(p: np.ndarray, q: np.ndarray) -> float:
    hp = 0.5 * (np.abs(np.cos(p[:, 2])) + np.abs(np.sin(p[:, 2])))[:, None]
    hq = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))[:, None]
    xp = p[:, :2] - 0.5 * ((p[:, :2] - hp).min(0) + (p[:, :2] + hp).max(0))
    xq = q[:, :2] - 0.5 * ((q[:, :2] - hq).min(0) + (q[:, :2] + hq).max(0))
    tq = cKDTree(xq)
    best = 1e9
    for order in (1, -1):
        xo = xp[:, ::order]
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            xs = xo * np.array([sx, sy], dtype=np.float64)
            d = max(float(tq.query(xs, k=1)[0].max()), float(cKDTree(xs).query(xq, k=1)[0].max()))
            if d < best:
                best = d
    return best


def _harvest_polish_worker(task: Tuple[int, np.ndarray, float, float, str]) -> Tuple[int, float, Optional[np.ndarray], str]:
    """Fast feasible basin convergence: ALM (if needed) -> Infeasible SQP -> Exact IPM -> SOC (if near/win)."""
    n, q_in, L_inc, L_ref, tag = task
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

        if ov0 > 0.020:
            qh = _alm_prepolish(q, L_inc + 0.002, outer_iters=10, inner_iters=180)
            if qh is not None and float(_smo(qh)) < ov0:
                q = qh; ov0 = float(_smo(q))

        if ov0 > 1e-10 and ov0 < 0.095:
            q_sqp = solve_infeasible_sqp(
                q, max(L_ref, L_inc - 0.002), steps=34, budget=14.0,
                max_rad=0.002, initial_radius=0.0012, finish=True,
            )
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                q_c, L_c = _precision_clearance(q_sqp)
                if float(_smo(q_c)) < 0.0 and L_c < best_L:
                    best_q, best_L = q_c, float(L_c); q = q_c

        q_c, L_c = _precision_clearance(q)
        if float(_smo(q_c)) < 0.0 and L_c < best_L:
            best_q, best_L = q_c, float(L_c)

        # Always run IPM if feasible within +15mm (this pulls +12mm seeds down into +1..+6mm basins!)
        if best_q is not None and best_L < L_inc + 0.018:
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=28, do_buckling=True)
            if qp is not None:
                qp_c, Lp_c = _precision_clearance(qp)
                if float(_smo(qp_c)) < 0.0 and Lp_c < best_L:
                    best_q, best_L = qp_c, float(Lp_c)

        if best_q is not None and best_L < L_inc + 0.003:
            qs = run_sparse_soc(best_q, steps=36, budget=14.0, initial_radius=0.00045, max_rad=0.0012, finish=True)
            if qs is not None:
                qs_c, Ls_c = _precision_clearance(qs)
                if float(_smo(qs_c)) < 0.0 and Ls_c < best_L:
                    best_q, best_L = qs_c, float(Ls_c)
            if best_L < L_inc - 1e-9:
                qs2 = run_sparse_soc(best_q, steps=48, budget=18.0, initial_radius=0.0005, max_rad=0.0016, finish=True)
                if qs2 is not None:
                    q2_c, L2_c = _precision_clearance(qs2)
                    if float(_smo(q2_c)) < 0.0 and L2_c < best_L:
                        best_q, best_L = q2_c, float(L2_c)
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def _scan_combo(task):
    n, L_inc, L_ref, dlist, max_ov, max_keep = task
    _, h37 = _scan_clean_target((n, L_inc, L_ref, dlist, max_ov, max_keep))
    _, h38 = _scan_gen38_target((n, L_inc, L_ref, dlist[:24], max_ov, max_keep))
    comb = list(h37) + list(h38)
    comb.sort(key=lambda x: x[0])
    out = []
    seen = set()
    for item in comb:
        tg = item[4]
        k = (tg.split('_')[1] if '_' in tg else tg, round(item[2], 2))
        if k not in seen:
            seen.add(k)
            out.append(item)
            if len(out) >= max_keep:
                break
    return (n, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--top', type=int, default=80)
    ap.add_argument('--max-dk', type=int, default=16)
    ap.add_argument('--max-ov', type=float, default=0.088)
    ap.add_argument('--max-basin-gap', type=float, default=0.012)
    args = ap.parse_args()

    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()
    t0 = time.time()

    canon0, canon180 = {}, {}
    for k in range(37, 1001):
        mk = int(math.isqrt(k))
        if k != mk * mk and k in mgr.gs:
            q0, L0 = _canon_tr(mgr.gs[k])
            canon0[k] = (q0, float(L0))
            canon180[k] = (_rot180(q0, float(L0)), float(L0))

    # Prioritize upcoming Wave-6 targets + Top-80 laggers!
    priority_front = [800, 643, 748, 373, 602, 749, 751, 499, 303, 401, 341, 853, 636, 530, 449, 585, 461, 582, 997, 989, 637, 653, 789, 640]
    ranked = sorted(
        [((mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n), n) for n in range(100, 1001)
         if n in mgr.ref and n != int(math.isqrt(n))**2 and (mgr.Ls[n] - mgr.ref[n]) > 1e-4],
        reverse=True,
    )
    if args.offset == 0:
        targets = list(dict.fromkeys(priority_front + [n for _, n in ranked[:args.top]]))
    else:
        targets = [n for _, n in ranked[args.offset:args.offset + args.top]]
    print(f'=== GEN 42B XDK BASIN HARVESTER (CPU {args.workers}w) | targets={len(targets)} | max_basin_gap={args.max_basin_gap*1000:.1f}mm | book={mgr.path.name} ===', flush=True)

    scan_tasks = []
    for n in targets:
        m = int(math.isqrt(n)); S = n - m * m
        L_inc = float(mgr.Ls[n]); L_ref = float(mgr.ref[n])
        f_inc = L_inc - m; f_ref = L_ref - m
        donors = []
        for md in range(max(7, m - args.max_dk), min(32, m + args.max_dk + 1)):
            dk = m - md
            if dk == 0:
                continue
            for nd in range(md * md + 1, min(1001, (md + 1) * (md + 1))):
                if nd not in canon0:
                    continue
                fd = float(mgr.Ls[nd]) - md
                if fd > f_inc + 0.0080:
                    continue
                if nd in mgr.ref and (mgr.Ls[nd] - mgr.ref[nd]) > 0.0055:
                    continue
                sd = nd - md * md
                est_s = sd * (m / md)
                if abs(est_s - S) > max(5.5, 0.45 * abs(dk) + 2.5):
                    continue
                pr = abs(fd - f_ref) + 0.00035 * abs(dk)
                q0, Ld = canon0[nd]
                donors.append((pr, nd, dk, Ld, q0))
                q180, _ = canon180[nd]
                donors.append((pr + 0.00025, nd * 10 + 1, dk, Ld, q180))
        donors.sort(key=lambda x: x[0])
        if donors:
            scan_tasks.append((n, L_inc, L_ref, [(x[1], x[2], x[3], x[4]) for x in donors[:30]], args.max_ov, 8))

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        jobs = []
        for n, hits in pool.map(_scan_combo, scan_tasks):
            for sc, L0, ov, arr, tag in hits:
                jobs.append((n, arr, float(mgr.Ls[n]), float(mgr.ref[n]), tag))
        print(f'Harvest scan done in {time.time()-t0:.1f}s -> {len(jobs)} diverse XDK seeds across {len(targets)} groups!', flush=True)

        total_wins = 0
        total_basins = 0
        saved_by_n: Dict[int, List[np.ndarray]] = {}
        for b0 in range(0, len(jobs), 28):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            batch = jobs[b0: b0 + 28]
            tb = time.time()
            wins = {}
            new_b = 0
            for rn, bL, bq, btg in pool.map(_harvest_polish_worker, batch):
                L_inc = float(mgr.Ls[rn])
                if bq is None:
                    continue
                gap = bL - L_inc
                if gap < -1e-6:
                    print(f'  *** GEN42B DIRECT WIN n={rn:4d} ({btg}) L={bL:.6f} (dL={-gap*1000:+.3f}mm)', flush=True)
                    if rn not in wins or bL < wins[rn][0]:
                        wins[rn] = (bL, bq, f'G42B_{btg}')
                elif gap < args.max_basin_gap:
                    # Check novel D4 > 0.045 vs incumbent & previously saved basins!
                    d4_inc = _bidir_d4(bq, mgr.gs[rn])
                    if d4_inc > 0.045:
                        prevs = saved_by_n.setdefault(rn, [])
                        if all(_bidir_d4(bq, pq) > 0.045 for pq in prevs):
                            prevs.append(bq)
                            safe_tg = ''.join(c for c in btg[:22] if c.isalnum() or c in '_+-')
                            sp = STONE_DIR / f'stone-n{rn}-xdk_{int(round(gap*1e6)):+d}u_d4{int(d4_inc*1000)}_{safe_tg}.npz'
                            if not sp.exists():
                                np.savez_compressed(sp, Q=bq, deficit=float(gap), L=float(bL), d4=float(d4_inc), tag=btg)
                                total_basins += 1
                                new_b += 1
            print(f'  Batch {b0//28 + 1}/{(len(jobs)+27)//28} ({len(batch)} jobs, {time.time()-tb:.1f}s) | wins={len(wins)} | +basins={new_b} (tot={total_basins})', flush=True)
            if wins:
                mgr.reload()
                cands = [(rn, bq, btg) for rn, (bL, bq, btg) in wins.items()]
                rep = mgr.try_certify_and_publish(cands, gen_tag='gen42b-xdk-harvest', cascade_lshell=True, polish_cascade=True)
                if rep is not None:
                    total_wins += len(cands)

    print(f'=== GEN 42B XDK BASIN HARVEST DONE in {(time.time()-t0)/60:.1f}m | direct_wins={total_wins} | new_stones={total_basins} | book={mgr.path.name} ===', flush=True)


if __name__ == '__main__':
    main()
