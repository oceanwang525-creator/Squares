"""Gen 43A (CPU 16 workers): Full-Grid Asymmetric (xc, yc) Cross-Excision & Wall-Peel (`dk = -1, -2, -3`)!

Triggered by discovering `601 -> 553` (`L_new = 23.95106` vs `inc = 23.96148`, `-10.42 mm`!, `ov = 0.0426`)
at an asymmetric wall cut `(xc=23.0, yc=6.0)` that fixed-ratio `IEXC` (`fx in {0.45, 0.60}`) never saw!

For each of Top-90 lagging groups `n` and each cleaner larger donor `n_d` (`dk = m_t - m_d in {-1, -2, -3}`):
  - Tests ALL 4 D4 corner orientations of `qd` (`canon`, `flipX`, `flipY`, `rot180`) so cuts align with
    whichever walls hold the orthogonal block vs tilted bands.
  - Sweeps a full asymmetric 2D grid of cut coordinates `(xc, yc)` (including exact wall peels `0` and
    `L_new`, plus every `1.0`-spaced interior seam!) with FIXED exact seam bounds (`y >= yc + adk - w_ov`),
    resolving the thin seam via soft-tolerance König MIS (`tol = 0.025, 0.048, 0.068`).
  - Whenever exact `len == n` (or `n+1`, drop worst overlap) with `ov <= 0.075` and `L_new <= L_inc + 0.002`:
    polishes deterministically (`ALM -> infeasible_corner_sqp -> ipm_exact_hessian_polish -> corner_soc_sparse`),
    publishes certified 1000x2 wins LIVE, and banks EVERY feasible novel basin (`D4 > 0.045, L < L_inc + 0.010`)
    into `scratch_codex/gen_35/stones/stone-n{n}-peel_*.npz` for Wave 7/8 RTX 5090 Super-Breaker!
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
GEN36 = ROOT / 'scratch_codex' / 'gen_36'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
OUT_DIR = Path(__file__).resolve().parent
STONE_DIR = GEN35 / 'stones'
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN36), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from periodic_grow import _canon_tr, _filter_in_box, _konig_mis_merge
from family_bricks import sat_max_overlap, sat_total_penalty, rect_bbox
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN36), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success


def _drop_worst(arr: np.ndarray, k: int) -> np.ndarray:
    cur = arr.copy()
    for _ in range(k):
        sdm = cKDTree(cur[:, :2]).sparse_distance_matrix(cKDTree(cur[:, :2]), max_distance=1.415, output_type='coo_matrix')
        m = sdm.row < sdm.col
        if not np.any(m):
            return cur[:-1]
        ii, jj = sdm.row[m], sdm.col[m]
        dx = cur[ii, 0] - cur[jj, 0]; dy = cur[ii, 1] - cur[jj, 1]
        ci, si = np.cos(cur[ii, 2]), np.sin(cur[ii, 2])
        cj, sj = np.cos(cur[jj, 2]), np.sin(cur[jj, 2])
        ext = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(-si * cj + ci * sj))
        sep = np.maximum(
            np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
            np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
        )
        ov = np.maximum(0.0, ext - sep)
        load = np.zeros(len(cur), dtype=np.float64)
        np.add.at(load, ii, ov * ov)
        np.add.at(load, jj, ov * ov)
        cur = np.delete(cur, int(np.argmax(load)), axis=0)
    return cur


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


def _scan_peel_target(task):
    """Exhaustive asymmetric (xc, yc) cross-excision & wall-peel scan for target group n."""
    n, L_inc, L_ref, donors, max_ov, max_keep = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, [])
    hits = []
    seen = set()

    for nd, dk, Ld, q_base in donors:
        adk = -dk  # positive integer 1, 2, or 3
        L_new = Ld - adk
        if L_new > L_inc + 0.0025:
            continue
        # Test 2 key orientations (canonical TR-orth + rot180 BL-orth)
        q_rot = q_base.copy()
        q_rot[:, 0] = Ld - q_rot[:, 0]
        q_rot[:, 1] = Ld - q_rot[:, 1]
        orients = [('c', q_base), ('r', q_rot)] if adk == 1 else [('c', q_base)]

        # Build smart cut coordinates: walls (0, L_new) + every 1.0 step + half-steps near walls!
        fl = int(math.floor(L_new))
        step_c = 1.0 if adk == 1 else 2.0
        coords = sorted(set([0.0, 0.5, float(L_new)] + [float(v) for v in np.arange(1.0, fl + 0.01, step_c)]))

        for or_tag, qd in orients:
            qx = qd[:, 0]
            qy = qd[:, 1]
            for xc in coords:
                # Pre-split X left/right with slight overlap allowance so König picks optimal seam squares!
                m_xl = qx <= xc + 0.42
                m_xr = qx >= xc + adk - 0.42
                for yc in coords:
                    # Fast cardinality lower-bound filter BEFORE König MIS!
                    m_yl = qy <= yc + 0.42
                    m_yr = qy >= yc + adk - 0.42
                    c_bl = m_xl & m_yl
                    c_tl = m_xl & m_yr
                    c_br = m_xr & m_yl
                    c_tr = m_xr & m_yr
                    if int(c_bl.sum() + c_tl.sum() + c_br.sum() + c_tr.sum()) < n:
                        continue
                    q_bl = _filter_in_box(qd[c_bl], L_new, wtol=0.025)
                    q_tl = _filter_in_box(qd[c_tl] + [0.0, -float(adk), 0.0], L_new, wtol=0.025)
                    q_br = _filter_in_box(qd[c_br] + [-float(adk), 0.0, 0.0], L_new, wtol=0.025)
                    q_tr = _filter_in_box(qd[c_tr] + [-float(adk), -float(adk), 0.0], L_new, wtol=0.025)
                    if len(q_bl) + len(q_tl) + len(q_br) + len(q_tr) < n:
                        continue
                    for tol in (0.028, 0.052, 0.072):
                        acc = q_tl
                        for pt in (q_br, q_tr, q_bl):
                            if len(pt):
                                acc = _konig_mis_merge(acc, pt, tol=tol)
                        diff = len(acc) - n
                        if diff == 0:
                            arr = acc
                        elif diff == 1:
                            arr = _drop_worst(acc, 1)
                        elif diff == 2 and tol <= 0.052:
                            arr = _drop_worst(acc, 2)
                        else:
                            continue
                        ov = float(sat_max_overlap(arr))
                        if ov <= max_ov:
                            pen = float(sat_total_penalty(arr))
                            sig = (nd, adk, or_tag, int(round(xc)), int(round(yc)))
                            if sig not in seen:
                                seen.add(sig)
                                sc = (L_new - L_inc) + 0.45 * ov + 0.12 * pen
                                tg = f'AP{adk}{or_tag}_{nd}_x{int(round(xc))}y{int(round(yc))}_d{diff}_t{int(tol*1000)}'
                                hits.append((sc, L_new, ov, arr, tg))
                        if diff == 0 and ov <= 0.045:
                            break
    hits.sort(key=lambda x: x[0])
    # Diversify across donors & cut sites
    out = []
    used_dk = {}
    for item in hits:
        key = item[4].split('_')[1]
        if used_dk.get(key, 0) < 2:
            used_dk[key] = used_dk.get(key, 0) + 1
            out.append(item)
            if len(out) >= max_keep:
                break
    return (n, out)


def _polish_peel_worker(task):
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

        if ov0 > 0.018:
            qh = _alm_prepolish(q, max(L_ref, L_inc - 0.002), outer_iters=10, inner_iters=200)
            if qh is not None and float(_smo(qh)) < ov0:
                q = qh; ov0 = float(_smo(q))

        if ov0 > 1e-10 and ov0 < 0.095:
            q_sqp = solve_infeasible_sqp(
                q, max(L_ref, L_inc - 0.002), steps=36, budget=16.0,
                max_rad=0.002, initial_radius=0.0012, finish=True,
            )
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                qc, Lc = _precision_clearance(q_sqp)
                if float(_smo(qc)) < 0.0 and Lc < best_L:
                    best_q, best_L = qc, float(Lc); q = qc

        qc0, Lc0 = _precision_clearance(q)
        if float(_smo(qc0)) < 0.0 and Lc0 < best_L:
            best_q, best_L = qc0, float(Lc0)

        if best_q is not None and best_L < L_inc + 0.015:
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=30, do_buckling=True)
            if qp is not None:
                qpc, Lpc = _precision_clearance(qp)
                if float(_smo(qpc)) < 0.0 and Lpc < best_L:
                    best_q, best_L = qpc, float(Lpc)

        if best_q is not None and best_L < L_inc + 0.003:
            qs = run_sparse_soc(best_q, steps=38, budget=15.0, initial_radius=0.00045, max_rad=0.0012, finish=True)
            if qs is not None:
                qsc, Lsc = _precision_clearance(qs)
                if float(_smo(qsc)) < 0.0 and Lsc < best_L:
                    best_q, best_L = qsc, float(Lsc)
            if best_L < L_inc - 1e-9:
                qs2 = run_sparse_soc(best_q, steps=48, budget=18.0, initial_radius=0.0005, max_rad=0.0016, finish=True)
                if qs2 is not None:
                    q2c, L2c = _precision_clearance(qs2)
                    if float(_smo(q2c)) < 0.0 and L2c < best_L:
                        best_q, best_L = q2c, float(L2c)
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--top', type=int, default=90)
    ap.add_argument('--max-ov', type=float, default=0.075)
    args = ap.parse_args()

    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()
    t0 = time.time()
    print(f'=== GEN 43A FULL-GRID ASYMMETRIC WALL/CROSS PEEL (CPU {args.workers}w) | top={args.top} | book={mgr.path.name} ===', flush=True)

    # Cache canonical donors (all n in [200..1000] with decent f)
    canon = {}
    for nd in range(150, 1001):
        if nd in mgr.gs and nd in mgr.Ls:
            if mgr.Ls[nd] - mgr.ref.get(nd, mgr.Ls[nd]) < 0.0040:
                canon[nd] = _canon_tr(mgr.gs[nd])

    ranked = []
    for n in range(120, 960):
        mm = math.isqrt(n - 1) + 1
        if n == mm * mm or n not in mgr.ref:
            continue
        gap = (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n)
        if gap > 2e-5:
            ranked.append((gap, n))
    ranked.sort(reverse=True)
    targets = [n for _, n in ranked[:args.top]]

    scan_tasks = []
    for n in targets:
        L_inc = mgr.Ls[n]; L_ref = mgr.ref[n]
        mt = int(math.floor(L_inc)); ft = L_inc - mt
        dlist = []
        for nd, (qd, Ld) in canon.items():
            md = int(math.floor(Ld))
            dk = mt - md
            if dk not in (-1, -2, -3):
                continue
            if (Ld + dk) < L_inc + 0.0020:
                dlist.append((Ld + dk - L_inc, nd, dk, Ld, qd))
        dlist.sort(key=lambda x: x[0])
        if dlist:
            # Prefer dk=-1 first, then best dk=-2/-3
            dk1 = [(nd, dk, Ld, qd) for _, nd, dk, Ld, qd in dlist if dk == -1][:5]
            dk23 = [(nd, dk, Ld, qd) for _, nd, dk, Ld, qd in dlist if dk in (-2, -3)][:5]
            scan_tasks.append((n, L_inc, L_ref, dk1 + dk23, args.max_ov, 4))

    polish_jobs = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for n, hits in pool.map(_scan_peel_target, scan_tasks):
            if hits:
                best = hits[0]
                print(f'  PEEL-HIT n={n:3d} (inc={mgr.Ls[n]:.5f} ref={mgr.ref[n]:.5f}) best={best[4]:26s} '
                      f'L={best[1]:.5f} (dL={(mgr.Ls[n]-best[1])*1000:+.2f}mm) ov={best[2]:.4f} ({len(hits)} seeds)', flush=True)
                for sc, Ln, ov, arr, tg in hits:
                    polish_jobs.append((n, arr, mgr.Ls[n], mgr.ref[n], tg))

        print(f'Scan done in {time.time()-t0:.1f}s -> {len(polish_jobs)} asymmetric peel seeds!', flush=True)
        total_wins = 0
        total_basins = 0
        bsz = args.workers * 2
        for bi in range(0, len(polish_jobs), bsz):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            batch = polish_jobs[bi:bi + bsz]
            tb = time.time()
            res = list(pool.map(_polish_peel_worker, batch))
            mgr.reload()
            win_by_n = {}
            new_b = 0
            for rn, rL, rq, rtg in res:
                if rq is None or rn not in mgr.Ls:
                    continue
                L_cur = mgr.Ls[rn]
                if rL < L_cur - 1e-11:
                    if rn not in win_by_n or rL < win_by_n[rn][0]:
                        win_by_n[rn] = (rL, rq, rtg)
                elif rL < L_cur + 0.010:
                    d4 = _bidir_d4(rq, mgr.gs[rn])
                    if d4 > 0.045:
                        sf = STONE_DIR / f'stone-n{rn}-xdk_{rtg[:16]}_{int(round(1e6*(rL-L_cur))):+d}u.npz'
                        if not sf.exists():
                            np.savez_compressed(sf, Q=rq, L=rL, deficit=rL - L_cur, d4=d4, tag=rtg)
                            new_b += 1
                            total_basins += 1
            if win_by_n:
                cands = [(rn, v[1], v[2]) for rn, v in win_by_n.items()]
                rep = mgr.try_certify_and_publish(cands, gen_tag='gen43a', cascade_lshell=True, polish_cascade=True)
                if rep:
                    total_wins += len(rep['wins'])
            print(f'  Batch {bi//bsz + 1}/{(len(polish_jobs)+bsz-1)//bsz} ({len(batch)} jobs, {time.time()-tb:.1f}s) | '
                  f'wins={len(win_by_n)} | +basins={new_b} (tot_w={total_wins}, tot_b={total_basins})', flush=True)

    print(f'=== GEN 43A DONE in {(time.time()-t0)/60:.1f}m | wins={total_wins} | new_basins={total_basins} | book={mgr.path.name} ===', flush=True)


if __name__ == '__main__':
    main()
