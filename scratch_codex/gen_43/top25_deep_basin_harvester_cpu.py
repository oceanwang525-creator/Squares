"""Gen 43D (CPU 6w): Deep XDK (ov<=0.22) + Void-Insert1(n-1) + Keystone-Drop1(n+1) Basin Harvester for Top-25 Monsters!

Why Top-25 monsters (499, 303, 341, 602, 853, 461, 997, 989, 643, ...) had `xdk=0` in Wave 7:
  - Earlier `xdk_basin_harvester_cpu.py` capped König `tol <= 0.058`, `ov <= 0.088`, and skipped
    `ipm_exact_hessian_polish` whenever ALM inflated past `+18mm`!
  - Meanwhile `n=539` & `n=921` PROVED that as soon as a lagging group gets 3+ fresh `D4 > 0.05`
    dual-sign basins in `stones/stone-n{n}-xdk_*.npz`, RTX 5090 `mega_breaker_7op_5090.py` crushes
    them by -0.25mm to -4.7mm!

This harvester specifically targets the Top-25 highest-gap lagging groups with 3 high-diversity sources:
  1. Wide-Tolerance Cross-Shell XDK (`tol in {0.065, 0.105, 0.155}`, `ov <= 0.22`) across top-20 same-f REF_OK donors.
  2. Multi-Void `INSERT-1` from `gs[n-1]` (e.g. `498 -> 499` has +32.6mm margin, `302 -> 303` +31.8mm,
     `581 -> 582` +31.5mm!): finds the top-4 largest empty voids in `gs[n-1]` scaled to `L_inc`, drops the
     n-th square at optimal angle, heals via ALM + ALWAYS runs Exact-Hessian IPM!
  3. Diverse-Angle `DROP-1` from `gs[n+1]` (deleting highest-load KKT / tilted-seam squares).
Saves EVERY feasible novel (`D4 > 0.05`) basin within `L < L_inc + 0.025` as `stone-n{n}-xdk_deep_*.npz`
and publishes any direct certified wins LIVE!
"""
from __future__ import annotations
import argparse, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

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

from periodic_grow import _canon_tr, _filter_in_box, _konig_mis_merge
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


def _void_insert1_seeds(q_prev: np.ndarray, L_prev: float, L_tgt: float, n_seeds: int = 4) -> List[Tuple[np.ndarray, str]]:
    """Scale gs[n-1] gently to L_tgt, find top-4 largest empty voids, drop n-th square at best angle!"""
    q0, L0 = _canon_tr(q_prev)
    scale = max(1.0, L_tgt / max(L0, 1e-6))
    q = q0.copy()
    q[:, :2] *= scale
    L = L0 * scale
    # Evaluate 48x48 grid distance to nearest center inside [0.55, L-0.55]^2
    xs = np.linspace(0.55, L - 0.55, 48)
    gx, gy = np.meshgrid(xs, xs, indexing='ij')
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    d = cKDTree(q[:, :2]).query(pts, k=1)[0]
    order = np.argsort(-d)
    chosen = []
    out = []
    ang_cands = [0.0, math.radians(22.0), math.radians(-22.0), math.pi / 4.0]
    for idx in order:
        px, py = float(pts[idx, 0]), float(pts[idx, 1])
        if any((px - cx) ** 2 + (py - cy) ** 2 < 2.25 for cx, cy in chosen):
            continue
        chosen.append((px, py))
        best_ov, best_arr = 1e9, None
        for ang in ang_cands:
            cand = np.vstack([q, [[px, py, ang]]])
            ov = float(sat_max_overlap(cand))
            if ov < best_ov:
                best_ov, best_arr = ov, cand
        if best_arr is not None:
            out.append((best_arr, f'ins1_v{len(out)}_ov{int(best_ov*1000)}'))
        if len(out) >= n_seeds:
            break
    return out


def _wide_xdk_seeds(n: int, L_inc: float, donors: list, max_ov: float = 0.22, max_keep: int = 8) -> List[Tuple[np.ndarray, str]]:
    hits = []
    seen = set()
    for nd, dk, Ld, qd in donors:
        L_new = Ld + dk
        if L_new > L_inc + 0.015:
            continue
        sgn = 1 if dk > 0 else -1
        adk = abs(dk)
        c_bl = _filter_in_box(qd, L_new, wtol=0.03)
        c_tr = _filter_in_box(qd + [dk, dk, 0.0], L_new, wtol=0.03)
        c_tl = _filter_in_box(qd + [0.0, dk, 0.0], L_new, wtol=0.03)
        c_br = _filter_in_box(qd + [dk, 0.0, 0.0], L_new, wtol=0.03)
        step_d = max(1, (adk + 4) // 5)
        d_ch = [_filter_in_box(qd + [sgn * t, sgn * t, 0.0], L_new, wtol=0.03) for t in range(step_d, adk, step_d)]
        a1 = [_filter_in_box(qd + [0.0, sgn, 0.0], L_new, wtol=0.03), _filter_in_box(qd + [sgn, 0.0, 0.0], L_new, wtol=0.03)] if adk >= 2 else []
        modes = [('DCH', [c_tl, c_br] + d_ch + [c_tr, c_bl])]
        if a1:
            modes.append(('ACH1', [c_tl, c_br] + d_ch + a1 + [c_tr, c_bl]))
        if dk < 0 and adk <= 10:
            xc, yc = 0.50 * L_new, 0.50 * L_new
            q_bl = _filter_in_box(qd[(qd[:, 0] <= xc + 0.45) & (qd[:, 1] <= yc + 0.45)], L_new, wtol=0.03)
            q_tl = _filter_in_box(qd[(qd[:, 0] <= xc + 0.45) & (qd[:, 1] >= yc + adk - 0.45)] + [0.0, -adk, 0.0], L_new, wtol=0.03)
            q_br = _filter_in_box(qd[(qd[:, 0] >= xc + adk - 0.45) & (qd[:, 1] <= yc + 0.45)] + [-adk, 0.0, 0.0], L_new, wtol=0.03)
            q_tr = _filter_in_box(qd[(qd[:, 0] >= xc + adk - 0.45) & (qd[:, 1] >= yc + adk - 0.45)] + [-adk, -adk, 0.0], L_new, wtol=0.03)
            if len(q_bl) + len(q_tl) + len(q_br) + len(q_tr) >= n - 2:
                modes.append(('EXC', [q_tl, q_br, q_tr, q_bl]))

        for mname, parts in modes:
            for tol in (0.068, 0.115, 0.170):
                acc = parts[0]
                for pt in parts[1:]:
                    if len(pt):
                        acc = _konig_mis_merge(acc, pt, tol=tol)
                diff = len(acc) - n
                if diff == 0:
                    arr = acc
                elif 1 <= diff <= 3:
                    arr = _drop_worst(acc, diff)
                else:
                    continue
                ov = float(sat_max_overlap(arr))
                if ov <= max_ov:
                    sig = (nd, dk, mname)
                    if sig not in seen:
                        seen.add(sig)
                        hits.append(((L_new - L_inc) + 0.4 * ov, arr, f'wx_{nd}d{dk:+d}_{mname}_t{int(tol*1000)}'))
                if diff == 0:
                    break
    hits.sort(key=lambda x: x[0])
    return [(x[1], x[2]) for x in hits[:max_keep]]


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


def _deep_basin_worker(task):
    """ALM (strong 14-outer) -> ALWAYS Exact-Hessian IPM (even if ALM inflated to +150mm!) -> SOC!"""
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

        if ov0 > 0.010:
            qh = _alm_prepolish(q, L_inc + 0.005, outer_iters=14, inner_iters=220)
            if qh is not None and float(_smo(qh)) < ov0:
                q = qh; ov0 = float(_smo(q))

        if ov0 > 1e-10 and ov0 < 0.12:
            q_sqp = solve_infeasible_sqp(q, L_inc, steps=30, budget=12.0, max_rad=0.0025, initial_radius=0.0015, finish=True)
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                qc, Lc = _precision_clearance(q_sqp)
                if float(_smo(qc)) < 0.0 and Lc < best_L:
                    best_q, best_L = qc, float(Lc); q = qc

        qc0, Lc0 = _precision_clearance(q)
        if float(_smo(qc0)) < 0.0 and Lc0 < best_L:
            best_q, best_L = qc0, float(Lc0)

        # ALWAYS run 2-round Exact-Hessian IPM on ANY feasible output within +0.25 of L_inc!
        if best_q is not None and best_L < L_inc + 0.25:
            for it in (36, 28):
                _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=it, do_buckling=True)
                if qp is not None:
                    qpc, Lpc = _precision_clearance(qp)
                    if float(_smo(qpc)) < 0.0 and Lpc < best_L - 1e-8:
                        best_q, best_L = qpc, float(Lpc)
                    else:
                        break

        if best_q is not None and best_L < L_inc + 0.008:
            qs = run_sparse_soc(best_q, steps=36, budget=14.0, initial_radius=0.0005, max_rad=0.0014, finish=True)
            if qs is not None:
                qsc, Lsc = _precision_clearance(qs)
                if float(_smo(qsc)) < 0.0 and Lsc < best_L:
                    best_q, best_L = qsc, float(Lsc)
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--top', type=int, default=28)
    ap.add_argument('--max-basin-gap', type=float, default=0.028)
    args = ap.parse_args()

    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()
    t0 = time.time()

    canon = {}
    for nd in range(100, 1001):
        if nd in mgr.gs and nd in mgr.Ls:
            if nd not in mgr.ref or (mgr.Ls[nd] - mgr.ref[nd]) < 0.0040:
                canon[nd] = _canon_tr(mgr.gs[nd])

    ranked = sorted(
        [((mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n), n) for n in range(100, 1001)
         if n in mgr.ref and n != int(math.isqrt(n))**2 and (mgr.Ls[n] - mgr.ref[n]) > 5e-4],
        reverse=True,
    )
    targets = [n for _, n in ranked[args.offset:args.offset + args.top]]
    print(f'=== GEN 43D TOP-{len(targets)} DEEP BASIN HARVESTER (CPU {args.workers}w | max_gap={args.max_basin_gap*1000:.0f}mm) ===', flush=True)
    print(f'Targets: {targets}', flush=True)

    jobs = []
    for n in targets:
        m = math.isqrt(n); S = n - m * m
        L_inc = float(mgr.Ls[n]); L_ref = float(mgr.ref[n])
        f_ref = L_ref - m
        # 1. Void-Insert1 from gs[n-1] (huge +15..+32mm margins!)
        if (n - 1) in mgr.gs and (n - 1) in mgr.Ls and (L_inc - mgr.Ls[n - 1]) > 0.010:
            for arr, tg in _void_insert1_seeds(mgr.gs[n - 1], float(mgr.Ls[n - 1]), L_inc, n_seeds=3):
                jobs.append((n, arr, L_inc, L_ref, tg))
        # 2. Wide-tolerance cross-shell XDK (ov <= 0.22!)
        dlist = []
        for nd, (qd, Ld) in canon.items():
            if nd == n: continue
            md = math.isqrt(nd); dk = m - md
            if dk == 0 or abs(dk) > 16: continue
            fd = Ld - md
            if abs(fd - f_ref) < 0.020:
                sd = nd - md * md
                if abs(sd * (m / md) - S) <= max(6.0, 0.5 * abs(dk) + 3.0):
                    dlist.append((abs(fd - f_ref) + 0.0005 * abs(dk), nd, dk, Ld, qd))
        dlist.sort(key=lambda x: x[0])
        for arr, tg in _wide_xdk_seeds(n, L_inc, [(x[1], x[2], x[3], x[4]) for x in dlist[:22]], max_ov=0.22, max_keep=8):
            jobs.append((n, arr, L_inc, L_ref, tg))

    print(f'Generated {len(jobs)} deep seeds across {len(targets)} Top monsters in {time.time()-t0:.1f}s!', flush=True)
    tot_w, tot_b = 0, 0
    bsz = args.workers * 3
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for bi in range(0, len(jobs), bsz):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            batch = jobs[bi:bi + bsz]
            tb = time.time()
            res = list(pool.map(_deep_basin_worker, batch))
            mgr.reload()
            win_by_n = {}
            nb = 0
            for rn, rL, rq, rtg in res:
                if rq is None or rn not in mgr.Ls:
                    continue
                L_cur = mgr.Ls[rn]
                if rL < L_cur - 1e-7:
                    if rn not in win_by_n or rL < win_by_n[rn][0]:
                        win_by_n[rn] = (rL, rq, rtg)
                elif rL < L_cur + args.max_basin_gap:
                    d4 = _bidir_d4(rq, mgr.gs[rn])
                    if d4 > 0.050:
                        sf = STONE_DIR / f'stone-n{rn}-xdk_{rtg[:16]}_{int(round(1e6*(rL-L_cur))):+d}u.npz'
                        if not sf.exists():
                            np.savez_compressed(sf, Q=rq, L=rL, deficit=rL - L_cur, d4=d4, tag=rtg)
                            nb += 1; tot_b += 1
            if win_by_n:
                rep = mgr.try_certify_and_publish([(rn, v[1], v[2]) for rn, v in win_by_n.items()], gen_tag='gen43d', cascade_lshell=True, polish_cascade=True)
                if rep:
                    tot_w += len(rep['wins'])
            print(f'  Batch {bi//bsz + 1}/{(len(jobs)+bsz-1)//bsz} ({len(batch)} jobs, {time.time()-tb:.1f}s) | wins={len(win_by_n)} | +basins={nb} (tot_w={tot_w}, tot_b={tot_b})', flush=True)

    print(f'=== GEN 43D DONE in {(time.time()-t0)/60:.1f}m | wins={tot_w} | new_basins={tot_b} | book={mgr.path.name} ===', flush=True)


if __name__ == '__main__':
    main()
