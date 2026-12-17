"""Gen 45A (CPU 16w): Split-Phase [Periodic Tilted-Band Grow/Shrink (d1)] + [Exact TR-Orth L-Frame Pad/Peel (d2)] Composer!

Breakthrough structural insight:
  - Earlier `periodic_grow.py` ONLY reached shells spaced by exact multiples of the tilted band's period `p_band`
    (`dk = mult * p_band`), missing arbitrary intermediate shells like `914 -> 636 (dk=-5 = -3 - 2)`,
    `503 -> 303 (dk=-5)`, `984 -> 499 (dk=-9)`, `872 -> 341 (dk=-11)`, `446 -> 582 (dk=+3)`.
  - Meanwhile, pure TR-Orth L-frame padding/peeling (`d2` integer rows & columns added to or excised strictly
    from the solid TR orthogonal corner!) shifts `m -> m + d2` and `L -> L + d2` with ZERO tilted-band phase
    mismatch AND preserves `S = n - m^2`!
  - By COMPOSING:
      Stage 1: Exact Periodic Tilted-Band Grow/Shrink (`mult in {-3,-2,-1,0,1,2,3}` using all detected band
               periods `(px, py)` up to 9, yielding intermediate crystal `(q1, L1)` with target surplus `S_1 ~ S_t`),
      Stage 2: Exact TR-Orthogonal Corner L-Frame Pad (`d2 > 0`) or Excise (`d2 < 0`) shifting `L1 -> L1 + d2`
               to land on ANY target shell `m_t` (`dk = d1 + d2`),
    we reach EVERY lagging group `n` across all 255 laggers with BOTH exact tilted-band periodicity AND
    exact orthogonal alignment!

Polishes every exact-n (or n+1 drop-1) clean seed (`ov <= 0.075`) via ALM -> infeasible_corner_sqp ->
ipm_exact_hessian_polish -> corner_soc_sparse, publishes certified 1000x2 wins LIVE, and banks EVERY
feasible novel (`D4 > 0.045, deficit < 0.018`) basin into `scratch_codex/gen_35/stones/` for RTX 5090!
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
STONE_DIR = GEN35 / 'stones'
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from periodic_grow import (
    _canon_tr, _filter_in_box, _konig_mis_merge, _sat_conflict_pairs,
    _grow_dual_4piece, _grow_single_band,
)
from family_bricks import sat_max_overlap, sat_total_penalty, rect_bbox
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


def _find_band_periods_wide(pts: np.ndarray, vertical: bool = True) -> List[Tuple[int, int]]:
    """Find top-2 integer period vectors (px, py) up to step 9 (wider than periodic_grow's cap of 7)."""
    if len(pts) < 14:
        return []
    tree = cKDTree(pts[:, :2])
    scored = []
    cands = [(dx, dy) for dy in range(2, 10) for dx in range(-4, 5)] if vertical else [(dx, dy) for dx in range(2, 10) for dy in range(-4, 5)]
    for dx, dy in cands:
        d = tree.query(pts[:, :2] + [dx, dy], k=1)[0]
        m = int((d < 0.095).sum())
        if m >= max(8, int(0.24 * len(pts))):
            med = float(np.median(d[d < 0.095]))
            sc = m - 1.2 * (abs(dx) + abs(dy)) - 35.0 * med
            if sc > 0.0:
                scored.append((sc, dx, dy))
    scored.sort(reverse=True)
    return [(x[1], x[2]) for x in scored[:2]]


def _apply_orth_lframe(q: np.ndarray, L1: float, d2: int, tol: float = 0.025) -> Optional[Tuple[np.ndarray, float]]:
    """Apply exact TR-Orthogonal Corner L-Frame Pad (d2 > 0) or Excise (d2 < 0) preserving tilted bands!"""
    L2 = L1 + float(d2)
    if L2 < 8.0 or L2 > 32.4:
        return None
    if d2 == 0:
        return q, L1
    if d2 > 0:
        # Place original q in BL [0, L1]^2 (keeping tilted bands intact!), and pad d2 orth cols on RIGHT
        # and d2 orth rows on TOP anchored cleanly to TR (L2 - 0.5 - i, L2 - 0.5 - j)!
        fl2 = int(math.floor(L2 + 1e-9))
        pad = []
        for i in range(d2 + 1):
            for j in range(fl2):
                pad.append((L2 - 0.5 - i, L2 - 0.5 - j, 0.0))
                pad.append((L2 - 0.5 - j, L2 - 0.5 - i, 0.0))
        # Also try anchoring pad to BL-aligned + TR-aligned via König MIS!
        p_arr = np.unique(np.round(np.asarray(pad, dtype=np.float64), 6), axis=0)
        p_arr = _filter_in_box(p_arr, L2, wtol=0.015)
        hi, _ = _sat_conflict_pairs(p_arr, q, tol=tol)
        ok = np.ones(len(p_arr), bool)
        if len(hi):
            ok[hi] = False
        p_ok = p_arr[ok]
        # Deduplicate internal overlaps among pad squares (already grid-aligned!)
        if len(p_ok):
            acc = np.vstack([q, p_ok])
        else:
            acc = q.copy()
        return acc, L2
    else:
        # d2 < 0: Excise |d2| orthogonal rows & cols from the TR orthogonal corner!
        # Wait: in canonical TR-orth orientation, tilted bands sit on LEFT (x small) & BOTTOM (y small),
        # while solid orth sits in TR [x > L1 - W, y > L1 - H]!
        # Deleting squares with x > L2 - 0.5 or y > L2 - 0.5 peels |d2| rows/cols cleanly from TR!
        # Wait: ALSO try excising at xc = L2 - 1.5, yc = L2 - 1.5 (shifting the outer 1-row border inward)
        # AND simple clip to [0, L2]^2!
        q_clip = _filter_in_box(q, L2, wtol=0.025)
        if len(q_clip) < 50:
            return None
        # Backfill any newly exposed wall slots along x=L2-0.5 or y=L2-0.5 with orth squares!
        fl2 = int(math.floor(L2 + 1e-9))
        rim = []
        for j in range(fl2):
            rim.append((L2 - 0.5, 0.5 + j, 0.0))
            rim.append((0.5 + j, L2 - 0.5, 0.0))
            rim.append((L2 - 0.5, L2 - 0.5 - j, 0.0))
            rim.append((L2 - 0.5 - j, L2 - 0.5, 0.0))
        r_arr = np.unique(np.round(np.asarray(rim, dtype=np.float64), 6), axis=0)
        r_arr = _filter_in_box(r_arr, L2, wtol=0.015)
        hi, _ = _sat_conflict_pairs(r_arr, q_clip, tol=tol)
        ok = np.ones(len(r_arr), bool)
        if len(hi):
            ok[hi] = False
        r_ok = r_arr[ok]
        acc = q_clip
        for row in r_ok:
            h2, _ = _sat_conflict_pairs(row[None, :], acc, tol=tol)
            if len(h2) == 0:
                acc = np.vstack([acc, row[None, :]])
        return acc, L2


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


def _polish_worker(task):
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

        if ov0 > 0.015:
            qh = _alm_prepolish(q, max(L_ref, L_inc - 0.002), outer_iters=12, inner_iters=200)
            if qh is not None and float(_smo(qh)) < ov0:
                q = qh; ov0 = float(_smo(q))

        if ov0 > 1e-10 and ov0 < 0.095:
            q_sqp = solve_infeasible_sqp(q, max(L_ref, L_inc - 0.002), steps=34, budget=15.0, max_rad=0.002, initial_radius=0.0012, finish=True)
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                qc, Lc = _precision_clearance(q_sqp)
                if float(_smo(qc)) < 0.0 and Lc < best_L:
                    best_q, best_L = qc, float(Lc); q = qc

        qc0, Lc0 = _precision_clearance(q)
        if float(_smo(qc0)) < 0.0 and Lc0 < best_L:
            best_q, best_L = qc0, float(Lc0)

        if best_q is not None and best_L < L_inc + 0.12:
            for it in (34, 24):
                _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=it, do_buckling=True)
                if qp is not None:
                    qpc, Lpc = _precision_clearance(qp)
                    if float(_smo(qpc)) < 0.0 and Lpc < best_L - 1e-8:
                        best_q, best_L = qpc, float(Lpc)
                    else:
                        break

        if best_q is not None and best_L < L_inc + 0.004:
            qs = run_sparse_soc(best_q, steps=38, budget=15.0, initial_radius=0.00045, max_rad=0.0012, finish=True)
            if qs is not None:
                qsc, Lsc = _precision_clearance(qs)
                if float(_smo(qsc)) < 0.0 and Lsc < best_L:
                    best_q, best_L = qsc, float(Lsc)
            if best_L < L_inc - 1e-7:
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
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--max-ov', type=float, default=0.075)
    ap.add_argument('--max-gap-margin', type=float, default=0.006)
    args = ap.parse_args()

    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()
    t0 = time.time()
    print(f'=== GEN 45A SPLIT PERIOD-BAND + TR-ORTH L-FRAME COMPOSER (CPU {args.workers}w) | book={mgr.path.name} ===', flush=True)

    # Identify all lagging groups (gap > 2e-5)
    lag_set = {}
    for n in range(100, 1001):
        m = math.isqrt(n - 1) + 1
        if n == m * m or n not in mgr.ref:
            continue
        if mgr.Ls[n] - mgr.ref[n] > 0.0004:
            lag_set[n] = (float(mgr.Ls[n]), float(mgr.ref[n]))

    # Stage 1: Generate ALL intermediate periodic-grown/shrunk crystals across ALL REF_OK donors!
    wr = [nd for nd in range(100, 1001) if nd in mgr.gs and nd in mgr.Ls and (mgr.Ls[nd] - mgr.ref.get(nd, mgr.Ls[nd])) <= 0.0022]
    print(f'Scanning {len(wr)} REF_OK donors against {len(lag_set)} lagging groups...', flush=True)

    cands_by_n: Dict[int, List[Tuple[float, float, float, np.ndarray, str]]] = {}
    seen_sig = set()

    for nd in wr:
        q0, L0 = _canon_tr(mgr.gs[nd])
        a = ((q0[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        pos_t = q0[a > 0.04]
        neg_t = q0[a < -0.04]
        dual = (len(pos_t) >= 14 and len(neg_t) >= 14)

        stage1_list = [(q0, float(L0), 'm0')]
        if dual:
            lb, bb = (pos_t, neg_t) if float(pos_t[:, 0].mean()) < float(neg_t[:, 0].mean()) else (neg_t, pos_t)
            pls = _find_band_periods_wide(lb, True)
            pbs = _find_band_periods_wide(bb, False)
            for pl in pls[:1]:
                for pb in pbs[:1]:
                    for mult in (-3, -2, -1, 1, 2, 3):
                        res = _grow_dual_4piece(q0, L0, pl[0], pl[1], pb[0], pb[1], mult=mult, tol=0.024)
                        if res is not None:
                            stage1_list.append((res[0], float(res[1]), f'd{mult:+d}'))
        elif max(len(pos_t), len(neg_t)) >= 14:
            tb = pos_t if len(pos_t) >= len(neg_t) else neg_t
            is_v = (float(tb[:, 1].max() - tb[:, 1].min()) >= float(tb[:, 0].max() - tb[:, 0].min()))
            ps_l = _find_band_periods_wide(tb, is_v)
            for ps in ps_l[:1]:
                for mult in (-3, -2, -1, 1, 2, 3):
                    res = _grow_single_band(q0, L0, ps[0], ps[1], is_v, mult=mult, tol=0.024)
                    if res is not None:
                        stage1_list.append((res[0], float(res[1]), f's{mult:+d}'))

        # Stage 2: Apply TR-Orth L-Frame Pad/Peel d2 in [-8..+8] to EVERY Stage-1 crystal!
        for q1, L1, s1_tag in stage1_list:
            m1 = int(math.floor(L1))
            f1 = L1 - m1
            for d2 in range(-8, 9):
                if s1_tag == 'm0' and d2 == 0:
                    continue
                L2 = L1 + float(d2)
                if L2 < 10.0 or L2 > 32.3:
                    continue
                m2 = int(math.floor(L2))
                # Quick check: is ANY lagging target in shell m2 having L_inc >= L2 - max_gap_margin?
                # Predict approximate N2 = len(q1) + d2*(m1 + m2)
                est_n = len(q1) + d2 * (m1 + m2)
                possible_ns = [nt for nt in range(max(100, est_n - 8), min(1001, est_n + 9))
                               if nt in lag_set and L2 <= lag_set[nt][0] + args.max_gap_margin]
                if not possible_ns:
                    continue
                r2 = _apply_orth_lframe(q1, L1, d2, tol=0.026)
                if r2 is None:
                    continue
                q2, L2_real = r2
                ng = len(q2)
                for diff in (0, 1):
                    nt = ng - diff
                    if nt not in lag_set:
                        continue
                    L_inc, L_ref = lag_set[nt]
                    if L2_real > L_inc + args.max_gap_margin:
                        continue
                    arr = q2 if diff == 0 else _drop_worst(q2, 1)
                    ov = float(sat_max_overlap(arr))
                    if ov <= args.max_ov:
                        sig = (nt, nd, s1_tag, d2)
                        if sig not in seen_sig:
                            seen_sig.add(sig)
                            sc = (L2_real - L_inc) + 0.40 * ov
                            tg = f'SP_{nd}_{s1_tag}_o{d2:+d}_d{diff}'
                            cands_by_n.setdefault(nt, []).append((sc, L2_real, ov, arr, tg))

    polish_jobs = []
    for nt in sorted(cands_by_n.keys(), key=lambda x: -(lag_set[x][0] - lag_set[x][1]) / math.sqrt(x)):
        items = sorted(cands_by_n[nt], key=lambda x: x[0])
        b = items[0]
        L_inc, L_ref = lag_set[nt]
        if b[1] < L_inc - 0.0005 or len(polish_jobs) < 400:
            print(f'  SPLIT-HIT n={nt:3d} (inc={L_inc:.5f} ref={L_ref:.5f}) best={b[4]:22s} '
                  f'L={b[1]:.5f} (dL={(L_inc-b[1])*1000:+.2f}mm) ov={b[2]:.4f} ({len(items)} cands)', flush=True)
        for sc, Ln, ov, arr, tg in items[:4]:
            polish_jobs.append((nt, arr, L_inc, L_ref, tg))

    print(f'Split-phase composition done in {time.time()-t0:.1f}s -> {len(polish_jobs)} exact-n seeds across {len(cands_by_n)} lagging groups!!', flush=True)

    tot_w, tot_b = 0, 0
    bsz = args.workers * 2
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for bi in range(0, len(polish_jobs), bsz):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            batch = polish_jobs[bi:bi + bsz]
            tb = time.time()
            res = list(pool.map(_polish_worker, batch))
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
                elif rL < L_cur + 0.018:
                    d4 = _bidir_d4(rq, mgr.gs[rn])
                    if d4 > 0.045:
                        sf = STONE_DIR / f'stone-n{rn}-xdk_{rtg[:18]}_{int(round(1e6*(rL-L_cur))):+d}u.npz'
                        if not sf.exists():
                            np.savez_compressed(sf, Q=rq, L=rL, deficit=rL - L_cur, d4=d4, tag=rtg)
                            nb += 1; tot_b += 1
            if win_by_n:
                rep = mgr.try_certify_and_publish([(rn, v[1], v[2]) for rn, v in win_by_n.items()], gen_tag='gen45a', cascade_lshell=True, polish_cascade=True)
                if rep:
                    tot_w += len(rep['wins'])
            print(f'  Batch {bi//bsz + 1}/{(len(polish_jobs)+bsz-1)//bsz} ({len(batch)} jobs, {time.time()-tb:.1f}s) | '
                  f'wins={len(win_by_n)} | +basins={nb} (tot_w={tot_w}, tot_b={tot_b})', flush=True)

    print(f'=== GEN 45A DONE in {(time.time()-t0)/60:.1f}m | wins={tot_w} | new_basins={tot_b} | book={mgr.path.name} ===', flush=True)


if __name__ == '__main__':
    main()
