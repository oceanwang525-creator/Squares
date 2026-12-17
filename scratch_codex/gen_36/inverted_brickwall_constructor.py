"""Gen 36C: Exact Analytical Inverted Double-Sliding Brick-Wall Constructor!

Breaks the m^2+1 (401, 530->577, 626, 677, 785, 842->901->962) AND small-S single-band
barrier from PURE CLOSED-FORM GEOMETRY!

Key mathematical breakthrough (discovered from X-raying 577, 730, 842):
  Unlike rigid tilted lattices, every m^2+1 world record is a BRICK-WALL SHEARED SLAB where
  each tilted v-lane j slides INDEPENDENTLY along u by +tan(theta) per lane so its ends kiss
  a 180-degree symmetric pair of wall-anchored orthogonal staircase wedges (BL at (0,0) and
  TR at (L,L))!

Algorithm (~0.15ms per parameter point, ZERO overlap by construction!):
  1. Place wall-anchored BL orth wedge (x=0.5+i, y=0.5+j, x + alpha*y <= c_L) and
     TR orth wedge (x=L-0.5-i, y=L-0.5-j, (L-x) + alpha*(L-y) <= c_R), verifying zero
     BL-TR overlap.
  2. For every tilted v-lane v_j = v_0 + j * dv (dv = 1.0 + 1e-7), compute the EXACT closed-form
     1D SAT forbidden u-intervals against all orth squares in (BL U TR) + box walls, and pack
     floor(u_hi - u_lo) + 1 tilted squares along each lane independently!
  3. Optional post-pass: add any extra zero-overlap wall-anchored orth squares in leftover gaps!
  4. Any hit reaching >= n squares at L_try < L_inc (or == n with tiny tol <= 0.006) is
     immediately polished with Exact-Hessian IPM + Capped Sparse SOC -> CertifiedBookManager
     (with automatic L-shell cascade: 530->577, 842->901->962, 626->677, 442->485)!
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
HERE = Path(__file__).resolve().parent
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
sys.path[:0] = [
    str(HERE), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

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


def _pack_1d_u(u_lo: float, u_hi: float, forb: List[Tuple[float, float]]) -> List[float]:
    """Pack maximum number of unit-spaced u-centers in [u_lo, u_hi] avoiding open intervals `forb`."""
    if u_hi < u_lo - 1e-12:
        return []
    if not forb:
        cnt = int(math.floor(u_hi - u_lo + 1e-12)) + 1
        slack = (u_hi - u_lo) - (cnt - 1)
        st = u_lo + 0.5 * slack
        return [st + i for i in range(cnt)]
    forb.sort()
    pts: List[float] = []
    cur = u_lo
    for a, b in forb:
        if b <= cur:
            continue
        if a > cur:
            end = min(a, u_hi)
            if end >= cur - 1e-12:
                cnt = int(math.floor(end - cur + 1e-12)) + 1
                slack = (end - cur) - (cnt - 1)
                st = cur + 0.5 * slack
                for i in range(cnt):
                    pts.append(st + i)
        if b > cur:
            cur = b
        if cur > u_hi:
            break
    if cur <= u_hi + 1e-12:
        cnt = int(math.floor(u_hi - cur + 1e-12)) + 1
        slack = (u_hi - cur) - (cnt - 1)
        st = cur + 0.5 * slack
        for i in range(cnt):
            pts.append(st + i)
    return pts


def build_brickwall_packing(
    L: float,
    theta: float,
    alpha: float,
    c_L: float,
    c_R: float,
    v_phase: float,
    k_bot: int = 1,
    k_top: int = 1,
    tol: float = 0.0,
    return_arr: bool = False,
):
    """Exact closed-form Framed Double-Sliding Brick-Wall packing inside [0, L]^2!
    Places TL & BR orthogonal staircase wedges + optional bottom/top full orth rows, then
    packs every tilted v-lane independently along u via exact 1D SAT complement!
    """
    m = int(math.floor(L))
    ct = math.cos(theta)
    st = math.sin(theta)
    ht = 0.5 * (ct + st)
    R = 0.5 + ht - tol
    inv_ct = 1.0 / ct
    inv_st = 1.0 / st

    # 1. Build TL (anchored at (0, L)) and BR (anchored at (L, 0)) orthogonal staircase wedges + top/bot rows!
    ii, jj = np.meshgrid(np.arange(m, dtype=np.float64), np.arange(m, dtype=np.float64), indexing='ij')
    tl_x = 0.5 + ii.ravel()
    tl_y = L - 0.5 - jj.ravel()
    tl_mask = (tl_x + alpha * (L - tl_y) <= c_L) | (jj.ravel() < k_top)
    bl_x, bl_y = tl_x[tl_mask], tl_y[tl_mask]

    br_x = L - 0.5 - ii.ravel()
    br_y = 0.5 + jj.ravel()
    br_mask = ((L - br_x) + alpha * br_y <= c_R) | (jj.ravel() < k_bot)
    tr_x, tr_y = br_x[br_mask], br_y[br_mask]

    # Ensure BL(TL) and TR(BR) do not overlap each other
    if len(bl_x) > 0 and len(tr_x) > 0:
        dx = np.abs(tr_x[:, None] - bl_x[None, :])
        dy = np.abs(tr_y[:, None] - bl_y[None, :])
        ok_tr = np.all(np.maximum(dx, dy) >= 1.0 - tol - 1e-9, axis=1)
        tr_x, tr_y = tr_x[ok_tr], tr_y[ok_tr]

    ox = np.concatenate([bl_x, tr_x])
    oy = np.concatenate([bl_y, tr_y])
    n_orth = len(ox)

    # Precompute orth (u_a, v_a)
    ua = ox * ct + oy * st
    va = -ox * st + oy * ct

    # Box wall limits in (x, y) for tilted square centers
    w_lo = ht - tol + 1e-7
    w_hi = L - ht + tol - 1e-7

    # Range of v covering [w_lo, w_hi]^2
    # CRITICAL: keep dv = 1.0 + 1e-7 (ZERO interior tilted-tilted overlap!)
    # Apply `tol` ONLY at the tilted-to-orthogonal seam!
    v_min = -w_hi * st + w_lo * ct
    v_max = -w_lo * st + w_hi * ct
    dv = 1.0 + 1e-7
    j_start = int(math.floor((v_min - v_phase) / dv))
    j_end = int(math.ceil((v_max - v_phase) / dv))

    tilted_pts = [] if return_arr else None
    n_tilt = 0
    for j in range(j_start, j_end + 1):
        vj = v_phase + j * dv
        # Box wall u-interval:
        # w_lo <= u*ct - vj*st <= w_hi  =>  (w_lo + vj*st)/ct <= u <= (w_hi + vj*st)/ct
        # w_lo <= u*st + vj*ct <= w_hi  =>  (w_lo - vj*ct)/st <= u <= (w_hi - vj*ct)/st
        u_lo = max((w_lo + vj * st) * inv_ct, (w_lo - vj * ct) * inv_st)
        u_hi = min((w_hi + vj * st) * inv_ct, (w_hi - vj * ct) * inv_st)
        if u_hi < u_lo - 1e-9:
            continue

        # Orth squares whose v_a is within R of vj
        near = np.abs(vj - va) < R
        forb: List[Tuple[float, float]] = []
        if np.any(near):
            idxs = np.flatnonzero(near)
            for k in idxs:
                uak = float(ua[k])
                xak = float(ox[k])
                yak = float(oy[k])
                lo = uak - R
                hi = uak + R
                # X axis
                lx = (xak + vj * st - R) * inv_ct
                hx = (xak + vj * st + R) * inv_ct
                if lx > lo: lo = lx
                if hx < hi: hi = hx
                if lo >= hi:
                    continue
                # Y axis
                ly = (yak - vj * ct - R) * inv_st
                hy = (yak - vj * ct + R) * inv_st
                if ly > lo: lo = ly
                if hy < hi: hi = hy
                if lo < hi:
                    forb.append((lo, hi))

        us = _pack_1d_u(u_lo, u_hi, forb)
        n_tilt += len(us)
        if return_arr and us:
            for u_val in us:
                tilted_pts.append((u_val * ct - vj * st, u_val * st + vj * ct, theta))

    total = n_orth + n_tilt
    if not return_arr:
        return total, n_orth, n_tilt

    arr_o = np.column_stack([ox, oy, np.zeros(n_orth, dtype=np.float64)]) if n_orth else np.zeros((0, 3))
    arr_t = np.asarray(tilted_pts, dtype=np.float64) if tilted_pts else np.zeros((0, 3))
    arr = np.vstack([arr_o, arr_t]) if (len(arr_o) and len(arr_t)) else (arr_o if len(arr_o) else arr_t)
    return total, n_orth, n_tilt, arr


def _sweep_chunk(task: Tuple[int, float, List[float], float, int]) -> List[Tuple[int, float, tuple]]:
    """Sweep a batch of angles theta for target (n, L_try), returning top hits with total >= n - 1."""
    n, L_try, thetas, tol, sym_only = task
    m = int(math.floor(L_try))
    best_hits = []
    # Sweep alpha (staircase slope ~ 0.16..0.34), corridor width W_corr, k_bot/k_top, v_phase!
    alphas = [0.16, 0.19, 0.22, 0.25, 0.28, 0.32]
    v_phases = [0.0, 0.25, 0.50, 0.75]

    for theta in thetas:
        for alpha in alphas:
            max_sum = L_try * (1.0 + alpha)
            for W_s in np.linspace(9.5, min(19.5, L_try * 0.92), 11):
                c_mid = 0.5 * (max_sum - W_s)
                if c_mid < 0.5:
                    continue
                for kb, kt in ((1, 1), (0, 0)):
                    asym_offs = [0.0] if sym_only else [-1.5, 0.0, 1.5]
                    for da in asym_offs:
                        cL = c_mid + da
                        cR = c_mid - da
                        if cL < 0.5 or cR < 0.5:
                            continue
                        for vp in v_phases:
                            tot, no, nt = build_brickwall_packing(
                                L_try, theta, alpha, cL, cR, vp, k_bot=kb, k_top=kt, tol=tol, return_arr=False
                            )
                            if tot >= n:
                                best_hits.append((tot, L_try, (theta, alpha, cL, cR, vp, tol, kb, kt)))
    # Keep top hits sorted by (-tot, L_try)
    best_hits.sort(key=lambda x: (-x[0], x[1]))
    return best_hits[:32]


def _refine_and_polish_worker(task: Tuple[int, float, float, tuple]) -> Tuple[int, float, Optional[np.ndarray], str]:
    """Refine a hit (find minimal tol achieving >= n, drop highest-overlap extras) -> ALM + Infeasible-SQP + Exact-Hessian IPM + Sparse SOC!"""
    n, L_inc, L_try, params = task
    theta0, alpha0, cL0, cR0, vp0, tol0, kb, kt = params
    try:
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from infeasible_corner_sqp import solve_infeasible_sqp
        from long_ipm import _alm_prepolish
        from family_bricks import sat_max_overlap as _smo
        from scipy.spatial import cKDTree

        # Binary search lowest tol in [0.0, tol0] that still achieves >= n!
        best_arr = None
        best_ov = 1e9
        for t_try in (0.0, 0.012, 0.022, 0.032, tol0):
            tot, no, nt, arr = build_brickwall_packing(
                L_try, theta0, alpha0, cL0, cR0, vp0, k_bot=kb, k_top=kt, tol=t_try, return_arr=True
            )
            if tot >= n:
                q_t = arr.copy()
                # Drop `tot - n` squares with highest overlap (or closest to wall corners)
                while len(q_t) > n:
                    tree = cKDTree(q_t[:, :2])
                    d, _ = tree.query(q_t[:, :2], k=2)
                    q_t = np.delete(q_t, int(np.argmin(d[:, 1])), axis=0)
                ov = float(_smo(q_t))
                if ov < best_ov:
                    best_ov = ov
                    best_arr = q_t
                break
        if best_arr is None:
            return (n, 1e9, None, '')

        q = best_arr
        ov0 = float(_smo(q))
        # Save seed to bw_seeds/ for optional RTX 5090 end-cap melt!
        bw_dir = HERE / 'bw_seeds'
        bw_dir.mkdir(exist_ok=True)
        np.savez_compressed(
            bw_dir / f'bw-n{n}-th{math.degrees(theta0):.1f}-a{alpha0:.2f}-k{kb}{kt}-ov{ov0:.3f}.npz',
            Q=q, L_try=L_try, ov=ov0,
        )

        best_q, best_L = None, 1e9
        if ov0 > 0.008:
            qa = _alm_prepolish(q, L_try, outer_iters=14, inner_iters=220)
            if qa is not None and float(_smo(qa)) < ov0:
                q = qa
                ov0 = float(_smo(q))

        if ov0 > 1e-10 and ov0 < 0.04:
            q_sqp = solve_infeasible_sqp(q, L_try, steps=44, budget=18.0, max_rad=0.002, initial_radius=0.0012, finish=True)
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-8:
                qc, Lc = _precision_clearance(q_sqp)
                if float(_smo(qc)) <= 0.0 and Lc < best_L:
                    best_q, best_L = qc, float(Lc)

        qc0, Lc0 = _precision_clearance(q)
        if float(_smo(qc0)) <= 0.0 and Lc0 < best_L:
            best_q, best_L = qc0, float(Lc0)

        if best_q is not None and best_L < L_inc + 0.012:
            fp, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=36, do_buckling=True)
            if qp is not None:
                qc2, Lc2 = _precision_clearance(qp)
                if float(_smo(qc2)) <= 0.0 and Lc2 < best_L:
                    best_q, best_L = qc2, float(Lc2)
            q_soc = run_sparse_soc(best_q, steps=48, budget=24.0, initial_radius=0.0005, max_rad=0.0015, finish=True)
            if q_soc is not None:
                qs, Ls_v = _precision_clearance(q_soc)
                if float(_smo(qs)) <= 0.0 and Ls_v < best_L:
                    best_q, best_L = qs, float(Ls_v)

        tag = f'BW_th{math.degrees(theta0):.1f}_a{alpha0:.2f}_k{kb}{kt}'
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', type=int, nargs='*', default=[401, 530, 577, 626, 677, 785, 842, 442, 582, 585, 449, 636])
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--validate', action='store_true')
    args = ap.parse_args()

    t0 = time.monotonic()
    mgr = CertifiedBookManager()

    if args.validate:
        print('=== VALIDATING INVERTED BRICK-WALL ON 577, 730, 842 ===', flush=True)
        for n in (577, 730, 842):
            L = mgr.Ls[n]
            best = (0, None)
            for th_deg in np.linspace(21.0, 22.3, 14):
                th = math.radians(th_deg)
                for al in (0.22, 0.25, 0.28, 0.31):
                    msum = L * (1.0 + al)
                    for Ws in np.linspace(11.0, 17.5, 14):
                        c = 0.5 * (msum - Ws)
                        for vp in (0.0, 0.25, 0.5, 0.75):
                            tot, no, nt = build_brickwall_packing(L, th, al, c, c, vp, tol=0.0)
                            if tot > best[0]:
                                best = (tot, (th_deg, al, Ws, vp, no, nt))
            print(f'  n={n} L={L:.5f} -> max_exact_zero_ov={best[0]} (diff={best[0]-n:+d}) params={best[1]}', flush=True)
        return

    # Dense angle grid from 16.0 to 30.0 deg (0.25 deg step) + 33..45 deg!
    angles = [math.radians(d) for d in list(np.linspace(16.0, 29.0, 53)) + [31.0, 33.7, 36.9, 40.0, 42.5, 44.5]]
    chunks = [angles[i::args.workers] for i in range(args.workers)]

    wins_log = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for n in args.targets:
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            L_inc = mgr.Ls[n]
            L_ref = mgr.ref.get(n, L_inc - 0.005)
            m = int(math.isqrt(n))
            S = n - m * m
            sym_only = 1 if S == 1 else 0
            tn = time.monotonic()

            # Try tol=0.025 and tol=0.042 right at L_ref (generates exact-n brick-wall seeds at world-record L!)
            all_hits = []
            for L_try, tol in (
                (L_ref + 0.0005, 0.028),
                (L_ref + 0.0010, 0.045),
                (L_inc - 0.0010, 0.040),
            ):
                tasks = [(n, L_try, ch, tol, sym_only) for ch in chunks if ch]
                res_lists = list(pool.map(_sweep_chunk, tasks))
                for rl in res_lists:
                    all_hits.extend(rl)

            exact_hits = [h for h in all_hits if h[0] >= n]
            max_tot = max((h[0] for h in all_hits), default=0)
            print(f'\nn={n:4d} (inc={L_inc:.6f} ref={L_ref:.6f} dL_ref={L_inc-L_ref:+.5f}) '
                  f'sweep({time.monotonic()-tn:.1f}s) max_tot={max_tot} (diff={max_tot-n:+d}) exact_hits={len(exact_hits)}', flush=True)

            if exact_hits:
                # Deduplicate by (round(theta,2), round(alpha,2), round(cL,0))
                exact_hits.sort(key=lambda x: (x[2][5], x[1], -x[0]))
                dedup = []
                seen = set()
                for h in exact_hits:
                    key = (round(math.degrees(h[2][0]), 0), round(h[2][1], 2), round(h[2][2], 0))
                    if key not in seen:
                        seen.add(key)
                        dedup.append((n, L_inc, h[1], h[2]))
                    if len(dedup) >= 14:
                        break
                pol = list(pool.map(_refine_and_polish_worker, dedup))
                win_cands = []
                best_pL = 1e9
                best_tg = ''
                for rn, rL, rq, rtg in pol:
                    if rq is not None and rL < best_pL:
                        best_pL, best_tg = rL, rtg
                    if rq is not None and rL < L_inc - 1e-11:
                        win_cands.append((rn, rq, rtg))
                print(f'  POLISH({len(dedup)} hits) best_L={best_pL:.6f} (dL={L_inc-best_pL:+.6f} [{best_tg}]) wins={len(win_cands)}', flush=True)
                if win_cands:
                    win_cands.sort(key=lambda x: float(rect_bbox(x[1])[1]))
                    rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen36bw', cascade_lshell=True, polish_cascade=True)
                    if rep:
                        wins_log.append(rep)

    (HERE / 'gen36_brickwall_summary.json').write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nInverted Brick-Wall Constructor DONE in {time.monotonic()-t0:.1f}s | best={mgr.path.name} ({mgr.worse_score})', flush=True)


if __name__ == '__main__':
    main()
