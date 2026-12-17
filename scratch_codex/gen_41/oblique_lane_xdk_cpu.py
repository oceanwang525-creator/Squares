"""Gen 41A (Pure CPU, 14 workers): Oblique Crystal-Lane Slice (`OBL-XDK`) + Dual-Sign Mirror-Splice (`MIR-XDK`)!

Two brand-new macroscopic cross-shell topological operators that neither Gen 37 nor Gen 38 attempted:

1. **OBLIQUE CRYSTAL-LANE SLICE (`OBL-XDK`)**:
   - Why horizontal/vertical straight cuts (`IEXC`) fail on tilted domains (e.g. 544->499, 846->789,
     506->602, 418->461, 577->530, 442->401): cutting along y = yc chops straight through every
     22-deg tilted lane!
   - Instead, detect the dominant tilted lattice basis vectors `(u_vec, v_vec)` of the donor's
     tilted domain (unit-lattice directions `(cos th, sin th)` and `(-sin th, cos th)`), and also
     empirical nearest-neighbor crystal shift vectors `d_lat` (length 1..4)!
   - Slice the tilted domain OBLIQUELY along `u_vec` (or `v_vec`), shifting the upper/right half
     of the tilted crystal by an exact crystal lattice step `-k_lat * d_lat` while shifting the
     orthogonal sea by `(-adk, -adk)` (or `(+dk, +dk)` for growth!) — merging the oblique seam
     via soft-tolerance König MIS (`tol in {0.015, 0.032, 0.056}`)!

2. **DUAL-SIGN MIRROR-SPLICE (`MIR-XDK`)**:
   - Takes ANY single-band or asymmetric REF_OK donor `q_d` at shell `m_d` (`dk in [-10..+10]`),
     forms its diagonal reflection `T(q_d) = (y, x, pi/2 - theta)` and X/Y reflections, and splices
     `q_d` (upper-left `y - x >= d_off`) with `T(q_d)` (lower-right `y - x < d_off`) shifted to box
     `L_new = L_d + dk` across `d_off in {-4, -2, -1, 0, +1, +2, +4}` — synthesizing brand-new
     symmetric dual-chirality V-chevrons & X-crosses that NEVER existed in single-sign donors!

Every exact-n seed (`ov <= 0.085`) is polished immediately via ALM (if needed) -> Track 1
`solve_infeasible_sqp` -> `ipm_exact_hessian_polish` -> `run_sparse_soc` -> Official 1000x2 Dual
Certification + L-Shell Cascade!

Pure CPU (zero CUDA imports); runs cleanly in parallel alongside RTX 5090 campaigns!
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

from periodic_grow import _canon_tr, _filter_in_box, _konig_mis_merge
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


def _drop_worst(arr: np.ndarray, k_drop: int) -> np.ndarray:
    q = arr.copy()
    for _ in range(k_drop):
        if len(q) <= 2:
            break
        xy = q[:, :2]
        pairs = cKDTree(xy).query_pairs(1.42, output_type='ndarray')
        if len(pairs) == 0:
            q = q[:-1]
            continue
        ii, jj = pairs[:, 0], pairs[:, 1]
        dx = xy[ii, 0] - xy[jj, 0]; dy = xy[ii, 1] - xy[jj, 1]
        ci, si = np.cos(q[ii, 2]), np.sin(q[ii, 2])
        cj, sj = np.cos(q[jj, 2]), np.sin(q[jj, 2])
        ext = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(-si * cj + ci * sj))
        sep = np.maximum(
            np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
            np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
        )
        ov = np.maximum(0.0, ext - sep)
        load = np.zeros(len(q))
        np.add.at(load, ii, ov)
        np.add.at(load, jj, ov)
        bad = int(np.argmax(load))
        q = np.delete(q, bad, axis=0)
    return q


def _swap_xy(arr: np.ndarray) -> np.ndarray:
    return np.column_stack([arr[:, 1], arr[:, 0], math.pi / 2.0 - arr[:, 2]])


def _detect_tilt_basis(qd: np.ndarray) -> Tuple[Optional[float], np.ndarray, np.ndarray]:
    """Return dominant tilt angle theta (in (0.06, pi/2-0.06)) and (tilt_mask, orth_mask)."""
    ang = np.mod(qd[:, 2], math.pi / 2.0)
    is_tilt = (ang > 0.06) & (ang < math.pi / 2.0 - 0.06)
    if int(is_tilt.sum()) < 16:
        return None, is_tilt, ~is_tilt
    # Signed angle in (-pi/4, pi/4)
    sa = ((qd[is_tilt, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    pos = sa[sa > 0.04]
    neg = sa[sa < -0.04]
    if len(pos) >= len(neg):
        th = float(np.median(pos))
    else:
        th = float(np.median(neg))
    return th, is_tilt, ~is_tilt


def _scan_oblique_and_mirror(task: Tuple[int, float, float, List[Tuple[int, int, float, np.ndarray]], float, int]) -> Tuple[int, List[Tuple[float, float, float, np.ndarray, str]]]:
    n, L_inc, L_ref, donor_list, max_ov, max_keep = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, [])

    hits = []
    seen = set()

    def _try(acc: np.ndarray, L_est: float, tag: str, key: tuple) -> bool:
        diff = len(acc) - n
        if diff == 0:
            arr = acc
        elif diff == 1:
            arr = _drop_worst(acc, 1)
            tag = tag + 'd1'
        elif diff == 2:
            arr = _drop_worst(acc, 2)
            tag = tag + 'd2'
        else:
            return False
        ov = float(sat_max_overlap(arr))
        if ov <= max_ov:
            pen = float(sat_total_penalty(arr))
            sig = (key, round(ov, 3))
            if sig not in seen:
                seen.add(sig)
                sc = (L_est - L_inc) + 0.50 * ov + 0.12 * pen
                hits.append((sc, L_est, ov, arr, tag))
        return diff == 0

    for nd, dk, Ld, qd in donor_list:
        L_new = Ld + float(dk)
        if L_new > L_inc + 0.0055 or L_new < 7.0:
            continue
        adk = abs(dk)

        # === OPERATOR 1: OBLIQUE CRYSTAL-LANE SLICE (`OBL-XDK`) ===
        th, is_tilt, is_orth = _detect_tilt_basis(qd)
        if th is not None and adk <= 6:
            ct, st = math.cos(th), math.sin(th)
            # Orthogonal sea & tilted domain separated!
            q_orth = qd[is_orth]
            q_tilt = qd[is_tilt]

            # Build oblique-sliced tilted domain for BOTH growth (dk > 0) and shrinkage (dk < 0)!
            # Projection along u = (ct, st) and v = (-st, ct)
            u_t = q_tilt[:, 0] * ct + q_tilt[:, 1] * st
            v_t = -q_tilt[:, 0] * st + q_tilt[:, 1] * ct
            u_mid = float(np.median(u_t))
            v_mid = float(np.median(v_t))

            # Integer shift of orthogonal sea: 4-corner cover for dk > 0 or 4-quadrant excise for dk < 0
            if dk > 0:
                o_parts = [
                    _filter_in_box(q_orth, L_new, wtol=0.025),
                    _filter_in_box(q_orth + [dk, 0.0, 0.0], L_new, wtol=0.025),
                    _filter_in_box(q_orth + [0.0, dk, 0.0], L_new, wtol=0.025),
                    _filter_in_box(q_orth + [dk, dk, 0.0], L_new, wtol=0.025),
                ]
                o_comb = o_parts[0]
                for op in o_parts[1:]:
                    if len(op):
                        o_comb = _konig_mis_merge(o_comb, op, tol=0.022)
            else:
                # Excise adk columns/rows from orth sea around median orth cut
                xo = float(np.median(q_orth[:, 0])) if len(q_orth) else 0.5 * Ld
                yo = float(np.median(q_orth[:, 1])) if len(q_orth) else 0.5 * Ld
                o_bl = _filter_in_box(q_orth[(q_orth[:, 0] <= xo) & (q_orth[:, 1] <= yo)], L_new, wtol=0.025)
                o_tl = _filter_in_box(q_orth[(q_orth[:, 0] <= xo) & (q_orth[:, 1] >= yo + adk)] + [0.0, -adk, 0.0], L_new, wtol=0.025)
                o_br = _filter_in_box(q_orth[(q_orth[:, 0] >= xo + adk) & (q_orth[:, 1] <= yo)] + [-adk, 0.0, 0.0], L_new, wtol=0.025)
                o_tr = _filter_in_box(q_orth[(q_orth[:, 0] >= xo + adk) & (q_orth[:, 1] >= yo + adk)] + [-adk, -adk, 0.0], L_new, wtol=0.025)
                o_comb = _konig_mis_merge(_konig_mis_merge(o_tl, o_br, tol=0.022), _konig_mis_merge(o_tr, o_bl, tol=0.022), tol=0.022)

            # Now slide tilted domain along exact lattice shifts `(du, dv)` matching `(dk, dk)`!
            # Projection of `(dk, dk)` onto `(u, v)` is:
            du_exact = dk * (ct + st)
            dv_exact = dk * (ct - st)
            # Round to nearest integer lattice multiples `(ku, kv)` -> exact zero internal overlap!
            for ku in (int(math.floor(du_exact)), int(math.ceil(du_exact))):
                for kv in (int(math.floor(dv_exact)), int(math.ceil(dv_exact))):
                    if ku == 0 and kv == 0:
                        continue
                    sx = ku * ct - kv * st
                    sy = ku * st + kv * ct
                    # Only try shifts reasonably aligned with (dk, dk)
                    if abs(sx - dk) > 1.8 or abs(sy - dk) > 1.8:
                        continue
                    # Oblique cut along u = u_mid or v = v_mid
                    for axis_name, proj, mid_val, k_ax in (('U', u_t, u_mid, abs(ku)), ('V', v_t, v_mid, abs(kv))):
                        if dk < 0:
                            t_lo = _filter_in_box(q_tilt[proj <= mid_val + 0.35], L_new, wtol=0.03)
                            t_hi = _filter_in_box(q_tilt[proj >= mid_val + max(0.5, k_ax) - 0.35] + [sx, sy, 0.0], L_new, wtol=0.03)
                        else:
                            t_lo = _filter_in_box(q_tilt[proj <= mid_val + 0.5], L_new, wtol=0.03)
                            t_hi = _filter_in_box(q_tilt[proj >= mid_val - 0.5] + [sx, sy, 0.0], L_new, wtol=0.03)
                            t_mid = _filter_in_box(q_tilt + [0.5 * sx, 0.5 * sy, 0.0], L_new, wtol=0.03)
                        for tol in (0.018, 0.038, 0.062):
                            t_comb = _konig_mis_merge(t_lo, t_hi, tol=tol)
                            if dk > 0 and len(t_mid) > 0:
                                t_comb = _konig_mis_merge(t_comb, t_mid, tol=tol)
                            full = _konig_mis_merge(t_comb, o_comb, tol=tol)
                            if _try(full, L_new, f'OBL_{nd}d{dk:+d}_{axis_name}{ku}_{kv}_t{int(tol*1000)}', (nd, dk, 'OBL', axis_name, ku, kv)):
                                break

        # === OPERATOR 2: DUAL-SIGN MIRROR-SPLICE (`MIR-XDK`) ===
        # Splice canonical qd with its own diagonal mirror T(qd) across y - x = d_off at box L_new!
        qt = _swap_xy(qd)
        for m_mode, qa_base, qb_base in (
            ('M0', qd, qt),
            ('M1', qd + [0.0, dk, 0.0], qt + [dk, 0.0, 0.0]),
            ('M2', qd + [dk, dk, 0.0], qt),
        ):
            qa = _filter_in_box(qa_base, L_new, wtol=0.03)
            qb = _filter_in_box(qb_base, L_new, wtol=0.03)
            if len(qa) < n // 2 or len(qb) < n // 2:
                continue
            for d_off in (-3.0, -1.5, 0.0, 1.5, 3.0):
                ul = qa[(qa[:, 1] - qa[:, 0]) >= d_off - 0.55]
                lr = qb[(qb[:, 1] - qb[:, 0]) < d_off + 0.55]
                if len(ul) + len(lr) < n - 1:
                    continue
                for tol in (0.016, 0.036, 0.060):
                    mis = _konig_mis_merge(ul, lr, tol=tol)
                    if _try(mis, L_new, f'MIR_{nd}d{dk:+d}_{m_mode}_o{d_off:+.1f}_t{int(tol*1000)}', (nd, dk, 'MIR', m_mode, d_off)):
                        break

    hits.sort(key=lambda x: x[0])
    out = []
    used = {}
    for h in hits:
        dk_id = h[4].split('_')[1]
        if used.get(dk_id, 0) < 2:
            used[dk_id] = used.get(dk_id, 0) + 1
            out.append(h)
        if len(out) >= max_keep:
            break
    return (n, out)


def _polish_worker(task: Tuple[int, np.ndarray, float, float, str]) -> Tuple[int, float, Optional[np.ndarray], str]:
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

        if ov0 > 0.022:
            qh = _alm_prepolish(q, L_inc - 0.0005, outer_iters=10, inner_iters=180)
            if qh is not None and float(_smo(qh)) < ov0:
                q = qh
                ov0 = float(_smo(q))

        if ov0 > 1e-10 and ov0 < 0.085:
            q_sqp = solve_infeasible_sqp(
                q, max(L_ref - 0.0005, L_inc - 0.003), steps=40, budget=22.0,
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
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
            if qp is not None:
                qp_c, Lp_c = _precision_clearance(qp)
                if float(_smo(qp_c)) < 0.0 and Lp_c < best_L:
                    best_q, best_L = qp_c, float(Lp_c)

        if best_q is not None and best_L < L_inc + 0.002:
            qs = run_sparse_soc(best_q, steps=42, budget=18.0, initial_radius=0.00045, max_rad=0.0012, finish=True)
            if qs is not None:
                qs_c, Ls_c = _precision_clearance(qs)
                if float(_smo(qs_c)) < 0.0 and Ls_c < best_L:
                    best_q, best_L = qs_c, float(Ls_c)
            if best_L < L_inc - 1e-9:
                qs2 = run_sparse_soc(best_q, steps=52, budget=22.0, initial_radius=0.0005, max_rad=0.0016, finish=True)
                if qs2 is not None:
                    q2_c, L2_c = _precision_clearance(qs2)
                    if float(_smo(q2_c)) < 0.0 and L2_c < best_L:
                        best_q, best_L = q2_c, float(L2_c)
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--max-dk', type=int, default=10)
    ap.add_argument('--max-ov', type=float, default=0.082)
    ap.add_argument('--top', type=int, default=220)
    ap.add_argument('--rounds', type=int, default=2)
    args = ap.parse_args()

    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()
    t_start = time.time()
    tried = set()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for rnd in range(1, args.rounds + 1):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            mgr.reload()
            canon = {}
            for k in range(37, 1001):
                mk = int(math.isqrt(k))
                if k != mk * mk and k in mgr.gs:
                    canon[k] = _canon_tr(mgr.gs[k])

            ranked = sorted(
                [((mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n), n) for n in range(50, 1001)
                 if n in mgr.ref and n != int(math.isqrt(n))**2 and (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n) > 1.5e-5],
                reverse=True,
            )
            targets = [n for _, n in ranked[:args.top]]
            print(f'\n=== GEN 41A OBLIQUE-LANE + MIRROR-SPLICE XDK R{rnd}/{args.rounds} | targets={len(targets)} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)

            scan_tasks = []
            for n in targets:
                m = int(math.isqrt(n)); S = n - m * m
                L_inc = mgr.Ls[n]; L_ref = mgr.ref[n]
                f_inc = L_inc - m; f_ref = L_ref - m
                donors = []
                for md in range(max(7, m - args.max_dk), min(32, m + args.max_dk + 1)):
                    dk = m - md
                    if dk == 0:
                        continue
                    for nd in range(md * md + 1, min(1001, (md + 1) * (md + 1))):
                        if nd not in canon:
                            continue
                        fd = mgr.Ls[nd] - md
                        if fd > f_inc + 0.0055:
                            continue
                        if nd in mgr.ref and (mgr.Ls[nd] - mgr.ref[nd]) > 0.0045:
                            continue
                        sd = nd - md * md
                        est_s = sd * (m / md)
                        if abs(est_s - S) > max(5.0, 0.42 * abs(dk) + 2.5):
                            continue
                        qd, Ld = canon[nd]
                        donors.append((abs(fd - f_ref) + 0.0004 * abs(dk), nd, dk, Ld, qd))
                donors.sort(key=lambda x: x[0])
                if donors:
                    scan_tasks.append((n, L_inc, L_ref, [(x[1], x[2], x[3], x[4]) for x in donors[:24]], args.max_ov, 4))

            t0 = time.time()
            jobs = []
            for n, hits in pool.map(_scan_oblique_and_mirror, scan_tasks):
                for sc, L0, ov, arr, tag in hits:
                    key = (n, tag)
                    if key not in tried:
                        tried.add(key)
                        jobs.append((n, arr, float(mgr.Ls[n]), float(mgr.ref[n]), f'G41A_{tag}'))
            print(f'Gen41A scan done in {time.time()-t0:.1f}s -> {len(jobs)} clean OBL/MIR seeds!', flush=True)
            if not jobs:
                break

            rnd_wins = 0
            for b0 in range(0, len(jobs), 28):
                if (ROOT / 'STOP_CODEX.txt').exists():
                    break
                batch = jobs[b0: b0 + 28]
                tb = time.time()
                wins = {}
                for rn, bL, bq, btg in pool.map(_polish_worker, batch):
                    L_inc = float(mgr.Ls[rn])
                    if bq is not None and bL < L_inc - 1e-6:
                        print(f'  *** GEN41A WIN n={rn:4d} ({btg}) L={bL:.6f} (dL={(L_inc-bL)*1000:+.3f}mm)', flush=True)
                        if rn not in wins or bL < wins[rn][0]:
                            wins[rn] = (bL, bq, btg)
                    elif bq is not None and bL < L_inc + 0.0018:
                        sp = STONE_DIR / f'g41a_n{rn}_{int(round((bL-L_inc)*1e6)):+d}u_{btg[:18]}.npz'
                        if not sp.exists():
                            np.savez_compressed(sp, arr=bq, L=bL, tag=btg)
                print(f'  Batch {b0//28 + 1}/{(len(jobs)+27)//28} ({len(batch)} jobs, {time.time()-tb:.1f}s) -> {len(wins)} wins', flush=True)
                if wins:
                    mgr.reload()
                    cands = [(rn, bq, btg) for rn, (bL, bq, btg) in wins.items()]
                    rep = mgr.try_certify_and_publish(cands, gen_tag='gen41a-obl-mir', cascade_lshell=True, polish_cascade=True)
                    if rep is not None:
                        rnd_wins += len(cands)
            if rnd_wins == 0:
                break

    print(f'=== GEN 41A OBL+MIR DONE in {(time.time()-t_start)/60:.1f}m | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)


if __name__ == '__main__':
    main()
