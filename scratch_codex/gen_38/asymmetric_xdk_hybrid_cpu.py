"""Gen 38 SUPERWEAPON: Integer-Grid Asymmetric EXCISE-CROSS + Single-Band/45-deg Periodic (SPER)
+ Dual-Donor Cross-Shell Hybrid (DDCS) Engine!

Targets the exact remaining structural classes that survived single-donor symmetric XDK:
  1. `IEXC` (Integer-Grid Symmetric & Asymmetric Cross Excision for dk < 0):
     Sweeps cut coordinates (xc, yc) strictly on TR-sea integer grid lines `L_new - k` (including
     asymmetric kx != ky for rectangular TR seas like 499, 853, 602, 643!), plus sheared BL shift!
  2. `SPER` (Single-Band & 42°/45° Diagonal-Stripe Periodic Growth/Excision):
     Directly extends single-sign tilted bands & diagonal stripes (e.g., 237->303, 407->449/585,
     686->585/853, 446->582, 379->461) along their exact detected 2D lattice period (px, py),
     including 45° diagonal step (+1,-1)/(+2,-2)!
  3. `DDCS` (Dual-Donor Cross-Shell Asymmetric Chevron):
     Builds synthetic grown/shrunk arms from TWO different REF_OK donors (A grown by dk_A on
     Upper-Left y >= x + d, B grown by dk_B on Lower-Right y < x + d) aligned rigidly at the
     TR corner (L_mid, L_mid) — directly synthesizing asymmetric dual-angle chevrons!
  4. `PCOMP` (Pre-Compressed Cross-Shell Shift):
     Applies small pre-compression `delta_L in {0.002, 0.005}` to `c_tr, c_tl, c_br` before
     König MIS so donors sitting slightly above L_inc compress straight into winning basins!

All low-overlap hits (ov <= 0.068) are resolved deterministically across 14 CPU cores via
2nd-Order Infeasible-Start SQP + Exact-Hessian IPM + Capped Sparse SOC -> CertifiedBookManager!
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
GEN36 = ROOT / 'scratch_codex' / 'gen_36'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
sys.path[:0] = [
    str(HERE), str(GEN36), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, rect_bbox, sat_max_overlap, sat_total_penalty, extract_subbricks_from_packing
from periodic_grow import _canon_tr, _konig_mis_merge, _filter_in_box, _find_band_period
from cert_publish import CertifiedBookManager
from cross_shell_chevron_5090 import (
    _worker_init, _swap_xy, _drop_worst_overlapping, _sqp_and_exact_polish_worker,
)


def _find_general_2d_period(pts: np.ndarray) -> Optional[Tuple[int, int]]:
    """Detect exact integer 2D periodicity vector (dx, dy) for ANY single band (vertical, horizontal, or 45-deg diagonal!)."""
    if len(pts) < 12:
        return None
    tree = cKDTree(pts[:, :2])
    best = (0.0, 0, 0)
    # Include diagonal (+1,-1), (+2,-2), vertical (-3..3, 2..7), horizontal (2..7, -3..3)
    cands = []
    for dx in range(-4, 7):
        for dy in range(-4, 7):
            if abs(dx) + abs(dy) < 2 or abs(dx) > 6 or abs(dy) > 6:
                continue
            if dy < 0 and dx <= 0:
                continue
            cands.append((dx, dy))
    for dx, dy in cands:
        d = tree.query(pts[:, :2] + [dx, dy], k=1)[0]
        m_cnt = int((d < 0.085).sum())
        if m_cnt >= max(8, int(0.28 * len(pts))):
            med = float(np.median(d[d < 0.085]))
            sc = m_cnt - 1.2 * (abs(dx) + abs(dy)) - 45.0 * med
            if sc > best[0]:
                best = (sc, dx, dy)
    return (best[1], best[2]) if best[0] > 0.0 else None


def _scan_gen38_target(task: Tuple[int, float, float, List[Tuple[int, int, float, np.ndarray]], float, int]) -> Tuple[int, List[Tuple[float, float, float, np.ndarray, str]]]:
    n, L_inc, L_ref, donor_list, max_ov_cap, max_keep = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, [])
    m = int(math.isqrt(n))
    hits: List[Tuple[float, float, float, np.ndarray, str]] = []
    seen = set()

    def _try_accept(acc: np.ndarray, L_est: float, tag: str, key_id: tuple):
        diff = len(acc) - n
        if diff == 0:
            arr = acc
        elif diff == 1:
            arr = _drop_worst_overlapping(acc, 1)
            tag = tag + 'd1'
        else:
            return False
        ov = float(sat_max_overlap(arr))
        if ov <= max_ov_cap:
            pen = float(sat_total_penalty(arr))
            sig = (key_id, round(ov, 3))
            if sig not in seen:
                seen.add(sig)
                sc = (L_est - L_inc) + 0.55 * ov + 0.15 * pen
                hits.append((sc, L_est, ov, arr, tag))
        return diff == 0

    # Store clean grown/shrunk crystal skeletons for DDCS (Dual-Donor Cross-Shell Hybrid!)
    synth_pool: List[Tuple[float, int, int, np.ndarray]] = []

    for nd, dk, Ld, qd in donor_list:
        L_new = Ld + dk
        if L_new > L_inc + 0.0065:
            continue
        sgn = 1 if dk > 0 else -1
        adk = abs(dk)
        a_ang = ((qd[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        pos_t = qd[a_ang > 0.04]
        neg_t = qd[a_ang < -0.04]
        is_dual = (len(pos_t) >= 14 and len(neg_t) >= 14)

        # --- 1. INTEGER-GRID SYMMETRIC & ASYMMETRIC EXCISE-CROSS (`IEXC`) for dk < 0 ---
        if dk < 0 and adk <= 10:
            # Cut coordinates strictly on TR-sea integer grid lines: xc = L_new - kx, yc = L_new - ky!
            ks = sorted(set([
                max(4, int(round(0.32 * m))),
                max(5, int(round(0.42 * m))),
                max(6, int(round(0.52 * m))),
                max(7, int(round(0.62 * m))),
            ]))
            cut_pairs = [(k, k) for k in ks] + [(ks[0], ks[2]), (ks[2], ks[0]), (ks[1], ks[2]), (ks[2], ks[1])]
            # Detect periodic shift for sheared BL junction
            jx_p, jy_p = 0, 0
            if is_dual:
                lb, bb = (pos_t, neg_t) if float(pos_t[:, 0].mean()) < float(neg_t[:, 0].mean()) else (neg_t, pos_t)
                pl = _find_band_period(lb, True)
                pb = _find_band_period(bb, False)
                if pl is not None and pb is not None:
                    jx_p = round(-dk * pl[0] / max(1, abs(pl[1])))
                    jy_p = round(-dk * pb[1] / max(1, abs(pb[0])))

            for kx, ky in cut_pairs:
                xc = L_new - float(kx)
                yc = L_new - float(ky)
                if xc < 3.0 or yc < 3.0 or xc > L_new - 3.0 or yc > L_new - 3.0:
                    continue
                q_bl = _filter_in_box(qd[(qd[:, 0] <= xc + 0.45) & (qd[:, 1] <= yc + 0.45)], L_new, wtol=0.025)
                q_tl = _filter_in_box(qd[(qd[:, 0] <= xc + 0.45) & (qd[:, 1] >= yc + adk - 0.45)] + [0.0, -adk, 0.0], L_new, wtol=0.025)
                q_br = _filter_in_box(qd[(qd[:, 0] >= xc + adk - 0.45) & (qd[:, 1] <= yc + 0.45)] + [-adk, 0.0, 0.0], L_new, wtol=0.025)
                q_tr = _filter_in_box(qd[(qd[:, 0] >= xc + adk - 0.45) & (qd[:, 1] >= yc + adk - 0.45)] + [-adk, -adk, 0.0], L_new, wtol=0.025)
                if len(q_bl) + len(q_tl) + len(q_br) + len(q_tr) < n - 3:
                    continue
                for tol in (0.012, 0.028, 0.052):
                    acc = _konig_mis_merge(q_tl, q_br, tol=tol)
                    acc = _konig_mis_merge(acc, q_tr, tol=tol)
                    acc = _konig_mis_merge(acc, q_bl, tol=tol)
                    if abs(len(acc) - n) <= 2 and tol == 0.028 and len(synth_pool) < 10:
                        synth_pool.append((L_new, nd, dk, acc))
                    if _try_accept(acc, L_new, f'IEXC_{nd}d{dk}_{kx}x{ky}_t{int(tol*1000)}', (nd, dk, 'IEXC', kx, ky)):
                        break
                if jx_p != 0 or jy_p != 0:
                    q_bls = _filter_in_box(qd[(qd[:, 0] + jx_p <= xc + 0.45) & (qd[:, 1] + jy_p <= yc + 0.45)] + [float(jx_p), float(jy_p), 0.0], L_new, wtol=0.025)
                    if len(q_bls) + len(q_tl) + len(q_br) + len(q_tr) >= n - 2:
                        for tol in (0.015, 0.036, 0.058):
                            acc = _konig_mis_merge(q_tl, q_br, tol=tol)
                            acc = _konig_mis_merge(acc, q_tr, tol=tol)
                            acc = _konig_mis_merge(acc, q_bls, tol=tol)
                            if _try_accept(acc, L_new, f'IEXCS_{nd}d{dk}_{kx}x{ky}_t{int(tol*1000)}', (nd, dk, 'IEXCS', kx, ky)):
                                break

        # --- 2. SINGLE-BAND & 45-DEG STRIPE PERIODIC GROWTH (`SPER`) ---
        if not is_dual and max(len(pos_t), len(neg_t)) >= 12:
            tb = pos_t if len(pos_t) >= len(neg_t) else neg_t
            per = _find_general_2d_period(tb)
            if per is not None:
                px, py = per
                c_bl = _filter_in_box(qd, L_new, wtol=0.025)
                c_tr = _filter_in_box(qd + [dk, dk, 0.0], L_new, wtol=0.025)
                c_tl = _filter_in_box(qd + [0.0, dk, 0.0], L_new, wtol=0.025)
                c_br = _filter_in_box(qd + [dk, 0.0, 0.0], L_new, wtol=0.025)
                # Build copies shifted along (px, py) covering the diagonal / single-band stretch!
                extra = []
                for step_k in (-2, -1, 1, 2):
                    sx = dk - step_k * px if dk > 0 else step_k * px
                    sy = dk - step_k * py if dk > 0 else step_k * py
                    if abs(sx) <= adk + 2 and abs(sy) <= adk + 2:
                        extra.append(_filter_in_box(qd + [float(sx), float(sy), 0.0], L_new, wtol=0.025))
                parts = [c_tl, c_br] + extra[:3] + [c_tr, c_bl]
                for tol in (0.012, 0.028, 0.052):
                    acc = parts[0]
                    for pt in parts[1:]:
                        if len(pt) > 0:
                            acc = _konig_mis_merge(acc, pt, tol=tol)
                    if _try_accept(acc, L_new, f'SPER_{nd}d{dk:+d}_p{px}_{py}_t{int(tol*1000)}', (nd, dk, 'SPER')):
                        break

        # --- 3. PRE-COMPRESSED POSITIVE GROWTH (`PCOMP`) + COLLECT FOR DDCS ---
        if dk > 0:
            step_d = max(1, (adk + 4) // 5)
            # Test pre-compressed L_try = L_new - dL_c when L_new is slightly tight or above L_inc!
            dL_list = (0.003,) if L_new > L_inc - 0.0005 else (0.0, 0.0035)
            for dLc in dL_list:
                Lt = L_new - dLc
                if Lt >= L_inc + 0.0025:
                    continue
                c_bl = _filter_in_box(qd, Lt, wtol=0.025)
                c_tr = _filter_in_box(qd + [dk - dLc, dk - dLc, 0.0], Lt, wtol=0.025)
                c_tl = _filter_in_box(qd + [0.0, dk - dLc, 0.0], Lt, wtol=0.025)
                c_br = _filter_in_box(qd + [dk - dLc, 0.0, 0.0], Lt, wtol=0.025)
                dc = [_filter_in_box(qd + [t * (1.0 - dLc / adk), t * (1.0 - dLc / adk), 0.0], Lt, wtol=0.025) for t in range(step_d, adk, step_d)]
                a1 = [_filter_in_box(qd + [0.0, 1.0 - dLc / adk, 0.0], Lt, wtol=0.025),
                      _filter_in_box(qd + [1.0 - dLc / adk, 0.0, 0.0], Lt, wtol=0.025)] if adk >= 2 else []
                parts = [c_tl, c_br] + dc + a1 + [c_tr, c_bl]
                for tol in (0.015, 0.032, 0.055):
                    acc = parts[0]
                    for pt in parts[1:]:
                        if len(pt) > 0:
                            acc = _konig_mis_merge(acc, pt, tol=tol)
                    if dLc == 0.0 and tol == 0.032 and abs(len(acc) - n) <= 2 and len(synth_pool) < 12:
                        synth_pool.append((Lt, nd, dk, acc))
                    if dLc > 0.0:
                        if _try_accept(acc, Lt, f'PCOMP_{nd}d{dk:+d}_t{int(tol*1000)}', (nd, dk, 'PCOMP')):
                            break

    # --- 4. DUAL-DONOR CROSS-SHELL HYBRID (`DDCS`): splice two distinct synthetic crystals along y - x = d_off! ---
    if len(synth_pool) >= 2:
        synth_pool.sort(key=lambda x: x[0])
        sp_top = synth_pool[:6]
        for i in range(len(sp_top)):
            La, nda, dka, qa = sp_top[i]
            for j in range(i + 1, len(sp_top)):
                Lb, ndb, dkb, qb = sp_top[j]
                if nda == ndb:
                    continue
                L_mid = 0.5 * (La + Lb)
                if L_mid > L_inc + 0.002:
                    continue
                for sb_f, qbc in (('N', qb), ('T', _swap_xy(qb))):
                    xa = qa.copy(); xa[:, 0] += L_mid - La; xa[:, 1] += L_mid - La
                    xb = qbc.copy(); xb[:, 0] += L_mid - Lb; xb[:, 1] += L_mid - Lb
                    for d_off in (-2.0, 0.0, 2.0):
                        ul = _filter_in_box(xa[(xa[:, 1] - xa[:, 0]) >= d_off - 0.5], L_mid, wtol=0.035)
                        lr = _filter_in_box(xb[(xb[:, 1] - xb[:, 0]) < d_off + 0.5], L_mid, wtol=0.035)
                        for tol in (0.015, 0.035, 0.058):
                            mis = _konig_mis_merge(ul, lr, tol=tol)
                            if _try_accept(mis, L_mid, f'DDCS_{nda}+{ndb}{sb_f}_d{d_off:+.0f}_t{int(tol*1000)}', (nda, ndb, sb_f, d_off)):
                                break

    hits.sort(key=lambda x: x[0])
    dedup = []
    used_d = {}
    for h in hits:
        d_key = h[4].split('_')[1]
        if used_d.get(d_key, 0) < 2:
            used_d[d_key] = used_d.get(d_key, 0) + 1
            dedup.append(h)
        if len(dedup) >= max_keep:
            break
    return (n, dedup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-dk', type=int, default=14)
    ap.add_argument('--max-ov', type=float, default=0.068)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--top', type=int, default=240)
    args = ap.parse_args()

    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    cat = BrickCatalog()
    cat.load()
    stop_path = ROOT / 'STOP_CODEX.txt'
    total_wins_all = []
    tried_keys = set()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for rnd in range(1, args.rounds + 1):
            if stop_path.exists():
                break
            mgr.reload()
            t_r = time.monotonic()
            canon_all: Dict[int, Tuple[np.ndarray, float]] = {}
            for k in range(37, 1001):
                if k in mgr.gs and k in mgr.Ls:
                    m_k = int(math.isqrt(k))
                    if k != m_k * m_k:
                        canon_all[k] = _canon_tr(mgr.gs[k])

            ranked = []
            for n in range(50, 1001):
                m = math.isqrt(n - 1) + 1
                if n == m * m or n not in mgr.ref:
                    continue
                gap = (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n)
                if gap > 1.2e-5:
                    ranked.append((gap, n))
            ranked.sort(reverse=True)
            targets = [n for _, n in ranked[:args.top]]

            print(f'\n================ GEN 38 ASYM-XDK+SPER+DDCS ROUND {rnd}/{args.rounds} | targets={len(targets)} | '
                  f'book={mgr.path.name} ({mgr.worse_score}) ================', flush=True)

            scan_tasks = []
            for n in targets:
                m = int(math.isqrt(n))
                S = n - m * m
                L_inc = mgr.Ls[n]
                L_ref = mgr.ref.get(n, L_inc - 0.005)
                f_inc = L_inc - m
                f_ref = L_ref - m
                donors = []
                for md in range(max(7, m - args.max_dk), min(32, m + args.max_dk + 1)):
                    dk = m - md
                    if dk == 0:
                        continue
                    for nd in range(md * md + 1, min(1001, (md + 1) * (md + 1))):
                        if nd not in canon_all:
                            continue
                        fd = mgr.Ls[nd] - md
                        if fd > f_inc + 0.0060:
                            continue
                        if nd in mgr.ref and (mgr.Ls[nd] - mgr.ref[nd]) > 0.0040:
                            continue
                        sd = nd - md * md
                        est_s = sd * (m / md)
                        if abs(est_s - S) > max(5.0, 0.40 * abs(dk) + 2.5):
                            continue
                        qd, Ld = canon_all[nd]
                        donors.append((abs(fd - f_ref) + 0.0004 * abs(dk), nd, dk, Ld, qd))
                donors.sort(key=lambda x: x[0])
                if donors:
                    scan_tasks.append((n, L_inc, L_ref, [(x[1], x[2], x[3], x[4]) for x in donors[:28]], args.max_ov, 5))

            scan_results = []
            for si_done, res_s in enumerate(pool.map(_scan_gen38_target, scan_tasks), 1):
                scan_results.append(res_s)
                if si_done % 40 == 0 or si_done == len(scan_tasks):
                    print(f'  scanned {si_done}/{len(scan_tasks)} ({time.monotonic()-t_r:.1f}s)...', flush=True)

            polish_jobs = []
            hit_groups = []
            for n, hits in scan_results:
                new_h = [h for h in hits if (n, h[4]) not in tried_keys]
                if not new_h:
                    continue
                hit_groups.append((n, new_h))
                L_inc = mgr.Ls[n]
                L_ref = mgr.ref.get(n, L_inc - 0.005)
                for h in new_h:
                    tried_keys.add((n, h[4]))
                    polish_jobs.append((n, h[3], L_inc, L_ref, f'G38_{h[4]}', 40.0))

            print(f'Gen38 scan done in {time.monotonic()-t_r:.1f}s -> {len(polish_jobs)} clean seeds across {len(hit_groups)} groups!!', flush=True)
            for n, hits in hit_groups[:25]:
                h0 = hits[0]
                print(f'  G38 n={n:4d} (inc={mgr.Ls[n]:.5f} ref={mgr.ref.get(n,0):.5f}) '
                      f'best={h0[4]:28s} L={h0[1]:.5f} (dL={mgr.Ls[n]-h0[1]:+.5f}) ov={h0[2]:.4f}', flush=True)

            if not polish_jobs:
                break

            rnd_wins = 0
            bsz = max(args.workers * 2, 24)
            for bi in range(0, len(polish_jobs), bsz):
                if stop_path.exists():
                    break
                batch = polish_jobs[bi:bi + bsz]
                tb = time.monotonic()
                res_b = list(pool.map(_sqp_and_exact_polish_worker, batch))
                win_cands = []
                for rn, rL, rq, rtg in res_b:
                    if rq is not None and rL < mgr.Ls[rn] - 1e-11:
                        print(f'  *** GEN38 WIN n={rn:4d} ({rtg}) L={rL:.6f} (dL={mgr.Ls[rn]-rL:+.6f})', flush=True)
                        win_cands.append((rn, rq, rtg))
                print(f'  Batch {bi//bsz + 1}/{(len(polish_jobs)+bsz-1)//bsz} ({len(batch)} jobs, {time.monotonic()-tb:.1f}s) -> {len(win_cands)} wins', flush=True)
                if win_cands:
                    best_by_n: Dict[int, Tuple[float, np.ndarray, str]] = {}
                    for rn, rq, rtg in win_cands:
                        lv = float(max(rect_bbox(rq)[1:]))
                        if rn not in best_by_n or lv < best_by_n[rn][0]:
                            best_by_n[rn] = (lv, rq, rtg)
                    pub_list = [(rn, v[1], v[2]) for rn, v in sorted(best_by_n.items())]
                    rep = mgr.try_certify_and_publish(pub_list, gen_tag=f'gen38_r{rnd}', cascade_lshell=True, polish_cascade=True)
                    if rep:
                        total_wins_all.append(rep)
                        rnd_wins += len(rep['wins'])
                        added_b = 0
                        for wn in rep['wins']:
                            for b in extract_subbricks_from_packing(mgr.gs[wn], f'g38_{wn}'):
                                if cat.add(b, check_ov=False):
                                    added_b += 1
                        if added_b:
                            cat.save()

            print(f'Gen38 Round {rnd} DONE: {rnd_wins} certified wins | best={mgr.path.name} ({mgr.worse_score})', flush=True)
            if rnd_wins == 0:
                break

    (HERE / 'gen38_asym_summary.json').write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t_start, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        wins=total_wins_all,
    ), indent=2), encoding='utf8')
    print(f'\nGEN 38 ASYM-XDK DONE in {time.monotonic()-t_start:.1f}s | best={mgr.path.name} ({mgr.worse_score})', flush=True)


if __name__ == '__main__':
    main()
