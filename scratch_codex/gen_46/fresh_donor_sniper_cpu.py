"""Gen 46A: Fresh-Donor Cross-Shell Domino Sniper (12 CPU cores, zero GPU).

Exploits our newly union-merged & Wave-7/8 winning donors (499 -2.36mm below ref!,
378, 539, 805, 866, 921, 909, 975, 876, 924, 984, 697, 530, 591, 685, 903, 910, 793)
across ALL symmetric (dk in [-14..+14]) AND asymmetric (dk_x, dk_y with |dk_x-dk_y|<=2)
cross-shell crystal shifts (DCH, ACH1, ACHF, TACH+-1, PER, REVR, n+1 drop-1),
then runs deterministic 4-stage SQP -> IPM -> Exact-Hessian -> Sparse-SOC polish
and atomically dual-certifies any certified wins!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN36 = ROOT / 'scratch_codex' / 'gen_36'
GEN37 = ROOT / 'scratch_codex' / 'gen_37'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
sys.path[:0] = [
    str(HERE), str(GEN37), str(GEN36), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import sat_max_overlap, rect_bbox
from periodic_grow import _canon_tr, _konig_mis_merge, _filter_in_box, _find_band_period
from cert_publish import CertifiedBookManager
from cross_shell_chevron_5090 import _worker_init, _drop_worst_overlapping, _sqp_and_exact_polish_worker


def _merge_seq(seq: List[np.ndarray], tol: float = 0.020) -> np.ndarray:
    q = None
    for s in seq:
        if len(s) == 0:
            continue
        q = s if q is None else _konig_mis_merge(q, s, tol)
    return np.zeros((0, 3), dtype=np.float64) if q is None else q


def _generate_hits_for_donor(task):
    nd, qd_raw, Ld, Ls_map, ref_map, max_ov, dL_floor = task
    qd, Ld_c = _canon_tr(qd_raw)
    Ld = float(Ld_c)
    hits = []
    seen = set()

    # Band period for PER mode
    a_ang = ((qd[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    pos_t = qd[a_ang > 0.04]
    neg_t = qd[a_ang < -0.04]
    per_pair = None
    if len(pos_t) >= 14 and len(neg_t) >= 14:
        lb, bb = (pos_t, neg_t) if float(pos_t[:, 0].mean()) < float(neg_t[:, 0].mean()) else (neg_t, pos_t)
        pl = _find_band_period(lb, True)
        pb = _find_band_period(bb, False)
        if pl is not None and pb is not None:
            per_pair = (pl, pb)

    # 1) Symmetric cross-shell jumps dk in [-14..+14]
    for dk in range(-14, 15):
        if dk == 0:
            continue
        L_new = Ld + dk
        if L_new < 10.0 or L_new > 33.0:
            continue
        sgn = 1 if dk > 0 else -1
        adk = abs(dk)
        c_bl = _filter_in_box(qd, L_new, wtol=0.025)
        c_tr = _filter_in_box(qd + [dk, dk, 0.0], L_new, wtol=0.025)
        c_tl = _filter_in_box(qd + [0.0, dk, 0.0], L_new, wtol=0.025)
        c_br = _filter_in_box(qd + [dk, 0.0, 0.0], L_new, wtol=0.025)
        step_d = max(1, (adk + 4) // 5)
        dc = [_filter_in_box(qd + [sgn * t, sgn * t, 0.0], L_new, wtol=0.025) for t in range(step_d, adk, step_d)]
        a1 = [_filter_in_box(qd + [0.0, sgn, 0.0], L_new, wtol=0.025),
              _filter_in_box(qd + [sgn, 0.0, 0.0], L_new, wtol=0.025)] if adk >= 2 else []
        a_full = []
        if 3 <= adk <= 6:
            for t in range(1, adk):
                a_full.append(_filter_in_box(qd + [0.0, sgn * t, 0.0], L_new, wtol=0.025))
                a_full.append(_filter_in_box(qd + [sgn * t, 0.0, 0.0], L_new, wtol=0.025))

        modes = [
            ('DCH', [c_tl, c_br] + dc + [c_tr, c_bl]),
            ('REVR', [c_bl, c_tr, c_tl, c_br] + dc),
        ]
        if a1:
            modes.append(('ACH1', [c_tl, c_br] + dc + a1 + [c_tr, c_bl]))
        if a_full:
            modes.append(('ACHF', [c_tl, c_br] + dc + a_full + [c_tr, c_bl]))
        if 1 <= dk <= 12:
            for td in (-1, 1):
                c_tl_t = _filter_in_box(qd + [float(td), float(dk), 0.0], L_new, wtol=0.025)
                c_br_t = _filter_in_box(qd + [float(dk), float(td), 0.0], L_new, wtol=0.025)
                modes.append((f'TACH{td:+d}', [c_tl_t, c_br_t, c_tl, c_br] + dc + [c_tr, c_bl]))
        if per_pair is not None and 1 <= adk <= 10:
            (px_l, py_l), (px_b, py_b) = per_pair
            jx_p = round(-dk * px_l / max(1, abs(py_l)))
            jy_p = round(-dk * py_b / max(1, abs(px_b)))
            if jx_p != 0 or jy_p != 0:
                c_bl_p = _filter_in_box(qd + [float(jx_p), float(jy_p), 0.0], L_new, wtol=0.025)
                modes.append(('PER', [c_tl, c_br] + dc + [c_tr, c_bl_p, c_bl]))
        if dk < 0 and adk <= 10:
            for fi, (fx, fy) in enumerate(((0.45, 0.45), (0.60, 0.60))):
                xc, yc = fx * L_new, fy * L_new
                q_bl = _filter_in_box(qd[(qd[:, 0] <= xc + 0.45) & (qd[:, 1] <= yc + 0.45)], L_new, wtol=0.025)
                q_tl = _filter_in_box(qd[(qd[:, 0] <= xc + 0.45) & (qd[:, 1] >= yc + adk - 0.45)] + [0.0, -adk, 0.0], L_new, wtol=0.025)
                q_br = _filter_in_box(qd[(qd[:, 0] >= xc + adk - 0.45) & (qd[:, 1] <= yc + 0.45)] + [-adk, 0.0, 0.0], L_new, wtol=0.025)
                q_tr = _filter_in_box(qd[(qd[:, 0] >= xc + adk - 0.45) & (qd[:, 1] >= yc + adk - 0.45)] + [-adk, -adk, 0.0], L_new, wtol=0.025)
                modes.append((f'EXC{fi}', [q_tl, q_br, q_tr, q_bl]))

        for mname, seq in modes:
            for tol in (0.020, 0.032):
                q = _merge_seq(seq, tol)
                for drop in (0, 1):
                    if drop == 1:
                        if len(q) < 101:
                            continue
                        qc = _drop_worst_overlapping(q, 1)
                    else:
                        qc = q
                    n = len(qc)
                    if not (100 <= n <= 1000):
                        continue
                    L_inc = Ls_map[n]
                    dL = L_inc - L_new
                    if dL < dL_floor:
                        continue
                    # Only target laggers or strict wins!
                    L_ref = ref_map.get(n, L_inc)
                    if dL <= 0.0 and (L_inc - L_ref) < 0.0004:
                        continue
                    ov = float(sat_max_overlap(qc))
                    if ov > max_ov:
                        continue
                    key_h = (n, nd, dk, mname, drop, round(ov, 4))
                    if key_h in seen:
                        continue
                    seen.add(key_h)
                    tag = f'g46_{nd}_{dk:+d}_{mname}_d{drop}_t{int(tol*1000)}'
                    hits.append((dL, -ov, n, qc, L_new, L_inc, L_ref, ov, tag))

    # 2) Asymmetric (dk_x, dk_y) where |dk_x - dk_y| == 1 (shrinks/grows rectangularly -> square aspect!)
    for dkx in range(-8, 10):
        for dky in (dkx - 1, dkx + 1):
            if dkx == 0 and dky == 0:
                continue
            Lx, Ly = Ld + dkx, Ld + dky
            L_new = max(Lx, Ly)
            if L_new < 10.0 or L_new > 33.0:
                continue
            c_bl = _filter_in_box(qd, L_new, wtol=0.025)
            c_tr = _filter_in_box(qd + [dkx, dky, 0.0], L_new, wtol=0.025)
            c_tl = _filter_in_box(qd + [0.0, dky, 0.0], L_new, wtol=0.025)
            c_br = _filter_in_box(qd + [dkx, 0.0, 0.0], L_new, wtol=0.025)
            # Filter inside actual [0, Lx] x [0, Ly] clipped to L_new
            seq = [c_tl, c_br, c_tr, c_bl]
            q = _merge_seq(seq, 0.022)
            for drop in (0, 1):
                qc = _drop_worst_overlapping(q, 1) if (drop == 1 and len(q) >= 101) else q
                n = len(qc)
                if not (100 <= n <= 1000):
                    continue
                L_inc = Ls_map[n]
                _, w_b, h_b = rect_bbox(qc)
                L_box = max(float(w_b), float(h_b))
                L_est = max(L_new, float(L_box))
                dL = L_inc - L_est
                if dL < dL_floor:
                    continue
                ov = float(sat_max_overlap(qc))
                if ov > max_ov:
                    continue
                key_h = (n, nd, dkx, dky, 'ASYM', drop, round(ov, 4))
                if key_h in seen:
                    continue
                seen.add(key_h)
                tag = f'g46a_{nd}_{dkx:+d}_{dky:+d}_d{drop}'
                hits.append((dL, -ov, n, qc, L_est, L_inc, ref_map.get(n, L_inc), ov, tag))

    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--donors', type=int, nargs='*',
                    default=[499, 378, 539, 805, 866, 921, 909, 975, 876, 924, 984, 697, 530, 591, 685, 903, 910, 793, 413, 863, 864, 925])
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--max-ov', type=float, default=0.036)
    ap.add_argument('--dL-floor', type=float, default=-0.0025)
    ap.add_argument('--max-per-target', type=int, default=3)
    ap.add_argument('--rounds', type=int, default=2)
    args = ap.parse_args()

    t0 = time.monotonic()
    mgr = CertifiedBookManager()
    stones_dir = GEN35 / 'stones'
    stones_dir.mkdir(parents=True, exist_ok=True)
    donors = list(args.donors)
    total_wins = []

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for rd in range(args.rounds):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            mgr.reload()
            print(f'\n=== GEN 46A FRESH-DONOR DOMINO SNIPER rd={rd} | donors={len(donors)} | book={mgr.path.name} ===', flush=True)
            tasks = [(nd, mgr.gs[nd], float(mgr.Ls[nd]), dict(mgr.Ls), dict(mgr.ref), args.max_ov, args.dL_floor)
                     for nd in donors if nd in mgr.gs]
            all_hits = []
            for hs in pool.map(_generate_hits_for_donor, tasks):
                all_hits.extend(hs)
            all_hits.sort(key=lambda x: (x[0], x[1]), reverse=True)

            # Group top candidates per target n
            by_n: Dict[int, list] = {}
            for h in all_hits:
                n = h[2]
                lst = by_n.setdefault(n, [])
                if len(lst) < args.max_per_target:
                    lst.append(h)

            jobs = []
            for n, lst in sorted(by_n.items(), key=lambda kv: kv[1][0][0], reverse=True):
                for h in lst:
                    dL, _, n_, qc, L_est, L_inc, L_ref, ov, tag = h
                    jobs.append((n_, qc, L_inc, L_ref, tag, ov))
            print(f'Found {len(all_hits)} raw hits -> {len(jobs)} jobs across {len(by_n)} targets', flush=True)
            for j in jobs[:25]:
                print(f'  cand n={j[0]:4d} {j[4]:28s} inc={j[2]:.6f} ref={j[3]:.6f} ov={j[5]:.5f}', flush=True)

            if not jobs:
                break

            # Polish in parallel!
            p_tasks = [(n_, qc, L_inc, L_ref, tag, 26.0) for (n_, qc, L_inc, L_ref, tag, _) in jobs]
            results = list(pool.map(_sqp_and_exact_polish_worker, p_tasks))
            mgr.reload()
            win_cands = []
            stones_saved = 0
            best_by_n = {}
            for res in results:
                if res is None:
                    continue
                rn, rL, rq, rtg = res
                if rq is None:
                    continue
                if rn not in best_by_n or rL < best_by_n[rn][0]:
                    best_by_n[rn] = (rL, rq, rtg)

            for rn, (rL, rq, rtg) in sorted(best_by_n.items()):
                L_cur = float(mgr.Ls[rn])
                dL_fin = L_cur - rL
                if dL_fin > 1e-7:
                    print(f'  [WIN-CAND] n={rn:4d} ({rtg}) L: {L_cur:.6f} -> {rL:.6f} (dL={dL_fin:+.6f})', flush=True)
                    win_cands.append((rn, rq, rtg))
                elif rL < L_cur + 0.005:
                    sf = stones_dir / f'stone-n{rn}-xdk_{rtg}_{int(round(1e6*(rL-L_cur))):+d}u.npz'
                    if not sf.exists():
                        np.savez_compressed(sf, Q=rq, L=rL, deficit=rL - L_cur, d4=0.15, tag=rtg)
                        stones_saved += 1
            print(f'Round {rd} polish done: win_cands={len(win_cands)} +stones={stones_saved}', flush=True)

            if not win_cands:
                break
            rep = mgr.try_certify_and_publish(win_cands, gen_tag=f'gen46a_r{rd}', cascade_lshell=True, polish_cascade=True)
            if rep and rep.get('wins'):
                total_wins.append(rep)
                # Next round uses brand-new winners as donors for chain reaction!
                donors = sorted(set(rep['wins']))
            else:
                break

    (HERE / 'gen46a_summary.json').write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        wins=total_wins,
    ), indent=2), encoding='utf8')
    print(f'\nGEN 46A DONE in {time.monotonic()-t0:.1f}s | best={mgr.path.name} | pub_rounds={len(total_wins)}', flush=True)


if __name__ == '__main__':
    main()
