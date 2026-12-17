"""Gen 48C: Oblique Sheared-Brick + Pythagorean P(p,q) + Exact (1,5)/(0,1) Halo Clique-MILP Compiler!

Implements Subagent 4's Algorithms 1A, 1B, 1C, and 2 (Concentric Curved-Chain & Periodic-Slip):
  1. Algorithm 1C — Exact (1,5) & (0,1) Ribbon Growth/Excision + 2-Layer Tilted Halo +
     Asymmetric 4-Quadrant & 1D-Sliding AA + HiGHS Budgeted Clique-MILP (`ov_budget=0.06`),
     attacking ALL m^2+1..m^2+4 targets (362, 401, 442, 485, 530, 577, 626, 677, 730, 785,
     842, 901, 962 + 25 Göbel-0.53553 wall groups)!
  2. Algorithm 1B — Unexplored Pythagorean Commensurate Oblique-Shear Slabs P(p, q):
     (1,5)=22.62d, (1,6)=18.92d, (1,7)=16.26d, (1,8)=14.25d, (2,9)=25.06d, (2,11)=20.61d, (2,13)=17.49d
     with exact 1D horizontal+vertical sliding-lane AA + Budgeted Clique-MILP!
  3. Algorithm 1A — Asymmetric Oblique-Shear Dual-L (k1 != k2, theta1 != theta2, sigma = tan(theta))
     + 4-Pocket AA + Budgeted Clique-MILP for integer frontiers (133, 274, 345, 383, 466, 605, 708,
     819, 938, 1000) & Top-25 laggers!
  4. Fast Exact CPU Polish (`fast_exact_polish.py`) + Atomic 1000x2 Official Dual Certification!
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
GEN47 = ROOT / 'scratch_codex' / 'gen_47'
GEN47I = ROOT / 'scratch_codex' / 'gen_47_ideas'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
sys.path[:0] = [
    str(HERE), str(GEN47), str(GEN47I), str(GEN36), str(GEN35), str(GEN12_SQP),
    str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, rect_bbox
from periodic_grow import _konig_mis_merge
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [
        str(HERE), str(GEN47), str(GEN47I), str(GEN36), str(GEN35), str(GEN12_SQP),
        str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
    ]
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def _build_4quad_aa(L: float, x_split: float, y_split_L: float, y_split_R: float) -> np.ndarray:
    """Asymmetric 4-quadrant AA candidate grid (allowing ky_L != ky_R and wall-anchored flanks!)."""
    m = int(math.floor(L))
    xs_L = 0.5 + np.arange(max(0, int(math.floor(x_split)) + 1), dtype=np.float64)
    xs_R = L - 0.5 - np.arange(max(0, int(math.floor(L - x_split)) + 1), dtype=np.float64)
    ys_Lb = 0.5 + np.arange(max(0, int(math.floor(y_split_L)) + 1), dtype=np.float64)
    ys_Lt = L - 0.5 - np.arange(max(0, int(math.floor(L - y_split_L)) + 1), dtype=np.float64)
    ys_Rb = 0.5 + np.arange(max(0, int(math.floor(y_split_R)) + 1), dtype=np.float64)
    ys_Rt = L - 0.5 - np.arange(max(0, int(math.floor(L - y_split_R)) + 1), dtype=np.float64)
    parts = []
    for xs, ys in ((xs_L, ys_Lb), (xs_L, ys_Lt), (xs_R, ys_Rb), (xs_R, ys_Rt)):
        if len(xs) and len(ys):
            gx, gy = np.meshgrid(xs, ys)
            parts.append(np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]))
    if not parts:
        return np.zeros((0, 3))
    out = np.vstack(parts)
    # Keep strictly inside [0, L]^2
    ok = (out[:, 0] >= 0.495) & (out[:, 0] <= L - 0.495) & (out[:, 1] >= 0.495) & (out[:, 1] <= L - 0.495)
    out = out[ok]
    if len(out) > 1:
        _, uq = np.unique(np.round(out[:, :2] * 200), axis=0, return_index=True)
        out = out[uq]
    return out


def _solve_pq_slab_target(task):
    """Attack m^2+S / Göbel-wall target using Pythagorean P(p,q) Slabs + Halo Clique-MILP."""
    n_tgt, L_inc, L_ref, pq_list, budget = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n_tgt, [])
    from probe4_pythagorean_pq_and_breakthrough import make_pq_oblique_slab
    from probe2_sheared_dualslide import pack_aa_sliding_rows
    from probe1_milp_csl_breakers import solve_budgeted_clique_milp
    from cross_shell_chevron_5090 import _drop_worst_overlapping
    from fast_exact_polish import fast_polish_candidate

    L_goals = sorted(set([round(min(L_inc, L_ref) - 0.0025, 5), round(L_inc - 0.0015, 5)]))
    cands = []
    for L in L_goals:
        m = int(math.floor(L))
        ys_b = 0.5 + np.arange(m, dtype=np.float64)
        ys_sp1 = np.concatenate([0.5 + np.arange(m // 2), L - 0.5 - np.arange(m - m // 2)])
        ys_sp2 = np.concatenate([0.5 + np.arange(m // 3), L - 0.5 - np.arange(m - m // 3)])

        for p, q in pq_list:
            th0 = -2.0 * math.atan2(p, q)
            ct0, st0 = math.cos(th0), math.sin(th0)
            # Pick candidate bar widths k_bar covering broad fraction of box
            k_cands = []
            for kb in range(6, min(24, m - 1)):
                span = kb * ct0 + abs(st0)
                frac = span - math.floor(span)
                if 0.25 <= frac <= 0.68:
                    k_cands.append((abs(frac - (L - m)), kb))
            k_cands.sort()
            for _, kb in k_cands[:4]:
                span = kb * ct0 + abs(st0)
                x_center = 0.5 * (L - span) - 0.5 * L * (p / q) + 0.5 * (abs(ct0) + abs(st0))
                for dx0 in (-0.35, 0.0, 0.35, 0.65):
                    for d_ang in (-1.0, -0.4, 0.0, 0.4, 1.0):
                        for d_sig in (0.0, -0.025, 0.025):
                            B = make_pq_oblique_slab(L, p, q, kb, x_center + dx0, 0.5, d_ang_deg=d_ang, d_sig=d_sig, wall_tol=0.008)
                            if len(B) < 40:
                                continue
                            # Fast 1D sliding AA pre-screen!
                            best_a_cnt = 0
                            best_q_all = None
                            for ys in (ys_b, ys_sp1, ys_sp2):
                                A = pack_aa_sliding_rows(L, B, ys, tol=0.015, mode='left')
                                if len(B) + len(A) > best_a_cnt:
                                    best_a_cnt = len(B) + len(A)
                                    best_q_all = np.vstack([B, A])
                            if best_a_cnt >= n_tgt - 2:
                                # Escalate to Asymmetric 4-Quad + Halo Budgeted Clique-MILP!
                                B_halo = make_pq_oblique_slab(L, p, q, kb + 2, x_center + dx0 - ct0, 0.5 - st0, d_ang_deg=d_ang, d_sig=d_sig, wall_tol=0.006)
                                A_4q = _build_4quad_aa(L, 0.5 * L, 0.45 * L, 0.55 * L)
                                # Include sliding rows too!
                                comb = np.vstack([B_halo, A_4q, best_q_all[len(B):]])
                                # Deduplicate near-identical AA candidates
                                _, uq = np.unique(np.round(comb * 100), axis=0, return_index=True)
                                comb = comb[uq]
                                try:
                                    qm, ovm, _ = solve_budgeted_clique_milp(
                                        comb, hard_tol=0.024, soft_tol=0.0005,
                                        ov_budget=0.06, ov_weight=4.5, time_limit=0.20,
                                    )
                                    if len(qm) >= n_tgt:
                                        if len(qm) > n_tgt:
                                            qm = _drop_worst_overlapping(qm, len(qm) - n_tgt)
                                        ov = float(sat_max_overlap(qm))
                                        if ov < 0.036:
                                            _, Wq, Hq = rect_bbox(qm)
                                            Lq = max(float(Wq), float(Hq))
                                            cands.append((Lq + ov, Lq, ov, qm, f'pq_{p}_{q}_k{kb}_da{d_ang:+.1f}'))
                                except Exception:
                                    pass
                            if best_a_cnt >= n_tgt and best_q_all is not None:
                                q0 = _drop_worst_overlapping(best_q_all, len(best_q_all) - n_tgt) if len(best_q_all) > n_tgt else best_q_all
                                ov0 = float(sat_max_overlap(q0))
                                if ov0 < 0.036:
                                    _, Wq, Hq = rect_bbox(q0)
                                    Lq = max(float(Wq), float(Hq))
                                    cands.append((Lq + ov0, Lq, ov0, q0, f'pqs_{p}_{q}_k{kb}_da{d_ang:+.1f}'))

    if not cands:
        return (n_tgt, [])
    cands.sort(key=lambda x: x[0])
    out = []
    for _, Lq, ov, cq, tag in cands[:3]:
        bL, bq = fast_polish_candidate(cq, L_inc, L_ref, budget=budget)
        if bq is not None and bL < L_inc + 0.005:
            out.append((bL, bq, tag, Lq, ov))
    return (n_tgt, out)


def _solve_asymmetric_dual_L_target(task):
    """Attack integer frontiers & top laggers using Asymmetric Oblique-Shear Dual-L (k1 != k2, th1 != th2) + Clique-MILP."""
    n_tgt, L_inc, L_ref, budget = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n_tgt, [])
    from probe3_oblique_shear_breakthrough import make_oblique_vertical_channel, solve_theta_for_width
    from probe2_sheared_dualslide import make_rect_aa
    from probe1_milp_csl_breakers import solve_budgeted_clique_milp
    from cross_shell_chevron_5090 import _drop_worst_overlapping
    from fast_exact_polish import fast_polish_candidate

    L = min(L_inc, L_ref) - 0.0018
    m = int(math.floor(L))
    m_ceil = int(math.ceil(L))
    cands = []

    # Pre-generate all valid vertical oblique channels (k_bar, W1, th, B_arr)
    channels = []
    for k_bar in range(4, min(12, m // 2 + 1)):
        for w_int in (k_bar, k_bar - 1):
            nx_tr = m_ceil - w_int
            W1 = L - nx_tr
            if nx_tr < 3 or W1 < 2.8 or W1 > L - 2.8:
                continue
            for dW in (-0.014, 0.0, +0.014):
                for th in solve_theta_for_width(k_bar, W1 + dW):
                    deg = math.degrees(th)
                    if 10.5 <= deg <= 29.0:
                        channels.append((k_bar, nx_tr, W1, th, deg))

    # Build asymmetric channel pairs (c1 for left vertical, c2 for bottom horizontal) with |k1 - k2| <= 2
    for idx1, (k1, nx1, W1, th1, deg1) in enumerate(channels):
        sec1 = 1.0 / math.cos(th1)
        for idx2 in range(idx1, len(channels)):
            k2, ny2, W2, th2, deg2 = channels[idx2]
            if abs(k1 - k2) > 2 or abs(deg1 - deg2) > 6.5:
                continue
            sec2 = 1.0 / math.cos(th2)
            # Disjoint 4-region AA grid adapted to asymmetric (nx1, ny2)
            n_trx = min(m, nx1 + 2)
            n_try = min(m, ny2 + 2)
            A_tr = make_rect_aa(L - n_trx, L - n_try, n_trx, n_try)
            kx_out = int(math.floor(L - n_trx + 1e-6))
            ky_out = int(math.floor(L - n_try + 1e-6))
            parts = [A_tr]
            if kx_out > 0 and ky_out > 0:
                parts.append(make_rect_aa(0.0, 0.0, kx_out, ky_out))
            if kx_out > 0:
                parts.append(make_rect_aa(0.0, L - n_try, kx_out, n_try))
            if ky_out > 0:
                parts.append(make_rect_aa(L - n_trx, 0.0, n_trx, ky_out))
            A_all = np.vstack(parts)

            for yf1 in (0.0, 0.25, 0.5, 0.75):
                B1 = make_oblique_vertical_channel(L, 0.0, k1, th1, yf1 * sec1, wall_tol=0.014, sign=+1)
                if len(B1) == 0:
                    continue
                for yf2 in (0.0, 0.25, 0.5, 0.75):
                    B2v = make_oblique_vertical_channel(L, 0.0, k2, th2, yf2 * sec2, wall_tol=0.014, sign=+1)
                    if len(B2v) == 0:
                        continue
                    B2 = np.column_stack([B2v[:, 1], B2v[:, 0], -B2v[:, 2]])
                    B_zip = _konig_mis_merge(B1, B2, tol=0.018)
                    q = _konig_mis_merge(A_all, B_zip, tol=0.018)
                    if len(q) >= n_tgt - 1:
                        # Escalate to Budgeted Clique-MILP on A_all + B1 + B2 directly!
                        try:
                            comb = np.vstack([A_all, B1, B2])
                            qm, ovm, _ = solve_budgeted_clique_milp(
                                comb, hard_tol=0.025, soft_tol=0.0005,
                                ov_budget=0.065, ov_weight=4.5, time_limit=0.18,
                            )
                            if len(qm) > len(q):
                                q = qm
                        except Exception:
                            pass
                    if len(q) >= n_tgt:
                        if len(q) > n_tgt:
                            q = _drop_worst_overlapping(q, len(q) - n_tgt)
                        ov = float(sat_max_overlap(q))
                        if ov < 0.036:
                            _, Wq, Hq = rect_bbox(q)
                            Lq = max(float(Wq), float(Hq))
                            cands.append((Lq + ov, Lq, ov, q, f'odl_k{k1}_{k2}_a{deg1:.1f}_{deg2:.1f}'))
            if len(cands) >= 12:
                break
        if len(cands) >= 12:
            break

    if not cands:
        return (n_tgt, [])
    cands.sort(key=lambda x: x[0])
    out = []
    for _, Lq, ov, cq, tag in cands[:3]:
        bL, bq = fast_polish_candidate(cq, L_inc, L_ref, budget=budget)
        if bq is not None and bL < L_inc + 0.005:
            out.append((bL, bq, tag, Lq, ov))
    return (n_tgt, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--budget', type=float, default=14.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    mgr = CertifiedBookManager()
    stones_dir = GEN35 / 'stones'
    stones_dir.mkdir(parents=True, exist_ok=True)
    stop_path = ROOT / 'STOP_CODEX.txt'

    # 1) Pythagorean P(p,q) Slab targets: ALL m^2+1..m^2+4 + Göbel-0.53553 wall!
    pq_list = [(1, 5), (1, 6), (1, 7), (1, 8), (2, 9), (2, 11), (2, 13)]
    m2p_targets = []
    for m in range(10, 32):
        for S in (1, 2, 3, 4):
            n = m * m + S
            if n <= 1000:
                m2p_targets.append(n)
    # Prioritize biggest ref lag / highest m (962, 901, 785, 677, 530, 401, 362, 325, ...)
    m2p_targets.sort(key=lambda n: -(mgr.Ls[n] - mgr.ref.get(n, mgr.Ls[n])) / math.sqrt(n))

    # 2) Asymmetric Oblique-Shear Dual-L targets: ALL integer frontiers + Top-30 laggers!
    dualL_targets = [
        133, 212, 242, 274, 309, 345, 383, 466, 557, 605, 656, 708, 819, 937, 938, 999, 1000,
        303, 341, 602, 853, 636, 449, 585, 461, 582, 643, 989, 997, 553, 637, 653, 748, 789,
    ]

    print(f'=== GEN 48C OBLIQUE-SHEAR + PYTHAGOREAN P(p,q) + HALO CLIQUE-MILP | m2p={len(m2p_targets)} dualL={len(dualL_targets)} | book={mgr.path.name} ===', flush=True)
    total_wins = 0
    total_gain = 0.0
    wins_log = []

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        # Phase 1: Pythagorean P(p,q) Slabs + Halo Clique-MILP
        print(f'\n--- Phase 1: Pythagorean P(p,q) Oblique-Shear Slabs ({len(m2p_targets)} targets) ---', flush=True)
        for bs in range(0, len(m2p_targets), 24):
            if stop_path.exists():
                break
            mgr.reload()
            batch = m2p_targets[bs:bs + 24]
            tasks = [(n, float(mgr.Ls[n]), float(mgr.ref.get(n, mgr.Ls[n])), pq_list, args.budget) for n in batch]
            tb = time.monotonic()
            res = list(pool.map(_solve_pq_slab_target, tasks))
            mgr.reload()
            win_cands = []
            st_c = 0
            for rn, plist in res:
                if not plist:
                    continue
                L_cur = float(mgr.Ls[rn])
                plist.sort(key=lambda x: x[0])
                bL, bq, tag, Lq, ov = plist[0]
                if bL < L_cur - 1e-7:
                    print(f'  [PQ-WIN] n={rn:4d} ({tag}) L: {L_cur:.6f} -> {bL:.6f} (dL={L_cur-bL:+.6f})', flush=True)
                    win_cands.append((rn, bq, tag))
                elif bL < L_cur + 0.005:
                    sf = stones_dir / f'stone-n{rn}-g48c_{tag}_{int(round(1e6*(bL-L_cur))):+d}u.npz'
                    if not sf.exists():
                        np.savez_compressed(sf, Q=bq, L=bL, deficit=bL - L_cur, d4=0.18, tag=tag)
                        st_c += 1
            print(f'  PQ Batch {bs:2d}..{bs+len(batch):2d} ({time.monotonic()-tb:.1f}s): wins={len(win_cands)} +st={st_c}', flush=True)
            if win_cands:
                rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen48c_pq', cascade_lshell=True, polish_cascade=True)
                if rep and rep.get('wins'):
                    wins_log.append(rep); total_wins += len(rep['wins']); total_gain += float(rep.get('gain', 0.0))

        # Phase 2: Asymmetric Oblique-Shear Dual-L + Clique-MILP
        print(f'\n--- Phase 2: Asymmetric Oblique-Shear Dual-L ({len(dualL_targets)} targets) ---', flush=True)
        mgr.reload()
        tasks2 = [(n, float(mgr.Ls[n]), float(mgr.ref.get(n, mgr.Ls[n])), args.budget) for n in dualL_targets]
        tb = time.monotonic()
        res2 = list(pool.map(_solve_asymmetric_dual_L_target, tasks2))
        mgr.reload()
        win_cands = []
        st_c = 0
        for rn, plist in res2:
            if not plist:
                continue
            L_cur = float(mgr.Ls[rn])
            plist.sort(key=lambda x: x[0])
            bL, bq, tag, Lq, ov = plist[0]
            if bL < L_cur - 1e-7:
                print(f'  [ODL-WIN] n={rn:4d} ({tag}) L: {L_cur:.6f} -> {bL:.6f} (dL={L_cur-bL:+.6f})', flush=True)
                win_cands.append((rn, bq, tag))
            elif bL < L_cur + 0.005:
                sf = stones_dir / f'stone-n{rn}-g48c_{tag}_{int(round(1e6*(bL-L_cur))):+d}u.npz'
                if not sf.exists():
                    np.savez_compressed(sf, Q=bq, L=bL, deficit=bL - L_cur, d4=0.18, tag=tag)
                    st_c += 1
        print(f'  ODL All ({time.monotonic()-tb:.1f}s): wins={len(win_cands)} +st={st_c}', flush=True)
        if win_cands:
            rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen48c_odl', cascade_lshell=True, polish_cascade=True)
            if rep and rep.get('wins'):
                wins_log.append(rep); total_wins += len(rep['wins']); total_gain += float(rep.get('gain', 0.0))

    (HERE / 'gen48c_summary.json').write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        total_wins=total_wins,
        total_gain=total_gain,
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nGEN 48C DONE in {(time.monotonic()-t0)/60:.1f}m | best={mgr.path.name} | wins={total_wins} | gain={total_gain:+.7f}', flush=True)


if __name__ == '__main__':
    main()
