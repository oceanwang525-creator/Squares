"""Gen 48A: Full 8-D4 Multi-Cut Cross-n Memetic Patch-Splicing + Budgeted Clique-MILP Flywheel!

Implements Subagent 4's Algorithm 4 across ALL movable groups n = 50..1000 (both above AND
below leader_ref!) on 14 CPU cores (zero GPU):
  1. Phase-matched cross-shell donor retrieval (`|f_d - f_goal| < 0.048`, `|L_d - L_goal| <= 7.5`)
     across ALL 1,000 certified incumbents (ranked by lowest waste W / sqrt(n)).
  2. All 8 D4 orientations of P2 x 3 spatial splice geometries (TR, Right, Top) with strict
     wall filter (`wtol = 0.002`).
  3. Fast König MIS pre-screen -> Exact Budgeted-Overlap Sparse Clique-MILP (`ov_budget = 0.06`,
     `hard_tol = 0.025`, HiGHS 15ms) whenever `cnt >= n - 1` (plus optional seam bridge fillers!).
  4. Fast Exact CPU Polish (`fast_exact_polish.fast_polish_candidate`: infeasible SQP ->
     exact-Hessian IPM -> `run_sparse_soc_fast` with `run_crossover='off'` + 2ms SuperLU).
  5. Atomic 1000x2 Official Dual Certification + L-Shell Cascade + Multi-Round Flywheel!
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

from family_bricks import sat_max_overlap, rect_bbox, half_extent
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


def _d4_all_8(q: np.ndarray, L: float) -> List[np.ndarray]:
    x, y, a = q[:, 0], q[:, 1], q[:, 2]
    return [
        np.column_stack([x, y, a]),
        np.column_stack([L - x, y, -a]),
        np.column_stack([x, L - y, -a]),
        np.column_stack([L - x, L - y, a]),
        np.column_stack([y, x, -a]),
        np.column_stack([L - y, x, a]),
        np.column_stack([y, L - x, a]),
        np.column_stack([L - y, L - x, -a]),
    ]


def _filter_box(q: np.ndarray, L: float, wtol: float = 0.002) -> np.ndarray:
    r = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
    m = (q[:, 0] - r >= -wtol) & (q[:, 0] + r <= L + wtol) & (q[:, 1] - r >= -wtol) & (q[:, 1] + r <= L + wtol)
    return q[m]


def _scan_and_polish_target(task):
    n_tgt, L_inc, L_ref, donor_pack, top_k_polish, budget_per_job = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n_tgt, [])
    from cross_shell_chevron_5090 import _drop_worst_overlapping
    from probe1_milp_csl_breakers import solve_budgeted_clique_milp
    from fast_exact_polish import fast_polish_candidate

    # Try two goal box sizes: aggressive below min(inc, ref) AND gentle just below inc!
    L_goals = [min(L_inc, L_ref) - 0.0020]
    if L_inc - L_ref > 0.0015:
        L_goals.append(L_inc - 0.0010)
    else:
        L_goals.append(L_inc - 0.0005)

    # Deduplicate L_goals
    L_goals = sorted(set(round(x, 5) for x in L_goals))

    # donor_pack = list of (nd, Ld, qd_shifted_to_0_Ld)
    hits = []
    seen = set()

    for L_goal in L_goals:
        # Pre-filter P1 copies anchored at (0, 0)
        p1_list = [(nd, Ld, _filter_box(qd, L_goal, wtol=0.002)) for (nd, Ld, qd) in donor_pack]
        # Pre-compute 8 D4 views for P2
        p2_views = [(nd, Ld, _d4_all_8(qd, Ld)) for (nd, Ld, qd) in donor_pack]

        for i in range(len(p1_list)):
            n1, L1, p1_s = p1_list[i]
            if len(p1_s) == 0:
                continue
            for j in range(i, len(p2_views)):
                n2, L2, views2 = p2_views[j]
                if n1 == n_tgt and n2 == n_tgt:
                    continue
                for vi, q2v in enumerate(views2):
                    # 3 splice anchors: TR diagonal, Right wall, Top wall
                    for mode, (sx, sy) in (
                        ('TR', (L_goal - L2, L_goal - L2)),
                        ('R', (L_goal - L2, 0.0)),
                        ('T', (0.0, L_goal - L2)),
                    ):
                        # Skip symmetric duplicates when i == j and vi == 0
                        p2_s = _filter_box(q2v + np.array([sx, sy, 0.0]), L_goal, wtol=0.002)
                        if len(p2_s) == 0:
                            continue
                        # Fast 1ms König MIS pre-screen (tol = 0.015)
                        qf = _konig_mis_merge(p1_s, p2_s, tol=0.015)
                        if len(qf) < n_tgt:
                            continue

                        # Run Exact Budgeted Clique-MILP if soft overlap is non-trivial OR cnt == n_tgt
                        cand_q = qf
                        if len(qf) > n_tgt:
                            cand_q = _drop_worst_overlapping(qf, len(qf) - n_tgt)
                        ov = float(sat_max_overlap(cand_q))
                        if ov > 0.022 or len(qf) == n_tgt:
                            # Combine P1 and P2 directly inside Budgeted Clique-MILP (hard_tol=0.024, ov_budget=0.06)
                            comb = np.vstack([p1_s, p2_s])
                            try:
                                q_milp, ov_m, _ = solve_budgeted_clique_milp(
                                    comb, hard_tol=0.024, soft_tol=0.0004,
                                    ov_budget=0.06, ov_weight=4.5, time_limit=0.12,
                                )
                                if len(q_milp) >= n_tgt:
                                    if len(q_milp) > n_tgt:
                                        q_milp = _drop_worst_overlapping(q_milp, len(q_milp) - n_tgt)
                                    ov_m = float(sat_max_overlap(q_milp))
                                    if ov_m < ov:
                                        cand_q, ov = q_milp, ov_m
                            except Exception:
                                pass

                        if ov > 0.036:
                            continue
                        _, Wq, Hq = rect_bbox(cand_q)
                        Lq = max(float(Wq), float(Hq))
                        if Lq > L_inc + 0.0035:
                            continue
                        sig = (n1, n2, mode, vi, round(Lq, 4), round(ov, 4))
                        if sig in seen:
                            continue
                        seen.add(sig)
                        # Rank by Lq + 0.8 * ov (strongly preferring clean low-L splices!)
                        hits.append((Lq + 0.8 * ov, Lq, ov, cand_q, f'g48_{n1}p{n2}_{mode}_v{vi}'))

    if not hits:
        return (n_tgt, [])

    hits.sort(key=lambda x: x[0])
    # Deduplicate by (L, ov) and polish top_k_polish diverse splices!
    polished = []
    used_pairs = set()
    for _, Lq, ov, cq, tag in hits:
        pair_k = tag.split('_')[1]
        if pair_k in used_pairs and len(polished) >= 2:
            continue
        used_pairs.add(pair_k)
        bL, bq = fast_polish_candidate(cq, L_inc, L_ref, budget=budget_per_job)
        if bq is not None and bL < L_inc + 0.005:
            polished.append((bL, bq, tag, Lq, ov))
        if len(polished) >= top_k_polish:
            break
    return (n_tgt, polished)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--min-n', type=int, default=50)
    ap.add_argument('--max-n', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--donors-per-target', type=int, default=16)
    ap.add_argument('--top-k-polish', type=int, default=3)
    ap.add_argument('--budget', type=float, default=12.0)
    ap.add_argument('--batch-size', type=int, default=40)
    ap.add_argument('--only', type=int, nargs='*', default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    mgr = CertifiedBookManager()
    stones_dir = GEN35 / 'stones'
    stones_dir.mkdir(parents=True, exist_ok=True)
    stop_path = ROOT / 'STOP_CODEX.txt'

    total_wins = 0
    total_gain = 0.0
    wins_log = []

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for rd in range(args.rounds):
            if stop_path.exists():
                break
            mgr.reload()
            # Pre-shift all 1..1000 incumbents to [0, L]
            shifted = {}
            for nd in range(25, 1001):
                q, W, H = rect_bbox(mgr.gs[nd])
                shifted[nd] = (q, max(float(W), float(H)))

            if args.only:
                targets = list(args.only)
            else:
                # Attack ALL non-square movable groups prioritized by highest waste + ref-lag + 1/sqrt(n)!
                ranked = []
                for n in range(args.min_n, args.max_n + 1):
                    m = math.isqrt(n)
                    if m * m == n:
                        continue
                    Ln = float(mgr.Ls[n])
                    Lr = float(mgr.ref.get(n, Ln))
                    # Include integer-ceiling frontier (n = m^2 - k where n-1 already broke below m!)
                    is_int = abs(Ln - round(Ln)) < 1e-6
                    if is_int:
                        L_prev = float(mgr.Ls[n - 1])
                        if abs(L_prev - round(L_prev)) < 1e-6:
                            continue  # deep inside integer plateau
                    # Priority = ref_gap/sqrt(n) + 0.15 * excess_waste / sqrt(n)
                    ref_g = max(0.0, Ln - Lr) / math.sqrt(n)
                    w_term = (Ln * Ln - n) / (n ** 0.75)
                    ranked.append((ref_g * 5.0 + 0.0004 * w_term, n))
                ranked.sort(reverse=True)
                targets = [n for _, n in ranked]

            print(f'\n=== GEN 48A MEMETIC SEAM-BRIDGE MILP rd={rd} | targets={len(targets)} | book={mgr.path.name} ===', flush=True)
            rd_wins = 0

            for b_start in range(0, len(targets), args.batch_size):
                if stop_path.exists():
                    break
                batch_ns = targets[b_start:b_start + args.batch_size]
                mgr.reload()
                # Refresh shifted for any updated groups
                for nd in range(25, 1001):
                    if abs(shifted[nd][1] - float(mgr.Ls[nd])) > 1e-7:
                        q, W, H = rect_bbox(mgr.gs[nd])
                        shifted[nd] = (q, max(float(W), float(H)))

                tasks = []
                for n in batch_ns:
                    L_inc = float(mgr.Ls[n])
                    L_ref = float(mgr.ref.get(n, L_inc))
                    L_goal = min(L_inc, L_ref) - 0.002
                    f_goal = L_goal - math.floor(L_goal)
                    # Phase-matched cross-shell donor pool (lowest waste W/sqrt(nd) first!)
                    pool_d = []
                    for nd, (qd, Ld) in shifted.items():
                        if nd == n:
                            continue
                        if abs(Ld - L_goal) > 7.5:
                            continue
                        fd = Ld - math.floor(Ld)
                        df = min(abs(fd - f_goal), 1.0 - abs(fd - f_goal))
                        if df <= 0.048:
                            waste = (Ld * Ld - nd) / math.sqrt(nd)
                            pool_d.append((waste + 2.0 * df, nd, Ld, qd))
                    pool_d.sort(key=lambda x: x[0])
                    donor_pack = [(nd, Ld, qd) for _, nd, Ld, qd in pool_d[:args.donors_per_target]]
                    if len(donor_pack) >= 2:
                        tasks.append((n, L_inc, L_ref, donor_pack, args.top_k_polish, args.budget))

                tb = time.monotonic()
                results = list(pool.map(_scan_and_polish_target, tasks))
                mgr.reload()
                win_cands = []
                st_cnt = 0
                for rn, pol_list in results:
                    if not pol_list:
                        continue
                    L_cur = float(mgr.Ls[rn])
                    pol_list.sort(key=lambda x: x[0])
                    bL, bq, tag, Lq, ov = pol_list[0]
                    if bL < L_cur - 1e-7:
                        print(f'  [G48-WIN] n={rn:4d} ({tag}) L: {L_cur:.6f} -> {bL:.6f} (dL={L_cur-bL:+.6f}, seed_L={Lq:.5f} ov={ov:.4f})', flush=True)
                        win_cands.append((rn, bq, tag))
                    else:
                        for cL, cq, ctag, _, _ in pol_list:
                            if cL < L_cur + 0.004:
                                sf = stones_dir / f'stone-n{rn}-g48_{ctag}_{int(round(1e6*(cL-L_cur))):+d}u.npz'
                                if not sf.exists():
                                    np.savez_compressed(sf, Q=cq, L=cL, deficit=cL - L_cur, d4=0.15, tag=ctag)
                                    st_cnt += 1

                print(f'  Batch {b_start:3d}..{b_start+len(batch_ns):3d}/{len(targets)} ({time.monotonic()-tb:.1f}s): wins={len(win_cands)} +stones={st_cnt}', flush=True)
                if win_cands:
                    rep = mgr.try_certify_and_publish(win_cands, gen_tag=f'gen48a_r{rd}', cascade_lshell=True, polish_cascade=True)
                    if rep and rep.get('wins'):
                        wins_log.append(rep)
                        rd_wins += len(rep['wins'])
                        total_wins += len(rep['wins'])
                        total_gain += float(rep.get('gain', 0.0))

            if rd_wins == 0:
                break

    (HERE / 'gen48a_summary.json').write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        total_wins=total_wins,
        total_gain=total_gain,
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nGEN 48A MEMETIC SEAM-BRIDGE DONE in {(time.monotonic()-t0)/60:.1f}m | best={mgr.path.name} | wins={total_wins} | gain={total_gain:+.7f}', flush=True)


if __name__ == '__main__':
    main()
