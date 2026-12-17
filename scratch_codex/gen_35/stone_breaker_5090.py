"""Campaign 35D / Gen 36: RTX 5090 4-Engine Stone-Breaker & Chained Win-Cascade Hunter!

Takes ALL fresh stepping stones (from Gen 35B DP-Melt + 133 protected TopoNiche stones +
.elite_archive + live Joint-XY KKT Min-Cut + Non-Convex Seam Window Repacks) and blasts
Top lagging groups with our 4 proven GPU breakthrough engines in sequence on RTX 5090:
  1. sa_epitaxial_crush (256-chain Cooperative 2-Square Epitaxial Warp-SA + Dinic König + 14r Crush)
  2. konig_crush        (CM-Quadrant-Aligned Stratified-Quota König + 24r Aniso-Shear Crush)
  3. memetic_konig_bhpt (2-Gen Memetic König + 32x4 PT Aniso-Shear BH-PT)
  4. elite_bhpt_crush   (32x4 PT BH-PT seeded with stones + DEL1(n+1) + L-shell lift + XY-cut + SeamWin)

AND whenever ANY group scores a certified win (dL > 1e-6), immediately chains follow-on
rounds on `n` (up to 4 rounds!) + triggers neighbors `n-1, n+1` + L-shell cascade + live
BrickCatalog re-harvesting!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
GEN12_JXY = ROOT / 'scratch_codex' / 'gen_12' / 'joint'
GEN12_WIN = ROOT / 'scratch_codex' / 'gen_12' / 'window'
sys.path[:0] = [
    str(HERE), str(GEN12_SQP), str(GEN12_JXY), str(GEN12_WIN),
    str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, rect_bbox, sat_max_overlap, extract_subbricks_from_packing
from self_learner import SelfLearner
from topo_niche import TopoNiche
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [
        str(HERE), str(GEN12_SQP), str(DATA), str(ROOT),
        str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
    ]
    import warnings as _wmod
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wmod.catch_warnings():
        _wmod.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success
    import ipm_slow
    ipm_slow.IPM_OPTS = dict(ipm_slow.IPM_OPTS, threads=1)
    ipm_slow.DS_OPTS = dict(ipm_slow.DS_OPTS, threads=1)


def _deep_polish_worker(task: Tuple[int, np.ndarray, float, float, str, float]) -> Tuple[int, float, Optional[np.ndarray], str]:
    """Full 4-stage exact CPU polish: ALM+IPM + Exact-Hessian IPM + Capped Sparse SOC-IPM."""
    n, q_in, L_inc, L_ref, tag, budget = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from long_ipm import polish_seed, extent
        import long_ipm, ipm_slow
        long_ipm.step = ipm_slow.step
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from infeasible_corner_sqp import solve_infeasible_sqp
        from family_bricks import sat_max_overlap as _smo

        best_q, best_L = None, 1e9
        q = q_in.copy()
        ov0 = float(_smo(q))
        if ov0 > 1e-10 and ov0 < 0.035:
            q_sqp = solve_infeasible_sqp(
                q, max(L_ref, L_inc - 0.0015), steps=32, budget=min(12.0, budget * 0.45),
                max_rad=0.002, initial_radius=0.001, finish=True,
            )
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                qc, Lc = _precision_clearance(q_sqp)
                if float(_smo(qc)) < 0.0 and Lc < best_L:
                    best_q, best_L = qc, float(Lc)

        # Standard production polish_seed (PHR-ALM + HiGHS IPM + Exact-Hessian + Stage-4 SOC!)
        res = polish_seed((tag, q, L_inc, 0.012), stage4=None, stage4_v17=True)
        if res is not None and res[2] is not None:
            qp = res[2]
            qc, Lc = _precision_clearance(qp)
            if float(_smo(qc)) < 0.0 and Lc < best_L:
                best_q, best_L = qc, float(Lc)

        # Also check direct precision clearance + Exact-Hessian IPM
        qc0, Lc0 = _precision_clearance(q)
        if float(_smo(qc0)) < 0.0 and Lc0 < best_L:
            best_q, best_L = qc0, float(Lc0)
        if best_q is not None and best_L < L_inc + 0.0025:
            fp, qp2 = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=28, do_buckling=True)
            if qp2 is not None:
                qc2, Lc2 = _precision_clearance(qp2)
                if float(_smo(qc2)) < 0.0 and Lc2 < best_L:
                    best_q, best_L = qc2, float(Lc2)

        # Deep v17 capped Sparse SOC continuation if promising or winning!
        if best_q is not None and best_L < L_inc + 0.0015:
            q_soc = run_sparse_soc(
                best_q, steps=36, budget=min(16.0, budget * 0.6),
                initial_radius=0.0004, max_rad=0.0012, finish=True,
            )
            if q_soc is not None:
                qs, Ls_v = _precision_clearance(q_soc)
                if float(_smo(qs)) < 0.0 and Ls_v < best_L:
                    best_q, best_L = qs, float(Ls_v)
            if best_L < L_inc - 1e-9:
                q_soc2 = run_sparse_soc(
                    best_q, steps=44, budget=18.0,
                    initial_radius=0.0005, max_rad=0.0016, finish=True,
                )
                if q_soc2 is not None:
                    qs2, Ls2 = _precision_clearance(q_soc2)
                    if float(_smo(qs2)) < 0.0 and Ls2 < best_L:
                        best_q, best_L = qs2, float(Ls2)

        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def collect_heterogeneous_elites(
    n: int,
    L_n: float,
    p_inc: np.ndarray,
    learner: SelfLearner,
    niche: TopoNiche,
    stones_dir: Path,
    gen_xy_win: bool = True,
) -> List[Tuple[float, np.ndarray]]:
    """Gather ALL distinct high-quality stepping stones for group n from:
      1. Gen 35B fresh DP/König stones (scratch_codex/gen_35/stones/)
      2. Protected 133-stone TopoNiche bank + scratch_astra/gen_10/stonesgpu/
      3. .elite_archive/
      4. Live Joint-XY KKT Min-Cut & Non-Convex Seam Window proposals!
    """
    elites = []
    seen = D4BasinSet(thresh=0.030)
    seen.add(p_inc)

    def _add(arr: np.ndarray, gap_est: float):
        if arr is None or arr.shape != (n, 3) or not np.isfinite(arr).all():
            return
        qn = normalize_pose(arr)
        if seen.is_novel(qn):
            seen.add(qn)
            elites.append((float(gap_est), qn))

    # 1. Fresh Gen 35B stones (prioritize tightest first!)
    if stones_dir.is_dir():
        st_files = sorted(stones_dir.glob(f'stone-n{n}-*.npz'))
        for sf in st_files:
            try:
                with np.load(sf, allow_pickle=False) as z:
                    q = z['Q'] if 'Q' in z else z['q']
                    df = float(z['deficit']) if 'deficit' in z else float(max(rect_bbox(q)[1:]) - L_n)
                    _add(q, df)
            except Exception:
                pass

    # 2. Historical gen_10 stonesgpu (e.g. post-636-1B.npz, post-401-0B.npz)
    sg_dir = ROOT / 'scratch_astra' / 'gen_10' / 'stonesgpu'
    if sg_dir.is_dir():
        for sf in sorted(sg_dir.glob(f'post-{n}-*.npz')):
            try:
                with np.load(sf, allow_pickle=False) as z:
                    q = z['Q'] if 'Q' in z else z['q']
                    df = float(max(rect_bbox(q)[1:]) - L_n)
                    _add(q, df)
            except Exception:
                pass

    # 3. Protected TopoNiche bank
    try:
        for q_n, _, meta in niche.sample(n, L_n, limit=6, inc_arr=p_inc):
            _add(q_n, float(max(rect_bbox(q_n)[1:]) - L_n))
    except Exception:
        pass

    # 4. Existing .elite_archive
    for g_e, q_e in learner.load_elites(n):
        _add(q_e, g_e)

    # 5. Live Track 3 (Joint-XY KKT Cut) & Track 4 (Seam Window Repack) on tightest parent!
    if gen_xy_win:
        parent = elites[0][1] if (elites and elites[0][0] < 0.0005) else p_inc
        try:
            import joint_xy_arch_collapse as jxy
            moves = jxy.propose(parent.copy(), L_n - 0.0012, limit=3, phase=n % 17, relax_steps=80)
            for mv in (moves or [])[:2]:
                _add(mv[0], 0.0003)
        except Exception:
            pass
        try:
            import seam_window_repack as swr
            res_w = swr.generate(parent.copy(), L_n, seed=n % 13, delta=0.0012, budget=2.5)
            if res_w is not None:
                _add(res_w[0], 0.0004)
        except Exception:
            pass

    elites.sort(key=lambda x: x[0])
    return elites[:16]


def main():
    from gpu_engine import GPUEngine, normalize_pose, D4BasinSet, basin_dist_d4, topo_sig
    from brick_sniper import extract_extended_bricks
    globals().update(GPUEngine=GPUEngine, normalize_pose=normalize_pose, D4BasinSet=D4BasinSet,
                     basin_dist_d4=basin_dist_d4, topo_sig=topo_sig,
                     extract_extended_bricks=extract_extended_bricks)
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=45, help='Number of top lagging groups to assault')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--only', type=int, nargs='*', default=None)
    ap.add_argument('--rounds', type=int, default=2, help='Base rounds of 4-op cycle per group')
    args = ap.parse_args()

    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    learner = SelfLearner(ROOT, DATA)
    niche = TopoNiche(DATA)
    gpu = GPUEngine(DATA / 'packing_gpu_fire.cu')
    cat = BrickCatalog()
    cat.load()
    stones_dir = HERE / 'stones'
    stones_dir.mkdir(exist_ok=True)
    stop_path = ROOT / 'STOP_CODEX.txt'

    if args.only:
        queue_ns = list(args.only)
    else:
        # Prioritize groups that have fresh Gen 35B stones FIRST, then Top-K laggers!
        fresh_ns = sorted({
            int(f.name.split('-n')[1].split('-')[0])
            for f in stones_dir.glob('stone-n*.npz')
        })
        ranked = []
        for n in range(30, 1001):
            m = math.isqrt(n - 1) + 1
            if n == m * m or n not in mgr.ref:
                continue
            gap = (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n)
            if gap > 1e-5:
                ranked.append((gap, n))
        ranked.sort(reverse=True)
        top_ns = [n for _, n in ranked[args.offset:args.offset + args.top]]
        # Put fresh-stone groups (sorted by gap) at front!
        gap_map = {n: g for g, n in ranked}
        fresh_sorted = sorted([n for n in fresh_ns if n in gap_map], key=lambda x: -gap_map[x])
        queue_ns = list(dict.fromkeys(fresh_sorted + top_ns))

    print(f'Campaign 35D Stone-Breaker attacking {len(queue_ns)} groups (RTX 5090 + {args.workers} CPU workers)', flush=True)
    print(f'Queue front 20: {queue_ns[:20]}', flush=True)

    ops = ['sa_epitaxial_crush', 'konig_crush', 'memetic_konig_bhpt', 'elite_bhpt_crush']
    wins_log = []
    chained_extra = []
    total_wins = 0

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        idx = 0
        visited_chain_budget: Dict[int, int] = {}
        while idx < len(queue_ns):
            if stop_path.exists():
                break
            n = queue_ns[idx]
            idx += 1
            L_n = mgr.Ls[n]
            L_ref = mgr.ref.get(n, L_n - 0.005)
            p0 = normalize_pose(mgr.gs[n])
            elites = collect_heterogeneous_elites(n, L_n, p0, learner, niche, stones_dir, gen_xy_win=True)

            # Gather neighbor elites (List[np.ndarray]) + cross-shell same-f donors for König crossover
            nbr_elites = []
            for m_nbr in range(max(20, n - 4), min(1000, n + 5)):
                if m_nbr == n:
                    continue
                for _, eq in learner.load_elites(m_nbr)[:3]:
                    if len(eq) == m_nbr:
                        nbr_elites.append(eq)
                for sf in sorted(stones_dir.glob(f'stone-n{m_nbr}-*.npz'))[:2]:
                    try:
                        with np.load(sf, allow_pickle=False) as z:
                            q_s = z['Q'] if 'Q' in z else z['q']
                            if len(q_s) == m_nbr:
                                nbr_elites.append(q_s)
                    except Exception:
                        pass
            # Cross-shell same-f donors (m-1 and m+1 shells with closest fractional part L - floor(L))
            cross_donors = []
            f_tgt = L_n - math.floor(L_n)
            k_sh = int(math.floor(L_n))
            for k_d in (k_sh - 1, k_sh + 1, k_sh - 2, k_sh + 2):
                if k_d < 10 or k_d > 31:
                    continue
                cands_k = []
                for nc in range(k_d * k_d + 1, min(1001, (k_d + 1) * (k_d + 1))):
                    if nc in mgr.Ls and nc in mgr.gs:
                        fc = mgr.Ls[nc] - math.floor(mgr.Ls[nc])
                        if abs(fc - f_tgt) < 0.045:
                            cands_k.append((abs(fc - f_tgt), nc))
                cands_k.sort()
                for _, nc in cands_k[:2]:
                    cross_donors.append(mgr.gs[nc])

            print(f'\n[{idx:2d}/{len(queue_ns)}] n={n:4d} (inc={L_n:.6f} ref={L_ref:.6f} dL_ref={L_n-L_ref:+.5f} '
                  f'topo={topo_sig(p0)}) | elites={len(elites)}', flush=True)

            group_won = False
            for r_i in range(args.rounds):
                if stop_path.exists():
                    break
                # Refresh incumbents if we won in previous round!
                L_n = mgr.Ls[n]
                p0 = normalize_pose(mgr.gs[n])
                cpu_jobs = []
                for op in ops:
                    if stop_path.exists():
                        break
                    params = {'delta': 1.0 if r_i == 0 else 0.7, 'scale': 1.0, 'rad': 1.0, 'breathe': 0.036}
                    try:
                        best_dL, inc_inf, best_inf, best_dist, top_cands, new_elites, dt_op = gpu.run_episode(
                            n, op, params, mgr.gs, mgr.Ls, elites, stop_path,
                            nbr_elites=nbr_elites, cross_donors=cross_donors,
                        )
                    except Exception as exc:
                        print(f'  op={op} error: {exc}', flush=True)
                        continue
                    print(f'  r{r_i} {op:19s} ({dt_op:4.1f}s) dL={best_dL:+.6f} inc_dL={L_n-inc_inf:+.6f} '
                          f'd4={best_dist:.3f} cands={len(top_cands)}', flush=True)

                    # Feed newly found tight elites directly into elites list for the NEXT op!
                    for g_el, q_el in (new_elites or []):
                        if g_el < 0.0010:
                            elites.append((g_el, normalize_pose(q_el)))
                    elites.sort(key=lambda x: x[0])
                    elites = elites[:16]

                    # Enqueue promising candidates for parallel exact CPU polish!
                    # top_cands tuple format: (dL_i, qi, inf_i, d_inc, gap_i)
                    for ci, cand in enumerate((top_cands or [])[:5]):
                        if isinstance(cand, tuple) and len(cand) >= 4:
                            c_dL, c_q, c_inf, c_d4 = cand[0], cand[1], cand[2], cand[3]
                            if c_dL > -0.0005 or c_inf < inc_inf - 2e-6 or (c_d4 > 0.08 and c_dL > -0.0012):
                                cpu_jobs.append((n, c_q, L_n, L_ref, f'{op[:8]}_r{r_i}_{ci}', 22.0))

                if not cpu_jobs:
                    continue

                # Deduplicate cpu_jobs by D4 before spending CPU
                dedup_jobs = []
                j_set = D4BasinSet(thresh=0.015)
                for job in cpu_jobs:
                    qn = normalize_pose(job[1])
                    if j_set.is_novel(qn):
                        j_set.add(qn)
                        dedup_jobs.append(job)
                dedup_jobs = dedup_jobs[:14]

                t_c = time.monotonic()
                results = list(pool.map(_deep_polish_worker, dedup_jobs))
                win_cands = []
                best_cL = 1e9
                for rn, rL, rq, rtg in results:
                    if rq is None:
                        continue
                    if rL < best_cL:
                        best_cL = rL
                    if rL < L_n - 1e-11:
                        win_cands.append((rn, rq, rtg))
                    elif rL < L_n + 0.0008:
                        d4_v = basin_dist_d4(normalize_pose(rq), p0)
                        if d4_v > 0.04:
                            st_f = stones_dir / f'stone-n{n}-{int(round(1e6*(rL-L_n))):+d}u-d4_{d4_v:.3f}.npz'
                            if not st_f.exists():
                                np.savez_compressed(st_f, Q=rq, L=rL, deficit=rL - L_n, d4=d4_v, tag=rtg)
                            elites.append((rL - L_n, normalize_pose(rq)))

                print(f'  CPU({len(dedup_jobs)} jobs, {time.monotonic()-t_c:.1f}s) best_dL={L_n-best_cL:+.6f} wins={len(win_cands)}', flush=True)

                if win_cands:
                    win_cands.sort(key=lambda x: float(rect_bbox(x[1])[1]))
                    rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen35d', cascade_lshell=True, polish_cascade=True)
                    if rep:
                        wins_log.append(rep)
                        total_wins += len(rep['wins'])
                        group_won = True
                        # Re-harvest bricks + update elites!
                        added_b = 0
                        for wn in rep['wins']:
                            for b in extract_subbricks_from_packing(mgr.gs[wn], f'g35d_{wn}') + extract_extended_bricks(mgr.gs[wn], f'eg35d_{wn}'):
                                if cat.add(b, check_ov=False):
                                    added_b += 1
                        if added_b:
                            cat.save()
                        # If substantial win (dL > 5e-6), chain follow-on attack on n and neighbors n-1, n+1!
                        gain_val = float(rep['total_gain'])
                        if gain_val > 5e-7 and visited_chain_budget.get(n, 0) < 3:
                            visited_chain_budget[n] = visited_chain_budget.get(n, 0) + 1
                            queue_ns.insert(idx, n)
                            for nb in (n - 1, n + 1):
                                if 30 <= nb <= 1000 and visited_chain_budget.get(nb, 0) < 1:
                                    visited_chain_budget[nb] = 1
                                    queue_ns.insert(idx + 1, nb)
                            print(f'  >>> CHAINING follow-on attack on {n} and neighbors ({n-1}, {n+1})!', flush=True)

    out_sum = HERE / f'campaign35d_summary_{args.offset}_{args.top}.json'
    out_sum.write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t_start, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        total_wins=total_wins,
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nCampaign 35D DONE in {time.monotonic()-t_start:.1f}s | best={mgr.path.name} ({mgr.worse_score}) | wins={total_wins}', flush=True)


if __name__ == '__main__':
    main()
