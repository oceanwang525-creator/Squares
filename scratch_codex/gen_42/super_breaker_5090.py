"""Gen 42C / Wave 7 ASYNC-PIPELINED SUPER-BREAKER (RTX 5090 + 12 CPUs):
Universal XDK-Basin + Exact-n Cross-Donor + 5-Engine Crusher at ~6x RTX 5090 Throughput!

Fixes ALL 3 bottlenecks of `stone_breaker_5090.py`:
  1. Async Pipelined GPU+CPU: RTX 5090 NEVER stalls waiting 90s for `pool.map`! GPU blasts the next
     target group immediately while 12 background CPU workers polish the top <=8 candidates per group
     and publish certified wins LIVE as futures complete!
  2. Universal Stepping-Stone Loader: ingests ALL D4-distinct basins across:
       - `scratch_codex/gen_35/stones/` (both `stone-n{n}-*.npz` incl. fresh XDK basins AND `*_n{n}_*.npz`)
       - `scratch_codex/gen_40/stones/` (MILP seam-window & KKT-peel stones)
       - `scratch_astra/gen_10/stonesgpu/post-{n}-*.npz`
       - Upgraded 426-stone / 53-group `TopoNiche(DATA)` snapshot
       - `.elite_archive/` + live Joint-XY KKT Cut + Non-Convex Seam Window proposals
     Supports `Q`/`q`/`arr` keys and reserves 8 dedicated slots for fresh XDK dual-sign basins!
  3. True Exact-n Cross-Shell Crystal `cross_donors`: uses `periodic_grow` + fast on-the-fly
     `DCH/ACH1/PER/EXC` exact-n crystals instead of un-scaled `mgr.gs[nc]`!
  4. 5-Engine GPU Rotation: `sa_epitaxial_crush`, `konig_crush`, `memetic_konig_bhpt`,
     `elite_bhpt_crush`, AND guarded `backbone_bridge_crush` whenever `TopoNiche` has parents for `n`!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor, Future
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN36 = ROOT / 'scratch_codex' / 'gen_36'
GEN37 = ROOT / 'scratch_codex' / 'gen_37'
GEN40 = ROOT / 'scratch_codex' / 'gen_40'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
GEN12_JXY = ROOT / 'scratch_codex' / 'gen_12' / 'joint'
GEN12_WIN = ROOT / 'scratch_codex' / 'gen_12' / 'window'
sys.path[:0] = [
    str(HERE), str(GEN35), str(GEN36), str(GEN37),
    str(GEN12_SQP), str(GEN12_JXY), str(GEN12_WIN),
    str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, rect_bbox, sat_max_overlap, extract_subbricks_from_packing
from periodic_grow import build_periodic_donor_bank, _canon_tr
from self_learner import SelfLearner
from topo_niche import TopoNiche
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [
        str(HERE), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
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


def _load_pose_npz(sf: Path, n: int, L_n: float) -> Optional[Tuple[float, np.ndarray]]:
    try:
        with np.load(sf, allow_pickle=False) as z:
            q = None
            for k in ('Q', 'q', 'arr', 'pose'):
                if k in z:
                    q = np.asarray(z[k], dtype=np.float64)
                    break
            if q is None or q.shape != (n, 3) or not np.isfinite(q).all():
                return None
            df = float(z['deficit']) if 'deficit' in z else float(max(rect_bbox(q)[1:]) - L_n)
            return (df, q)
    except Exception:
        return None


def _deep_polish_worker(task: Tuple[int, np.ndarray, float, float, str, float]) -> Tuple[int, float, Optional[np.ndarray], str]:
    """Full 4-stage exact CPU polish: Infeasible SQP + ALM/IPM + Exact-Hessian IPM + Capped Sparse SOC-IPM."""
    n, q_in, L_inc, L_ref, tag, budget = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from long_ipm import polish_seed
        import long_ipm, ipm_slow
        long_ipm.step = ipm_slow.step
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from infeasible_corner_sqp import solve_infeasible_sqp
        from family_bricks import sat_max_overlap as _smo

        best_q, best_L = None, 1e9
        q = q_in.copy()
        ov0 = float(_smo(q))
        if ov0 > 1e-10 and ov0 < 0.045:
            q_sqp = solve_infeasible_sqp(
                q, max(L_ref, L_inc - 0.0018), steps=30, budget=min(10.0, budget * 0.45),
                max_rad=0.002, initial_radius=0.001, finish=True,
            )
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                qc, Lc = _precision_clearance(q_sqp)
                if float(_smo(qc)) < 0.0 and Lc < best_L:
                    best_q, best_L = qc, float(Lc)

        res = polish_seed((tag, q, L_inc, 0.014), stage4=None, stage4_v17=True)
        if res is not None and res[2] is not None:
            qc, Lc = _precision_clearance(res[2])
            if float(_smo(qc)) < 0.0 and Lc < best_L:
                best_q, best_L = qc, float(Lc)

        qc0, Lc0 = _precision_clearance(q)
        if float(_smo(qc0)) < 0.0 and Lc0 < best_L:
            best_q, best_L = qc0, float(Lc0)

        if best_q is not None and best_L < L_inc + 0.0035:
            _, qp2 = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=28, do_buckling=True)
            if qp2 is not None:
                qc2, Lc2 = _precision_clearance(qp2)
                if float(_smo(qc2)) < 0.0 and Lc2 < best_L:
                    best_q, best_L = qc2, float(Lc2)

        if best_q is not None and best_L < L_inc + 0.0018:
            q_soc = run_sparse_soc(
                best_q, steps=36, budget=min(14.0, budget * 0.6),
                initial_radius=0.0004, max_rad=0.0012, finish=True,
            )
            if q_soc is not None:
                qs, Ls_v = _precision_clearance(q_soc)
                if float(_smo(qs)) < 0.0 and Ls_v < best_L:
                    best_q, best_L = qs, float(Ls_v)
            if best_L < L_inc - 1e-9:
                q_soc2 = run_sparse_soc(
                    best_q, steps=48, budget=18.0,
                    initial_radius=0.0005, max_rad=0.0016, finish=True,
                )
                if q_soc2 is not None:
                    qs2, Ls2 = _precision_clearance(q_soc2)
                    if float(_smo(qs2)) < 0.0 and Ls2 < best_L:
                        best_q, best_L = qs2, float(Ls2)

        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def collect_universal_elites(
    n: int,
    L_n: float,
    p_inc: np.ndarray,
    learner: SelfLearner,
    niche: TopoNiche,
    stone_dirs: List[Path],
    gen_xy_win: bool = True,
) -> Tuple[List[Tuple[float, np.ndarray]], int]:
    """Gather up to 18 D4-distinct elites giving dedicated slots to fresh XDK basins!"""
    tight_elites: List[Tuple[float, np.ndarray]] = []
    xdk_elites: List[Tuple[float, np.ndarray]] = []
    seen = D4BasinSet(thresh=0.032)
    seen.add(p_inc)

    def _add(arr: np.ndarray, gap_est: float, is_xdk: bool = False):
        if arr is None or arr.shape != (n, 3) or not np.isfinite(arr).all():
            return
        if gap_est > 0.015:
            return
        qn = normalize_pose(arr)
        if seen.is_novel(qn):
            seen.add(qn)
            if is_xdk:
                xdk_elites.append((float(gap_est), qn))
            else:
                tight_elites.append((float(gap_est), qn))

    for sdir in stone_dirs:
        if not sdir.is_dir():
            continue
        files = list(sdir.glob(f'stone-n{n}-*.npz')) + list(sdir.glob(f'*_n{n}_*.npz'))
        seen_f = set()
        for sf in sorted(files):
            if sf in seen_f:
                continue
            seen_f.add(sf)
            loaded = _load_pose_npz(sf, n, L_n)
            if loaded is not None:
                df, q = loaded
                _add(q, df, is_xdk=('xdk' in sf.name.lower() or 'g38' in sf.name.lower() or 'xl_' in sf.name.lower()))

    try:
        for q_n, _, _ in niche.sample(n, L_n, limit=8, inc_arr=p_inc):
            _add(q_n, float(max(rect_bbox(q_n)[1:]) - L_n), is_xdk=False)
    except Exception:
        pass

    sg_dir = ROOT / 'scratch_astra' / 'gen_10' / 'stonesgpu'
    if sg_dir.is_dir():
        for sf in sorted(sg_dir.glob(f'post-{n}-*.npz')):
            loaded = _load_pose_npz(sf, n, L_n)
            if loaded is not None:
                _add(loaded[1], loaded[0], is_xdk=False)

    for g_e, q_e in learner.load_elites(n):
        _add(q_e, g_e, is_xdk=False)

    if gen_xy_win:
        all_tmp = sorted(tight_elites + xdk_elites, key=lambda x: x[0])
        parent = all_tmp[0][1] if (all_tmp and all_tmp[0][0] < 0.0006) else p_inc
        try:
            import joint_xy_arch_collapse as jxy
            moves = jxy.propose(parent.copy(), L_n - 0.0012, limit=2, phase=n % 17, relax_steps=75)
            for mv in (moves or [])[:2]:
                _add(mv[0], 0.0003, is_xdk=False)
        except Exception:
            pass
        try:
            import seam_window_repack as swr
            res_w = swr.generate(parent.copy(), L_n, seed=n % 13, delta=0.0012, budget=1.8)
            if res_w is not None:
                _add(res_w[0], 0.0004, is_xdk=False)
        except Exception:
            pass

    tight_elites.sort(key=lambda x: x[0])
    xdk_elites.sort(key=lambda x: x[0])
    merged = xdk_elites[:8] + tight_elites[:10]
    merged.sort(key=lambda x: x[0])
    return merged[:18], len(xdk_elites)


def build_exact_cross_donors(
    n: int,
    L_n: float,
    L_ref: float,
    per_bank: Dict[int, List[np.ndarray]],
    canon_cache: Dict[int, Tuple[np.ndarray, float]],
) -> List[np.ndarray]:
    """Return TRUE exact-n (or n+-1) cross-shell crystals for König crossover & memetic BH-PT."""
    out: List[np.ndarray] = []
    for arr in per_bank.get(n, [])[:3]:
        if abs(len(arr) - n) <= 2:
            out.append(arr)
    m_t = int(math.floor(L_n))
    f_t = L_n - m_t
    dlist = []
    for nd, (qd, Ld) in canon_cache.items():
        if nd == n or abs(nd - n) <= 4:
            continue
        md = int(math.floor(Ld))
        dk = m_t - md
        if dk == 0 or abs(dk) > 8:
            continue
        fd = Ld - md
        if abs(fd - f_t) < 0.032 and (Ld + dk) < L_n + 0.005:
            dlist.append((abs(fd - f_t), nd, dk, Ld, qd))
    dlist.sort(key=lambda x: x[0])
    cand_donors = [(nd, dk, Ld, qd) for _, nd, dk, Ld, qd in dlist[:14]]
    if cand_donors:
        try:
            _, hits = _scan_clean_target((n, L_n + 0.002, L_ref, cand_donors, 0.055, 4))
            for _, _, _, arr, _ in hits[:4]:
                out.append(arr)
        except Exception:
            pass
    return out[:6]


def main():
    from gpu_engine import GPUEngine, normalize_pose, D4BasinSet, basin_dist_d4, topo_sig
    from brick_sniper import extract_extended_bricks
    import run as prod_run
    # Initialize CUDA BEFORE importing xdk_clean_laser_cpu (which sets CUDA_VISIBLE_DEVICES=-1)
    gpu = GPUEngine(DATA / 'packing_gpu_fire.cu')
    from xdk_clean_laser_cpu import _scan_clean_target
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    globals().update(
        GPUEngine=GPUEngine, normalize_pose=normalize_pose, D4BasinSet=D4BasinSet,
        basin_dist_d4=basin_dist_d4, topo_sig=topo_sig,
        extract_extended_bricks=extract_extended_bricks,
        _scan_clean_target=_scan_clean_target,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=65)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--only', type=int, nargs='*', default=None)
    ap.add_argument('--rounds', type=int, default=1)
    ap.add_argument('--max-jobs-per-group', type=int, default=8)
    ap.add_argument('--max-inflight', type=int, default=28)
    ap.add_argument('--use-bridge', action='store_true', default=True)
    args = ap.parse_args()

    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    learner = SelfLearner(ROOT, DATA)
    niche = TopoNiche(DATA)
    cat = BrickCatalog()
    cat.load()
    stones_dir = GEN35 / 'stones'
    stones_dir.mkdir(exist_ok=True)
    stone_dirs = [stones_dir, GEN40 / 'stones']
    stop_path = ROOT / 'STOP_CODEX.txt'

    print(f'[Wave7] Precomputing periodic_grow donor bank + canonical cache (TopoNiche={niche.version}: {niche.count} stones / {len(niche.groups)} groups)...', flush=True)
    per_bank = build_periodic_donor_bank(mgr.gs, mgr.Ls, mgr.ref, max_per_group=4)
    canon_cache: Dict[int, Tuple[np.ndarray, float]] = {}
    for nd in range(120, 1001):
        if nd in mgr.gs and nd in mgr.Ls:
            dref = mgr.Ls[nd] - mgr.ref.get(nd, mgr.Ls[nd])
            if dref < 0.0025:
                canon_cache[nd] = _canon_tr(mgr.gs[nd])

    if args.only:
        queue_ns = list(args.only)
    else:
        xdk_ns = set()
        for sf in stones_dir.glob('stone-n*-xdk_*.npz'):
            try:
                xdk_ns.add(int(sf.name.split('-n')[1].split('-')[0]))
            except Exception:
                pass
        ranked = []
        for n in range(30, 1001):
            m = math.isqrt(n - 1) + 1
            if n == m * m or n not in mgr.ref:
                continue
            gap = (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n)
            if gap > 2e-5:
                ranked.append((gap, n))
        ranked.sort(reverse=True)
        top_ns = [n for _, n in ranked[args.offset:args.offset + args.top]]
        gap_map = {n: g for g, n in ranked}
        xdk_ranked = sorted([n for n in xdk_ns if n in gap_map and gap_map[n] > 3e-5], key=lambda x: -gap_map[x])
        queue_ns = list(dict.fromkeys(xdk_ranked[:30] + top_ns))

    print(f'=== WAVE 7 ASYNC-PIPELINED SUPER-BREAKER (RTX 5090 + {args.workers} CPU) | targets={len(queue_ns)} | book={mgr.path.name} ===', flush=True)
    print(f'Queue front 24: {queue_ns[:24]}', flush=True)

    base_ops = ['sa_epitaxial_crush', 'konig_crush', 'memetic_konig_bhpt', 'elite_bhpt_crush']
    wins_log = []
    total_wins = 0
    inflight: List[Future] = []
    visited_chain_budget: Dict[int, int] = {}

    def _drain_completed(block_until_below: int, cur_idx: int):
        nonlocal total_wins
        while inflight and (len(inflight) > block_until_below or any(f.done() for f in inflight)):
            done_futs = [f for f in inflight if f.done()]
            if not done_futs:
                if len(inflight) <= block_until_below:
                    break
                time.sleep(0.25)
                continue
            still = [f for f in inflight if not f.done()]
            inflight[:] = still

            mgr.reload()
            win_by_n: Dict[int, Tuple[float, np.ndarray, str]] = {}
            new_stones = 0
            for fut in done_futs:
                try:
                    rn, rL, rq, rtg = fut.result()
                except Exception:
                    continue
                if rq is None or rn not in mgr.Ls:
                    continue
                L_inc_n = mgr.Ls[rn]
                if rL < L_inc_n - 1e-11:
                    if rn not in win_by_n or rL < win_by_n[rn][0]:
                        win_by_n[rn] = (rL, rq, rtg)
                elif rL < L_inc_n + 0.0010:
                    d4_v = basin_dist_d4(normalize_pose(rq), normalize_pose(mgr.gs[rn]))
                    if d4_v > 0.04:
                        st_f = stones_dir / f'stone-n{rn}-{int(round(1e6*(rL-L_inc_n))):+d}u-d4_{d4_v:.3f}.npz'
                        if not st_f.exists():
                            np.savez_compressed(st_f, Q=rq, L=rL, deficit=rL - L_inc_n, d4=d4_v, tag=rtg)
                            new_stones += 1

            if win_cands := [(rn, v[1], v[2]) for rn, v in win_by_n.items()]:
                rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen42w7', cascade_lshell=True, polish_cascade=True)
                if rep:
                    wins_log.append(rep)
                    total_wins += len(rep['wins'])
                    added_b = 0
                    for wn in rep['wins']:
                        canon_cache[wn] = _canon_tr(mgr.gs[wn])
                        for b in extract_subbricks_from_packing(mgr.gs[wn], f'w7_{wn}') + extract_extended_bricks(mgr.gs[wn], f'ew7_{wn}'):
                            if cat.add(b, check_ov=False):
                                added_b += 1
                    if added_b:
                        cat.save()
                    if float(rep['total_gain']) > 5e-7:
                        for wn in rep['wins']:
                            if visited_chain_budget.get(wn, 0) < 3:
                                visited_chain_budget[wn] = visited_chain_budget.get(wn, 0) + 1
                                queue_ns.insert(cur_idx, wn)
                                for nb in (wn - 1, wn + 1):
                                    if 30 <= nb <= 1000 and visited_chain_budget.get(nb, 0) < 1:
                                        visited_chain_budget[nb] = 1
                                        queue_ns.insert(cur_idx + 1, nb)
                                print(f'  >>> [ASYNC-CHAIN] Queued follow-on attack on {wn} & ({wn-1},{wn+1})!', flush=True)
            if new_stones:
                print(f'  [ASYNC-CPU] drained={len(done_futs)} inflight={len(inflight)} +{new_stones} stones', flush=True)
            if len(inflight) <= block_until_below and not any(f.done() for f in inflight):
                break

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        idx = 0
        while idx < len(queue_ns):
            if stop_path.exists():
                break
            _drain_completed(args.max_inflight, idx)
            n = queue_ns[idx]
            idx += 1
            mgr.reload()
            L_n = mgr.Ls[n]
            L_ref = mgr.ref.get(n, L_n - 0.005)
            p0 = normalize_pose(mgr.gs[n])
            elites, n_xdk = collect_universal_elites(n, L_n, p0, learner, niche, stone_dirs, gen_xy_win=True)

            nbr_elites = []
            for m_nbr in range(max(20, n - 4), min(1000, n + 5)):
                if m_nbr == n:
                    continue
                for _, eq in learner.load_elites(m_nbr)[:2]:
                    if len(eq) == m_nbr:
                        nbr_elites.append(eq)
                for sf in sorted(stones_dir.glob(f'stone-n{m_nbr}-*.npz'))[:2]:
                    ld = _load_pose_npz(sf, m_nbr, mgr.Ls.get(m_nbr, L_n))
                    if ld is not None:
                        nbr_elites.append(ld[1])

            cross_donors = build_exact_cross_donors(n, L_n, L_ref, per_bank, canon_cache)
            has_niche = bool(args.use_bridge and niche.sample(n, L_n, limit=1, inc_arr=p0))
            ops = base_ops + (['backbone_bridge_crush'] if has_niche else [])

            print(f'\n[{idx:2d}/{len(queue_ns)}] n={n:4d} (inc={L_n:.6f} ref={L_ref:.6f} dL_ref={L_n-L_ref:+.5f} '
                  f'topo={topo_sig(p0)}) | elites={len(elites)} (xdk={n_xdk}) xdon={len(cross_donors)} bridge={has_niche} inflight={len(inflight)}', flush=True)

            for r_i in range(args.rounds):
                if stop_path.exists():
                    break
                L_n = mgr.Ls[n]
                p0 = normalize_pose(mgr.gs[n])
                cpu_cands = []
                bridge_seeds = None
                if 'backbone_bridge_crush' in ops:
                    try:
                        bridge_seeds = prod_run._prepare_bridge(niche, n, p0, L_n, phase=r_i)
                    except Exception:
                        bridge_seeds = None

                for op in ops:
                    if stop_path.exists():
                        break
                    if op == 'backbone_bridge_crush' and not bridge_seeds:
                        continue
                    params = {'delta': 1.0 if r_i == 0 else 0.7, 'scale': 1.0, 'rad': 1.0, 'breathe': 0.038}
                    try:
                        kwargs = dict(nbr_elites=nbr_elites, cross_donors=cross_donors)
                        if op == 'backbone_bridge_crush':
                            kwargs['pre_bridge'] = bridge_seeds
                        best_dL, inc_inf, best_inf, best_dist, top_cands, new_elites, dt_op = gpu.run_episode(
                            n, op, params, mgr.gs, mgr.Ls, elites, stop_path, **kwargs,
                        )
                    except Exception as exc:
                        print(f'  op={op} error: {exc}', flush=True)
                        continue
                    print(f'  r{r_i} {op:21s} ({dt_op:4.1f}s) dL={best_dL:+.6f} inc_dL={L_n-inc_inf:+.6f} '
                          f'd4={best_dist:.3f} cands={len(top_cands)}', flush=True)

                    for g_el, q_el in (new_elites or []):
                        if g_el < 0.0015:
                            elites.append((g_el, normalize_pose(q_el)))
                    elites.sort(key=lambda x: x[0])
                    elites = elites[:18]

                    for ci, cand in enumerate((top_cands or [])[:4]):
                        if isinstance(cand, tuple) and len(cand) >= 4:
                            c_dL, c_q, c_inf, c_d4 = cand[0], cand[1], cand[2], cand[3]
                            if c_dL > -0.0004 or c_inf < inc_inf - 2e-6 or (c_d4 > 0.07 and c_dL > -0.0014):
                                prio = -float(c_dL) - (0.0005 if c_d4 > 0.08 else 0.0)
                                cpu_cands.append((prio, (n, c_q, L_n, L_ref, f'w7_{op[:6]}_r{r_i}_{ci}', 20.0)))

                if cpu_cands:
                    cpu_cands.sort(key=lambda x: x[0])
                    j_set = D4BasinSet(thresh=0.018)
                    submitted = 0
                    for _, job in cpu_cands:
                        qn = normalize_pose(job[1])
                        if j_set.is_novel(qn):
                            j_set.add(qn)
                            inflight.append(pool.submit(_deep_polish_worker, job))
                            submitted += 1
                            if submitted >= args.max_jobs_per_group:
                                break
                    print(f'  -> Submitted {submitted} async CPU polish jobs (total inflight={len(inflight)})', flush=True)
                    _drain_completed(args.max_inflight, idx)

        # Drain all remaining async CPU jobs at end of wave!
        print(f'\n[Wave7] GPU queue finished! Draining {len(inflight)} remaining async CPU jobs...', flush=True)
        _drain_completed(0, idx)

    out_sum = HERE / f'wave7_summary_{args.offset}_{args.top}.json'
    out_sum.write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t_start, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        total_wins=total_wins,
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nWave 7 Super-Breaker DONE in {time.monotonic()-t_start:.1f}s | best={mgr.path.name} ({mgr.worse_score}) | wins={total_wins}', flush=True)


if __name__ == '__main__':
    main()
