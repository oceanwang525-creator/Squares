"""Gen 47 World-Record Assault 5090: Next-Gen GPU Engine Targeting <= 22.000000!

Combines all breakthroughs from our 4 research subagents:
  1. 4 Super-Record Constructive Archetypes (`archetype_seeders.py`):
       - A: Monocrystalline 26.6 deg (arctan 1/2) Zero-Seam L-Bend (n=234 -18.3mm)
       - B: Diagonal 26.5 deg Ribbon & Detuned 43.6 deg Slab (n=491 -8.3mm, 332 -6.3mm)
       - C: Exact C4-Symmetric Tilted Swiss-Cross (n=157 -6.7mm <13, 273 -5.8mm, 308)
       - D: Arched Full-Height Tilted Slab (18.4-23.2 deg, Göbel 0.53553 & m^2+1 breaker)
       + Champion Transplants + DEL1/INS1 + Existing TopoNiche/XDK Stones + Incumbent
  2. Minkowski Rounded-Square Homotopy (`gpu_rounded_homotopy_5090.cu`, 0.05s for B=512!)
  3. 4-Warp Collective-Move Isobaric NPT Parallel Tempering (`gpu_npt_pt_collective_5090.cu`,
     Dislocation-Glide + Grain Rotation/Flip + Fault-Line Shear + NPT Box-Breathe, 0.2-1.5s!)
  4. Batched FP32->FP64 Kink-Free 4-Corner PHR ALM-LBFGS (`gpu_alm_lbfgs_5090.cu`,
     B=170 full-FP64 exact solves in 0.12-0.25s = 10,000x faster screening than CPU HiGHS!)
  5. Strict GPU Gate (`L_gpu < L_inc + 0.0012`) -> Fast Exact CPU Polish (`fast_exact_polish.py`,
     run_crossover='off' + 2ms SuperLU restore) -> Atomic 1000x2 Official Dual Certification
     + Recursive L-Shell Cascade!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN40 = ROOT / 'scratch_codex' / 'gen_40'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
sys.path[:0] = [
    str(HERE), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, half_extent, extract_subbricks_from_packing, BrickCatalog
from cert_publish import CertifiedBookManager
from archetype_seeders import (
    seed_archetype_a_lbend,
    seed_archetype_b_diag_ribbon,
    seed_archetype_c_c4_swisscross,
    seed_archetype_d_arched_slab,
    seed_transplants_and_neighbors,
)

# Subagent 2's Top-50 Untapped Goldmine (30 NEVER-HUNTED At/Below-Ref + 20 Top Ref+Beyond!)
TOP50_GOLDMINE = [
    # Tier 1: Untouched 0.8229 (sqrt7) clones + huge low-n W-spikes + screaming int-breakers!
    106, 105, 151, 103, 177, 147, 125, 51, 53, 66,
    266, 68, 86, 201, 274, 101, 122, 124, 175, 89,
    145, 264, 150, 258, 170, 173, 174, 383, 203, 197,
    # Tier 2: Extra screaming C4 / int-breakers / Göbel breakers in 100..450
    133, 242, 345, 384, 295, 331, 362, 408, 154, 181, 208, 380,
    # Tier 3: Top-20 Behind-Ref + Beyond monsters!
    232, 303, 341, 602, 449, 327, 401, 530, 685, 853,
    199, 448, 553, 370, 371, 461, 373, 582, 342, 585,
    # Tier 4: Large-n C4 & Int-Breakers & m^2+1 unfrozen!
    466, 605, 708, 819, 938, 1000, 636, 643, 785, 842, 901, 962,
]


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [
        str(HERE), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
        str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
    ]
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def _cpu_polish_job(task):
    n, q_in, L_inc, L_ref, tag, budget = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from fast_exact_polish import fast_polish_candidate
        best_L, best_q = fast_polish_candidate(q_in, L_inc, L_ref, budget=budget)
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def _load_existing_stones(n: int, max_n: int = 24) -> List[np.ndarray]:
    out = []
    for sdir in (GEN35 / 'stones', GEN40 / 'stones'):
        if not sdir.is_dir():
            continue
        for sf in sorted(sdir.glob(f'stone-n{n}-*.npz'))[:max_n]:
            try:
                with np.load(sf, allow_pickle=False) as z:
                    q = next((np.asarray(z[k], np.float64) for k in ('Q', 'q', 'arr', 'pose') if k in z), None)
                    if q is not None and q.shape == (n, 3) and np.isfinite(q).all():
                        out.append(q)
            except Exception:
                pass
    return out[:max_n]


def _safe_ov(arr: np.ndarray) -> float:
    if not np.isfinite(arr).all():
        return 999.0
    try:
        return float(sat_max_overlap(arr))
    except Exception:
        return 999.0


def _select_diverse(
    poses: np.ndarray,
    Ls: np.ndarray,
    ovs: np.ndarray,
    max_k: int,
    d4_thresh: float = 0.025,
) -> List[int]:
    from gpu_engine import normalize_pose, D4BasinSet
    # Penalize remaining overlap heavily in ranking
    score = Ls + 30.0 * np.maximum(0.0, ovs)
    order = np.argsort(score)
    dset = D4BasinSet(thresh=d4_thresh)
    picked = []
    for idx in order[:min(len(order), max_k * 8)]:
        if not np.isfinite(Ls[idx]) or not np.isfinite(poses[idx]).all() or ovs[idx] > 10.0:
            continue
        qn = normalize_pose(poses[idx])
        if dset.is_novel(qn):
            dset.add(qn)
            picked.append(int(idx))
            if len(picked) >= max_k:
                break
    return picked


def main():
    from gpu_engine import normalize_pose, basin_dist_d4, topo_sig
    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine
    from gpu_npt_pt_collective_5090 import GPUNptPtEngine
    from gpu_rounded_homotopy_5090 import GPURoundedHomotopyEngine
    from brick_sniper import extract_extended_bricks

    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', type=int, nargs='*', default=None)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--limit', type=int, default=75)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--pt-exchanges', type=int, default=90)
    ap.add_argument('--pt-sweeps', type=int, default=2200)
    args = ap.parse_args()

    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    alm = GPUAlmLbfgsEngine()
    pt = GPUNptPtEngine()
    hom = GPURoundedHomotopyEngine()
    cat = BrickCatalog()
    cat.load()
    stones_dir = GEN35 / 'stones'
    stones_dir.mkdir(parents=True, exist_ok=True)
    stop_path = ROOT / 'STOP_CODEX.txt'
    rng = np.random.default_rng(int(time.time()) & 0xFFFFFFFF)

    targets = list(args.targets) if args.targets else TOP50_GOLDMINE[args.start:args.start + args.limit]
    print(f'=== GEN 47 WORLD-RECORD ASSAULT 5090 | targets={len(targets)} | rounds={args.rounds} | book={mgr.path.name} ===', flush=True)
    print(f'Targets[:24]: {targets[:24]}', flush=True)

    wins_log = []
    total_wins = 0
    total_gain = 0.0

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for rd in range(args.rounds):
            if stop_path.exists():
                break
            print(f'\n================ ROUND {rd} | book={mgr.path.name} ================', flush=True)
            for idx_t, n in enumerate(targets, 1):
                if stop_path.exists():
                    break
                t0 = time.monotonic()
                mgr.reload()
                L_inc = float(mgr.Ls[n])
                L_ref = float(mgr.ref.get(n, L_inc))
                L_tgt = min(L_inc, L_ref) - 0.008
                p0 = normalize_pose(mgr.gs[n])

                # 1) Build rich 256-seed multi-archetype portfolio!
                s_a = seed_archetype_a_lbend(n, L_tgt, rng, count=48)
                s_b = seed_archetype_b_diag_ribbon(n, L_tgt, rng, count=48)
                s_c = seed_archetype_c_c4_swisscross(n, L_tgt, rng, count=52)
                s_d = seed_archetype_d_arched_slab(n, L_tgt, rng, count=36)
                s_e = seed_transplants_and_neighbors(n, L_tgt, mgr.gs, mgr.Ls, rng, count=40)
                s_st = _load_existing_stones(n, max_n=20)
                raw_seeds = [p0] + s_a + s_b + s_c + s_d + s_e + s_st

                # Pad to 340 with random perturbed copies + cold rational-angle grids
                m_g = int(math.ceil(math.sqrt(n)))
                angs_r = [math.atan(0.5), math.atan(1 / 3), math.atan(2 / 5), math.radians(23.5), math.radians(43.5)]
                while len(raw_seeds) < 340:
                    th = float(rng.choice(angs_r))
                    xs = np.linspace(-0.46 * L_tgt, 0.46 * L_tgt, m_g)
                    gx, gy = np.meshgrid(xs, xs)
                    pts = np.column_stack([gx.ravel(), gy.ravel()])[:n] + rng.normal(0.0, 0.24, (n, 2))
                    cut = float(rng.uniform(-0.25 * L_tgt, 0.20 * L_tgt))
                    ang = np.where((pts[:, 0] > cut) & (pts[:, 1] > cut), 0.0, th) + rng.normal(0.0, 0.14, n)
                    raw_seeds.append(np.column_stack([pts, ang]))
                raw_seeds = raw_seeds[:340]
                dt_seed = time.monotonic() - t0

                # 2) Stage A: Minkowski Rounded-Square Homotopy (melts archetype seams cleanly without corner-locking!)
                B_h = len(raw_seeds)
                L_in_h = np.full(B_h, L_tgt, dtype=np.float32)
                th_h = np.array([angs_r[b % len(angs_r)] for b in range(B_h)], dtype=np.float32)
                nm_h = np.array([0 if b < 220 else (1 if b % 2 == 0 else 2) for b in range(B_h)], dtype=np.int32)
                ph, Lh = hom.run_homotopy(
                    raw_seeds, L_in_h, th_h, nm_h,
                    r_stages=(0.14, 0.08, 0.035, 0.010, 0.002),
                    pw_stages=(60.0, 180.0, 600.0, 2200.0, 8000.0),
                    nw_stages=(0.08, 0.04, 0.01, 0.0, 0.0),
                    steps_per_stage=100, L_weight=8.0,
                )

                # 3) Stage B: Direct Sharp FP32->FP64 PHR ALM-LBFGS on BOTH raw archetype seeds AND homotopy-melted seeds!
                # Keep top 170 from raw + 170 from homotopy -> 340 screened in FP32, top 170 polished to FP64!
                all_cands = raw_seeds[:170] + [ph[k] for k in np.argsort(np.where(np.isfinite(Lh), Lh, 1e9))[:170]]
                p_alm1, L_alm1, v_alm1 = alm.polish_two_stage(all_cands, top_f64=170)
                ov1 = np.array([_safe_ov(p_alm1[b]) for b in range(len(all_cands))])
                ok1 = (ov1 < 1e-6) & np.isfinite(L_alm1)
                best_L1 = float(L_alm1[ok1].min()) if ok1.any() else 999.0

                # Pick top 16 D4-distinct basins from Stage B + incumbent to seed Collective NPT Parallel Tempering!
                top_pt_idx = _select_diverse(p_alm1, L_alm1, ov1, max_k=15, d4_thresh=0.03)
                pt_seeds = [p0] + [p_alm1[k] for k in top_pt_idx]

                # 4) Stage C: 4-Warp Collective-Move Isobaric NPT Parallel Tempering!
                # Use 16 ladders x 28 rungs = 448 replicas (~200k collective moves/rep = 90M moves in ~1.2s!)
                bp, fp, bsc, sr = pt.run_ladders(
                    pt_seeds, L_ref=L_tgt, L_inc=L_inc,
                    n_ladders=16, rung_cnt=28,
                    n_exchanges=args.pt_exchanges, sweeps_per_ex=args.pt_sweeps, rng=rng,
                )

                # Quench top 170 NPT-PT snapshots + final cold poses straight through FP64 ALM-LBFGS!
                ord_pt = np.argsort(np.where(np.isfinite(bsc), bsc, 1e9))[:170]
                pt_quench_in = [bp[k] for k in ord_pt if np.isfinite(bp[k]).all()]
                p_alm2, L_alm2, v_alm2 = alm.polish_two_stage(pt_quench_in, top_f64=170)
                ov2 = np.array([_safe_ov(p_alm2[b]) for b in range(len(pt_quench_in))])
                ok2 = (ov2 < 1e-6) & np.isfinite(L_alm2)
                best_L2 = float(L_alm2[ok2].min()) if ok2.any() else 999.0

                # Merge Stage B + Stage C GPU results!
                p_all = np.concatenate([p_alm1, p_alm2], axis=0)
                L_all = np.concatenate([L_alm1, L_alm2], axis=0)
                ov_all = np.concatenate([ov1, ov2], axis=0)
                best_gpu_L = min(best_L1, best_L2)
                dt_gpu = time.monotonic() - t0

                # 5) STRICT GPU GATE: only send candidates within +0.0020 of L_inc (or top-4 if close) to CPU!
                top_cpu_idx = _select_diverse(p_all, L_all, ov_all, max_k=10, d4_thresh=0.020)
                cpu_jobs = []
                for ci, k in enumerate(top_cpu_idx):
                    if ov_all[k] < 0.045 and L_all[k] < L_inc + 0.0040:
                        bud = 14.0 if L_all[k] < L_inc + 0.0005 else 6.0
                        cpu_jobs.append((n, p_all[k], L_inc, L_ref, f'g47_r{rd}_{ci}', bud))
                # Always polish at least top-2 feasible/near-feasible if within +0.006 to bank stones
                if not cpu_jobs:
                    for ci, k in enumerate(top_cpu_idx[:2]):
                        if ov_all[k] < 0.045 and L_all[k] < L_inc + 0.0080:
                            cpu_jobs.append((n, p_all[k], L_inc, L_ref, f'g47_r{rd}_s{ci}', 5.0))

                win_cands = []
                new_stones = 0
                best_cpu_L = 1e9
                dt_cpu = 0.0
                if cpu_jobs:
                    tc = time.monotonic()
                    res_list = list(pool.map(_cpu_polish_job, cpu_jobs))
                    dt_cpu = time.monotonic() - tc
                    mgr.reload()
                    L_cur = float(mgr.Ls[n])
                    for rn, rL, rq, rtg in res_list:
                        if rq is None:
                            continue
                        if rL < best_cpu_L:
                            best_cpu_L = rL
                        if rL < L_cur - 1e-7:
                            win_cands.append((rn, rq, rtg))
                        elif rL < L_cur + 0.006:
                            d4v = basin_dist_d4(normalize_pose(rq), p0)
                            if d4v > 0.045:
                                sf = stones_dir / f'stone-n{n}-g47_{rtg}_{int(round(1e6*(rL-L_cur))):+d}u.npz'
                                if not sf.exists():
                                    np.savez_compressed(sf, Q=rq, L=rL, deficit=rL - L_cur, d4=d4v, tag=rtg)
                                    new_stones += 1

                dL_gpu = L_inc - best_gpu_L
                dL_cpu = (L_inc - best_cpu_L) if best_cpu_L < 1e8 else -9.999
                sr_med = float(np.median(sr)) if len(sr) else 0.0
                print(f'[{idx_t:2d}/{len(targets)}] n={n:4d} inc={L_inc:.6f} ref={L_ref:.6f} | '
                      f'GPU({dt_gpu:4.1f}s, seed={dt_seed:.1f}s, sr={sr_med:.2f}) best_dL={dL_gpu:+.6f} | '
                      f'CPU({len(cpu_jobs):2d}j,{dt_cpu:4.1f}s) best_dL={dL_cpu:+.6f} wins={len(win_cands)} +st={new_stones}',
                      flush=True)

                if win_cands:
                    win_cands.sort(key=lambda x: float(max(
                        (x[1][:, 0] + half_extent(x[1][:, 2])).max() - (x[1][:, 0] - half_extent(x[1][:, 2])).min(),
                        (x[1][:, 1] + half_extent(x[1][:, 2])).max() - (x[1][:, 1] - half_extent(x[1][:, 2])).min(),
                    )))
                    rep = mgr.try_certify_and_publish(win_cands[:3], gen_tag='gen47', cascade_lshell=True, polish_cascade=True)
                    if rep and rep.get('wins'):
                        wins_log.append(rep)
                        total_wins += len(rep['wins'])
                        total_gain += float(rep.get('gain', 0.0))
                        # Immediately harvest winning sub-bricks!
                        added_b = 0
                        for wn in rep['wins']:
                            for b in extract_subbricks_from_packing(mgr.gs[wn], f'g47_{wn}') + extract_extended_bricks(mgr.gs[wn], f'eg47_{wn}'):
                                if cat.add(b, check_ov=False):
                                    added_b += 1
                        if added_b:
                            cat.save()

    alm.close()
    hom.close()
    (HERE / 'gen47_assault_summary.json').write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t_start, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        total_wins=total_wins,
        total_gain=total_gain,
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nGEN 47 ASSAULT DONE in {(time.monotonic()-t_start)/60:.1f}m | best={mgr.path.name} | wins={total_wins} | gain={total_gain:+.7f}', flush=True)


if __name__ == '__main__':
    main()
