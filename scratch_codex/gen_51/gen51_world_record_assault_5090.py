"""Gen 51 World-Record Assault: RTX 5090 Equivariant Nematic-Pinned L_p + Defect-Teleport Basin-Hopping!

Targets the EXACT -0.0614 gap to <= 22.000000:
  - Tier 1: All 20 breakable integer ceilings (111, 133, 158, 184, 212, 242, 274, 309, 345, 383,
            424, 466, 511, 557, 605, 656, 708, 819, 938, 1000) + all 5 Friedman 0.8229 clones
            (53, 106, 151, 177, 266) + 55 high-leverage n=50..350 classical staircase traps!
  - Tier 2: Top-35 Lag > Ref monsters (303, 341, 401, 449, 461, 530, 582, 585, 602, 636, 643,
            685, 748, 758, 804, 853, 861, 989, ...) via warm-seeded Defect-Teleport + C2 parabolic arch!
  - Funnel: GPU Equivariant Lp->SAT->DTBH (B=340, 60-90 hops!) -> FP64 4-Corner GPUAlmLbfgsEngine
            (B=170, symmetry released!) -> async 12-CPU fast_exact_polish -> atomic 1000x2 dual cert
            + automatic L-shell cascade + `.elite_archive/` banking!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN47 = ROOT / 'scratch_codex' / 'gen_47'
GEN49 = ROOT / 'scratch_codex' / 'gen_49'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
for _p in (HERE, GEN49, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

STOP_FILE = ROOT / 'STOP_CODEX.txt'
ELITE_DIR = ROOT / '.elite_archive'
LOG_JSONL = HERE / 'gen51_eqnlp_events.jsonl'

TIER1_TARGETS = [
    # Immediate near-break integer cliffs (Subagent B already got ov=0.00039..0.00061 on 133, 158, 184!)
    133, 158, 184, 111, 212, 242, 274, 309, 345, 383,
    424, 466, 511, 557, 605, 656, 708, 819, 938, 1000,
    # 5 untouched 0.8229 Friedman clones + top low-n high-leverage goldmines!
    53, 106, 151, 177, 266,
    51, 66, 68, 84, 86, 101, 103, 104, 105, 122, 124, 125,
    145, 147, 148, 149, 150, 170, 173, 174, 175, 197, 199,
    200, 201, 203, 204, 205, 226, 231, 232, 233, 257, 258,
    264, 265, 290, 294, 296, 300, 325, 327, 331,
]

TIER2_MONSTERS = [
    303, 341, 401, 530, 449, 461, 602, 636, 853, 804,
    585, 582, 643, 685, 553, 370, 371, 373, 448, 342,
    748, 758, 861, 989, 362, 485, 577, 677, 785, 901, 962,
]


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for _p in (HERE, GEN49, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def _cpu_polish_job(task):
    n, q_in, L_inc, L_ref, tag, budget = task
    if STOP_FILE.exists():
        return (n, 1e9, None, tag)
    try:
        from fast_exact_polish import fast_polish_candidate
        bL, bq = fast_polish_candidate(q_in, L_inc, L_ref, budget=budget)
        return (n, float(bL), bq, tag)
    except Exception:
        return (n, 1e9, None, tag)


def _make_orbit_batch(
    n: int, sym: int, B: int, L_cur: float, p0: np.ndarray, rng: np.random.Generator, warm_p0: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate B diverse orbit initializations & spatial nematic configs centered in [-H, +H]^2."""
    K = n // sym
    has_cen = n - K * sym
    D = 3 * K + has_cen
    z_init = np.zeros((B, D), dtype=np.float32)
    L_goal = np.zeros(B, dtype=np.float32)
    nem_mode = np.zeros(B, dtype=np.int32)
    th1 = np.zeros(B, dtype=np.float32)
    th2 = np.zeros(B, dtype=np.float32)
    param = np.zeros(B, dtype=np.float32)

    # Full q=2..7 rational angle ladder matching C4/C2/L-bend super-champions!
    if n <= 160:
        ang_pool = [math.radians(26.57), math.radians(24.65), math.radians(22.62), math.radians(20.5), math.radians(18.43), math.radians(31.0), math.radians(43.6)]
    elif n <= 350:
        ang_pool = [math.radians(26.57), math.radians(23.5), math.radians(21.8), math.radians(18.43), math.radians(17.5), math.radians(15.5), math.radians(14.04), math.radians(43.6)]
    else:
        ang_pool = [math.radians(26.57), math.radians(22.62), math.radians(20.6), math.radians(18.43), math.radians(15.5), math.radians(14.04), math.radians(11.31), math.radians(9.46)]

    # Target L_goal sweeps tightly below L_cur (down to -0.025 for huge breakthroughs!)
    frac = L_cur - math.floor(L_cur)
    max_drop = 0.024 if frac < 1e-5 else 0.018

    for b in range(B):
        t_a = ang_pool[b % len(ang_pool)] * (1.0 if (b // len(ang_pool)) % 2 == 0 else -1.0)
        th1[b] = float(t_a)
        drop = 0.0015 + (max_drop - 0.0015) * ((b % 8) / 7.0)
        Lg = float(L_cur - drop)
        L_goal[b] = Lg
        H = 0.5 * Lg - 0.48

        if sym == 4:
            nem_mode[b] = 1 if (b % 3 < 2) else 2  # Diamond-Core or Swiss-Cross
            param[b] = float(1.05 + 0.30 * ((b // 3) % 5) / 4.0) if nem_mode[b] == 1 else float(0.28 + 0.22 * ((b // 3) % 5) / 4.0)
            th2[b] = 0.0
            # Fundamental domain Q1 [0.15, H]^2
            xs = rng.uniform(0.15, H, K)
            ys = rng.uniform(0.15, H, K)
            in_t = ((xs + ys) < param[b] * (0.5 * Lg)) if nem_mode[b] == 1 else ((xs < param[b] * 0.5 * Lg) | (ys < param[b] * 0.5 * Lg))
            ts = np.where(in_t, t_a, 0.0) + rng.normal(0.0, 0.14, K)
            z_init[b, 0:3 * K:3] = xs; z_init[b, 1:3 * K:3] = ys; z_init[b, 2:3 * K:3] = ts
            if has_cen:
                z_init[b, 3 * K] = float(t_a)
        elif sym == 2:
            m_pick = b % 3
            if m_pick == 0:
                nem_mode[b] = 3  # Curved Diagonal Ribbon
                param[b] = float(0.38 + 0.36 * ((b // 3) % 5) / 4.0)
                th2[b] = float(rng.uniform(-0.08, 0.08))
            elif m_pick == 1:
                nem_mode[b] = 4  # Parabolic Curved-Arch Vertical Slab (n=842!)
                param[b] = float(0.34 + 0.24 * ((b // 3) % 5) / 4.0)
                th2[b] = float(rng.uniform(-0.08, 0.08))
            else:
                nem_mode[b] = 1  # C2 Diamond
                param[b] = float(1.05 + 0.28 * ((b // 3) % 5) / 4.0)
                th2[b] = 0.0
            xs = rng.uniform(0.10, H, K)
            ys = rng.uniform(-H, H, K)
            ts = rng.choice([0.0, t_a], size=K) + rng.normal(0.0, 0.16, K)
            z_init[b, 0:3 * K:3] = xs; z_init[b, 1:3 * K:3] = ys; z_init[b, 2:3 * K:3] = ts
            if has_cen:
                z_init[b, 3 * K] = float(t_a)
        else:
            if warm_p0 and len(p0) == n:
                # Warm Defect-Teleport directly from incumbent p0 (for stuck Lag>Ref monsters!)
                nem_mode[b] = 7  # bimodal
                th2[b] = -float(t_a)
                param[b] = 0.25
                q = p0.copy()
                amp = 0.02 + 0.16 * ((b % 6) / 5.0)
                q[:, :2] += rng.normal(0.0, amp, (n, 2))
                q[:, 2] += rng.normal(0.0, 1.5 * amp, n)
                z_init[b] = q.ravel().astype(np.float32)
            else:
                nem_mode[b] = 5 if (b % 2 == 0) else 6  # Zero-Seam L-Bend or Asym Dual-L
                param[b] = float(0.08 + 0.36 * ((b // 2) % 5) / 4.0)
                th2[b] = -float(t_a * rng.uniform(0.85, 1.15))
                xs = rng.uniform(-H, H, n)
                ys = rng.uniform(-H, H, n)
                ts = rng.choice([0.0, t_a, th2[b]], size=n) + rng.normal(0.0, 0.16, n)
                z_init[b, 0::3] = xs; z_init[b, 1::3] = ys; z_init[b, 2::3] = ts
    return z_init, L_goal, nem_mode, th1, th2, param


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--B', type=int, default=340)
    ap.add_argument('--hops', type=int, default=140)
    ap.add_argument('--waves', type=int, default=2)
    ap.add_argument('--tier', choices=['1', '2', 'both'], default='both')
    ap.add_argument('--targets', type=int, nargs='*', default=None)
    args = ap.parse_args()

    from scipy.optimize import linprog, OptimizeWarning
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

    from cert_publish import CertifiedBookManager
    from family_bricks import sat_max_overlap, half_extent

    def exact_L(q: np.ndarray) -> float:
        h = half_extent(q[:, 2])
        return max(
            float((q[:, 0] + h).max() - (q[:, 0] - h).min()),
            float((q[:, 1] + h).max() - (q[:, 1] - h).min()),
        )

    bm = CertifiedBookManager()
    # Spawn pure-CPU workers BEFORE CUDA init!
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    _ = [f.result() for f in [pool.submit(os.getpid) for _ in range(args.workers)]]

    from gpu_equivariant_nematic_lp_5090 import GPUEquivariantNematicLpEngine
    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine
    from gpu_engine import normalize_pose, D4BasinSet

    eq_eng = GPUEquivariantNematicLpEngine()
    alm = GPUAlmLbfgsEngine()
    rng = np.random.default_rng(2026121751)

    if args.targets:
        targets = args.targets
    elif args.tier == '1':
        targets = TIER1_TARGETS
    elif args.tier == '2':
        targets = TIER2_MONSTERS
    else:
        targets = TIER1_TARGETS + TIER2_MONSTERS

    print(f'=== GEN 51 EQUIVARIANT NEMATIC Lp + GPU DEFECT-TELEPORT ASSAULT | targets={len(targets)} B={args.B} hops={args.hops} book={bm.path.name} ===', flush=True)

    pending = []
    total_wins = 0

    def bank_elite(n_b: int, gap_v: float, q_b: np.ndarray):
        ELITE_DIR.mkdir(exist_ok=True)
        ef = ELITE_DIR / f'n_{n_b}.npz'
        arrs, gaps = [], []
        if ef.exists():
            try:
                d = np.load(ef)
                arrs = list(d['arrs']); gaps = list(d['gaps'])
            except Exception:
                pass
        bset = D4BasinSet(thresh=0.045)
        for a in arrs:
            bset.add(normalize_pose(a))
        qn = normalize_pose(q_b)
        if bset.is_novel(qn):
            arrs.append(qn); gaps.append(float(gap_v))
            idx = np.argsort(gaps)[:16]
            np.savez_compressed(ef, arrs=np.asarray([arrs[i] for i in idx], np.float64), gaps=np.asarray([gaps[i] for i in idx], np.float64))

    def drain(force=False):
        nonlocal pending, total_wins
        wins = []; still = []
        for fut, nf, tgf in pending:
            if force or fut.done():
                try:
                    nr, bL, bq, tg = fut.result()
                    if bq is not None and bL < float(bm.Ls[nr]) - 1e-8:
                        wins.append((nr, bq, tg))
                except Exception:
                    pass
            else:
                still.append((fut, nf, tgf))
        pending = still
        if wins:
            old_sc = float(bm.worse_score)
            rep = bm.try_certify_and_publish(wins, gen_tag='gen51_eqnlp', cascade_lshell=True, polish_cascade=True)
            if rep is not None:
                total_wins += len(rep['wins'])
                new_sc = float(bm.worse_score)
                with LOG_JSONL.open('a', encoding='utf8') as f:
                    f.write(json.dumps({'ts': time.time(), 'old': old_sc, 'new': new_sc, 'wins': rep['wins'], 'book': bm.path.name}) + '\n')
                print(f'*** [GEN51 WORLD-RECORD WIN!] {old_sc:.12f} -> {new_sc:.12f} (dg={old_sc-new_sc:+.9f}) wins={rep["wins"]} ***', flush=True)

    try:
        for idx_t, n in enumerate(targets, 1):
            if STOP_FILE.exists():
                break
            drain(False)
            while len(pending) >= 24:
                time.sleep(0.15)
                drain(False)
            p0 = normalize_pose(bm.gs[n])
            L_cur = float(bm.Ls[n])
            L_ref = float(bm.ref.get(n, L_cur))
            t0 = time.monotonic()

            # Build modes list: C4 (if n mod 4 in {0,1}), C2, C1 de-novo, and C1 warm Defect-Teleport!
            modes = []
            if n % 4 in (0, 1):
                modes.append((4, False, 0))
            modes.append((2, False, 0))
            modes.append((1, False, 0))
            if L_cur > L_ref + 0.0001 or n >= 250:
                modes.append((1, True, 1))

            surv_poses = []
            min_ov_dt = 999.0
            for sym, warm_flag, skip_m in modes:
                n_w = args.waves if (not warm_flag and n <= 360) else 1
                hops_m = args.hops if n <= 400 else max(45, args.hops // 2)
                for _w in range(n_w):
                    z_in, Lg_a, nm_a, t1_a, t2_a, pr_a = _make_orbit_batch(n, sym, args.B, L_cur, p0, rng, warm_p0=warm_flag)
                    poses, Es, ovs, nbads = eq_eng.run_batch(
                        z_in, n, sym, Lg_a, nm_a, t1_a, t2_a, pr_a,
                        n_hops=hops_m, skip_melt=skip_m, rng=rng,
                    )
                    if len(ovs):
                        min_ov_dt = min(min_ov_dt, float(ovs.min()))
                    rank_sc = ovs + 0.0004 * nbads + 0.08 * np.maximum(0.0, Lg_a - L_cur)
                    for j in np.argsort(rank_sc)[:48]:
                        if np.isfinite(poses[int(j)]).all():
                            surv_poses.append((float(rank_sc[int(j)]), poses[int(j)]))

            surv_poses.sort(key=lambda x: x[0])
            alm_in = [x[1] for x in surv_poses[:170]]
            if not alm_in:
                continue
            p_alm, L_alm, v_alm = alm.polish_two_stage(alm_in, top_f64=170)

            # Stage 2: Iterative Free-Space Defect-Teleport Refinement on Top-24 Stage-1 ALM survivors!
            pr1 = L_alm + 60.0 * np.maximum(0.0, v_alm)
            top_s1 = [p_alm[int(i)] for i in np.argsort(pr1)[:24] if np.isfinite(p_alm[int(i)]).all()]
            if top_s1:
                z_s2 = np.zeros((args.B, 3 * n), dtype=np.float32)
                Lg_s2 = np.zeros(args.B, dtype=np.float32)
                nm_s2 = np.zeros(args.B, dtype=np.int32)
                t1_s2 = np.full(args.B, math.atan(0.5), dtype=np.float32)
                t2_s2 = np.full(args.B, -math.atan(0.5), dtype=np.float32)
                pr_s2 = np.full(args.B, 0.25, dtype=np.float32)
                for b in range(args.B):
                    qb = top_s1[b % len(top_s1)].copy()
                    amp = 0.002 + 0.025 * ((b % 6) / 5.0)
                    qb[:, :2] += rng.normal(0.0, amp, (n, 2))
                    qb[:, 2] += rng.normal(0.0, 1.5 * amp, n)
                    z_s2[b] = qb.ravel().astype(np.float32)
                    Lg_s2[b] = float(L_cur - 0.001 - 0.015 * ((b % 8) / 7.0))
                p_dt2, E_dt2, ov_dt2, nb_dt2 = eq_eng.run_batch(
                    z_s2, n, 1, Lg_s2, nm_s2, t1_s2, t2_s2, pr_s2,
                    n_hops=max(40, args.hops // 2), skip_melt=1, rng=rng,
                )
                idx2 = np.argsort(ov_dt2 + 0.0004 * nb_dt2)[:170]
                p_alm2, L_alm2, v_alm2 = alm.polish_two_stage([p_dt2[int(i)] for i in idx2], top_f64=170)
            else:
                p_alm2, L_alm2, v_alm2 = p_alm, L_alm, v_alm

            scored = []
            for P_set, L_set, V_set in ((p_alm, L_alm, v_alm), (p_alm2, L_alm2, v_alm2)):
                proxy = L_set + 60.0 * np.maximum(0.0, V_set)
                for j in np.argsort(proxy)[:20]:
                    qj = P_set[int(j)]
                    if not np.isfinite(qj).all():
                        continue
                    ov = float(sat_max_overlap(qj))
                    L_inf = exact_L(qj) / max(0.5, 1.0 - max(0.0, ov))
                    scored.append((L_inf, ov, normalize_pose(qj)))
            scored.sort(key=lambda x: x[0])

            best_L = scored[0][0] if scored else 999.0
            bset = D4BasinSet(thresh=0.030)
            n_sub = 0; n_bank = 0
            for L_inf, ov, qn in scored:
                if bset.is_novel(qn):
                    bset.add(qn)
                    if L_inf < L_cur + 0.020 and n_bank < 3:
                        bank_elite(n, L_inf - L_cur, qn)
                        n_bank += 1
                    if L_inf < L_cur + 0.0025 and n_sub < 4:
                        fut = pool.submit(_cpu_polish_job, (n, qn, L_cur, L_ref, 'g51_eqnlp', 18.0))
                        pending.append((fut, n, 'eqnlp'))
                        n_sub += 1
            print(
                f'[{idx_t:2d}/{len(targets)}] n={n:4d} L_cur={L_cur:.6f} (vs_ref={L_cur-L_ref:+.5f}) '
                f'| dt_min_ov={min_ov_dt:.4f} -> alm_L={best_L:.6f} (dL={L_cur-best_L:+.6f}) '
                f'sub={n_sub} bank={n_bank} dt={time.monotonic()-t0:.2f}s | sc={float(bm.worse_score):.9f}',
                flush=True,
            )
    finally:
        drain(True)
        pool.shutdown(wait=True)
        print(f'=== GEN 51 ASSAULT DONE | wins={total_wins} final={float(bm.worse_score):.12f} ===', flush=True)


if __name__ == '__main__':
    main()
