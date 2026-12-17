"""Gen 49B: Minkowski Rounded-Square Homotopy (r: 0.24 -> 0.004 -> 0) World-Record Nucleator for n=50..300.

Specifically designed to shatter Class-2 basins where local perturbation / König crossover from p0
cannot escape:
  - All 59 Gobel 45-deg locked groups (f in {0.5355, 0.6569, 0.7071, 0.7782})
  - All 5 untouched 0.8229 ((sqrt(7)-1)/2) twin-pair clones (53, 106, 151, 177, 266)
  - High-leverage n=50..300 At/Below-Ref goldmines & C4 integer-ceiling breakers (133, 242, 274)

Pipeline per target (~1.2s GPU for B=512 x 4 waves = 2,048 de-novo nucleations!):
  De-novo Liquid / Sheared-Brick / C4-Diamond seeds
    -> GPURoundedHomotopyEngine (r: 0.24 -> 0.16 -> 0.09 -> 0.04 -> 0.015 -> 0.004, B=512)
    -> GPUAlmLbfgsEngine.polish_two_stage (B=170 exact 4-corner FP64)
    -> async 12-CPU fast_exact_polish -> CertifiedBookManager (1000x2 dual cert + L-shell cascade!)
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
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
for _p in (HERE, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

STOP_FILE = ROOT / 'STOP_CODEX.txt'
ELITE_DIR = ROOT / '.elite_archive'
LOG_JSONL = HERE / 'homotopy_gen49b_events.jsonl'

GOLDMINE_LOW_N = [
    # 0.8229 clones + top low-n At/Below-Ref goldmines + Gobel 45-deg locks + integer breakers
    53, 106, 151, 177, 266,
    51, 66, 68, 86, 89, 101, 103, 105, 122, 124, 125,
    133, 145, 147, 150, 170, 173, 174, 175, 197, 199,
    201, 203, 232, 242, 258, 264, 274, 303, 327, 341, 345, 383,
]


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for _p in (HERE, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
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


def _gen_homotopy_batch(
    n: int, B: int, L_inc: float, p0: np.ndarray, rng: np.random.Generator
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Generate B genuinely de-novo diverse seeds (zero 45-deg Gobel trap!)."""
    ang_bank = [
        math.atan(0.5), math.atan(1.0 / 3.0), math.atan(0.25), math.atan(0.4),
        math.radians(23.5), math.radians(24.6), math.radians(17.7), math.radians(43.6),
    ]
    pos_list: List[np.ndarray] = []
    L_init = np.zeros(B, dtype=np.float32)
    th_arr = np.zeros(B, dtype=np.float32)
    nm_arr = np.zeros(B, dtype=np.int32)

    for b in range(B):
        t_ang = ang_bank[b % len(ang_bank)] * (1.0 if (b // len(ang_bank)) % 2 == 0 else -1.0)
        th_arr[b] = float(t_ang)
        L0 = float(L_inc + 0.16 + 0.28 * ((b % 8) / 7.0))
        L_init[b] = L0
        H = 0.5 * L0 - 0.45
        mode = b % 4
        if mode == 0:
            # Pure random liquid with oblique rational nematic bias
            nm_arr[b] = 1 if (b % 8 < 4) else 2
            q = np.empty((n, 3), dtype=np.float64)
            q[:, :2] = rng.uniform(-H, H, (n, 2))
            q[:, 2] = rng.choice([0.0, t_ang], size=n) + rng.normal(0, 0.22, n)
        elif mode == 1:
            # C4-symmetric diamond-core + 4-corner ortho pinwheel liquid
            nm_arr[b] = 1
            K = n // 4
            rem = n - 4 * K
            q = np.zeros((n, 3), dtype=np.float64)
            pts = rng.uniform(0.1, H, (K, 2))
            in_dia = (pts[:, 0] + pts[:, 1]) < 1.15 * (0.5 * L0)
            angs = np.where(in_dia, t_ang, 0.0) + rng.normal(0, 0.12, K)
            for k in range(K):
                x, y, a = pts[k, 0], pts[k, 1], angs[k]
                q[4 * k + 0] = (x, y, a)
                q[4 * k + 1] = (-y, x, a)
                q[4 * k + 2] = (-x, -y, a)
                q[4 * k + 3] = (y, -x, a)
            for r in range(rem):
                q[4 * K + r] = (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), t_ang)
            q[:, :2] += rng.normal(0, 0.06, (n, 2))
        elif mode == 2:
            # Zero-Seam 26.6d L-Bend OR Diagonal-Ribbon seed (n=234 / n=491 archetype!)
            nm_arr[b] = 1
            q = np.empty((n, 3), dtype=np.float64)
            q[:, :2] = rng.uniform(-H, H, (n, 2))
            if (b // 4) % 2 == 0:
                in_t = (q[:, 0] > 0.10 * L0) | (q[:, 1] < -0.10 * L0)
            else:
                in_t = np.abs(q[:, 0] + q[:, 1]) < 0.28 * L0
            q[:, 2] = np.where(in_t, t_ang, 0.0) + rng.normal(0, 0.15, n)
        else:
            # Deeply melted & sheared incumbent (breaks Gobel 45-deg symmetry!)
            nm_arr[b] = 2
            q = p0.copy()
            sh = float(rng.uniform(-0.08, 0.08))
            q[:, 0] += sh * q[:, 1]
            q[:, :2] += rng.normal(0, 0.35, (n, 2))
            q[:, 2] = np.where(rng.random(n) < 0.5, t_ang, q[:, 2]) + rng.normal(0, 0.30, n)
        pos_list.append(q)
    return pos_list, L_init, th_arr, nm_arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--waves', type=int, default=4)
    ap.add_argument('--B', type=int, default=512)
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
    # Spawn pure-CPU workers BEFORE CUDA init (ZERO VRAM leak!)
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    _ = [f.result() for f in [pool.submit(os.getpid) for _ in range(args.workers)]]

    from gpu_rounded_homotopy_5090 import GPURoundedHomotopyEngine
    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine
    from gpu_engine import normalize_pose, D4BasinSet

    hom = GPURoundedHomotopyEngine()
    alm = GPUAlmLbfgsEngine()
    rng = np.random.default_rng(2026121749)

    targets = args.targets if args.targets else GOLDMINE_LOW_N
    print(f'=== GEN 49B ROUNDED-SQUARE HOMOTOPY GOLDMINE | targets={len(targets)} waves={args.waves} B={args.B} book={bm.path.name} ===', flush=True)

    pending = []
    total_wins = 0

    def drain(force=False):
        nonlocal pending, total_wins
        wins = []
        still = []
        for fut, n_f, tg_f in pending:
            if force or fut.done():
                try:
                    nr, bL, bq, tg = fut.result()
                    if bq is not None and bL < float(bm.Ls[nr]) - 1e-8:
                        wins.append((nr, bq, tg))
                except Exception:
                    pass
            else:
                still.append((fut, n_f, tg_f))
        pending = still
        if wins:
            old_sc = float(bm.worse_score)
            rep = bm.try_certify_and_publish(wins, gen_tag='gen49b_hom', cascade_lshell=True, polish_cascade=True)
            if rep is not None:
                total_wins += len(rep['wins'])
                new_sc = float(bm.worse_score)
                with LOG_JSONL.open('a', encoding='utf8') as f:
                    f.write(json.dumps({'ts': time.time(), 'old': old_sc, 'new': new_sc, 'wins': rep['wins']}) + '\n')
                print(f'*** [GEN49B HOMOTOPY WIN!] {old_sc:.12f} -> {new_sc:.12f} wins={rep["wins"]} ***', flush=True)

    try:
        for n in targets:
            if STOP_FILE.exists():
                break
            drain(False)
            p0 = normalize_pose(bm.gs[n])
            L_inc = float(bm.Ls[n])
            L_ref = float(bm.ref.get(n, L_inc))
            t0 = time.monotonic()

            all_top = []
            for w in range(args.waves):
                if STOP_FILE.exists():
                    break
                seeds, L_init, th_a, nm_a = _gen_homotopy_batch(n, args.B, L_inc, p0, rng)
                p_hom, L_hom = hom.run_homotopy(
                    seeds, L_init, th_a, nm_a,
                    r_stages=(0.24, 0.16, 0.09, 0.04, 0.015, 0.004),
                    pw_stages=(35.0, 110.0, 350.0, 1200.0, 3500.0, 9000.0),
                    nw_stages=(0.24, 0.15, 0.08, 0.03, 0.0, 0.0),
                    steps_per_stage=130, L_weight=1.0,
                )
                idx = np.argsort(L_hom)[:170]
                p_alm, L_alm, v_alm = alm.polish_two_stage([p_hom[int(i)] for i in idx], top_f64=170)
                proxy = L_alm + 60.0 * np.maximum(0.0, v_alm)
                for j in np.argsort(proxy)[:12]:
                    qj = p_alm[int(j)]
                    if not np.isfinite(qj).all():
                        continue
                    ov = float(sat_max_overlap(qj))
                    L_inf = exact_L(qj) / max(0.5, 1.0 - max(0.0, ov))
                    all_top.append((L_inf, normalize_pose(qj)))

            all_top.sort(key=lambda x: x[0])
            bset = D4BasinSet(thresh=0.030)
            n_sub = 0
            best_L = all_top[0][0] if all_top else 999.0
            for L_inf, qn in all_top:
                if bset.is_novel(qn):
                    bset.add(qn)
                    if L_inf < L_inc + 0.0035 and n_sub < 4:
                        fut = pool.submit(_cpu_polish_job, (n, qn, L_inc, L_ref, 'g49b_hom', 14.0))
                        pending.append((fut, n, 'hom'))
                        n_sub += 1
                    if n_sub >= 4:
                        break
            print(f'[HOM n={n:3d}] L_inc={L_inc:.6f} best_hom_L={best_L:.6f} (dL={L_inc-best_L:+.5f}) sub={n_sub} dt={time.monotonic()-t0:.2f}s | sc={float(bm.worse_score):.9f}', flush=True)
    finally:
        drain(True)
        pool.shutdown(wait=True)
        print(f'=== GEN 49B DONE | wins={total_wins} final={float(bm.worse_score):.12f} ===', flush=True)


if __name__ == '__main__':
    main()
