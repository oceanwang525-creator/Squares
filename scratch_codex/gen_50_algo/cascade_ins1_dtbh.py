"""Gen 50 Breakthrough Engine E: Super-Champion `(n-1 -> n)` Void-Insert + L_p Superellipse Melt +
Defect-Teleport Basin-Hopping (`cascade_ins1_dtbh.py`)!

Attacks the largest `(n-1 -> n)` step-jump discontinuities & breakable integer-box frontiers across
`n = 50..1000` (e.g. 132->133 [+24mm], 273->274 [+22mm], 382->383 [+17mm], 241->242 [+13mm],
234->235, 127->128, 491->492, 261->262, 332->333, 499->500, etc.)!
Why this beats legacy `INS1`:
  Legacy `INS1` drops +1 square into a void and runs local ALM/SQP, which immediately jams on the
  0.20-0.45 initial overlap! Our engine instead runs:
    1. Angle-optimized Void-Insertion into top-4 distinct voids of `q[n-1]` (scaled gently to `L_goal`).
    2. Smooth `L_p` Superellipse Homotopy (`q: 1.50 -> 1.18 -> 1.00`, letting the +1 dislocation glide!).
    3. Free-Space Defect-Teleport Basin-Hopping (relocating the highest-stress blocking square to
       the boundary void where the 10-25mm of step-jump slack absorbs it!).
    4. Exact Zero-Bias SAT + Strict Certified-Grade CPU Polish (`SQP + Exact-Hessian IPM + Corner-SOC`)!

Strict CPU-only (`CUDA_VISIBLE_DEVICES=-1`), single-threaded BLAS/HiGHS, <= 4 CPU workers.
"""
from __future__ import annotations
import json, math, os, sys, time, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(r'C:\Users\yefan\.gemini\antigravity\scratch\Squares')
OUT_DIR = ROOT / 'scratch_codex' / 'gen_50_algo'
SEEDS_DIR = OUT_DIR / 'seeds'
for _p in (
    OUT_DIR,
    ROOT / 'scratch_codex' / 'gen_47',
    ROOT / 'scratch_codex' / 'gen_35',
    ROOT / 'scratch_codex' / 'gen_12' / 'sqp',
    ROOT / '.public-merge-inputs',
    ROOT,
    ROOT / '.cert-runtime',
    ROOT / '.optimization-deps',
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, rect_bbox
from test_slab_excision_and_unbiased_lp import run_unbiased_lp_to_sat
from defect_teleport_eqnlp import per_square_sat_stress, find_best_void_in_domain
from deep_dtbh_breakthrough import deep_polish_strict


def _worker_init():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    for _p in (
        OUT_DIR,
        ROOT / 'scratch_codex' / 'gen_47',
        ROOT / 'scratch_codex' / 'gen_35',
        ROOT / 'scratch_codex' / 'gen_12' / 'sqp',
        ROOT / '.public-merge-inputs',
        ROOT,
        ROOT / '.cert-runtime',
        ROOT / '.optimization-deps',
    ):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def find_top_distinct_voids(q: np.ndarray, L: float, k_voids: int = 4) -> list:
    G = 48
    xs = (np.arange(G) + 0.5) * L / G
    ys = (np.arange(G) + 0.5) * L / G
    GX, GY = np.meshgrid(xs, ys)
    grid = np.column_stack([GX.ravel(), GY.ravel()])
    ok = (grid[:, 0] >= 0.52) & (grid[:, 0] <= L - 0.52) & (grid[:, 1] >= 0.52) & (grid[:, 1] <= L - 0.52)
    grid = grid[ok]
    tree = cKDTree(q[:, :2])
    dists, _ = tree.query(grid)
    order = np.argsort(dists)[::-1]
    picked = []
    angles = np.linspace(0.0, math.pi / 2.0, 12, endpoint=False)
    for idx in order:
        px, py = float(grid[idx, 0]), float(grid[idx, 1])
        if all(math.hypot(px - p[0], py - p[1]) > 1.6 for p in picked):
            # Pick best local angle minimizing overlap
            nbrs = tree.query_ball_point([px, py], 1.55)
            sub = q[nbrs] if nbrs else np.zeros((0, 3))
            best_ov, best_a = 1e9, 0.0
            for ang in angles:
                r = 0.5 * (abs(math.cos(ang)) + abs(math.sin(ang)))
                wov = max(0.0, r - px, px + r - L, r - py, py + r - L)
                ov = max(wov, float(sat_max_overlap(np.vstack([sub, [[px, py, ang]]])))) if len(sub) > 0 else wov
                if ov < best_ov:
                    best_ov, best_a = ov, float(ang)
            picked.append((px, py, best_a, best_ov))
            if len(picked) >= k_voids:
                break
    return picked


def solve_ins1_dtbh_worker(task):
    n_tgt, L_inc, L_ref, q_prev, L_prev = task
    t0 = time.perf_counter()
    rng = np.random.default_rng(151007 + n_tgt)

    # Target strictly below incumbent (midway between L_prev and L_inc, or L_inc - 2.5mm!)
    L_goal = min(L_inc - 0.0020, 0.5 * (L_prev + L_inc))
    if L_goal < L_prev + 0.0005:
        L_goal = L_inc - 0.0015

    # Expand q_prev gently to fill [0, L_goal]^2 (gives extra room everywhere BEFORE void insertion!)
    q_exp = q_prev.copy()
    q_exp[:, :2] *= (L_goal / L_prev)
    voids = find_top_distinct_voids(q_exp, L_goal, k_voids=4)

    cands = []
    for vi, (vx, vy, va, vov) in enumerate(voids):
        q0 = np.vstack([q_exp, np.array([[vx, vy, va]])])
        # Stage 1: Smooth L_p Superellipse melt -> Zero-Bias SAT!
        qf, Lf, ovf = run_unbiased_lp_to_sat(
            q0, L_goal, lp_stages=(1.52, 1.24, 1.08), sat_rounds=6, iters_lp=35, iters_sat=85
        )
        cands.append((Lf + 4.0 * ovf, Lf, ovf, qf, f'ins1_lp_v{vi}'))

        # Stage 2: 10 Defect-Teleport Basin-Hopping moves on the melted state!
        q_cur, L_cur, ov_cur = qf.copy(), Lf, ovf
        q_best, L_best, ov_best = qf.copy(), Lf, ovf
        for hop in range(10):
            if ov_best < 1e-5:
                break
            stress, _ = per_square_sat_stress(q_cur, L_goal)
            top_s = np.argsort(stress)[::-1][:min(6, len(q_cur))]
            k_drop = int(rng.choice(top_s))
            # Teleport square k_drop to largest empty void!
            nvx, nvy = find_best_void_in_domain(q_cur, L_goal, 1, np.array([k_drop]), rng)
            q_try = q_cur.copy()
            q_try[k_drop, 0] = nvx
            q_try[k_drop, 1] = nvy
            q_try[k_drop, 2] = float(rng.choice([0.0, va, -va, math.radians(26.5), math.radians(-26.5), math.radians(18.0)]))
            qn, Ln, ovn = run_unbiased_lp_to_sat(
                q_try, L_goal, lp_stages=(1.22,), sat_rounds=4, iters_lp=22, iters_sat=65
            )
            if ovn < ov_cur * 0.99 or (abs(ovn - ov_cur) < 1e-4 and Ln < L_cur):
                q_cur, L_cur, ov_cur = qn, Ln, ovn
            if ovn < ov_best or (abs(ovn - ov_best) < 1e-5 and Ln < L_best):
                q_best, L_best, ov_best = qn.copy(), Ln, ovn
                q_cur, L_cur, ov_cur = qn.copy(), Ln, ovn
        cands.append((L_best + 4.0 * ov_best, L_best, ov_best, q_best, f'ins1_dt_v{vi}'))

    cands.sort(key=lambda x: x[0])

    win_L, win_q, win_tag, win_ov = L_inc, None, '', 1.0
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    saved = 0
    for rank, (sc, Lf, ovf, qf, tag) in enumerate(cands[:3]):
        if ovf < 0.030 and Lf < L_inc + 0.008:
            sp = SEEDS_DIR / f'ins1_n{n_tgt}_r{rank}_L{Lf:.5f}_ov{ovf:.5f}.npz'
            np.savez_compressed(sp, q=qf, n=n_tgt, L_seed=Lf, ov=ovf, L_inc=L_inc, L_ref=L_ref, tag=tag)
            saved += 1
            Lp, qp, ovp = deep_polish_strict(qf, L_inc, L_ref, budget=16.0)
            if qp is not None and ovp < 0.0 and Lp < win_L - 1e-7:
                win_L, win_q, win_tag, win_ov = Lp, qp, tag, ovp
                wp = SEEDS_DIR / f'VERIFIED_WIN_ins1_n{n_tgt}_L{Lp:.6f}.npz'
                np.savez_compressed(wp, q=qp, n=n_tgt, L=Lp, L_inc=L_inc, L_ref=L_ref, tag=tag, ov=ovp)

    b = cands[0]
    return dict(
        n=n_tgt, L_prev=L_prev, L_inc=L_inc, L_ref=L_ref, jump_mm=(L_inc - L_prev) * 1000.0,
        saved=saved,
        best=f'L={b[1]:.5f} ov={b[2]:.5f} ({b[4]})',
        win_L=win_L if win_q is not None else None,
        win_ov=win_ov if win_q is not None else None,
        gain_mm=(L_inc - win_L) * 1000.0 if win_q is not None else 0.0,
        win_tag=win_tag,
        elapsed=round(time.perf_counter() - t0, 2),
    )


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(ROOT / 'optimized-22.061697458093459.csv')
    ref = {int(k): float(v) for k, v in json.loads((ROOT / '.public-merge-inputs' / 'leader_ref.json').read_text(encoding='utf8')).items()}
    donors = {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, W, H = rect_bbox(arr)
        donors[int(n)] = (q, max(float(W), float(H)))

    # Select top-16 biggest (n-1 -> n) step-jumps where n >= 50 and n != m^2 + 1!
    jumps = []
    for n in range(51, 501):
        m = math.isqrt(n - 1)
        if m * m == n - 1:
            continue  # skip m^2 -> m^2+1 jump
        dL = donors[n][1] - donors[n - 1][1]
        if dL > 0.015:
            jumps.append((dL / math.sqrt(n), dL, n))
    jumps.sort(reverse=True)
    # Include both top step-jumps AND key integer frontiers (133, 274, 242, 383) & super-champ successors (235, 128, 492, 262)!
    chosen = []
    for n in [133, 235, 274, 242, 383, 128, 262, 492, 333, 210, 158]:
        if n not in chosen:
            chosen.append(n)
    for _, _, n in jumps:
        if n not in chosen and len(chosen) < 16:
            chosen.append(n)

    tasks = [(n, donors[n][1], ref.get(n, donors[n][1]), donors[n - 1][0], donors[n - 1][1]) for n in chosen]

    print(f'=== ENGINE E: SUPER-CHAMPION (n-1 -> n) VOID-INSERT + L_p MELT + DEFECT-TELEPORT ({len(tasks)} targets, 4 CPU workers) ===', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
        for res in pool.map(solve_ins1_dtbh_worker, tasks):
            results.append(res)
            wstr = f' *** VERIFIED STRICTLY FEASIBLE WIN!! L={res["win_L"]:.6f} (-{res["gain_mm"]:.3f}mm) ov={res["win_ov"]:.2e} via {res["win_tag"]} ***' if res['win_L'] is not None else ''
            print(f'  n={res["n"]:4d} prev={res["L_prev"]:.5f} inc={res["L_inc"]:.5f} (jump=+{res["jump_mm"]:4.1f}mm) | sav={res["saved"]} | '
                  f'{res["best"]} | {res["elapsed"]:5.1f}s{wstr}', flush=True)

    out_json = OUT_DIR / 'engine_e_ins1_dtbh_results.json'
    out_json.write_text(json.dumps(results, indent=2), encoding='utf8')
    wins = [r for r in results if r['win_L'] is not None]
    tot_gain = sum((r['L_inc'] - r['win_L']) / math.sqrt(r['n']) for r in wins)
    print(f'\nENGINE E DONE in {time.perf_counter() - t0:.1f}s | VERIFIED CPU WINS={len(wins)}/{len(results)} | '
          f'SCORE GAIN=-{tot_gain:.6f}', flush=True)


if __name__ == '__main__':
    main()
