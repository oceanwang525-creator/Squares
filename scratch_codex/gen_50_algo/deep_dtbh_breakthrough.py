"""Gen 50 Focused Deep Multi-Start Defect-Teleport Equivariant L_p Basin-Hopping Assault (`deep_dtbh_breakthrough.py`).
Tests whether deeper multi-start Defect-Teleport Basin-Hopping (6-8 starts x 50 hops, ~15s/target on 4 CPU cores)
drives `ov -> 0.000000` and lands STRICTLY FEASIBLE (`sat_max_overlap < 0.0`) WORLD-RECORD BREAKTHROUGHS
right here on pure CPU — proving the exact scaling curve for RTX 5090 B=512 deployment!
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

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, rect_bbox
from equivariant_nematic_lp import init_orbit_points
from defect_teleport_eqnlp import run_defect_teleport_basin_hopping, per_square_sat_stress
from test_slab_excision_and_unbiased_lp import run_unbiased_lp_to_sat
from infeasible_corner_sqp import solve_infeasible_sqp
from corner_soc_sparse import _precision_clearance
from fast_exact_polish import run_sparse_soc_fast
from sqp_ipm_polish import ipm_exact_hessian_polish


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


def deep_polish_strict(q_in: np.ndarray, L_inc: float, L_ref: float, budget: float = 18.0):
    """Strict certified-grade polish returning (L, q, ov) ONLY if ov < 0.0."""
    t0 = time.monotonic()
    qs, L1, ov1 = run_unbiased_lp_to_sat(q_in, L_inc - 0.0008, lp_stages=(), sat_rounds=10, iters_sat=150)
    qc, Lc = None, 1e9
    if ov1 < 1e-9:
        qc, Lc = _precision_clearance(qs)
        if float(sat_max_overlap(qc)) >= 0.0:
            qc, Lc = None, 1e9
    if qc is None and ov1 < 0.045:
        L_tgt = min(L1 - 1e-4, L_inc - 2e-4)
        try:
            q_sqp = solve_infeasible_sqp(qs, L_tgt, steps=60, budget=min(10.0, budget * 0.5), max_rad=0.002, initial_radius=0.0014, finish=False)
            if q_sqp is not None and float(sat_max_overlap(q_sqp)) < 1e-8:
                q_c, L_c = _precision_clearance(q_sqp)
                if float(sat_max_overlap(q_c)) < 0.0:
                    qc, Lc = q_c, float(L_c)
        except Exception:
            pass
    if qc is None:
        return 1e9, None, ov1
    # Exact-Hessian IPM + Fast Corner-SOC!
    if time.monotonic() - t0 < budget - 1.5:
        try:
            _, qp = ipm_exact_hessian_polish(qc, w_base=0.0, h_base=0.0, max_iters=36, do_buckling=True)
            if qp is not None:
                qpc, Lpc = _precision_clearance(qp)
                if float(sat_max_overlap(qpc)) < 0.0 and Lpc < Lc:
                    qc, Lc = qpc, float(Lpc)
        except Exception:
            pass
    rem = budget - (time.monotonic() - t0)
    if Lc < L_inc + 0.005 and rem > 1.0:
        try:
            qsoc = run_sparse_soc_fast(qc, steps=60, budget=min(rem, 10.0), finish=True)
            if qsoc is not None:
                q2, L2 = _precision_clearance(qsoc)
                if float(sat_max_overlap(q2)) < 0.0 and L2 < Lc:
                    qc, Lc = q2, float(L2)
        except Exception:
            pass
    return Lc, qc, float(sat_max_overlap(qc))


def assault_target(task):
    n_tgt, L_inc, L_ref, specs = task
    t0 = time.perf_counter()
    rng = np.random.default_rng(314159 + n_tgt)
    is_int = abs(L_inc - round(L_inc)) < 1e-6

    best_cands = []
    for sym, nmode, th1_d, th2_d, pm, L_goal, n_hops, tag in specs:
        z0 = init_orbit_points(n_tgt, L_goal + 0.12, sym, nmode, math.radians(th1_d), math.radians(th2_d), pm, rng)
        qf, Lf, ovf, ntil = run_defect_teleport_basin_hopping(
            z0, n_tgt, L_goal, sym, nmode, math.radians(th1_d), math.radians(th2_d), pm, n_hops=n_hops, rng=rng
        )
        pen = 0.05 if (is_int and ntil < 12) else 0.0
        best_cands.append((Lf + 4.0 * ovf + pen, Lf, ovf, ntil, qf, tag))

    best_cands.sort(key=lambda x: x[0])

    win_L = L_inc
    win_q = None
    win_tag = ''
    win_ov = 1.0
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    saved = 0

    for rank, (sc, Lf, ovf, ntil, qf, tag) in enumerate(best_cands[:3]):
        if ovf < 0.025 and Lf < L_inc + 0.005 and (ntil >= 12 or not is_int):
            sp = SEEDS_DIR / f'deepdt_n{n_tgt}_r{rank}_L{Lf:.5f}_ov{ovf:.5f}_t{ntil}.npz'
            np.savez_compressed(sp, q=qf, n=n_tgt, L_seed=Lf, ov=ovf, L_inc=L_inc, L_ref=L_ref, tag=tag, n_til=ntil)
            saved += 1
            Lp, qp, ovp = deep_polish_strict(qf, L_inc, L_ref, budget=18.0)
            if qp is not None and ovp < 0.0 and Lp < win_L - 1e-7:
                win_L, win_q, win_tag, win_ov = Lp, qp, f'{tag}(til={ntil})', ovp
                wp = SEEDS_DIR / f'VERIFIED_WIN_deepdt_n{n_tgt}_L{Lp:.6f}.npz'
                np.savez_compressed(wp, q=qp, n=n_tgt, L=Lp, L_inc=L_inc, L_ref=L_ref, tag=win_tag, ov=ovp)

    b = best_cands[0]
    return dict(
        n=n_tgt, L_inc=L_inc, L_ref=L_ref, saved=saved,
        best=f'L={b[1]:.5f} ov={b[2]:.5f} til={b[3]} ({b[5]})',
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
    Ls = {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        _, W, H = rect_bbox(arr)
        Ls[int(n)] = max(float(W), float(H))

    # First check our already-saved dtbh_n133_r0_L11.99766_ov0.0004_t29.npz!
    p133 = sorted(SEEDS_DIR.glob('dtbh_n133_r0_*.npz'))
    if p133:
        d = np.load(p133[0])
        Lp, qp, ovp = deep_polish_strict(d['q'], float(d['L_inc']), float(d['L_ref']), budget=15.0)
        print(f'[DirectCheck n=133 saved seed] L_seed={float(d["L_seed"]):.5f} ov={float(d["ov"]):.5f} -> polished L={Lp:.6f} ov={ovp:.3e} (til={int(d["n_til"])})', flush=True)

    # Focused deep assault on 8 prime targets (including C4 int-breakers 133, 184, 158, 111 + traps 68, 106, 177 + monster 303!)
    tasks = []
    target_list = [133, 158, 184, 68, 105, 106, 177, 303]
    for n in target_list:
        L_inc = Ls[n]; L_ref = ref.get(n, L_inc)
        is_int = abs(L_inc - round(L_inc)) < 1e-6
        L_g = min(L_inc, L_ref) - (0.0030 if is_int else 0.0050)
        can_c4 = (n % 4) in (0, 1)
        specs = []
        if can_c4:
            for th in (17.5, 19.5, 22.0, 24.5, 26.5):
                specs.append((4, 2, -th, 0.0, 0.38, L_g, 50, f'C4x_{th:.1f}'))
                specs.append((4, 1, -th, 0.0, 1.15, L_g, 50, f'C4d_{th:.1f}'))
        else:
            for th in (20.5, 22.5, 24.5, 26.5):
                specs.append((2, 4, -th, -2.0, 0.44, L_g, 42, f'C2v_{th:.1f}'))
                specs.append((2, 3, th, 2.5, 0.50, L_g, 42, f'C2d_{th:.1f}'))
            specs.append((1, 5, -26.565, 0.0, 0.24, L_g, 36, 'C1L_26.6'))
            specs.append((1, 5, -26.565, 0.0, 0.34, L_g, 36, 'C1L_26.6b'))
        tasks.append((n, L_inc, L_ref, specs))

    print(f'=== DEEP MULTI-START DEFECT-TELEPORT ASSAULT ({len(tasks)} targets, 4 CPU workers) ===', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
        for res in pool.map(assault_target, tasks):
            results.append(res)
            wstr = f' *** VERIFIED STRICTLY FEASIBLE WIN!! L={res["win_L"]:.6f} (-{res["gain_mm"]:.3f}mm) ov={res["win_ov"]:.2e} via {res["win_tag"]} ***' if res['win_L'] is not None else ''
            print(f'  n={res["n"]:4d} inc={res["L_inc"]:.5f} ref={res["L_ref"]:.5f} | sav={res["saved"]} | '
                  f'{res["best"]} | {res["elapsed"]:5.1f}s{wstr}', flush=True)

    out_json = OUT_DIR / 'deep_dtbh_results.json'
    out_json.write_text(json.dumps(results, indent=2), encoding='utf8')
    wins = [r for r in results if r['win_L'] is not None]
    tot_gain = sum((r['L_inc'] - r['win_L']) / math.sqrt(r['n']) for r in wins)
    print(f'\nDEEP DTBH DONE in {time.perf_counter() - t0:.1f}s | VERIFIED CPU WINS={len(wins)}/{len(results)} | '
          f'SCORE GAIN=-{tot_gain:.6f}', flush=True)


if __name__ == '__main__':
    main()
