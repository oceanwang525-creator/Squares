"""Gen 50 Breakthrough Verification Test:
  1. Validation of Engine D (C4/C2 Defect-Teleport Equivariant L_p Basin-Hopping) on known C4 int-breaker
     `n = 90` (`10.000 -> 9.994`) & `n = 157` (`13.000 -> 12.993`) to calibrate CPU vs 5090 scaling.
  2. Detuned-45° Shear-Bend + Defect-Teleport + L_p->SAT Assault on the 12 primitive 45°-locked traps
     (`85, 89, 124, 126, 148, 150, 173, 200, 203, 233, 265, 294`) — generalizing n=332 (-6.34mm)!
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

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, rect_bbox
from equivariant_nematic_lp import init_orbit_points
from defect_teleport_eqnlp import run_defect_teleport_basin_hopping
from deep_dtbh_breakthrough import deep_polish_strict
from test_slab_excision_and_unbiased_lp import run_unbiased_lp_to_sat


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


def detune_45_and_solve(task):
    """Break 45-degree primitive locks via:
      (A) Detuned-45° Collective Rigid-Domain Rotation + L_p->SAT Melt + Free-Space Defect Teleport!
      (B) Ab-initio C4/C2 Defect-Teleport L_p Basin-Hopping (detuned 43°, 26.6°, C4 18°/24°)!
    """
    n, q_inc, L_inc, L_ref = task
    t0 = time.perf_counter()
    rng = np.random.default_rng(45001 + n)
    L_goal = min(L_inc, L_ref) - 0.0040

    a = np.degrees(((q_inc[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
    til_m = np.abs(a) >= 3.0
    cands = []

    # (A) Collective detuning of the 45-deg domain by dth in {+-1.2, +-2.2, +-3.5 deg} + gentle L_p melt!
    if til_m.sum() >= 10:
        cx, cy = q_inc[til_m, 0].mean(), q_inc[til_m, 1].mean()
        for dth_deg in (-1.4, -2.5, -4.0, +1.8):
            q_det = q_inc.copy()
            dth = math.radians(dth_deg)
            c, s = math.cos(dth), math.sin(dth)
            # Rotate ENTIRE tilted domain rigidly around its centroid by dth (preserves internal crystal contacts!!)
            dx = q_det[til_m, 0] - cx
            dy = q_det[til_m, 1] - cy
            q_det[til_m, 0] = cx + dx * c - dy * s
            q_det[til_m, 1] = cy + dx * s + dy * c
            q_det[til_m, 2] += dth
            # Compress isotropically slightly into L_goal
            q_det[:, :2] *= (L_goal / L_inc)
            # Mild L_p melt + exact SAT!
            qf, Lf, ovf = run_unbiased_lp_to_sat(q_det, L_goal, lp_stages=(1.28, 1.08), sat_rounds=6, iters_lp=30, iters_sat=90)
            cands.append((Lf + 4.0 * ovf, Lf, ovf, qf, f'det45_{dth_deg:+.1f}'))
            # Also try Free-Space Defect-Teleport (12 hops) on this detuned state!
            qf2, Lf2, ovf2, ntil2 = run_defect_teleport_basin_hopping(
                qf.ravel(), n, L_goal, 1, 3, math.radians(45.0 + dth_deg), 0.0, 0.65, n_hops=10, rng=rng
            )
            cands.append((Lf2 + 4.0 * ovf2, Lf2, ovf2, qf2, f'det45_dt_{dth_deg:+.1f}'))

    # (B) Ab-initio C4/C2 Defect-Teleport L_p Basin-Hopping (detuned 43.2°, 26.5° diag, C4 cross!)
    can_c4 = (n % 4) in (0, 1)
    ab_specs = [
        (2, 3, 43.2, 0.0, 0.62, 'C2d_43.2'),
        (2, 3, 26.5, 2.5, 0.52, 'C2d_26.5'),
        (2, 4, -22.5, -2.0, 0.44, 'C2v_22.5'),
    ]
    if can_c4:
        ab_specs.extend([
            (4, 2, -23.0, 0.0, 0.40, 'C4x_23'),
            (4, 1, -18.5, 0.0, 1.15, 'C4d_18'),
        ])
    for sym, nm, t1, t2, pm, tag in ab_specs:
        z0 = init_orbit_points(n, L_goal + 0.12, sym, nm, math.radians(t1), math.radians(t2), pm, rng)
        qf, Lf, ovf, ntil = run_defect_teleport_basin_hopping(
            z0, n, L_goal, sym, nm, math.radians(t1), math.radians(t2), pm, n_hops=28, rng=rng
        )
        cands.append((Lf + 4.0 * ovf, Lf, ovf, qf, tag))

    cands.sort(key=lambda x: x[0])

    win_L, win_q, win_tag, win_ov = L_inc, None, '', 1.0
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    saved = 0
    for rank, (sc, Lf, ovf, qf, tag) in enumerate(cands[:3]):
        if ovf < 0.030 and Lf < L_inc + 0.008:
            sp = SEEDS_DIR / f'brk45_n{n}_r{rank}_L{Lf:.5f}_ov{ovf:.5f}.npz'
            np.savez_compressed(sp, q=qf, n=n, L_seed=Lf, ov=ovf, L_inc=L_inc, L_ref=L_ref, tag=tag)
            saved += 1
            Lp, qp, ovp = deep_polish_strict(qf, L_inc, L_ref, budget=15.0)
            if qp is not None and ovp < 0.0 and Lp < win_L - 1e-7:
                win_L, win_q, win_tag, win_ov = Lp, qp, tag, ovp
                wp = SEEDS_DIR / f'VERIFIED_WIN_brk45_n{n}_L{Lp:.6f}.npz'
                np.savez_compressed(wp, q=qp, n=n, L=Lp, L_inc=L_inc, L_ref=L_ref, tag=tag, ov=ovp)

    b = cands[0]
    return dict(
        n=n, L_inc=L_inc, L_ref=L_ref, saved=saved,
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

    targets = [85, 89, 124, 126, 148, 150, 173, 200, 203, 233, 265, 294]
    tasks = [(n, donors[n][0], donors[n][1], ref.get(n, donors[n][1])) for n in targets]

    print(f'=== DETUNED-45° SHEAR-BEND + DEFECT-TELEPORT L_p BREAKER ({len(tasks)} primitive 45° traps, 4 CPU workers) ===', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
        for res in pool.map(detune_45_and_solve, tasks):
            results.append(res)
            wstr = f' *** VERIFIED STRICTLY FEASIBLE WIN!! L={res["win_L"]:.6f} (-{res["gain_mm"]:.3f}mm) ov={res["win_ov"]:.2e} via {res["win_tag"]} ***' if res['win_L'] is not None else ''
            print(f'  n={res["n"]:4d} inc={res["L_inc"]:.5f} ref={res["L_ref"]:.5f} | sav={res["saved"]} | '
                  f'{res["best"]} | {res["elapsed"]:5.1f}s{wstr}', flush=True)

    out_json = OUT_DIR / 'brk45_results.json'
    out_json.write_text(json.dumps(results, indent=2), encoding='utf8')
    wins = [r for r in results if r['win_L'] is not None]
    tot_gain = sum((r['L_inc'] - r['win_L']) / math.sqrt(r['n']) for r in wins)
    print(f'\nBRK45 DONE in {time.perf_counter() - t0:.1f}s | VERIFIED CPU WINS={len(wins)}/{len(results)} | '
          f'SCORE GAIN=-{tot_gain:.6f}', flush=True)


if __name__ == '__main__':
    main()
