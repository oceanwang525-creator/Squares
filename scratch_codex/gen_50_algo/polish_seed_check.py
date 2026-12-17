"""Quick exact polish check on saved seeds (pure CPU, single-threaded)."""
from __future__ import annotations
import os, sys, time, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path

ROOT = Path(r'C:\Users\yefan\.gemini\antigravity\scratch\Squares')
for _p in (
    ROOT / 'scratch_codex' / 'gen_50_algo',
    ROOT / 'scratch_codex' / 'gen_47',
    ROOT / 'scratch_codex' / 'gen_12' / 'sqp',
    ROOT / '.public-merge-inputs',
    ROOT,
    ROOT / '.cert-runtime',
    ROOT / '.optimization-deps',
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, rect_bbox
from test_slab_excision_and_unbiased_lp import run_unbiased_lp_to_sat
from infeasible_corner_sqp import solve_infeasible_sqp
from corner_soc_sparse import _precision_clearance
from fast_exact_polish import run_sparse_soc_fast
from sqp_ipm_polish import ipm_exact_hessian_polish


def main():
    p = sorted((ROOT / 'scratch_codex' / 'gen_50_algo' / 'seeds').glob('exc_n530*.npz'))[0]
    d = np.load(p)
    q = d['q']
    L_inc = float(d['L_inc'])
    L_ref = float(d['L_ref'])
    print(f'Loaded n={len(q)} L_seed={float(d["L_seed"]):.6f} ov={float(d["ov"]):.6f} inc={L_inc:.6f} ref={L_ref:.6f}', flush=True)

    for Lt in (23.5220, 23.5200, 23.5175, 23.5150):
        qs, Ls, ovs = run_unbiased_lp_to_sat(q, Lt, lp_stages=(), sat_rounds=10, iters_sat=140)
        print(f'  SAT@Lt={Lt:.4f} -> L={Ls:.6f} ov={ovs:.7f}', flush=True)
        if ovs < 0.0005:
            q_sqp = solve_infeasible_sqp(qs, Ls + 0.001, steps=45, budget=12.0, max_rad=0.0025, initial_radius=0.0018, finish=True)
            if q_sqp is not None:
                qc, Lc = _precision_clearance(q_sqp)
                ovc = float(sat_max_overlap(qc))
                print(f'    SQP FEASIBLE!! L={Lc:.6f} ov={ovc:.3e} (gain={(L_inc-Lc)*1000:+.4f}mm, vsRef={(Lc-L_ref)*1000:+.4f}mm)', flush=True)
                if ovc < 0.0:
                    _, qp = ipm_exact_hessian_polish(qc, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
                    if qp is not None:
                        qpc, Lpc = _precision_clearance(qp)
                        if float(sat_max_overlap(qpc)) < 0.0 and Lpc < Lc:
                            qc, Lc = qpc, float(Lpc)
                    qsoc = run_sparse_soc_fast(qc, steps=50, budget=20.0, finish=True)
                    if qsoc is not None:
                        q2, L2 = _precision_clearance(qsoc)
                        if float(sat_max_overlap(q2)) < 0.0 and L2 < Lc:
                            qc, Lc = q2, float(L2)
                    print(f'    FINAL POLISHED!! L={Lc:.6f} ov={float(sat_max_overlap(qc)):.3e} (gain={(L_inc-Lc)*1000:+.4f}mm, vsRef={(Lc-L_ref)*1000:+.4f}mm)', flush=True)
                    if Lc < L_inc:
                        outp = ROOT / 'scratch_codex' / 'gen_50_algo' / 'seeds' / f'VERIFIED_WIN_n530_L{Lc:.6f}.npz'
                        np.savez_compressed(outp, q=qc, n=530, L=Lc, L_inc=L_inc, L_ref=L_ref, ov=float(sat_max_overlap(qc)))
                        print(f'    SAVED VERIFIED WIN -> {outp}', flush=True)
        elif ovs < 0.015:
            q_sqp = solve_infeasible_sqp(qs, Ls + 0.004, steps=45, budget=12.0, max_rad=0.0025, initial_radius=0.0018, finish=False)
            if q_sqp is not None:
                qc, Lc = _precision_clearance(q_sqp)
                print(f'    SQP FEASIBLE (from ov={ovs:.4f})!! L={Lc:.6f} ov={float(sat_max_overlap(qc)):.3e} (gain={(L_inc-Lc)*1000:+.4f}mm)', flush=True)


if __name__ == '__main__':
    main()
