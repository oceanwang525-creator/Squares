"""Inspect and deeply polish the top Engine A `(p, q)` surgery seeds (no swallowed exceptions!)."""
from __future__ import annotations
import os, sys, warnings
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
    sdir = ROOT / 'scratch_codex' / 'gen_50_algo' / 'seeds'
    files = sorted(sdir.glob('pq_n*.npz'))
    # Pick best (lowest L + 2*ov) per n
    by_n = {}
    for f in files:
        d = np.load(f)
        n = int(d['n']); Ls = float(d['L_seed']); ov = float(d['ov'])
        if n not in by_n or (Ls + 2*ov) < by_n[n][0]:
            by_n[n] = (Ls + 2*ov, f, d)

    for n in sorted(by_n):
        _, f, d = by_n[n]
        q = d['q']; Ls = float(d['L_seed']); ov = float(d['ov']); L_inc = float(d['L_inc']); L_ref = float(d['L_ref'])
        tag = str(d['tag'])
        if ov > 0.015:
            continue
        print(f'\n=== n={n} ({tag}) L_seed={Ls:.6f} ov={ov:.6f} inc={L_inc:.6f} ref={L_ref:.6f} ===', flush=True)
        # 1) Deep zero-bias SAT at L_inc - 0.0005 first to crush ov -> 0!
        qs, L1, ov1 = run_unbiased_lp_to_sat(q, L_inc - 0.0005, lp_stages=(), sat_rounds=10, iters_sat=150)
        print(f'  DeepSAT(@inc-0.5mm): L={L1:.6f} ov={ov1:.7f}', flush=True)
        if ov1 < 1e-9:
            qc, Lc = _precision_clearance(qs)
            print(f'  DIRECT FEASIBLE!! L={Lc:.6f} ov={float(sat_max_overlap(qc)):.3e} gain={(L_inc-Lc)*1000:+.4f}mm', flush=True)
        else:
            # Try SQP with L_target = L_inc - 0.0002 (NOT below L1 if L1 < L_inc!)
            # Note: solve_infeasible_sqp requires target < L_current? Let's check!
            L_tgt = min(L1 - 1e-4, L_inc - 1e-4)
            try:
                q_sqp = solve_infeasible_sqp(qs, L_tgt, steps=50, budget=12.0, max_rad=0.002, initial_radius=0.0014, finish=True)
                if q_sqp is not None:
                    qc, Lc = _precision_clearance(q_sqp)
                    ovc = float(sat_max_overlap(qc))
                    print(f'  SQP -> L={Lc:.6f} ov={ovc:.3e} (gain vs inc={(L_inc-Lc)*1000:+.4f}mm, vs ref={(Lc-L_ref)*1000:+.4f}mm)', flush=True)
                    if ovc < 0.0:
                        _, qp = ipm_exact_hessian_polish(qc, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
                        if qp is not None:
                            qpc, Lpc = _precision_clearance(qp)
                            if float(sat_max_overlap(qpc)) < 0.0 and Lpc < Lc:
                                qc, Lc = qpc, float(Lpc)
                        qsoc = run_sparse_soc_fast(qc, steps=50, budget=15.0, finish=True)
                        if qsoc is not None:
                            q2, L2 = _precision_clearance(qsoc)
                            if float(sat_max_overlap(q2)) < 0.0 and L2 < Lc:
                                qc, Lc = q2, float(L2)
                        print(f'  FINAL POLISHED: L={Lc:.6f} ov={float(sat_max_overlap(qc)):.3e} (gain vs inc={(L_inc-Lc)*1000:+.4f}mm, vs ref={(Lc-L_ref)*1000:+.4f}mm)', flush=True)
                        if Lc < L_inc - 1e-7:
                            wp = sdir / f'VERIFIED_WIN_pq_n{n}_L{Lc:.6f}.npz'
                            np.savez_compressed(wp, q=qc, n=n, L=Lc, L_inc=L_inc, L_ref=L_ref, tag=tag, ov=float(sat_max_overlap(qc)))
                            print(f'  *** SAVED STRICTLY FEASIBLE WIN -> {wp} ***', flush=True)
                else:
                    print(f'  SQP returned None (L_tgt={L_tgt:.6f})', flush=True)
            except Exception as e:
                print(f'  SQP exception: {e}', flush=True)


if __name__ == '__main__':
    main()
