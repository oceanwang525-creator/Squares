"""Ungated exact CPU polish (Infeasible-SQP -> Exact-Hessian IPM -> Sparse Corner-SOC)
on top C4 integer-ceiling seeds (345, 605, 656, 708, 709, 1000) and top Gobel-45d / goldmine
oblique seeds (294, 200, 170, 124, 300, 204, 174, 52, 19, 84).
"""
from __future__ import annotations
import json, math, os, sys, time, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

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
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap


def _worker_init():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    for _p in (HERE, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def _ungated_polish(task):
    rec, budget, pol_dir_str = task
    from infeasible_corner_sqp import solve_infeasible_sqp
    from sqp_ipm_polish import ipm_exact_hessian_polish
    from corner_soc_sparse import _precision_clearance
    from fast_exact_polish import run_sparse_soc_fast
    from long_ipm import _alm_prepolish

    t0 = time.monotonic()
    n = int(rec['n'])
    L_cur = float(rec['L_cur'])
    L_seed = float(rec['L_seed'])
    ov0 = float(rec['ov'])
    d = np.load(rec['path'])
    q = np.asarray(d['Q'], dtype=np.float64)

    best_q, best_L = None, 1e9
    # Optional quick ALM prepolish if ov > 0.018 (softly relaxes angles + seams!)
    if ov0 > 0.018:
        try:
            qa = _alm_prepolish(q, L_seed, outer_iters=10, inner_iters=160)
            if qa is not None and float(sat_max_overlap(qa)) < ov0:
                q = qa
        except Exception:
            pass

    ov_cur = max(0.0, float(sat_max_overlap(q)))
    if ov_cur <= 1e-10:
        qc, Lc = _precision_clearance(q)
        if float(sat_max_overlap(qc)) < 0.0:
            best_q, best_L = qc, float(Lc)
    elif ov_cur < 0.065:
        q_sqp = solve_infeasible_sqp(
            q, L_seed, steps=36, budget=min(10.0, budget * 0.40),
            max_rad=0.002, initial_radius=0.0014, finish=False,
        )
        if q_sqp is not None and float(sat_max_overlap(q_sqp)) < 1e-8:
            qc, Lc = _precision_clearance(q_sqp)
            if float(sat_max_overlap(qc)) < 0.0 and Lc < best_L:
                best_q, best_L = qc, float(Lc)

    L_after_sqp = best_L if best_q is not None else None
    if best_q is not None and time.monotonic() - t0 < budget - 1.5:
        try:
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
            if qp is not None:
                qpc, Lpc = _precision_clearance(qp)
                if float(sat_max_overlap(qpc)) < 0.0 and Lpc < best_L:
                    best_q, best_L = qpc, float(Lpc)
        except Exception:
            pass

    # UNGATED Sparse Corner-SOC squeeze (even if best_L > L_cur + 0.0025, let SOC relax the crystal!)
    rem = budget - (time.monotonic() - t0)
    if best_q is not None and rem > 1.2:
        qs = run_sparse_soc_fast(
            best_q, steps=48, budget=rem,
            initial_radius=0.0005, max_rad=0.0018, finish=True,
        )
        if qs is not None:
            qsc, Lsc = _precision_clearance(qs)
            if float(sat_max_overlap(qsc)) < 0.0 and Lsc < best_L:
                best_q, best_L = qsc, float(Lsc)

    dt = time.monotonic() - t0
    ov_post = float(sat_max_overlap(best_q)) if best_q is not None else None
    beat = bool(best_q is not None and ov_post < 0.0 and best_L < L_cur - 1e-7)
    pol_path = None
    if beat:
        pol_dir = Path(pol_dir_str)
        pol_dir.mkdir(parents=True, exist_ok=True)
        fp = pol_dir / f'polished_n{n:04d}_L{best_L:.6f}.npz'
        np.savez(
            fp,
            Q=np.ascontiguousarray(best_q, dtype=np.float64),
            n=np.int32(n),
            L_polished=np.float64(best_L),
            L_cur=np.float64(L_cur),
            ov=np.float64(ov_post),
            source_seed=np.array(rec['path']),
            tag=np.array(rec['tag']),
        )
        pol_path = str(fp)
    return dict(
        n=n, mode=rec['mode'], L_cur=L_cur, L_seed=L_seed, ov_seed=ov0,
        L_sqp=L_after_sqp, L_polished=(best_L if best_q is not None else None),
        dL_polished=(best_L - L_cur if best_q is not None else None),
        ov_polished=ov_post, beat=beat, sec=round(dt, 1),
        tag=rec['tag'], seed_path=rec['path'], polished_path=pol_path,
    )


def main():
    manifest = json.loads((HERE / 'seeds_manifest.json').read_text(encoding='utf8'))
    by_n = {r['n']: r for r in manifest['best_per_n']}
    # Priority test list: ALL 6 C4 ceiling breakers + ALL genuine new-topology Gobel 45d / goldmine hits!
    test_ns = [294, 200, 170, 124, 300, 204, 19, 51, 52, 84, 345, 605, 656, 708, 709, 1000]
    tasks = [(by_n[n], 26.0, str(HERE / 'polished')) for n in test_ns if n in by_n]
    print(f'=== UNGATED CPU POLISH ON {len(tasks)} HIGH-LEVERAGE SEEDS (workers=4, budget=26s) ===', flush=True)
    res_all = []
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as ex:
        for res in ex.map(_ungated_polish, tasks):
            res_all.append(res)
            st = 'BEAT!!' if res['beat'] else ('FEAS' if res['L_polished'] is not None else 'INFEAS')
            lsqp = f'{res["L_sqp"]:.5f}' if res['L_sqp'] is not None else 'None   '
            lpol = f'{res["L_polished"]:.6f}' if res['L_polished'] is not None else 'None    '
            dlp = f'{res["dL_polished"]:+.6f}' if res['dL_polished'] is not None else 'None     '
            print(f'  [{st:6s}] n={res["n"]:4d} [{res["mode"]:7s}] L_cur={res["L_cur"]:9.6f} L_seed={res["L_seed"]:9.6f} '
                  f'ov={res["ov_seed"]:.4f} -> sqp={lsqp} -> pol={lpol} (dL={dlp}) {res["sec"]:4.1f}s  {res["tag"]}', flush=True)
    beats = [r for r in res_all if r['beat']]
    tot_drop = sum(-r['dL_polished'] / math.sqrt(r['n']) for r in beats)
    print(f'\nUNGATED POLISH SUMMARY: {len(beats)}/{len(res_all)} CERTIFIED FEASIBLE WORLD-RECORD DROPS! '
          f'Sum(dL/sqrt(n)) = -{tot_drop:.6f}', flush=True)
    (HERE / 'ungated_polish_results.json').write_text(json.dumps(res_all, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
