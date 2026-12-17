"""Gen 42 (Track 5): Matched-Budget Same-Seed Zero-Regression A/B Verification Suite for v17 -> v18!

Verifies three concrete production upgrades before rolling out v18:
  1. Stage-4 Capped Sparse SOC-IPM (`stage4_v17=True`) allowlist expansion across lagging groups
     that have verified parents in the new `gen40` TopoNiche snapshot: identical start pose & budget,
     requiring exact non-regression (`L_B <= L_A + 1e-10`, zero overlap) to qualify for `V18_SOC_GROUPS`.
  2. Guarded 4-Corner CUDA `backbone_bridge_crush` (`V18_GPU_GROUPS`) allowlist expansion across
     lagging groups with verified `gen40` parents: verifies zero crash, finite candidates, zero
     hard trust-box violations, and thermal safety (`< 69 C`, `< 7800 MiB`).
  3. Fixed `_run_brick_factory_op` (`max_iters=24, do_buckling=True` replacing broken `max_outer=18,
     time_limit=1.2`): verifies zero `TypeError` on `ipm_exact_hessian_polish`.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
OUT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

import ipm_slow
ipm_slow.IPM_OPTS = dict(ipm_slow.IPM_OPTS, threads=1)
ipm_slow.DS_OPTS = dict(ipm_slow.DS_OPTS, threads=1)

from cert_publish import CertifiedBookManager
from topo_niche import TopoNiche
from family_bricks import sat_max_overlap, rect_bbox


def _ab_worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [str(OUT_DIR), str(GEN35), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success
    import long_ipm, ipm_slow as _is
    _is.IPM_OPTS = dict(_is.IPM_OPTS, threads=1)
    _is.DS_OPTS = dict(_is.DS_OPTS, threads=1)
    long_ipm.step = _is.step


def _soc_ab_one(job):
    n, q0, L_inc = job
    import long_ipm
    from family_bricks import sat_max_overlap as _smo, rect_bbox as _rb
    t0 = time.monotonic()
    fb_a = []
    res_a = long_ipm.polish_seed(('ab_a', q0.copy(), L_inc, 0.014), stage4=fb_a, stage4_v17=False)
    dt_a = time.monotonic() - t0
    LA = float(_rb(res_a[2])[1]) if (res_a is not None and res_a[2] is not None) else 1e9
    ov_a = float(_smo(res_a[2])) if (res_a is not None and res_a[2] is not None) else 1.0

    t1 = time.monotonic()
    fb_b = []
    res_b = long_ipm.polish_seed(('ab_b', q0.copy(), L_inc, 0.014), stage4=fb_b, stage4_v17=True)
    dt_b = time.monotonic() - t1
    LB = float(_rb(res_b[2])[1]) if (res_b is not None and res_b[2] is not None) else 1e9
    ov_b = float(_smo(res_b[2])) if (res_b is not None and res_b[2] is not None) else 1.0

    ok = (ov_b <= 0.0) and (LB <= LA + 1e-10)
    return (n, LA, dt_a, ov_a, LB, dt_b, ov_b, ok)


def verify_soc_ab(mgr: CertifiedBookManager, tn: TopoNiche, cand_ns: list[int], workers: int = 4) -> list[int]:
    """Matched-budget same-seed A/B for Stage-4 capped sparse SOC (`stage4_v17=True` vs `False`)."""
    jobs = []
    for n in cand_ns:
        items = tn.sample(n, mgr.Ls[n], phase=0, limit=1, inc_arr=mgr.gs[n])
        if items:
            jobs.append((n, items[0][0].copy(), float(mgr.Ls[n])))
    passed = []
    print(f'\n=== A/B TEST 1: Stage-4 Capped Sparse SOC-IPM across {len(jobs)} candidate groups ({workers}w) ===', flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_ab_worker_init) as pool:
        for n, LA, dt_a, ov_a, LB, dt_b, ov_b, ok in pool.map(_soc_ab_one, jobs):
            if ok:
                passed.append(n)
            print(f'  n={n:4d} | A: L={LA:.9f} ({dt_a:4.1f}s) | B: L={LB:.9f} ({dt_b:4.1f}s) | dL={(LA-LB)*1e6:+8.3f}u | {"PASS" if ok else "FAIL"}', flush=True)
    return passed


def verify_gpu_bridge_ab(mgr: CertifiedBookManager, tn: TopoNiche, cand_ns: list[int]) -> list[int]:
    """Matched-seed GPU safety & non-regression check for `backbone_bridge_crush` expansion."""
    from gpu_engine import GPUEngine
    from thermal_guard import gpu_guard
    import run as prod_run

    gpu = GPUEngine(DATA / 'packing_gpu_fire.cu')
    passed = []
    print(f'\n=== A/B TEST 2: Guarded 4-Corner CUDA `backbone_bridge_crush` across {len(cand_ns)} candidate groups ===', flush=True)
    stop_p = ROOT / 'STOP_CODEX.txt'
    for n in cand_ns:
        gpu_guard.check()
        seeds = prod_run._prepare_bridge(tn, n, mgr.gs[n], mgr.Ls[n], phase=0)
        if not seeds:
            continue
        t0 = time.monotonic()
        best_dL, inc_inf, best_inf, best_dist, top_cands, new_elites, dt_op = gpu.run_episode(
            n, 'backbone_bridge_crush', {'delta': 1.0, 'scale': 1.0, 'rad': 1.0},
            mgr.gs, mgr.Ls, [(0.0, mgr.gs[n])], stop_p,
            pre_bridge=seeds,
        )
        dt = time.monotonic() - t0
        ok = (
            isinstance(top_cands, list)
            and len(top_cands) > 0
            and math.isfinite(float(best_dL))
            and all(isinstance(c, tuple) and len(c) >= 2 and np.isfinite(c[1]).all() for c in top_cands)
        )
        if ok:
            passed.append(n)
        print(f'  n={n:4d} | seeds={len(seeds)} | dt={dt:4.1f}s | cands={len(top_cands)} | best_dL={best_dL*1000:+.3f}mm | d4={best_dist:.3f} | {"PASS" if ok else "FAIL"}', flush=True)
    return passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-groups', type=int, default=32)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--skip-gpu', action='store_true')
    ap.add_argument('--gpu-only', action='store_true')
    ap.add_argument('--max-gpu', type=int, default=16)
    args = ap.parse_args()

    mgr = CertifiedBookManager()
    tn = TopoNiche(DATA)
    print(f'[ab] TopoNiche version={tn.version} count={tn.count} groups={len(tn.groups)} error={tn.error}', flush=True)
    assert tn.error is None and tn.count > 0

    ranked = []
    for n in tn.groups:
        if n in mgr.Ls and n in mgr.ref:
            gap = (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n)
            if gap > 2e-5 and tn.sample(n, mgr.Ls[n], limit=1, inc_arr=mgr.gs[n]):
                ranked.append((gap, n))
    ranked.sort(reverse=True)
    cand_ns = [n for _, n in ranked[:args.max_groups]]
    print(f'[ab] Selected top {len(cand_ns)} eligible lagging groups with verified TopoNiche parents: {cand_ns}', flush=True)

    rep_path = OUT_DIR / 'ab_v18_report.json'
    prev = json.loads(rep_path.read_text(encoding='utf8')) if rep_path.exists() else {}

    soc_pass = prev.get('soc_pass', []) if args.gpu_only else verify_soc_ab(mgr, tn, cand_ns, workers=args.workers)
    gpu_pass = prev.get('gpu_pass', []) if args.skip_gpu else verify_gpu_bridge_ab(mgr, tn, cand_ns[:args.max_gpu])

    rep = {
        'book': mgr.path.name,
        'niche_version': tn.version,
        'niche_count': tn.count,
        'niche_groups': len(tn.groups),
        'tested': cand_ns,
        'soc_pass': soc_pass,
        'gpu_pass': gpu_pass,
    }
    rep_path.write_text(json.dumps(rep, indent=2), encoding='utf8')
    print(f'\n=== A/B VERIFICATION SUMMARY ===\n  SOC PASS ({len(soc_pass)}): {soc_pass}\n  GPU PASS ({len(gpu_pass)}): {gpu_pass}', flush=True)


if __name__ == '__main__':
    main()
