"""Verify all Gen 50 .npz seeds, emit master manifest, and CPU-polish top seeds via fast_exact_polish."""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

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
from c4_sheared_compiler import center_and_L, load_current_book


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


def _polish_one(task):
    path_str, n, L_cur, L_ref, L_seed, ov_seed, tag, budget, out_dir_str = task
    from fast_exact_polish import fast_polish_candidate
    t0 = time.monotonic()
    data = np.load(path_str)
    q_in = np.asarray(data['Q'], dtype=np.float64)
    bL, bq = fast_polish_candidate(q_in, L_cur, L_ref, budget=budget)
    dt = time.monotonic() - t0
    ov_post = float(sat_max_overlap(bq)) if bq is not None else 1e9
    pol_path = None
    if bq is not None and ov_post < 0.0 and bL < L_cur - 1e-7:
        out_dir = Path(out_dir_str)
        out_dir.mkdir(parents=True, exist_ok=True)
        fp = out_dir / f'polished_n{n:04d}_L{bL:.6f}.npz'
        np.savez(
            fp,
            Q=np.ascontiguousarray(bq, dtype=np.float64),
            n=np.int32(n),
            L_polished=np.float64(bL),
            L_cur=np.float64(L_cur),
            ov=np.float64(ov_post),
            source_seed=np.array(path_str),
            tag=np.array(tag),
        )
        pol_path = str(fp)
    return dict(
        n=n, L_cur=L_cur, L_ref=L_ref, L_seed=L_seed, ov_seed=ov_seed,
        L_polished=(float(bL) if bq is not None else None),
        ov_polished=(ov_post if bq is not None else None),
        dL_polished=(float(bL - L_cur) if bq is not None else None),
        beat_cur=bool(bq is not None and ov_post < 0.0 and bL < L_cur - 1e-7),
        seconds=round(dt, 2),
        tag=tag, seed_path=path_str, polished_path=pol_path,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--polish-ns', type=int, nargs='*', default=None)
    ap.add_argument('--max-polish', type=int, default=12)
    ap.add_argument('--budget', type=float, default=20.0)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    Ls, ref = load_current_book()
    seeds_dir = HERE / 'seeds'
    files = sorted(seeds_dir.glob('*.npz'))
    print(f'=== AUDITING {len(files)} .NPZ SEEDS IN {seeds_dir} ===', flush=True)

    records = []
    bad = 0
    for f in files:
        try:
            d = np.load(f)
            Q = np.asarray(d['Q'], dtype=np.float64)
            n = int(d['n'])
            assert Q.shape == (n, 3) and np.isfinite(Q).all()
            qc, L_seed = center_and_L(Q)
            ov = max(0.0, float(sat_max_overlap(qc)))
            L_cur = Ls[n]
            L_ref = ref.get(n, L_cur)
            tag = str(d['tag'].item()) if 'tag' in d else f.stem
            mode = f.name.split('_n')[0]
            if L_seed < L_cur - 0.0005 and ov <= 0.0405:
                records.append(dict(
                    n=n, mode=mode, L_cur=L_cur, L_ref=L_ref,
                    L_seed=L_seed, dL_seed=L_seed - L_cur, ov=ov,
                    tag=tag, path=str(f),
                ))
            else:
                bad += 1
        except Exception as exc:
            bad += 1
            print(f'  [BAD] {f.name}: {exc}', flush=True)

    # Best seed per n
    by_n: Dict[int, List[dict]] = {}
    for r in records:
        by_n.setdefault(r['n'], []).append(r)
    best_per_n = []
    for n, lst in sorted(by_n.items()):
        lst.sort(key=lambda r: (r['ov'] if r['ov'] <= 0.02 else 0.5 + r['ov'], r['L_seed']))
        best_per_n.append(lst[0])

    print(f'VALID SEEDS: {len(records)} files across {len(best_per_n)} unique n (bad/filtered={bad})', flush=True)
    for r in best_per_n:
        print(f'  n={r["n"]:4d} [{r["mode"]:7s}] L_cur={r["L_cur"]:9.6f} L_seed={r["L_seed"]:9.6f} '
              f'(dL={r["dL_seed"]:+.5f}) ov={r["ov"]:.4f}  {r["tag"]}', flush=True)

    manifest = dict(total_files=len(records), unique_n=len(best_per_n), best_per_n=best_per_n, all_seeds=records)
    (HERE / 'seeds_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')

    # Select top seeds for CPU exact polish!
    if args.polish_ns:
        cand_pol = [by_n[n][0] for n in args.polish_ns if n in by_n]
    else:
        # Prioritize: (a) ALL ov <= 0.02 seeds (top 8 by lowest ov & leverage), PLUS top C4 ceiling breakers!
        c4_ceils = [r for r in best_per_n if r['mode'].startswith('c4')]
        low_ov = sorted([r for r in best_per_n if r['ov'] <= 0.020 and not r['mode'].startswith('c4')],
                        key=lambda r: (r['ov'], r['dL_seed']))
        picked = []
        used_n = set()
        for r in (low_ov[:8] + c4_ceils[:6]):
            if r['n'] not in used_n:
                used_n.add(r['n'])
                picked.append(r)
            if len(picked) >= args.max_polish:
                break
        cand_pol = picked

    if not cand_pol:
        return

    print(f'\n=== CPU EXACT POLISH (`fast_exact_polish.py`) ON {len(cand_pol)} TOP SEEDS ===', flush=True)
    pol_dir = HERE / 'polished'
    tasks = [
        (r['path'], r['n'], r['L_cur'], r['L_ref'], r['L_seed'], r['ov'], r['tag'], float(args.budget), str(pol_dir))
        for r in cand_pol
    ]
    n_workers = max(1, min(4, int(args.workers)))
    pol_results = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
        for res in ex.map(_polish_one, tasks):
            pol_results.append(res)
            status = 'BEAT!!' if res['beat_cur'] else ('FEAS' if res['L_polished'] is not None else 'INFEAS')
            lp = f'{res["L_polished"]:.6f}' if res['L_polished'] is not None else 'None    '
            dlp = f'{res["dL_polished"]:+.6f}' if res['dL_polished'] is not None else 'None     '
            print(f'  [{status:6s}] n={res["n"]:4d} L_cur={res["L_cur"]:.6f} L_seed={res["L_seed"]:.6f} '
                  f'ov={res["ov_seed"]:.4f} -> L_pol={lp} (dL={dlp}) in {res["seconds"]:.1f}s  {res["tag"]}', flush=True)

    n_beat = sum(1 for r in pol_results if r['beat_cur'])
    tot_score_drop = sum(-r['dL_polished'] / math.sqrt(r['n']) for r in pol_results if r['beat_cur'])
    print(f'\nPOLISH SUMMARY: {n_beat}/{len(pol_results)} REAL FEASIBLE WORLD-RECORD DROPS! '
          f'Sum(dL/sqrt(n)) = -{tot_score_drop:.6f}', flush=True)
    (HERE / 'polish_results.json').write_text(json.dumps(pol_results, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
