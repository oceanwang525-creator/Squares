"""Gen 42A (CPU 14 workers): Dual-Orientation (0deg + 180deg) + Fresh-Winners + Stepping-Stone XDK Chain Laser!

Re-runs our highest-yielding overnight algorithm (`xdk_clean_laser_cpu._scan_clean_target`: DCH/ACH1/ACHF/
TACH/PER/EXC/EXCS + deterministic Infeasible SQP -> Exact IPM -> Sparse SOC) with THREE major upgrades:
  1. Injects ALL newly certified overnight winners (859 -2.06mm, 924 -0.62mm, 925 -0.23mm, 375 -3.46mm,
     863 -0.71mm, 644 -0.70mm, 876 -0.61mm, 413 -0.24mm, ...) to trigger multi-hop chain reactions!
  2. Tests BOTH `_canon_tr(q)` AND its 180-degree rotation `rot180(_canon_tr(q))` for every donor —
     unlocking growth/contraction from the OPPOSITE orthogonal sea in 2-brick & asymmetric crystals!
  3. Also adds top novel D4 > 0.08 stepping stones (`scratch_codex/gen_35/stones/`) as auxiliary donors!

Pure CPU (zero CUDA imports); runs cleanly in parallel alongside RTX 5090 campaigns!
"""
from __future__ import annotations
import argparse, json, math, os, re, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN37 = ROOT / 'scratch_codex' / 'gen_37'
GEN41 = ROOT / 'scratch_codex' / 'gen_41'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
OUT_DIR = Path(__file__).resolve().parent
STONE_DIR = GEN35 / 'stones'
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN37), str(GEN41), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from periodic_grow import _canon_tr
from xdk_clean_laser_cpu import _scan_clean_target
from midbody_excise_cpu import _polish_worker as _polish_xdk_worker
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN37), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success


def _rot180(q: np.ndarray, L: float) -> np.ndarray:
    r = q.copy()
    r[:, 0] = L - r[:, 0]
    r[:, 1] = L - r[:, 1]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--max-dk', type=int, default=18)
    ap.add_argument('--max-ov', type=float, default=0.072)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--top', type=int, default=240)
    args = ap.parse_args()

    mgr = CertifiedBookManager()
    t_start = time.time()
    tried = set()

    # Load up to 1 best auxiliary stepping stone per group (tight deficit < 0.0005)
    aux_stones: Dict[int, Tuple[np.ndarray, float]] = {}
    if STONE_DIR.is_dir():
        for sp in sorted(STONE_DIR.glob('*.npz')):
            m_re = re.search(r'_n(\d+)_', sp.name)
            if not m_re:
                continue
            ns = int(m_re[1])
            if ns in aux_stones or ns not in mgr.Ls:
                continue
            try:
                with np.load(sp, allow_pickle=False) as z:
                    arr = z['arr'] if 'arr' in z else z[list(z.keys())[0]]
                    if arr.ndim == 2 and arr.shape == (ns, 3) and np.isfinite(arr).all():
                        q, Ls = _canon_tr(arr.astype(np.float64))
                        if Ls <= mgr.Ls[ns] + 0.0005:
                            aux_stones[ns] = (q, float(Ls))
            except Exception:
                continue
    print(f'[gen42a] Loaded {len(aux_stones)} auxiliary stepping-stone donors', flush=True)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for rnd in range(1, args.rounds + 1):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            mgr.reload()
            canon0: Dict[int, Tuple[np.ndarray, float]] = {}
            canon180: Dict[int, Tuple[np.ndarray, float]] = {}
            for k in range(37, 1001):
                mk = int(math.isqrt(k))
                if k != mk * mk and k in mgr.gs:
                    q0, L0 = _canon_tr(mgr.gs[k])
                    canon0[k] = (q0, float(L0))
                    canon180[k] = (_rot180(q0, float(L0)), float(L0))

            ranked = sorted(
                [((mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n), n) for n in range(50, 1001)
                 if n in mgr.ref and n != int(math.isqrt(n))**2 and (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n) > 1.2e-5],
                reverse=True,
            )
            targets = [n for _, n in ranked[:args.top]]
            print(f'\n=== GEN 42A DUAL-ORIENTATION + STONE XDK LASER R{rnd}/{args.rounds} | targets={len(targets)} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)

            # Scan BOTH 180-deg rotated donors AND fresh/stone donors!
            scan_tasks = []
            for n in targets:
                m = int(math.isqrt(n)); S = n - m * m
                L_inc = float(mgr.Ls[n]); L_ref = float(mgr.ref[n])
                f_inc = L_inc - m; f_ref = L_ref - m
                donors = []
                for md in range(max(7, m - args.max_dk), min(32, m + args.max_dk + 1)):
                    dk = m - md
                    if dk == 0:
                        continue
                    for nd in range(md * md + 1, min(1001, (md + 1) * (md + 1))):
                        if nd not in canon0:
                            continue
                        fd = float(mgr.Ls[nd]) - md
                        if fd > f_inc + 0.0040:
                            continue
                        if nd in mgr.ref and (mgr.Ls[nd] - mgr.ref[nd]) > 0.0045:
                            continue
                        sd = nd - md * md
                        est_s = sd * (m / md)
                        if abs(est_s - S) > max(5.0, 0.42 * abs(dk) + 2.5):
                            continue
                        pr = abs(fd - f_ref) + 0.00035 * abs(dk)
                        # Add 180-deg rotated donor (novel!) + standard donor (catches brand-new winners!)
                        q180, Ld = canon180[nd]
                        donors.append((pr, nd * 10 + 1, dk, Ld, q180))
                        q0, _ = canon0[nd]
                        donors.append((pr + 0.0002, nd * 10 + 0, dk, Ld, q0))
                        if nd in aux_stones:
                            qs, Lst = aux_stones[nd]
                            donors.append((pr + 0.0003, nd * 10 + 2, dk, Lst, qs))
                donors.sort(key=lambda x: x[0])
                if donors:
                    scan_tasks.append((n, L_inc, L_ref, [(x[1], x[2], x[3], x[4]) for x in donors[:36]], args.max_ov, 5))

            t0 = time.time()
            jobs = []
            for n, hits in pool.map(_scan_clean_target, scan_tasks):
                for sc, L0, ov, arr, tag in hits:
                    key = (n, tag)
                    if key not in tried:
                        tried.add(key)
                        jobs.append((n, arr, float(mgr.Ls[n]), float(mgr.ref[n]), f'G42A_{tag}'))
            print(f'Gen42A scan done in {time.time()-t0:.1f}s -> {len(jobs)} clean Dual-Orient/Stone seeds!', flush=True)
            if not jobs:
                break

            rnd_wins = 0
            for b0 in range(0, len(jobs), 28):
                if (ROOT / 'STOP_CODEX.txt').exists():
                    break
                batch = jobs[b0: b0 + 28]
                tb = time.time()
                wins = {}
                for rn, bL, bq, btg in pool.map(_polish_xdk_worker, batch):
                    L_inc = float(mgr.Ls[rn])
                    if bq is not None and bL < L_inc - 1e-6:
                        print(f'  *** GEN42A WIN n={rn:4d} ({btg}) L={bL:.6f} (dL={(L_inc-bL)*1000:+.3f}mm)', flush=True)
                        if rn not in wins or bL < wins[rn][0]:
                            wins[rn] = (bL, bq, btg)
                print(f'  Batch {b0//28 + 1}/{(len(jobs)+27)//28} ({len(batch)} jobs, {time.time()-tb:.1f}s) -> {len(wins)} wins', flush=True)
                if wins:
                    mgr.reload()
                    cands = [(rn, bq, btg) for rn, (bL, bq, btg) in wins.items()]
                    rep = mgr.try_certify_and_publish(cands, gen_tag='gen42a-dualorient', cascade_lshell=True, polish_cascade=True)
                    if rep is not None:
                        rnd_wins += len(cands)
            if rnd_wins == 0:
                break

    print(f'=== GEN 42A DUAL-ORIENTATION DONE in {(time.time()-t_start)/60:.1f}m | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)


if __name__ == '__main__':
    main()
