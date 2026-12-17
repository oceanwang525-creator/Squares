"""Gen 50 Breakthrough Engine F-Full: Full 545-Donor 2D Dual-Axis Localized-Seam Crystal Sweep (`all545_dual_axis_sweep.py`).

Scans ALL ~545 tilted packings in `optimized-22.061697458093459.csv` across `dm in {-6..-1, +1..+6}` using
2D Dual-Axis König Clones (`BLTR`, `TLBR`, `4C`, `LR`, `BT`) + Free-Slip Gap Completion, strictly gated by:
  - `Lq < L_inc[n_eval] - 0.0002` (strictly beats incumbent!)
  - `ov <= 0.022` AND `nbad <= max(12, int(0.05 * n_eval))` (TRUE localized seam defects ONLY — eliminates
    global-compression false positives!)
Then polishes the top-24 highest-score-gain localized-seam hits on pure CPU (`SQP + Exact-Hessian IPM + Corner-SOC`)!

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

from family_bricks import sat_max_overlap, rect_bbox, half_extent
from periodic_grow import _konig_mis_merge
from free_slip_konig_compiler import drop_excess_smart
from defect_teleport_eqnlp import per_square_sat_stress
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


def _fbox(q: np.ndarray, L: float, wtol: float = 0.005) -> np.ndarray:
    r = half_extent(q[:, 2])
    m = (q[:, 0] >= r - wtol) & (q[:, 0] <= L - r + wtol) & (q[:, 1] >= r - wtol) & (q[:, 1] <= L - r + wtol)
    return q[m]


def scan_donor_batch(task):
    """Fast screening of a batch of donors across dm in {-5..-1, +1..+5} (pure Konig, zero polish)."""
    batch, Ls_book = task
    local_best = {}  # n_eval -> (score_est, Lq, ov, nbad, q_use, tag)
    for nd, q, Lc in batch:
        fc = Lc - math.floor(Lc)
        for dm in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):
            Ln = Lc + float(dm)
            if Ln < 6.5 or Ln > 32.0:
                continue
            p_bl = _fbox(q, Ln)
            p_tr = _fbox(q + np.array([dm, dm, 0.0]), Ln)
            p_br = _fbox(q + np.array([dm, 0.0, 0.0]), Ln)
            p_tl = _fbox(q + np.array([0.0, dm, 0.0]), Ln)

            for tol in (0.002, 0.015):
                # 1) BL+TR, 2) TL+BR, 3) 4-Corner Cross!
                q_bltr = _konig_mis_merge(p_bl, p_tr, tol=tol)
                q_tlbr = _konig_mis_merge(p_tl, p_br, tol=tol)
                q_bot = _konig_mis_merge(p_bl, p_br, tol=tol)
                q_top = _konig_mis_merge(p_tl, p_tr, tol=tol)
                q_4c = _konig_mis_merge(q_bot, q_top, tol=tol)

                for mtag, qm in (('BLTR', q_bltr), ('TLBR', q_tlbr), ('4C', q_4c)):
                    ng = len(qm)
                    if not (50 <= ng <= 1000):
                        continue
                    # Quick check against incumbent BEFORE computing SAT overlap!
                    hit_n = None
                    for ne in (ng, ng - 1):
                        if ne in Ls_book and Ln < Ls_book[ne] - 0.0003:
                            hit_n = ne
                            break
                    if hit_n is None:
                        continue
                    q_use = qm if hit_n == ng else drop_excess_smart(qm, hit_n, Ln)
                    _, Wq, Hq = rect_bbox(q_use)
                    Lq = max(float(Wq), float(Hq))
                    if Lq >= Ls_book[hit_n] - 0.0002:
                        continue
                    st, ov = per_square_sat_stress(q_use, Lq)
                    if ov > 0.022:
                        continue
                    nbad = int((st > 1e-4).sum())
                    if nbad > max(12, int(0.05 * hit_n)):
                        continue
                    # Estimate true feasible gain: favor low ov & low nbad!
                    gain_est = (Ls_book[hit_n] - Lq) / math.sqrt(hit_n) - 0.002 * ov
                    prev = local_best.get(hit_n)
                    if prev is None or gain_est > prev[0]:
                        local_best[hit_n] = (gain_est, Lq, ov, nbad, q_use, f's545_n{nd}_dm{dm:+d}_{mtag}_t{int(tol*1000)}')
    return local_best


def polish_hit_worker(task):
    n_eval, L_inc, L_ref, Lq, ov, nbad, q_use, tag = task
    Lp, qp, ovp = deep_polish_strict(q_use, L_inc, L_ref, budget=15.0)
    win = (qp is not None and ovp < 0.0 and Lp < L_inc - 1e-7)
    if win:
        SEEDS_DIR.mkdir(parents=True, exist_ok=True)
        wp = SEEDS_DIR / f'VERIFIED_WIN_s545_n{n_eval}_L{Lp:.6f}.npz'
        np.savez_compressed(wp, q=qp, n=n_eval, L=Lp, L_inc=L_inc, L_ref=L_ref, tag=tag, ov=ovp)
    return dict(
        n=n_eval, L_inc=L_inc, L_ref=L_ref, L_seed=Lq, ov_seed=ov, nbad=nbad, tag=tag,
        L_pol=Lp, ov_pol=ovp, win=win,
        gain_mm=(L_inc - Lp) * 1000.0 if qp is not None else -999.0,
        score_drop=(L_inc - Lp) / math.sqrt(n_eval) if win else 0.0,
    )


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(ROOT / 'optimized-22.061697458093459.csv')
    ref = {int(k): float(v) for k, v in json.loads((ROOT / '.public-merge-inputs' / 'leader_ref.json').read_text(encoding='utf8')).items()}
    donors, Ls = {}, {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, W, H = rect_bbox(arr)
        donors[int(n)] = q
        Ls[int(n)] = max(float(W), float(H))

    til_donors = [(n, donors[n], Ls[n]) for n in range(50, 1001) if (Ls[n] - math.floor(Ls[n])) >= 0.40]
    print(f'=== FULL 545-DONOR 2D DUAL-AXIS LOCALIZED-SEAM SWEEP ({len(til_donors)} donors, 4 CPU workers) ===', flush=True)
    # Split into 16 batches across 4 workers
    batches = [til_donors[i::16] for i in range(16)]
    merged = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
        for loc in pool.map(scan_donor_batch, [(b, Ls) for b in batches]):
            for n_e, val in loc.items():
                if n_e not in merged or val[0] > merged[n_e][0]:
                    merged[n_e] = val

    dt_scan = time.perf_counter() - t0
    print(f'Scan finished in {dt_scan:.1f}s -> found {len(merged)} unique target groups with localized-seam threats!', flush=True)

    ranked = sorted(merged.items(), key=lambda kv: kv[1][0], reverse=True)
    for n_e, (ge, Lq, ov, nbad, q_use, tag) in ranked[:20]:
        print(f'  CAND n={n_e:4d} inc={Ls[n_e]:.5f} -> seedL={Lq:.5f} (dL={(Ls[n_e]-Lq)*1000:+.2f}mm) ov={ov:.4f} nbad={nbad:2d} via {tag}', flush=True)

    # Save top-30 seeds & polish top-24 on 4 CPU workers!
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    ptasks = []
    for n_e, (ge, Lq, ov, nbad, q_use, tag) in ranked[:24]:
        sp = SEEDS_DIR / f's545_n{n_e}_L{Lq:.5f}_ov{ov:.4f}_nb{nbad}.npz'
        np.savez_compressed(sp, q=q_use, n=n_e, L_seed=Lq, ov=ov, nbad=nbad, L_inc=Ls[n_e], L_ref=ref.get(n_e, Ls[n_e]), tag=tag)
        ptasks.append((n_e, Ls[n_e], ref.get(n_e, Ls[n_e]), Lq, ov, nbad, q_use, tag))

    wins = []
    pres = []
    if ptasks:
        print(f'\nPolishing top {len(ptasks)} localized-seam hits on 4 CPU workers...', flush=True)
        with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
            for r in pool.map(polish_hit_worker, ptasks):
                pres.append(r)
                wstr = f' *** VERIFIED STRICTLY FEASIBLE WIN!! -{r["gain_mm"]:.3f}mm (score -{r["score_drop"]:.6f}) ***' if r['win'] else ''
                print(f'  n={r["n"]:4d} inc={r["L_inc"]:.5f} -> pol={r["L_pol"]:.6f} ov={r["ov_pol"]:.2e} ({r["tag"]}){wstr}', flush=True)
                if r['win']:
                    wins.append(r)

    tot_drop = sum(w['score_drop'] for w in wins)
    (OUT_DIR / 'all545_sweep_results.json').write_text(json.dumps(dict(scan_hits=len(merged), polished=pres, wins=wins, tot_drop=tot_drop), indent=2), encoding='utf8')
    print(f'\nFULL 545 SWEEP DONE in {time.perf_counter() - t0:.1f}s | VERIFIED CPU WINS={len(wins)}/{len(ptasks)} | TOTAL SCORE DROP=-{tot_drop:.6f}', flush=True)


if __name__ == '__main__':
    main()
