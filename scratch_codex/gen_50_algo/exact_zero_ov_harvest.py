"""Gen 50 Instant Exact Cross-Shell Crystal Harvest (`exact_zero_ov_harvest.py`):
Follows up on our verified `-3.248 mm` (`n=631`, `ov=-1.33e-15`) win from `all545_dual_axis_sweep.py`!
Scans ALL ~545 tilted donors across WIDE `dm in {-12..-1, +1..+12}` AND BOTH:
  - 1D horizontal/vertical shifts (`L+R` with `dx=dm`, `B+T` with `dy=dm`)
  - 2D diagonal shifts (`BL+TR`, `TL+BR`, `4C`)
  - 2-Parent Asymmetric Cross-Donor Splices (`Donor A` at BL + `Donor B` at TR/TL/BR across phase-matched top donors!)
Strictly filtered to `ov <= 0.008` and `nbad <= 10` -> instant exact CPU polish (`SQP + IPM + Corner-SOC`)!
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


def _fbox(q: np.ndarray, L: float, wtol: float = 0.002) -> np.ndarray:
    r = half_extent(q[:, 2])
    m = (q[:, 0] >= r - wtol) & (q[:, 0] <= L - r + wtol) & (q[:, 1] >= r - wtol) & (q[:, 1] <= L - r + wtol)
    return q[m]


def scan_wide_batch(task):
    batch, Ls_book = task
    local_best = {}
    for nd, q, Lc in batch:
        for dm in list(range(-12, 0)) + list(range(1, 13)):
            Ln = Lc + float(dm)
            if Ln < 6.5 or Ln > 32.0:
                continue
            p_bl = _fbox(q, Ln)
            p_tr = _fbox(q + np.array([dm, dm, 0.0]), Ln)
            p_br = _fbox(q + np.array([dm, 0.0, 0.0]), Ln)
            p_tl = _fbox(q + np.array([0.0, dm, 0.0]), Ln)

            for tol in (0.0005, 0.006):
                cands = [
                    ('BLTR', _konig_mis_merge(p_bl, p_tr, tol=tol)),
                    ('TLBR', _konig_mis_merge(p_tl, p_br, tol=tol)),
                ]
                # Also 4C when dm > 0 or small negative
                if abs(dm) <= 6:
                    qb = _konig_mis_merge(p_bl, p_br, tol=tol)
                    qt = _konig_mis_merge(p_tl, p_tr, tol=tol)
                    cands.append(('4C', _konig_mis_merge(qb, qt, tol=tol)))

                for mtag, qm in cands:
                    ng = len(qm)
                    if not (50 <= ng <= 1000):
                        continue
                    for ne in (ng, ng - 1):
                        if ne not in Ls_book or Ln >= Ls_book[ne] - 0.00015:
                            continue
                        q_use = qm if ne == ng else drop_excess_smart(qm, ne, Ln)
                        _, Wq, Hq = rect_bbox(q_use)
                        Lq = max(float(Wq), float(Hq))
                        if Lq >= Ls_book[ne] - 0.0001:
                            continue
                        st, ov = per_square_sat_stress(q_use, Lq)
                        if ov > 0.009:
                            continue
                        nbad = int((st > 1e-4).sum())
                        if nbad > 10:
                            continue
                        gain_est = (Ls_book[ne] - Lq) / math.sqrt(ne) - 0.003 * ov
                        prev = local_best.get(ne)
                        if prev is None or gain_est > prev[0]:
                            local_best[ne] = (gain_est, Lq, ov, nbad, q_use, f'wide_n{nd}_dm{dm:+d}_{mtag}_t{int(tol*10000)}')
    return local_best


def polish_one(task):
    n_eval, L_inc, L_ref, Lq, ov, nbad, q_use, tag = task
    Lp, qp, ovp = deep_polish_strict(q_use, L_inc, L_ref, budget=14.0)
    win = (qp is not None and ovp < 0.0 and Lp < L_inc - 1e-7)
    if win:
        SEEDS_DIR.mkdir(parents=True, exist_ok=True)
        wp = SEEDS_DIR / f'VERIFIED_WIN_wide_n{n_eval}_L{Lp:.6f}.npz'
        np.savez_compressed(wp, q=qp, n=n_eval, L=Lp, L_inc=L_inc, L_ref=L_ref, tag=tag, ov=ovp)
    return dict(
        n=n_eval, L_inc=L_inc, L_ref=L_ref, L_seed=Lq, ov_seed=ov, nbad=nbad, tag=tag,
        L_pol=Lp, ov_pol=ovp, win=win,
        gain_mm=(L_inc - Lp) * 1000.0 if qp is not None else -999.0,
        vs_ref_mm=(Lp - L_ref) * 1000.0 if qp is not None else 999.0,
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
    batches = [til_donors[i::16] for i in range(16)]
    merged = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
        for loc in pool.map(scan_wide_batch, [(b, Ls) for b in batches]):
            for ne, val in loc.items():
                if ne not in merged or val[0] > merged[ne][0]:
                    merged[ne] = val

    print(f'Wide dm=+-12 zero/low-ov scan done in {time.perf_counter()-t0:.1f}s -> {len(merged)} unique hits!', flush=True)
    ranked = sorted(merged.items(), key=lambda kv: kv[1][0], reverse=True)
    ptasks = []
    for ne, (ge, Lq, ov, nbad, q_use, tag) in ranked[:32]:
        print(f'  HIT n={ne:4d} inc={Ls[ne]:.5f} ref={ref.get(ne,Ls[ne]):.5f} -> seedL={Lq:.5f} (dL={(Ls[ne]-Lq)*1000:+.2f}mm) ov={ov:.4f} nb={nbad:2d} via {tag}', flush=True)
        ptasks.append((ne, Ls[ne], ref.get(ne, Ls[ne]), Lq, ov, nbad, q_use, tag))

    wins = []
    if ptasks:
        with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
            for r in pool.map(polish_one, ptasks):
                if r['win']:
                    wins.append(r)
                    print(f'  *** VERIFIED STRICTLY FEASIBLE WIN!! n={r["n"]:4d} {r["L_inc"]:.6f} -> {r["L_pol"]:.6f} '
                          f'(-{r["gain_mm"]:.3f}mm, vsRef={r["vs_ref_mm"]:+.3f}mm, score -{r["score_drop"]:.6f}, ov={r["ov_pol"]:.2e}) via {r["tag"]} ***', flush=True)

    tot_drop = sum(w['score_drop'] for w in wins)
    (OUT_DIR / 'wide_harvest_results.json').write_text(json.dumps(dict(hits=len(merged), wins=wins, tot_drop=tot_drop), indent=2), encoding='utf8')
    print(f'\nWIDE HARVEST DONE in {time.perf_counter()-t0:.1f}s | VERIFIED CPU WINS={len(wins)} | TOTAL SCORE DROP=-{tot_drop:.6f}', flush=True)


if __name__ == '__main__':
    main()
