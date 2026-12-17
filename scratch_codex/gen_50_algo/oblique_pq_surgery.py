"""Gen 50 Breakthrough Engine A: Exact (p, q) Oblique-Band Periodic Excision/Growth +
Split-Phase Sawtooth König + Zero-Bias L_p->SAT + Exact CPU Polish (`oblique_pq_surgery.py`).

Key algorithmic invention:
  Unlike rectangular `.brick_catalog/` (which ONLY cuts along flat axis-aligned guillotine lines),
  this engine automatically mines the exact 2D integer-commensurate self-similarity period vector
  `(p, q)` (`p in {-5..5}, q in {1..9}`, e.g. `(1,5)` in n=842, `(1,4)` in n=730, `(1,2)/(2,4)` in n=234/499,
  `(k, k)` diagonal in n=491/332!) directly from EVERY champion's tilted crystal, then performs:
    1. Exact Whole-Packing `(p, q)` Excision (`L -> L - q`, `m -> m - q`) or Growth (`L -> L + q`, `m -> m + q`):
       Excises or duplicates a `q`-tall interior strip of BOTH tilted AND orth squares, shifting the upper
       domain by exact integer `(-p, -q)` or `(+p, +q)` so tilted seams AND orth grids stay in exact phase!
    2. Split-Phase Axis-Aligned König Flank Repair (`O_top x O_bot` + `O_left x O_right`):
       Re-packs only the missing/conflicting orth columns at exact sawtooth half-row phase!
    3. Exact Cardinality Adjustment (KKT-load drop if > n_tgt, angle-optimized void-insert if < n_tgt)
       followed by Zero-Bias `L_p -> Exact SAT` L-BFGS + `fast_exact_polish` (`solve_infeasible_sqp` +
       `ipm_exact_hessian_polish` + `run_sparse_soc_fast`)!

Strict CPU-only (`CUDA_VISIBLE_DEVICES=-1`), single-threaded BLAS/HiGHS, <= 4 CPU workers.
"""
from __future__ import annotations
import json, math, os, sys, time, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, rect_bbox, half_extent
from periodic_grow import _konig_mis_merge
from free_slip_konig_compiler import pack_free_slip_layers, repack_orth_split_phase_konig, drop_excess_smart
from test_slab_excision_and_unbiased_lp import run_unbiased_lp_to_sat, void_insert_squares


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


def mod90(ang: np.ndarray) -> np.ndarray:
    return ((ang + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def find_integer_periods(q: np.ndarray, L: float) -> List[Tuple[int, int, int, float]]:
    """Automatically detect all strong integer self-similarity period vectors `(p, q_step)`
    inside the tilted sub-crystal of `q`!
    Returns sorted list of `(support_count, p, q_step, median_err)`.
    """
    a = np.degrees(mod90(q[:, 2]))
    qt = q[np.abs(a) >= 3.0]
    if len(qt) < 12:
        return []
    tree = cKDTree(qt[:, :2])
    out = []
    # Check all integer shifts (p, q_s) with q_s in 1..8, |p| <= q_s!
    for q_s in range(1, min(9, int(L // 2))):
        for p in range(-q_s, q_s + 1):
            # Shift qt by (p, q_s) and count how many shifted points land within 0.14 of another tilted square of similar angle!
            shifted = qt[:, :2] + np.array([float(p), float(q_s)])
            dists, idxs = tree.query(shifted)
            ang_diff = np.abs(mod90(qt[:, 2] - qt[idxs, 2]))
            ok = (dists < 0.14) & (ang_diff < math.radians(3.5))
            cnt = int(ok.sum())
            if cnt >= max(6, int(0.18 * len(qt))):
                med_err = float(np.median(dists[ok]))
                out.append((cnt, p, q_s, med_err))
    out.sort(key=lambda x: (-x[0], x[3]))
    return out


def apply_pq_excision_or_growth(
    q_donor: np.ndarray,
    L_donor: float,
    p: int,
    q_step: int,
    mode: str,  # 'excise' or 'grow'
    y_cut: float,
    L_goal: float,
) -> Optional[np.ndarray]:
    """Perform exact `(p, q_step)` oblique-band interior excision (`L_new ~ L_donor - q_step`)
    or growth (`L_new ~ L_donor + q_step`) on the tilted crystal, then repair ALL orth flanks via
    Split-Phase Axis-Aligned König (`O_top x O_bot` + `O_left x O_right`)!"""
    a = np.degrees(mod90(q_donor[:, 2]))
    qt = q_donor[np.abs(a) >= 3.0].copy()
    if len(qt) < 8:
        return None

    if mode == 'excise':
        # Cut out y in [y_cut, y_cut + q_step), shift upper tilted half by (-p, -q_step)!
        bot = qt[qt[:, 1] < y_cut].copy()
        top = qt[qt[:, 1] >= y_cut + q_step].copy()
        top[:, 0] -= float(p)
        top[:, 1] -= float(q_step)
        til_raw = np.vstack([bot, top]) if (len(bot) > 0 and len(top) > 0) else (bot if len(bot) > 0 else top)
    else:
        # Grow: keep bottom (y < y_cut + q_step) AND shift upper (y >= y_cut) by (+p, +q_step)!
        # Note: slice [y_cut, y_cut + q_step) is duplicated cleanly!
        bot = qt[qt[:, 1] < y_cut + q_step].copy()
        top = qt[qt[:, 1] >= y_cut].copy()
        top[:, 0] += float(p)
        top[:, 1] += float(q_step)
        # Merge via Konig to resolve any tiny cut-boundary duplicate automatically!
        til_raw = _konig_mis_merge(bot, top, tol=0.025)

    if len(til_raw) < 8:
        return None
    # Clean any cut-seam overlap inside til_raw
    if sat_max_overlap(til_raw) > 0.035:
        # Use Konig between bot and top!
        if mode == 'excise' and len(bot) > 0 and len(top) > 0:
            til_raw = _konig_mis_merge(bot, top, tol=0.028)
        if sat_max_overlap(til_raw) > 0.045:
            return None

    # Now compute best placement of `til_raw` inside `[0, L_goal]^2`:
    # Notice: in donor, x-range was [0, L_donor]. After shifting top by -p (or +p),
    # align `til_raw` preserving its exact wall-distance (x_min or L - x_max) OR centered!
    r = half_extent(til_raw[:, 2])
    xmin, xmax = float((til_raw[:, 0] - r).min()), float((til_raw[:, 0] + r).max())
    ymin, ymax = float((til_raw[:, 1] - r).min()), float((til_raw[:, 1] + r).max())
    Wt, Ht = xmax - xmin, ymax - ymin
    if Wt > L_goal + 0.08 or Ht > L_goal + 0.08:
        return None

    # Try 3 x-anchors (flush-left, centered, flush-right preserving integer-offset!) and 2 y-anchors!
    best_all = None
    best_cnt = 0
    x_shifts = [
        -xmin,  # flush left
        L_goal - xmax,  # flush right
        0.5 * (L_goal - Wt) - xmin,  # centered
    ]
    # Also preserve exact donor x-offset if it fits!
    if xmin >= -0.02 and xmax <= L_goal + 0.02:
        x_shifts.append(0.0)
    y_shifts = [0.5 * (L_goal - Ht) - ymin, -ymin, L_goal - ymax]

    for dx in x_shifts:
        for dy in y_shifts[:2]:
            B = til_raw.copy()
            B[:, 0] += dx
            B[:, 1] += dy
            rb = half_extent(B[:, 2])
            ok = (B[:, 0] >= rb - 0.015) & (B[:, 0] <= L_goal - rb + 0.015) & (B[:, 1] >= rb - 0.015) & (B[:, 1] <= L_goal - rb + 0.015)
            B = B[ok]
            if len(B) < 8:
                continue
            O = repack_orth_split_phase_konig(L_goal, B, tol=0.022, wtol=0.008)
            cnt = len(B) + len(O)
            if cnt > best_cnt:
                best_cnt = cnt
                best_all = np.vstack([B, O])
    return best_all


def safe_exact_polish(q_in: np.ndarray, L_inc: float, L_ref: float, budget: float = 12.0) -> Tuple[float, Optional[np.ndarray]]:
    """Bug-free exact CPU polish: Zero-Bias SAT -> infeasible SQP -> Exact-Hessian IPM -> Fast Corner-SOC!"""
    from infeasible_corner_sqp import solve_infeasible_sqp
    from sqp_ipm_polish import ipm_exact_hessian_polish
    from corner_soc_sparse import _precision_clearance
    from fast_exact_polish import run_sparse_soc_fast

    t0 = time.monotonic()
    q = q_in.copy()
    _, W, H = rect_bbox(q)
    L0 = max(float(W), float(H))
    ov0 = max(0.0, float(sat_max_overlap(q)))

    best_q, best_L = None, 1e9
    if ov0 <= 1e-10:
        qc, Lc = _precision_clearance(q)
        if float(sat_max_overlap(qc)) < 0.0:
            best_q, best_L = qc, float(Lc)
    elif ov0 < 0.055:
        # Target slightly below L_inc (must be > 0 and <= L0 + 0.01)
        L_sqp_tgt = max(math.sqrt(len(q)) + 0.01, min(L0 + 0.002, L_inc - 0.0005))
        try:
            q_sqp = solve_infeasible_sqp(
                q, L_sqp_tgt,
                steps=36, budget=min(6.0, budget * 0.45),
                max_rad=0.002, initial_radius=0.0014, finish=False,
            )
            if q_sqp is not None and float(sat_max_overlap(q_sqp)) < 1e-8:
                qc, Lc = _precision_clearance(q_sqp)
                if float(sat_max_overlap(qc)) < 0.0:
                    best_q, best_L = qc, float(Lc)
        except Exception:
            pass

    if best_q is None:
        return 1e9, None

    if time.monotonic() - t0 < budget - 1.0:
        try:
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
            if qp is not None:
                qpc, Lpc = _precision_clearance(qp)
                if float(sat_max_overlap(qpc)) < 0.0 and Lpc < best_L:
                    best_q, best_L = qpc, float(Lpc)
        except Exception:
            pass

    rem = budget - (time.monotonic() - t0)
    if best_L < L_inc + 0.004 and rem > 0.8:
        try:
            qs = run_sparse_soc_fast(best_q, steps=36, budget=min(rem, 8.0), finish=True)
            if qs is not None:
                qsc, Lsc = _precision_clearance(qs)
                if float(sat_max_overlap(qsc)) < 0.0 and Lsc < best_L:
                    best_q, best_L = qsc, float(Lsc)
        except Exception:
            pass

    return best_L, best_q


def solve_pq_target_worker(task):
    """Run Exact (p, q) Periodic Surgery from all compatible phase-matched donors onto target `n_tgt`!"""
    n_tgt, L_inc, L_ref, donor_jobs, polish_budget = task
    t0 = time.perf_counter()
    L_goal = min(L_inc, L_ref) - 0.0015
    if L_inc - L_ref < 0.001:
        L_goal = L_inc - 0.0040

    # Stage 1: Fast geometric (p, q) surgery across all compatible donors & cut lines!
    screened = []
    for nd, qd, Ld, p, q_step, mode in donor_jobs:
        # Try BOTH original and transposed donor (so horizontal bands work too!)
        for tr_i, q_use in ((0, qd), (1, np.column_stack([qd[:, 1], qd[:, 0], -qd[:, 2]]))):
            # Test 4 interior cut lines y_cut
            y_lo = max(1.5, 0.22 * Ld)
            y_hi = min(Ld - q_step - 1.5, 0.72 * Ld)
            if y_hi < y_lo:
                y_cuts = [0.5 * (Ld - q_step)]
            else:
                y_cuts = np.linspace(y_lo, y_hi, 4)
            for yc in y_cuts:
                q_cand = apply_pq_excision_or_growth(q_use, Ld, p, q_step, mode, float(yc), L_goal)
                if q_cand is None:
                    continue
                cnt = len(q_cand)
                if cnt >= n_tgt - 3:
                    ov0 = float(max(0.0, sat_max_overlap(q_cand)))
                    screened.append((cnt, -ov0, nd, p, q_step, mode, tr_i, q_cand))

    screened.sort(key=lambda x: (x[0], x[1]), reverse=True)

    # Stage 2: Escalate top-6 diverse candidates -> exact cardinality + Zero-Bias L_p->SAT + Exact CPU Polish!
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    best_sat = None
    best_win_L = L_inc
    best_win_q = None
    best_win_tag = ''
    seen_d = set()

    for cnt0, neg_ov, nd, p, q_step, mode, tr_i, q_cand in screened:
        key = (nd, p, q_step, tr_i)
        if key in seen_d:
            continue
        seen_d.add(key)
        if len(seen_d) > 6:
            break

        q_adj = q_cand
        if len(q_adj) > n_tgt:
            q_adj = drop_excess_smart(q_adj, n_tgt, L_goal)
        elif len(q_adj) < n_tgt:
            q_adj = void_insert_squares(q_adj, L_goal, n_tgt - len(q_adj))

        # Zero-Bias L_p -> Exact SAT Hardening!
        q_sat, L_sat, ov_sat = run_unbiased_lp_to_sat(
            q_adj, L_goal,
            lp_stages=(1.35, 1.10) if cnt0 < n_tgt else (1.18,),
            sat_rounds=6, iters_lp=30, iters_sat=75,
        )
        tag = f'pq_{mode}_n{nd}_({p:+d},{q_step})_tr{tr_i}_raw{cnt0}'
        if best_sat is None or (L_sat + 2.0 * ov_sat) < (best_sat[0] + 2.0 * best_sat[1]):
            best_sat = (L_sat, ov_sat, tag)

        if ov_sat < 0.035 and L_sat < L_inc + 0.006:
            sp = SEEDS_DIR / f'pq_n{n_tgt}_from{nd}_L{L_sat:.5f}_ov{ov_sat:.4f}.npz'
            np.savez_compressed(sp, q=q_sat, n=n_tgt, L_seed=L_sat, ov=ov_sat, L_inc=L_inc, L_ref=L_ref, tag=tag)
            saved_paths.append(str(sp))

            Lp, qp = safe_exact_polish(q_sat, L_inc, L_ref, budget=polish_budget)
            if qp is not None and Lp < best_win_L - 1e-7 and float(sat_max_overlap(qp)) < 0.0:
                best_win_L = Lp
                best_win_q = qp
                best_win_tag = tag
                wp = SEEDS_DIR / f'WIN_pq_n{n_tgt}_L{Lp:.6f}.npz'
                np.savez_compressed(wp, q=qp, n=n_tgt, L=Lp, L_inc=L_inc, L_ref=L_ref, tag=tag, ov=float(sat_max_overlap(qp)))

    dt = time.perf_counter() - t0
    bstr = f'L={best_sat[0]:.5f} ov={best_sat[1]:.5f} ({best_sat[2]})' if best_sat else f'NONE (screened={len(screened)})'
    return dict(
        n=n_tgt, L_inc=L_inc, L_ref=L_ref,
        n_screened=len(screened), n_saved=len(saved_paths),
        best_sat=bstr,
        win_L=best_win_L if best_win_q is not None else None,
        gain_mm=(L_inc - best_win_L) * 1000.0 if best_win_q is not None else 0.0,
        win_tag=best_win_tag,
        elapsed=round(dt, 2),
        saved_paths=saved_paths,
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

    # Mine exact integer (p, q) periods across all tilted donors n=50..1000!
    print('Mining exact integer (p, q) periods across all tilted donors...', flush=True)
    donor_periods = {}
    for nd, (qd, Ld) in donors.items():
        if nd < 50 or (Ld - math.floor(Ld)) < 0.40:
            continue
        pds = find_integer_periods(qd, Ld)
        if pds:
            donor_periods[nd] = pds[:4]
    print(f'Found exact integer (p, q) periods in {len(donor_periods)} tilted donors! '
          f'Examples: n=842->{donor_periods.get(842,[])[:2]}, n=234->{donor_periods.get(234,[])[:2]}, '
          f'n=499->{donor_periods.get(499,[])[:2]}, n=491->{donor_periods.get(491,[])[:2]}', flush=True)

    # Test on ALL 15 benchmark targets + top m^2+1 targets!
    targets = [105, 106, 147, 151, 175, 177, 266, 303, 341, 362, 401, 530, 577, 602, 636, 804, 853]
    tasks = []
    for n_tgt in targets:
        L_inc = donors[n_tgt][1]
        L_ref = ref.get(n_tgt, L_inc)
        m_tgt = int(math.floor(L_inc))
        f_tgt = min(L_inc, L_ref) - math.floor(min(L_inc, L_ref))

        jobs = []
        for nd, pds in donor_periods.items():
            if nd == n_tgt:
                continue
            qd, Ld = donors[nd]
            md = int(math.floor(Ld))
            fd = Ld - md
            # Donor must have BETTER or comparable fractional width f_d <= f_tgt + 0.015!
            if fd > f_tgt + 0.015 or fd < f_tgt - 0.065:
                continue
            dm = md - m_tgt
            if dm == 0 or abs(dm) > 8:
                continue
            mode = 'excise' if dm > 0 else 'grow'
            q_need = abs(dm)
            for cnt, p, q_s, merr in pds:
                if q_s == q_need:
                    # Rank by donor fractional tightness fd and support!
                    jobs.append((fd - f_tgt + 0.05 * merr, nd, qd, Ld, p, q_s, mode))
        jobs.sort(key=lambda x: x[0])
        donor_jobs = [(nd, qd, Ld, p, q_s, mode) for _, nd, qd, Ld, p, q_s, mode in jobs[:10]]
        tasks.append((n_tgt, L_inc, L_ref, donor_jobs, 10.0))

    print(f'=== ENGINE A: EXACT (p, q) OBLIQUE-BAND PERIODIC SURGERY ({len(tasks)} targets, 4 CPU workers) ===', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as pool:
        for res in pool.map(solve_pq_target_worker, tasks):
            results.append(res)
            wstr = f' *** VERIFIED CPU WIN!! L={res["win_L"]:.6f} (-{res["gain_mm"]:.3f}mm) via {res["win_tag"]} ***' if res['win_L'] is not None else ''
            print(f'  n={res["n"]:4d} inc={res["L_inc"]:.5f} ref={res["L_ref"]:.5f} | scr={res["n_screened"]:3d} sav={res["n_saved"]} | '
                  f'{res["best_sat"]} | {res["elapsed"]:5.1f}s{wstr}', flush=True)

    out_json = OUT_DIR / 'engine_a_pq_surgery_results.json'
    out_json.write_text(json.dumps(results, indent=2), encoding='utf8')
    wins = [r for r in results if r['win_L'] is not None]
    tot_gain = sum((r['L_inc'] - r['win_L']) / math.sqrt(r['n']) for r in wins)
    print(f'\nENGINE A DONE in {time.perf_counter() - t0:.1f}s | DIRECT VERIFIED CPU WINS={len(wins)}/{len(results)} | '
          f'SCORE GAIN=-{tot_gain:.6f} | SAVED SEEDS={sum(r["n_saved"] for r in results)}', flush=True)


if __name__ == '__main__':
    main()
