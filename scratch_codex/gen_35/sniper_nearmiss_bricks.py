"""Gen 35 Sniper: Compress the EXACT component bricks of our Top near-miss multi-brick DP
topologies (n=804, 499, 341, 853, 449, 585, 461, 582, 989, 789, 863, 338, 924, ...),
register them into BrickCatalog, and immediately re-assemble & melt the unlocked targets!
"""
from __future__ import annotations
import json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, make_brick, rect_bbox
from sqp_ipm_polish import ipm_exact_hessian_polish
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success


def _pol_brick(task: Tuple[int, int, int, np.ndarray]) -> Tuple[float, Optional[np.ndarray]]:
    w, h, g, q = task
    try:
        fp, qp = ipm_exact_hessian_polish(q, w_base=float(w), h_base=float(h), lock_x=False, max_iters=36, do_buckling=True)
        return float(fp), qp
    except Exception:
        return 1e9, None


def find_nearmiss_component_bricks(cat: BrickCatalog, mgr: CertifiedBookManager, focus_ns: List[int]) -> List[dict]:
    """For each high-priority lagging group n, find the EXACT pairs of bricks (w1,h1,g1)+(w2,h2,g2)
    sitting just above f_inc (in (f_inc - 0.001, f_inc + 0.015]) that form K=0/K=1 tilings for n!
    """
    from fault_dp_engine import FaultDPEngine
    dp_eng = FaultDPEngine(cat, K_max=1)
    bs = cat.by_shape
    targets: Dict[Tuple[int, int, int], dict] = {}

    for n in focus_ns:
        m = int(math.isqrt(n))
        S = n - m * m
        if S <= 1 or n not in mgr.ref:
            continue
        f_inc = mgr.Ls[n] - m
        f_ref = mgr.ref[n] - m
        gap = (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n)
        if gap < 5e-5:
            continue
        # Solve DP at f_inc + 0.010 to see which component bricks are literally 1-10mm from unlocking n!
        f_hi = min(0.992, f_inc + 0.010)
        dp, par, A_ref = dp_eng.solve_table(m, f_hi, exclude_wh=(m, m))
        # Check all (w1, h1) + (w2, h2) splits (both K=0 and K=1) that reach S at f_hi!
        for dx_m, dy_m, mode_w in ((1, 0, 1.5), (0, 1, 1.5), (0, 0, 1.0)):
            for w1 in range(4, m - 3 - dx_m):
                w2 = m - dx_m - w1
                for h1 in range(4, m - 3 - dy_m):
                    h2 = m - dy_m - h1
                    g1 = int(dp[0, w1, h1, 1, 1])
                    g2 = int(dp[0, w2, h2, 1, 1])
                    if g1 + g2 < S or g1 + g2 > S + 1:
                        continue
                    # Check if either atomic brick (w1,h1,g1) or (w2,h2,g2) is the bottleneck (f > f_inc - 0.001)!
                    for bw, bh, bg in ((min(w1, h1), max(w1, h1), g1), (min(w2, h2), max(w2, h2), g2)):
                        if bg < 2 or bw * bh + bg > 320:
                            continue
                        key = (bw, bh, bg)
                        if key not in bs:
                            continue
                        cur_f = float(bs[key][0]['f'])
                        if cur_f <= f_inc - 0.002:
                            continue
                        rec = targets.setdefault(key, {
                            'w': bw, 'h': bh, 'g': bg, 'N': bw * bh + bg,
                            'cur_f': cur_f, 'target_f': f_ref, 'score': 0.0, 'ns': [],
                        })
                        if n not in rec['ns']:
                            rec['ns'].append(n)
                            rec['score'] += gap * mode_w
                        rec['target_f'] = min(rec['target_f'], max(0.50, f_ref))
    ranked = sorted(targets.values(), key=lambda d: (-d['score'] / (max(0.002, d['cur_f'] - d['target_f']) + 0.008), d['N']))
    return ranked


def main():
    t0 = time.monotonic()
    mgr = CertifiedBookManager()
    cat = BrickCatalog()
    cat.load()

    # Focus on our Top-35 lagging groups (especially the near-miss s+6 groups!)
    ranked_ns = sorted(
        [(mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n) for n in range(30, 1001)
         if n in mgr.ref and n != (math.isqrt(n - 1) + 1) ** 2],
        reverse=True,
    )
    focus_ns = [
        n for _, n in sorted(
            [((mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n), n)
             for n in range(30, 1001) if n in mgr.ref and n != (math.isqrt(n - 1) + 1) ** 2],
            reverse=True,
        )[:35]
    ]

    bricks = find_nearmiss_component_bricks(cat, mgr, focus_ns)[:36]
    print(f'Found {len(bricks)} bottleneck component bricks for Top-35 laggers:', flush=True)
    for i, b in enumerate(bricks[:25], 1):
        print(f'  #{i:2d} ({b["w"]:2d}x{b["h"]:2d} g={b["g"]:2d} N={b["N"]:3d}) '
              f'cur_f={b["cur_f"]:.5f} -> tgt_f={b["target_f"]:.5f} | score={b["score"]:.5f} ns={b["ns"][:6]}', flush=True)

    from family_gpu import FamilyGPUEngine
    from sniper_lpeel import generate_2d_slice_and_lpeel_seeds
    feng = FamilyGPUEngine()
    improved = []
    unlocked_ns = set()

    with ProcessPoolExecutor(max_workers=8, initializer=_worker_init) as pool:
        for idx, b in enumerate(bricks, 1):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            w, h, g = b['w'], b['h'], b['g']
            cur_f, tgt_f = b['cur_f'], b['target_f']
            tb = time.monotonic()

            donors = list(cat.by_shape.get((w, h, g), [])[:3])
            for _, arr_s, tg_s in generate_2d_slice_and_lpeel_seeds(cat, w, h, g, tgt_f, max_seeds=10)[:8]:
                bm = make_brick(w, h, g, arr_s, tag=tg_s, check_ov=False)
                if bm is not None:
                    donors.append(bm)
            for dw, dh, dg in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
                nk = (min(w + dw, h + dh), max(w + dw, h + dh), g + dg)
                if nk in cat.by_shape:
                    donors.append(cat.by_shape[nk][0])

            res = feng.synthesize_brick_gpu(w, h, g, target_f=tgt_f, seed_bricks=donors, B=512, sa_sweeps=8500)
            sel = [(f_g, q_g, tg) for f_g, q_g, tg in res[:6] if f_g < cur_f + 0.012]
            jobs = [(w, h, g, q_g) for _, q_g, _ in sel]
            best_f, best_q, best_tg = cur_f, None, ''
            if jobs:
                pol = list(pool.map(_pol_brick, jobs))
                for (fp, qp), (_, _, tg) in zip(pol, sel):
                    if qp is not None and fp < best_f - 1e-5:
                        best_f, best_q, best_tg = fp, qp, tg

            dt = time.monotonic() - tb
            if best_q is not None and best_f < cur_f - 1e-5:
                nb = make_brick(w, h, g, best_q, tag=f'g35sn_{best_tg[:10]}', check_ov=True)
                if nb is not None and cat.add(nb, check_ov=False):
                    print(f'[{idx:2d}/{len(bricks)}] *** SNIPER BRICK WIN ({w}x{h} g={g} N={w*h+g}) '
                          f'{cur_f:.5f} -> {best_f:.5f} (df={cur_f-best_f:+.5f}) in {dt:.1f}s [{best_tg}] -> {b["ns"][:6]}', flush=True)
                    improved.append(dict(w=w, h=h, g=g, old_f=cur_f, new_f=best_f, ns=b['ns']))
                    unlocked_ns.update(b['ns'])
                    if len(improved) % 4 == 0:
                        cat.save()
            else:
                g0 = res[0][0] if res else 1.0
                print(f'[{idx:2d}/{len(bricks)}] ({w}x{h} g={g} N={w*h+g}) cur={cur_f:.5f} gpu={g0:.5f} ({dt:.1f}s)', flush=True)

    if improved:
        cat.save()
    (HERE / 'sniper_bricks_summary.json').write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        improved_count=len(improved),
        unlocked_ns=sorted(unlocked_ns),
        improved=improved,
    ), indent=2), encoding='utf8')
    print(f'\nSniper Bricks DONE in {time.monotonic()-t0:.1f}s | {len(improved)} bricks crushed | {len(unlocked_ns)} groups unlocked!', flush=True)


if __name__ == '__main__':
    main()
