"""Campaign 35C: Feasibility-Filtered High-Leverage RTX 5090 Super-Brick Factory
(Symmetric (w+f)x(h+f) AND 1D-Tight Asymmetric w x (h+f) bricks!).

Fixes the two historical failures of brick_factory_synth:
  1. Fixes the silent `TypeError(max_outer=...)` bug that killed 100% of v13 brick polishes!
  2. Filters Fault-DP value map strictly by physical density & neighbor feasibility (eliminating
     impossible tiny 4x5g5 shapes) and ranks bricks by total unlocked lagging-group gap score!
  3. Runs RTX 5090 B=512 (2x-4x wider than v13) + 10-round FP32 Crush + 2-stage FP64 varF +
     Exact-Hessian IPM Polish + live `.brick_catalog/` persistence!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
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

from family_bricks import BrickCatalog, make_brick, rect_bbox, sat_max_overlap
from fault_dp_engine import FaultDPEngine
from sqp_ipm_polish import ipm_exact_hessian_polish
from cert_publish import CertifiedBookManager


def _bf_worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success


def build_empirical_density_envelope(cat: BrickCatalog) -> Dict[int, float]:
    """Compute max empirically achieved packing density N/((w+f)*(h+f)) by coarse N-bucket (step 15)."""
    env: Dict[int, float] = {}
    for (w, h, g), blist in cat.by_shape.items():
        if not blist:
            continue
        b = blist[0]
        N = w * h + g
        f = float(b['f'])
        dens = N / ((w + f) * (h + f))
        bkt = N // 15
        if dens > env.get(bkt, 0.0):
            env[bkt] = dens
    return env


def compute_feasible_value_map(
    cat: BrickCatalog,
    Ls: Dict[int, float],
    ref: Dict[int, float],
    top_k: int = 50,
) -> List[dict]:
    """Find highest-leverage PHYSICALLY FEASIBLE bricks (w, h, g) unlocking Top lagging groups via K=0/K=1 DP!"""
    dp_eng = FaultDPEngine(cat, K_max=1)
    dens_env = build_empirical_density_envelope(cat)

    def _max_dens(N: int) -> float:
        bkt = N // 15
        vals = [dens_env[k] for k in range(max(1, bkt - 1), bkt + 2) if k in dens_env]
        return max(vals) if vals else 0.960

    lag_groups = []
    for n in range(105, 1001):
        m = int(math.isqrt(n))
        S = n - m * m
        if S <= 0 or n not in Ls or n not in ref:
            continue
        gap = (Ls[n] - ref[n]) / math.sqrt(n)
        if gap > 3e-5:
            lag_groups.append((n, m, S, Ls[n] - m, ref[n] - m, gap))

    f_levels = [0.54, 0.59, 0.63, 0.67, 0.70, 0.74, 0.78, 0.81, 0.84, 0.87, 0.90, 0.93, 0.96, 0.985]
    tables = {}
    for fl in f_levels:
        dp, _, _ = dp_eng.solve_table(31, fl)
        tables[fl] = dp[0, :, :, 1, 1]

    impact: Dict[Tuple[int, int, int], dict] = {}
    bs = cat.by_shape
    for n, m, S, f_inc, f_ref, gap in lag_groups:
        f_tgt = max(0.51, f_ref)
        fl_use = max((fl for fl in f_levels if fl <= f_inc - 0.0005), default=f_levels[0])
        dp0 = tables[fl_use]
        for w1 in range(5, min(17, m - 3)):
            for h1 in range(w1, min(25, m)):
                # Check both K=0 (anti-diag fault) and K=1 (corner-kiss) partners!
                g2_k0 = max(
                    int(dp0[max(0, m - 1 - w1), max(0, m - h1)]),
                    int(dp0[max(0, m - w1), max(0, m - 1 - h1)]),
                )
                g2_k1 = int(dp0[max(0, m - w1), max(0, m - h1)])
                for mode_k, g2 in ((0, g2_k0), (1, g2_k1)):
                    g_need = S - g2
                    N = w1 * h1 + g_need
                    if not (2 <= g_need <= 18 and 45 <= N <= 320):
                        continue
                    key = (w1, h1, g_need)
                    # Check empirical area feasibility at f_inc - 0.002!
                    f_check = max(0.50, f_inc - 0.002)
                    req_dens = N / ((w1 + f_check) * (h1 + f_check))
                    if req_dens > _max_dens(N) + 0.0045:
                        continue
                    if key in bs:
                        cur_f = float(bs[key][0]['f'])
                        if not (f_inc - 0.001 < cur_f <= f_inc + 0.042):
                            continue
                    else:
                        # Missing shape: require nearby existing brick proving feasibility!
                        nbr_fs = []
                        for dw, dh, dg in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1)):
                            nw, nh, ng = min(w1 + dw, h1 + dh), max(w1 + dw, h1 + dh), g_need + dg
                            if ng >= 1 and (nw, nh, ng) in bs:
                                nbr_fs.append(float(bs[(nw, nh, ng)][0]['f']))
                        if not nbr_fs or min(nbr_fs) > f_inc + 0.022:
                            continue
                        cur_f = min(0.995, min(nbr_fs) + 0.025)
                    rec = impact.setdefault(key, {
                        'w': w1, 'h': h1, 'g': g_need, 'N': N,
                        'cur_f': cur_f, 'target_f': f_check, 'score': 0.0, 'ns': [], 'k0_hits': 0,
                    })
                    w_mult = 1.35 if mode_k == 0 else 0.85
                    if n not in rec['ns']:
                        rec['ns'].append(n)
                        rec['score'] += gap * w_mult
                        if mode_k == 0:
                            rec['k0_hits'] += 1
                    rec['target_f'] = min(rec['target_f'], max(f_tgt, f_inc - 0.006))

    # Bonus for existing bricks that are very close (cur_f - target_f < 0.015) and smaller N (faster to converge)
    for rec in impact.values():
        df = max(0.001, rec['cur_f'] - rec['target_f'])
        rec['priority'] = rec['score'] / (df + 0.012) * (1.0 + 40.0 / max(50.0, float(rec['N'])))
    ranked = sorted(impact.values(), key=lambda d: -d['priority'])
    return ranked[:top_k]


def _polish_brick_worker(task: Tuple[int, int, int, np.ndarray, bool]) -> Tuple[float, Optional[np.ndarray]]:
    w, h, g, q, lock_x = task
    try:
        fp, qp = ipm_exact_hessian_polish(q, w_base=float(w), h_base=float(h), lock_x=lock_x, max_iters=32, do_buckling=True)
        return float(fp), qp
    except Exception:
        return 1e9, None


def synthesize_1d_tight_brick_5090(
    feng: FamilyGPUEngine,
    w: int,
    h: int,
    g: int,
    target_f: float,
    donors: List[dict],
    B: int = 512,
    sa_sweeps: int = 6500,
) -> List[Tuple[float, np.ndarray, str]]:
    """Synthesize a 1D-tight asymmetric brick fitting in [0, w] x [0, h + f] (fx = 0, lock_x = 1)!"""
    N = w * h + g
    rng = feng.rng
    seeds_pos = []
    wx0 = np.zeros(B, dtype=np.float32)
    hy0 = np.zeros(B, dtype=np.float32)
    wx1 = np.full(B, float(w), dtype=np.float32)
    hy1 = np.zeros(B, dtype=np.float32)
    t0 = np.zeros(B, dtype=np.float32)
    t1 = np.full(B, 1e-9, dtype=np.float32)
    dom_a = np.zeros(B, dtype=np.float32)
    nem_w = np.zeros(B, dtype=np.float32)
    nem_m = np.zeros(B, dtype=np.int32)
    sprob = np.zeros(B, dtype=np.float32)
    tags = []

    valid_d = [d for d in donors if len(d['arr']) == N]
    for b in range(B):
        th = RATIONAL_ANGLES[b % len(RATIONAL_ANGLES)]
        reg = (b * 4) // B
        f_end = target_f - 0.002 - 0.015 * ((b % 4) / 3.0)
        if reg == 0 and valid_d:
            d = valid_d[b % len(valid_d)]
            q, Wd, Hd = _center_rect(d['arr'])
            if (Wd > Hd) != (w > h):
                q = q[:, [1, 0, 2]].copy(); q[:, 2] = -q[:, 2]
            q[:, :2] += rng.normal(0.0, 0.02, (N, 2))
            wx0[b] = float(w) + 0.04 + 0.08 * rng.random()
            hy0[b] = float(h) + f_end + 0.05 + 0.10 * rng.random()
            t0[b] = 10.0 ** rng.uniform(-3.6, -1.8)
            dom_a[b] = th; nem_m[b] = 0; nem_w[b] = 0.0
            tags.append('1dt_donor')
        elif reg == 1 or reg == 0:
            q = seed_karimi_tilted_brick(w, h, g, th, rng, dual=(b % 2 == 1), orth_cols=0)
            wx0[b] = float(w) + 0.08 + 0.12 * rng.random()
            hy0[b] = float(h) + f_end + 0.08 + 0.14 * rng.random()
            t0[b] = 10.0 ** rng.uniform(-2.8, -1.5)
            dom_a[b] = th; nem_m[b] = 1 + (b % 2); nem_w[b] = 0.0025
            tags.append(f'1dt_kar_{int(math.degrees(th))}d')
        else:
            nm = (1 + (b % 3)) if reg == 2 else 0
            q = seed_liquid_crystal_brick(w, h, g, th, nm, rng)
            wx0[b] = float(w) + 0.12 + 0.14 * rng.random()
            hy0[b] = float(h) + f_end + 0.12 + 0.16 * rng.random()
            q[:, 0] *= wx0[b] / (w + 1.15)
            q[:, 1] *= hy0[b] / (h + 1.15)
            t0[b] = 10.0 ** rng.uniform(-2.5, -1.4)
            dom_a[b] = th; nem_m[b] = nm; nem_w[b] = 0.003 if nm else 0.0
            tags.append(f'1dt_lc{nm}')
        hy1[b] = float(h) + f_end
        seeds_pos.append(q)

    n_steps = max(800_000, min(2_200_000, sa_sweeps * N))
    sa_pos, sa_e = feng.run_sa_rect(seeds_pos, wx0, hy0, wx1, hy1, t0, t1, dom_a, nem_w, nem_m, None, sprob, n_steps)
    picked = []
    qs = B // 4
    for reg in range(4):
        sub = np.arange(reg * qs, (reg + 1) * qs)
        picked.extend(sub[np.argsort(sa_e[sub])[:16]].tolist())
    K = len(picked)
    p_arr = sa_pos[picked]
    p_tags = [tags[i] for i in picked]

    lx1 = np.full(K, float(w), dtype=np.float32)
    ly1 = np.full(K, float(h + target_f - 0.003), dtype=np.float32)
    for _ in range(8):
        cr = rng.uniform(0.004, 0.022, size=K).astype(np.float32)
        p_arr, _ = feng.run_f32_rect_crush(p_arr, lx1 - 0.5 * cr, ly1 - cr, lx1, ly1, 280, 180, 850)
    p_arr, _ = feng.run_f32_rect_crush(p_arr, lx1, ly1 + 0.004, lx1, ly1 + 0.004, 0, 0, 1200)

    wb = np.full(K, float(w), dtype=np.float64)
    hb = np.full(K, float(h), dtype=np.float64)
    f_init = np.array([min(target_f + 0.18, _inflated_rect_f(p_arr[k], w, h)[0]) for k in range(K)], dtype=np.float64)
    p64, _, _ = feng.run_f64_rect_varF(p_arr, wb, hb, f_init, steps=2800, gamma_start=0.0005, gamma_end=4e-7, lock_x=1)

    scored = []
    for k in range(K):
        q_c, Wc, Hc = _center_rect(p64[k])
        ov = sat_max_overlap(q_c)
        if ov > 0.0:
            q_c[:, :2] *= (1.0 + 1e-11) / (1.0 - ov)
            q_c, Wc, Hc = _center_rect(q_c)
        pen_x = max(0.0, Wc - w)
        f_eff = (Hc - h) + 25.0 * pen_x
        scored.append((f_eff, Hc - h, pen_x, k, q_c))
    scored.sort(key=lambda x: x[0])
    top_k = [x[3] for x in scored[:12]]
    p_deep, _, _ = feng.run_f64_rect_varF(
        p64[top_k], np.full(len(top_k), float(w)), np.full(len(top_k), float(h)),
        np.array([max(0.45, scored[i][1]) for i in range(len(top_k))], dtype=np.float64),
        steps=7000, gamma_start=1.2e-4, gamma_end=1.5e-7, lock_x=1,
    )
    out = []
    for i, ok in enumerate(top_k):
        q_c, Wc, Hc = _center_rect(p_deep[i])
        ov = sat_max_overlap(q_c)
        if ov > 0.0:
            q_c[:, :2] *= (1.0 + 1e-11) / (1.0 - ov)
            q_c, Wc, Hc = _center_rect(q_c)
        if Wc <= w + 0.006:
            out.append((max(Wc - w, Hc - h), q_c, p_tags[ok]))
    out.sort(key=lambda x: x[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=40, help='Number of highest-leverage feasible bricks to synthesize')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    t0 = time.monotonic()
    mgr = CertifiedBookManager()
    cat = BrickCatalog()
    cat.load()
    print(f'BrickCatalog loaded: {len(cat.by_shape)} shapes, {sum(len(v) for v in cat.by_shape.values())} bricks', flush=True)

    vmap = compute_feasible_value_map(cat, mgr.Ls, mgr.ref, top_k=args.top)
    print(f'\nComputed {len(vmap)} FEASIBLE high-leverage Pareto bricks:')
    for i, rec in enumerate(vmap[:25], 1):
        print(f'  #{i:2d} ({rec["w"]:2d}x{rec["h"]:2d} g={rec["g"]:2d} N={rec["N"]:3d}) '
              f'cur_f={rec["cur_f"]:.4f} -> tgt_f={rec["target_f"]:.4f} | '
              f'k0={rec["k0_hits"]} score={rec["score"]:.5f} ns={rec["ns"][:8]}', flush=True)

    from family_gpu import FamilyGPUEngine, _center_rect, _inflated_rect_f, seed_karimi_tilted_brick, seed_liquid_crystal_brick, RATIONAL_ANGLES
    from sniper_lpeel import generate_2d_slice_and_lpeel_seeds
    globals().update(FamilyGPUEngine=FamilyGPUEngine, _center_rect=_center_rect, _inflated_rect_f=_inflated_rect_f,
                     seed_karimi_tilted_brick=seed_karimi_tilted_brick, seed_liquid_crystal_brick=seed_liquid_crystal_brick,
                     RATIONAL_ANGLES=RATIONAL_ANGLES)
    feng = FamilyGPUEngine()
    improved = []
    unlocked_ns = set()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_bf_worker_init) as pool:
        for idx, rec in enumerate(vmap, 1):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            w, h, g = rec['w'], rec['h'], rec['g']
            cur_f = rec['cur_f']
            tgt_f = rec['target_f']
            t_b = time.monotonic()

            sliced = generate_2d_slice_and_lpeel_seeds(cat, w, h, g, tgt_f, max_seeds=12)
            donors = []
            if (w, h, g) in cat.by_shape:
                donors.extend(cat.by_shape[(w, h, g)][:3])
            for _, arr_s, tg_s in sliced[:8]:
                bm = make_brick(w, h, g, arr_s, tag=tg_s, check_ov=False)
                if bm is not None:
                    donors.append(bm)
            for dw in (-1, 0, 1):
                for dh in (-1, 0, 1):
                    for dg in (-1, 0, 1):
                        if dw == 0 and dh == 0 and dg == 0:
                            continue
                        nk = (min(w + dw, h + dh), max(w + dw, h + dh), g + dg)
                        if nk in cat.by_shape:
                            donors.append(cat.by_shape[nk][0])

            res = feng.synthesize_brick_gpu(w, h, g, target_f=tgt_f, seed_bricks=donors, B=512, sa_sweeps=6500)
            sel = [(f_g, q_g, tg) for f_g, q_g, tg in res[:6] if f_g < cur_f + 0.015]
            jobs = [(w, h, g, q_g, False) for _, q_g, _ in sel]
            best_f, best_q, best_tg = cur_f, None, ''
            if jobs:
                pol_res = list(pool.map(_polish_brick_worker, jobs))
                for (fp, qp), (_, _, tg) in zip(pol_res, sel):
                    if qp is not None and fp < best_f - 1e-5:
                        best_f, best_q, best_tg = fp, qp, tg

            dt = time.monotonic() - t_b
            if best_q is not None and best_f < cur_f - 1e-5:
                nb = make_brick(w, h, g, best_q, tag=f'g35bf_{best_tg[:10]}', check_ov=True)
                if nb is not None and cat.add(nb, check_ov=False):
                    print(f'[{idx:2d}/{len(vmap)}] *** BRICK WIN ({w}x{h} g={g} N={w*h+g}) '
                          f'{cur_f:.5f} -> {best_f:.5f} (df={cur_f-best_f:+.5f}, tgt={tgt_f:.5f}) '
                          f'in {dt:.1f}s [{best_tg}] unlocks={rec["ns"][:6]}', flush=True)
                    improved.append(dict(w=w, h=h, g=g, old_f=cur_f, new_f=best_f, tgt_f=tgt_f, ns=rec['ns']))
                    if best_f <= tgt_f + 0.008:
                        unlocked_ns.update(rec['ns'])
                    if len(improved) % 5 == 0:
                        cat.save()
            else:
                g0 = res[0][0] if res else 1.0
                print(f'[{idx:2d}/{len(vmap)}] ({w}x{h} g={g} N={w*h+g}) cur={cur_f:.5f} gpu={g0:.5f} tgt={tgt_f:.5f} ({dt:.1f}s)', flush=True)

    if improved:
        cat.save()
    out = HERE / 'campaign35c_brick_factory.json'
    out.write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        bricks_improved=len(improved),
        unlocked_ns=sorted(unlocked_ns),
        improved=improved,
    ), indent=2), encoding='utf8')
    print(f'\nCampaign 35C DONE in {time.monotonic()-t0:.1f}s | {len(improved)} bricks improved | {len(unlocked_ns)} groups unlocked!', flush=True)


if __name__ == '__main__':
    main()
