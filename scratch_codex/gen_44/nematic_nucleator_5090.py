"""Gen 44B: RTX 5090 B=512 Long-Horizon (5M-Move!) Nematic Crystal Nucleator!

Why Top-14 smallest/highest-gap monsters (303, 341, 371, 373, 338, 401, 449, 461, 499, 530, 582, 585, 602, 636)
have resisted 3-second (`200k`-move, `breathe=0.04`, `nem_w=0`) episodes:
  - 200k moves (~400 sweeps/square) with 0.04 breathing CANNOT melt a 100-square tilted domain across a
    non-convex topological barrier or nucleate a fresh global dual-sign / pinwheel / slab crystal from scratch!
  - Meanwhile our RTX 5090 (170 SMs!) can run `B = 512` parallel chains x `5,000,000` moves (~10,000-16,000
    sweeps/square!) with the Kink-Free 4-Corner CUDA Nematic Rational-Angle Field (`nem_mode in {1, 2}`,
    `nem_w0 = 0.001..0.005` fading cleanly to 0 by frac=0.65) in ~30 seconds per group!

Seed Mix across B=512 chains:
  - 96 chains:  Cold jittered orth/tilted grid melt (`L0 = L_ref + 0.55 -> L_ref - 0.001`) across rational angles
                `theta in {16, 17.5, 19, 20.5, 22, 23.5, 25, 27, 45} deg` (both single-sign & dual-sign nematic!)
  - 144 chains: Deep-Breathe (`+0.35 -> L_ref - 0.001`) melt of doubled-catalog Fault-DP/DK/LBND/Slab macro-families
  - 160 chains: Deep-Breathe (`+0.25 -> L_ref - 0.001`) melt of fresh Gen 42B/43D XDK + 45-deg Diamond + TopoNiche basins
  - 112 chains: Deep-Breathe (`+0.22 -> L_ref - 0.001`) melt of incumbent `p0` + Keystone `DEL1(gs[n+1])`!
Followed by 10-round Aniso-Shear FP32 Crush -> Unbiased FP32 Heal -> FP64 `_varL_screen(steps=4500)` ->
14-CPU Exact 4-Stage Polish (`infeasible_corner_sqp -> polish_seed -> ipm_exact_hessian_polish -> corner_soc_sparse`)
-> atomic 1000x2 official dual certification!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN40 = ROOT / 'scratch_codex' / 'gen_40'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
sys.path[:0] = [str(HERE), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, rect_bbox, sat_max_overlap, extract_subbricks_from_packing
from topo_niche import TopoNiche
from self_learner import SelfLearner
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [str(HERE), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success
    import ipm_slow
    ipm_slow.IPM_OPTS = dict(ipm_slow.IPM_OPTS, threads=1)
    ipm_slow.DS_OPTS = dict(ipm_slow.DS_OPTS, threads=1)


def _exact_polish_worker(task):
    n, q_in, L_inc, L_ref, tag = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from long_ipm import polish_seed
        import long_ipm, ipm_slow
        long_ipm.step = ipm_slow.step
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from infeasible_corner_sqp import solve_infeasible_sqp
        from family_bricks import sat_max_overlap as _smo

        best_q, best_L = None, 1e9
        q = q_in.copy()
        ov0 = float(_smo(q))
        if ov0 > 1e-10 and ov0 < 0.055:
            q_sqp = solve_infeasible_sqp(q, max(L_ref, L_inc - 0.002), steps=34, budget=12.0, max_rad=0.002, initial_radius=0.001, finish=True)
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                qc, Lc = _precision_clearance(q_sqp)
                if float(_smo(qc)) < 0.0 and Lc < best_L:
                    best_q, best_L = qc, float(Lc)

        res = polish_seed((tag, q, L_inc, 0.015), stage4=None, stage4_v17=True)
        if res is not None and res[2] is not None:
            qc, Lc = _precision_clearance(res[2])
            if float(_smo(qc)) < 0.0 and Lc < best_L:
                best_q, best_L = qc, float(Lc)

        qc0, Lc0 = _precision_clearance(q)
        if float(_smo(qc0)) < 0.0 and Lc0 < best_L:
            best_q, best_L = qc0, float(Lc0)

        if best_q is not None and best_L < L_inc + 0.010:
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
            if qp is not None:
                qpc, Lpc = _precision_clearance(qp)
                if float(_smo(qpc)) < 0.0 and Lpc < best_L:
                    best_q, best_L = qpc, float(Lpc)

        if best_q is not None and best_L < L_inc + 0.002:
            qs = run_sparse_soc(best_q, steps=40, budget=16.0, initial_radius=0.00045, max_rad=0.0014, finish=True)
            if qs is not None:
                qsc, Lsc = _precision_clearance(qs)
                if float(_smo(qsc)) < 0.0 and Lsc < best_L:
                    best_q, best_L = qsc, float(Lsc)
            if best_L < L_inc - 1e-7:
                try:
                    qs2 = run_sparse_soc(best_q, steps=48, budget=18.0, initial_radius=0.0005, max_rad=0.0016, finish=True)
                    if qs2 is not None:
                        q2c, L2c = _precision_clearance(qs2)
                        if float(_smo(q2c)) < 0.0 and L2c < best_L:
                            best_q, best_L = q2c, float(L2c)
                except Exception:
                    pass
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def _make_cold_seed(n: int, L0: float, th_rad: float, dual: bool, rng: np.random.Generator) -> np.ndarray:
    """Create a well-spaced jittered grid inside [-L0/2, L0/2]^2 initialized to {0, +th, -th}."""
    m = int(math.ceil(math.sqrt(n)))
    xs = np.linspace(-0.5 * L0 + 0.65, 0.5 * L0 - 0.65, m)
    gx, gy = np.meshgrid(xs, xs, indexing='ij')
    pts = np.column_stack([gx.ravel(), gy.ravel()])[:n]
    pts += rng.uniform(-0.18, 0.18, size=pts.shape)
    ang = np.zeros(n, dtype=np.float64)
    # Seed 45% tilted (left/bottom channels) and 55% orth (TR core)!
    left_mask = pts[:, 0] < -0.15 * L0
    bot_mask = (pts[:, 1] < -0.15 * L0) & (~left_mask)
    if dual:
        ang[left_mask] = th_rad
        ang[bot_mask] = -th_rad
    else:
        ang[left_mask | bot_mask] = th_rad
    ang += rng.uniform(-0.08, 0.08, size=n)
    return np.column_stack([pts, ang])


def _load_stones(n: int, L_n: float, p0: np.ndarray, niche: TopoNiche, learner: SelfLearner) -> List[np.ndarray]:
    out = []
    for sdir in (GEN35 / 'stones', GEN40 / 'stones'):
        if not sdir.is_dir(): continue
        for sf in sorted(list(sdir.glob(f'stone-n{n}-*.npz')) + list(sdir.glob(f'*_n{n}_*.npz'))):
            try:
                with np.load(sf, allow_pickle=False) as z:
                    q = next((np.asarray(z[k], np.float64) for k in ('Q', 'q', 'arr', 'pose') if k in z), None)
                    if q is not None and q.shape == (n, 3) and np.isfinite(q).all():
                        out.append(q)
            except Exception:
                pass
    try:
        for qn, _, _ in niche.sample(n, L_n, limit=8, inc_arr=p0):
            out.append(qn)
    except Exception:
        pass
    for _, qe in learner.load_elites(n)[:6]:
        if qe.shape == (n, 3):
            out.append(qe)
    return out


def main():
    from gpu_engine import GPUEngine, normalize_pose, D4BasinSet, basin_dist_d4, topo_sig
    from family_gpu import FamilyGPUEngine, _center_rect
    from brick_sniper import extract_extended_bricks

    ap = argparse.ArgumentParser()
    ap.add_argument('--only', type=int, nargs='*', default=[303, 341, 371, 373, 338, 401, 449, 461, 499, 530, 582, 585, 602, 636, 643, 553])
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--steps', type=int, default=4_500_000, help='Total SA moves per chain (~10k-15k sweeps!)')
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--rounds', type=int, default=1)
    args = ap.parse_args()

    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    learner = SelfLearner(ROOT, DATA)
    niche = TopoNiche(DATA)
    gpu = GPUEngine(DATA / 'packing_gpu_fire.cu')
    feng = FamilyGPUEngine()
    feng.thermal = gpu.guard
    cat = BrickCatalog()
    cat.load()
    by_g = cat.oriented_pareto_by_g(include_secondary=True)
    stones_dir = GEN35 / 'stones'
    stop_path = ROOT / 'STOP_CODEX.txt'
    rng = np.random.default_rng(int(time.time()) & 0xFFFFFFFF)

    # Rational crystal angles spanning all known WR families
    ang_grid_deg = [16.5, 18.0, 19.5, 21.0, 22.5, 24.0, 25.5, 27.5, 45.0]
    B = args.B
    print(f'=== GEN 44B B={B} {args.steps/1e6:.1f}M-MOVE RTX 5090 NEMATIC CRYSTAL NUCLEATOR | targets={len(args.only)} | book={mgr.path.name} ===', flush=True)

    wins_log = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for idx_n, n in enumerate(args.only, 1):
            if stop_path.exists():
                break
            mgr.reload()
            L_n = float(mgr.Ls[n])
            L_ref = float(mgr.ref.get(n, L_n - 0.006))
            p0 = normalize_pose(mgr.gs[n])
            m = math.isqrt(n); S = n - m * m

            pre_fam = gpu.prepare_family_candidates(n, L_n, by_g, brick_cat=cat)
            stone_pool = _load_stones(n, L_n, p0, niche, learner)
            del1_pool = []
            if (n + 1) in mgr.gs:
                qn1 = normalize_pose(mgr.gs[n + 1])
                for k_del in range(min(8, n + 1)):
                    del1_pool.append(np.delete(qn1, int(rng.integers(0, n + 1)), axis=0))

            print(f'\n[{idx_n:2d}/{len(args.only)}] n={n:4d} (m={m}, S={S:2d}) inc={L_n:.6f} ref={L_ref:.6f} '
                  f'dL_ref={L_n-L_ref:+.5f} topo={topo_sig(p0)} | fam={len(pre_fam)} stones={len(stone_pool)}', flush=True)

            for r_i in range(args.rounds):
                if stop_path.exists():
                    break
                gpu.guard.check()
                t0 = time.monotonic()

                pos_list = []
                wx0 = np.zeros(B, dtype=np.float32)
                wx1 = np.zeros(B, dtype=np.float32)
                t0_a = np.zeros(B, dtype=np.float32)
                t1_a = np.full(B, 1e-9, dtype=np.float32)
                dom_a = np.zeros(B, dtype=np.float32)
                nw = np.zeros(B, dtype=np.float32)
                nm = np.zeros(B, dtype=np.int32)
                masks = np.ones((B, n), dtype=np.uint8)
                sprob = np.full(B, 0.5, dtype=np.float32)

                for b in range(B):
                    th_deg = ang_grid_deg[b % len(ang_grid_deg)]
                    th_rad = math.radians(th_deg)
                    is_single = (S <= 2) or ((b // len(ang_grid_deg)) % 3 == 0)
                    dom_a[b] = float(th_rad)
                    nm[b] = 1 if is_single else 2
                    wx1[b] = float(L_ref - 0.0005 - 0.004 * ((b % 4) / 3.0))

                    if b < int(0.20 * B):
                        # Bucket 1: From-scratch Cold Nematic Nucleation!
                        L_start = L_ref + 0.50 + 0.25 * (b % 4) / 3.0
                        pos_list.append(_make_cold_seed(n, L_start, th_rad, dual=not is_single, rng=rng))
                        wx0[b] = float(L_start)
                        t0_a[b] = float(10.0 ** (-1.8 - 1.0 * ((b % 5) / 4.0)))
                        nw[b] = float(0.0025 + 0.0035 * ((b % 3) / 2.0))
                    elif b < int(0.48 * B) and pre_fam:
                        # Bucket 2: Deep-Breathe Doubled-Catalog Macro-Families!
                        arr_s, msk_s, da_s, _ = pre_fam[b % len(pre_fam)]
                        q_c, _, _ = _center_rect(arr_s)
                        pos_list.append(q_c)
                        wx0[b] = float(L_n + 0.12 + 0.24 * ((b % 6) / 5.0))
                        t0_a[b] = float(10.0 ** (-2.3 - 1.2 * ((b % 5) / 4.0)))
                        dom_a[b] = float(da_s) if abs(da_s) > 0.05 else float(th_rad)
                        nw[b] = float(0.0012 * ((b % 3) / 2.0))
                    elif b < int(0.78 * B) and stone_pool:
                        # Bucket 3: Deep-Breathe Fresh XDK / 45-deg Diamond / TopoNiche Stones!
                        q_s, _, _ = _center_rect(stone_pool[b % len(stone_pool)])
                        pos_list.append(q_s)
                        wx0[b] = float(L_n + 0.08 + 0.22 * ((b % 6) / 5.0))
                        t0_a[b] = float(10.0 ** (-2.6 - 1.2 * ((b % 5) / 4.0)))
                        nw[b] = float(0.0015 * ((b % 3) / 2.0))
                    else:
                        # Bucket 4: Deep-Breathe Incumbent p0 + DEL1(gs[n+1])!
                        q_b = del1_pool[b % len(del1_pool)] if (del1_pool and (b % 2 == 0)) else p0
                        q_c, _, _ = _center_rect(q_b)
                        pos_list.append(q_c)
                        wx0[b] = float(L_n + 0.10 + 0.26 * ((b % 6) / 5.0))
                        t0_a[b] = float(10.0 ** (-2.4 - 1.3 * ((b % 5) / 4.0)))
                        nw[b] = float(0.0020 * ((b % 3) / 2.0))

                # Long-Horizon RTX 5090 Kink-Free 4-Corner Nematic Warp-SA!
                p_sa, e_sa = feng.run_sa_rect(
                    pos_list, wx0, wx0, wx1, wx1, t0_a, t1_a,
                    dom_a, nw, nm, masks, sprob, args.steps,
                )
                dt_sa = time.monotonic() - t0

                # Pick top-36 D4-diverse lowest-energy chains across all 4 buckets!
                ord_all = np.argsort(e_sa)
                picked = []
                dset = D4BasinSet(thresh=0.025)
                for bi in ord_all[:160]:
                    qn = normalize_pose(p_sa[bi])
                    if dset.is_novel(qn):
                        dset.add(qn)
                        picked.append(int(bi))
                        if len(picked) >= 32:
                            break
                if len(picked) < 16:
                    picked = ord_all[:24].tolist()
                K = len(picked)
                p_cr = p_sa[np.asarray(picked, dtype=np.int64)]

                # 10-round Anisotropic-Shear FP32 Crush -> Unbiased FP32 Heal at L_n!
                le = np.full(K, float(L_ref), dtype=np.float32)
                for rd in range(10):
                    if stop_path.exists(): break
                    sh = rng.uniform(-0.024, 0.024, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
                    cr = rng.uniform(0.003, 0.018, K).astype(np.float32)
                    p_cr, _ = feng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 260, 180, 900)
                le_h = np.full(K, float(L_n), dtype=np.float32)
                p_cr, _ = feng.run_f32_rect_crush(p_cr, le_h, le_h, le_h, le_h, 0, 0, 1200)

                cand_pool = [normalize_pose(p_cr[k]) for k in range(K)]
                best_dL, inc_inf, best_inf, best_dist, top_cands, new_elites = gpu._varL_screen(p0, L_n, cand_pool, steps=4500)
                dt_gpu = time.monotonic() - t0
                print(f'  r{r_i} SA({dt_sa:.1f}s) + Crush/FP64({dt_gpu-dt_sa:.1f}s) | e_sa_min={float(e_sa.min()):.3e} '
                      f'best_dL={best_dL:+.6f} d4={best_dist:.3f} cands={len(top_cands)}', flush=True)

                # Polish top 12 D4-diverse candidates in parallel on 14 CPU workers!
                cpu_jobs = []
                jset = D4BasinSet(thresh=0.018)
                for ci, cand in enumerate((top_cands or [])[:8]):
                    c_dL, c_q = cand[0], cand[1]
                    qn = normalize_pose(c_q)
                    if jset.is_novel(qn):
                        jset.add(qn)
                        cpu_jobs.append((n, c_q, L_n, L_ref, f'nuc44_r{r_i}_{ci}'))
                for ei, (g_el, q_el) in enumerate((new_elites or [])[:6]):
                    qn = normalize_pose(q_el)
                    if jset.is_novel(qn):
                        jset.add(qn)
                        cpu_jobs.append((n, q_el, L_n, L_ref, f'nuc44e_r{r_i}_{ei}'))

                if cpu_jobs:
                    tc = time.monotonic()
                    res_list = list(pool.map(_exact_polish_worker, cpu_jobs[:14]))
                    mgr.reload()
                    L_cur = float(mgr.Ls[n])
                    win_cands = []
                    new_st = 0
                    best_cL = 1e9
                    for rn, rL, rq, rtg in res_list:
                        if rq is None: continue
                        if rL < best_cL: best_cL = rL
                        if rL < L_cur - 1e-7:
                            win_cands.append((rn, rq, rtg))
                        elif rL < L_cur + 0.006:
                            d4v = basin_dist_d4(normalize_pose(rq), p0)
                            if d4v > 0.045:
                                sf = stones_dir / f'stone-n{n}-xdk_{rtg}_{int(round(1e6*(rL-L_cur))):+d}u.npz'
                                if not sf.exists():
                                    np.savez_compressed(sf, Q=rq, L=rL, deficit=rL - L_cur, d4=d4v, tag=rtg)
                                    new_st += 1
                    print(f'  CPU({len(cpu_jobs[:14])} jobs, {time.monotonic()-tc:.1f}s) best_dL={L_cur-best_cL:+.6f} wins={len(win_cands)} +stones={new_st}', flush=True)
                    if win_cands:
                        win_cands.sort(key=lambda x: float(rect_bbox(x[1])[1]))
                        rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen44b', cascade_lshell=True, polish_cascade=True)
                        if rep:
                            wins_log.append(rep)
                            added_b = 0
                            for wn in rep['wins']:
                                for b in extract_subbricks_from_packing(mgr.gs[wn], f'g44b_{wn}') + extract_extended_bricks(mgr.gs[wn], f'eg44b_{wn}'):
                                    if cat.add(b, check_ov=False):
                                        added_b += 1
                            if added_b:
                                cat.save()
                                by_g.clear()
                                by_g.update(cat.oriented_pareto_by_g(include_secondary=True))

    (HERE / 'gen44b_nucleator_summary.json').write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t_start, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nGEN 44B NEMATIC NUCLEATOR DONE in {(time.monotonic()-t_start)/60:.1f}m | best={mgr.path.name} | wins={len(wins_log)}', flush=True)


if __name__ == '__main__':
    main()
