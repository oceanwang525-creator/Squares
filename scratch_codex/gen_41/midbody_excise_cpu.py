"""Gen 41B (CPU 14 workers): Exhaustive Full-Interior Mid-Body Cross-Excision (`MID-IEXC`) Scanner & Polisher!

Key breakthrough over Gen 37/38 `IEXC`:
  - Gen 37/38 ONLY tested cuts near the TR corner (`kx, ky in {6,8,10,12}`), which sliced straight
    through the beveled kiss-corners of 2-brick packings (like 973, 741, 972, 540)!
  - Sweeping ALL interior cut coordinates `xc, yc in [3 .. L_new - 3]` cuts straight through the
    uniform mid-body of BL, TL, and BR while keeping all 4 outer walls AND the beveled kiss-corner
    100% intact!
  - Because f(m, S) strictly decreases with m for fixed S, shrinking larger REF_OK crystals
    (dk = -1..-8) starts -10mm to -60mm BELOW incumbent!

Dual output:
  1. Immediately polishes all exact-n seeds with `ov <= 0.095` on 14 CPU cores (ALM -> Infeasible SQP
     -> Exact IPM -> Sparse SOC) and publishes strict wins via official 1000x2 certifier + L-shell cascade!
  2. Saves the highest-leverage moderate-overlap seeds (`ov in (0.06, 0.28)` with `L_new < L_inc - 0.004`)
     with their exact cut coordinates `(xc, yc)` to `scratch_codex/gen_41/midbody_gpu_queue/` for our
     RTX 5090 B=512 Ultra-Deep Cut-Seam Melt!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
OUT_DIR = Path(__file__).resolve().parent
GPU_Q_DIR = OUT_DIR / 'midbody_gpu_queue'
STONE_DIR = GEN35 / 'stones'
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from periodic_grow import _filter_in_box, _konig_mis_merge
from family_bricks import sat_max_overlap, sat_total_penalty
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success


def _drop_worst(arr: np.ndarray, k_drop: int) -> np.ndarray:
    q = arr.copy()
    for _ in range(k_drop):
        if len(q) <= 2:
            break
        xy = q[:, :2]
        pairs = cKDTree(xy).query_pairs(1.42, output_type='ndarray')
        if len(pairs) == 0:
            q = q[:-1]; continue
        ii, jj = pairs[:, 0], pairs[:, 1]
        dx = xy[ii, 0] - xy[jj, 0]; dy = xy[ii, 1] - xy[jj, 1]
        ci, si = np.cos(q[ii, 2]), np.sin(q[ii, 2])
        cj, sj = np.cos(q[jj, 2]), np.sin(q[jj, 2])
        ext = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(-si * cj + ci * sj))
        sep = np.maximum(
            np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
            np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
        )
        ov = np.maximum(0.0, ext - sep)
        load = np.zeros(len(q))
        np.add.at(load, ii, ov); np.add.at(load, jj, ov)
        q = np.delete(q, int(np.argmax(load)), axis=0)
    return q


def _pad_in_seam(arr: np.ndarray, k_add: int, xc: float, yc: float, L_new: float, da: float) -> np.ndarray:
    """Insert k_add squares into largest empty gaps near the cut cross (xc, yc)."""
    q = arr.copy()
    tree = cKDTree(q[:, :2])
    # Sample candidate points along the x=xc and y=yc cut strips
    pts = []
    for y in np.linspace(0.6, L_new - 0.6, int(2 * L_new)):
        for dx in (-0.35, 0.0, 0.35):
            px = min(L_new - 0.55, max(0.55, xc + dx))
            pts.append((px, float(y)))
    for x in np.linspace(0.6, L_new - 0.6, int(2 * L_new)):
        for dy in (-0.35, 0.0, 0.35):
            py = min(L_new - 0.55, max(0.55, yc + dy))
            pts.append((float(x), py))
    p_arr = np.asarray(pts, dtype=np.float64)
    dists, _ = tree.query(p_arr, k=1)
    order = np.argsort(-dists)
    added = []
    for idx in order:
        if len(added) >= k_add:
            break
        px, py = p_arr[idx]
        if all(math.hypot(px - ax, py - ay) >= 0.85 for ax, ay, _ in added):
            # Pick angle (0 or da) minimizing local overlap
            best_a, best_o = 0.0, 1e9
            for a_try in (0.0, da, -da):
                cand = np.vstack([q, np.array([[px, py, a_try]])])
                # local overlap around (px, py)
                near = cand[np.hypot(cand[:, 0] - px, cand[:, 1] - py) < 1.5]
                o = float(sat_max_overlap(near))
                if o < best_o:
                    best_o, best_a = o, a_try
            added.append((px, py, best_a))
    if added:
        q = np.vstack([q, np.asarray(added, dtype=np.float64)])
    return q


def _scan_midbody_target(task: Tuple[int, float, float, List[Tuple[int, int, float, np.ndarray]], float, float]) -> Tuple[int, list, list]:
    """Scan all full-interior (xc, yc) excision cuts for one target n."""
    n, L_inc, L_ref, donor_list, cpu_ov_cap, gpu_ov_cap = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, [], [])

    cpu_hits = []
    gpu_hits = []
    seen = set()

    for nd, adk, Ld, qd in donor_list:
        L_new = Ld - float(adk)
        if L_new > L_inc + 0.002 or L_new < 7.0:
            continue
        ang = np.minimum(np.mod(qd[:, 2], math.pi / 2), math.pi / 2 - np.mod(qd[:, 2], math.pi / 2))
        t_a = ang[ang > 0.06]
        da = float(np.median(t_a)) if len(t_a) >= 4 else math.radians(22.0)

        # Sweep full interior cuts xc, yc in [3 .. L_new - 3] (step 2 -> ~12x12 grid, ultra fast!)
        step = 2 if L_new >= 18.0 else 1
        xs = list(range(3, int(L_new) - 2, step))
        ys = list(range(3, int(L_new) - 2, step))

        best_d_cpu = None
        best_d_gpu = None
        for xc in xs:
            m_xl = qd[:, 0] <= xc + 0.45
            m_xr = qd[:, 0] >= xc + adk - 0.45
            for yc in ys:
                m_yb = qd[:, 1] <= yc + 0.45
                m_yt = qd[:, 1] >= yc + adk - 0.45
                q_bl = _filter_in_box(qd[m_xl & m_yb], L_new, wtol=0.03)
                q_tl = _filter_in_box(qd[m_xl & m_yt] + [0.0, -adk, 0.0], L_new, wtol=0.03)
                q_br = _filter_in_box(qd[m_xr & m_yb] + [-adk, 0.0, 0.0], L_new, wtol=0.03)
                q_tr = _filter_in_box(qd[m_xr & m_yt] + [-adk, -adk, 0.0], L_new, wtol=0.03)
                tot_est = len(q_bl) + len(q_tl) + len(q_br) + len(q_tr)
                if tot_est < n - 2:
                    continue
                for tol in (0.015, 0.042, 0.085, 0.145):
                    acc = _konig_mis_merge(q_tl, q_br, tol=tol)
                    acc = _konig_mis_merge(acc, q_tr, tol=tol)
                    acc = _konig_mis_merge(acc, q_bl, tol=tol)
                    diff = len(acc) - n
                    if not (-2 <= diff <= 3):
                        continue
                    if diff > 0:
                        arr = _drop_worst(acc, diff)
                    elif diff < 0:
                        arr = _pad_in_seam(acc, -diff, float(xc), float(yc), L_new, da)
                    else:
                        arr = acc
                    if len(arr) != n:
                        continue
                    ov = float(sat_max_overlap(arr))
                    if ov <= cpu_ov_cap:
                        sc = (L_new - L_inc) + 0.45 * ov + 0.005 * abs(diff)
                        if best_d_cpu is None or sc < best_d_cpu[0]:
                            best_d_cpu = (sc, L_new, ov, arr, f'MID_{nd}d-{adk}_{xc}x{yc}_t{int(tol*1000)}_df{diff:+d}', xc, yc)
                    if ov <= gpu_ov_cap and L_new <= L_inc - 0.003:
                        sc_g = (L_new - L_inc) + 0.25 * ov + 0.004 * abs(diff)
                        if best_d_gpu is None or sc_g < best_d_gpu[0]:
                            best_d_gpu = (sc_g, L_new, ov, arr, f'MIDG_{nd}d-{adk}_{xc}x{yc}_t{int(tol*1000)}_df{diff:+d}', xc, yc)
                    if ov <= 0.06:
                        break
        if best_d_cpu is not None:
            cpu_hits.append(best_d_cpu)
        if best_d_gpu is not None:
            gpu_hits.append(best_d_gpu)

    cpu_hits.sort(key=lambda x: x[0])
    gpu_hits.sort(key=lambda x: x[0])
    return (n, cpu_hits[:4], gpu_hits[:4])


def _polish_worker(task: Tuple[int, np.ndarray, float, float, str]) -> Tuple[int, float, Optional[np.ndarray], str]:
    n, q_in, L_inc, L_ref, tag = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from long_ipm import _alm_prepolish
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from infeasible_corner_sqp import solve_infeasible_sqp
        from family_bricks import sat_max_overlap as _smo

        q = q_in.copy()
        ov0 = float(_smo(q))
        best_q, best_L = None, 1e9

        if ov0 > 0.020:
            qh = _alm_prepolish(q, L_inc - 0.0005, outer_iters=12, inner_iters=200)
            if qh is not None and float(_smo(qh)) < ov0:
                q = qh
                ov0 = float(_smo(q))

        if ov0 > 1e-10 and ov0 < 0.095:
            q_sqp = solve_infeasible_sqp(
                q, max(L_ref - 0.0005, L_inc - 0.004), steps=42, budget=22.0,
                max_rad=0.002, initial_radius=0.0012, finish=True,
            )
            if q_sqp is not None and float(_smo(q_sqp)) < 1e-9:
                q_c, L_c = _precision_clearance(q_sqp)
                if float(_smo(q_c)) < 0.0 and L_c < best_L:
                    best_q, best_L = q_c, float(L_c)
                    q = q_c

        q_c, L_c = _precision_clearance(q)
        if float(_smo(q_c)) < 0.0 and L_c < best_L:
            best_q, best_L = q_c, float(L_c)

        if best_q is not None and best_L < L_inc + 0.004:
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
            if qp is not None:
                qp_c, Lp_c = _precision_clearance(qp)
                if float(_smo(qp_c)) < 0.0 and Lp_c < best_L:
                    best_q, best_L = qp_c, float(Lp_c)

        if best_q is not None and best_L < L_inc + 0.002:
            qs = run_sparse_soc(best_q, steps=44, budget=18.0, initial_radius=0.00045, max_rad=0.0012, finish=True)
            if qs is not None:
                qs_c, Ls_c = _precision_clearance(qs)
                if float(_smo(qs_c)) < 0.0 and Ls_c < best_L:
                    best_q, best_L = qs_c, float(Ls_c)
            if best_L < L_inc - 1e-9:
                qs2 = run_sparse_soc(best_q, steps=54, budget=22.0, initial_radius=0.0005, max_rad=0.0016, finish=True)
                if qs2 is not None:
                    q2_c, L2_c = _precision_clearance(qs2)
                    if float(_smo(q2_c)) < 0.0 and L2_c < best_L:
                        best_q, best_L = q2_c, float(L2_c)
        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--top', type=int, default=160)
    ap.add_argument('--max-adk', type=int, default=7)
    ap.add_argument('--cpu-ov', type=float, default=0.095)
    ap.add_argument('--gpu-ov', type=float, default=0.28)
    args = ap.parse_args()

    GPU_Q_DIR.mkdir(parents=True, exist_ok=True)
    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()

    # Normalize all packings to [0, L]^2 (preserving exact original orientation!)
    norm_gs = {}
    for k in range(37, 1001):
        if k in mgr.gs:
            arr = mgr.gs[k].copy()
            c = np.abs(np.cos(arr[:, 2])); s = np.abs(np.sin(arr[:, 2])); hw = 0.5 * (c + s)
            arr[:, 0] -= float((arr[:, 0] - hw).min())
            arr[:, 1] -= float((arr[:, 1] - hw).min())
            norm_gs[k] = arr

    ranked = sorted(
        [((mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n), n) for n in range(100, 995)
         if n in mgr.ref and n != int(math.isqrt(n))**2 and (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n) > 2e-5],
        reverse=True,
    )
    targets = [n for _, n in ranked[:args.top]]
    print(f'=== GEN 41B FULL-INTERIOR MID-BODY EXCISION (CPU {args.workers}w) | targets={len(targets)} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)

    scan_tasks = []
    for n in targets:
        m = int(math.isqrt(n)); S = n - m * m
        L_inc = float(mgr.Ls[n]); L_ref = float(mgr.ref[n])
        f_inc = L_inc - m; f_ref = L_ref - m
        donors = []
        for adk in range(1, args.max_adk + 1):
            md = m + adk
            if md > 31:
                break
            # Try BOTH constant S (same surplus S, e.g. 973->853, 741->637, 972->636!) AND scaled S*md/m!
            sd_set = set()
            for ds in range(-2, 3):
                sd_set.add(S + ds)
                sd_set.add(int(round(S * (md / m))) + ds)
            for sd in sorted(sd_set):
                nd = md * md + sd
                if not (md * md < nd <= 1000) or nd not in norm_gs:
                    continue
                fd = float(mgr.Ls[nd]) - md
                if fd > f_inc + 0.0015:
                    continue
                if nd in mgr.ref and (mgr.Ls[nd] - mgr.ref[nd]) > 0.0030:
                    continue
                donors.append((fd - f_inc + 0.0005 * adk, nd, adk, float(mgr.Ls[nd]), norm_gs[nd]))
        donors.sort(key=lambda x: x[0])
        if donors:
            scan_tasks.append((n, L_inc, L_ref, [(x[1], x[2], x[3], x[4]) for x in donors[:16]], args.cpu_ov, args.gpu_ov))

    t0 = time.time()
    cpu_jobs = []
    gpu_saved = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for n, chits, ghits in pool.map(_scan_midbody_target, scan_tasks):
            L_inc = float(mgr.Ls[n]); L_ref = float(mgr.ref[n])
            for sc, L_new, ov, arr, tag, xc, yc in chits:
                cpu_jobs.append((n, arr, L_inc, L_ref, tag))
            for sc, L_new, ov, arr, tag, xc, yc in ghits[:2]:
                sp = GPU_Q_DIR / f'mid_n{n}_{tag[:36]}.npz'
                if not sp.exists():
                    np.savez_compressed(sp, arr=arr, n=n, L_new=L_new, L_inc=L_inc, ov=ov, xc=xc, yc=yc, tag=tag)
                    gpu_saved += 1

        print(f'Mid-Body scan done in {time.time()-t0:.1f}s -> {len(cpu_jobs)} CPU-clean seeds (ov<={args.cpu_ov}) & {gpu_saved} GPU-queue seeds (ov<={args.gpu_ov}, L_new<=L_inc-3mm)!', flush=True)

        total_wins = 0
        for b0 in range(0, len(cpu_jobs), 28):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            batch = cpu_jobs[b0: b0 + 28]
            tb = time.time()
            wins = {}
            for rn, bL, bq, btg in pool.map(_polish_worker, batch):
                L_inc = float(mgr.Ls[rn])
                if bq is not None and bL < L_inc - 1e-6:
                    print(f'  *** GEN41B MID-IEXC WIN n={rn:4d} ({btg}) L={bL:.6f} (dL={(L_inc-bL)*1000:+.3f}mm)', flush=True)
                    if rn not in wins or bL < wins[rn][0]:
                        wins[rn] = (bL, bq, btg)
                elif bq is not None and bL < L_inc + 0.0018:
                    sp = STONE_DIR / f'g41b_n{rn}_{int(round((bL-L_inc)*1e6)):+d}u_{btg[:18]}.npz'
                    if not sp.exists():
                        np.savez_compressed(sp, arr=bq, L=bL, tag=btg)
            print(f'  Batch {b0//28 + 1}/{(len(cpu_jobs)+27)//28} ({len(batch)} jobs, {time.time()-tb:.1f}s) -> {len(wins)} wins', flush=True)
            if wins:
                mgr.reload()
                cands = [(rn, bq, btg) for rn, (bL, bq, btg) in wins.items()]
                rep = mgr.try_certify_and_publish(cands, gen_tag='gen41b-mid-iexc', cascade_lshell=True, polish_cascade=True)
                if rep is not None:
                    total_wins += len(cands)

    print(f'=== GEN 41B MID-BODY EXCISION DONE in {(time.time()-t0)/60:.1f}m | wins={total_wins} | gpu_queue={gpu_saved} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)


if __name__ == '__main__':
    main()
