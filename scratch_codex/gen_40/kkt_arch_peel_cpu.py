r"""Gen 40C (Track 3): Joint X+Y KKT Min-Cut Arch-Peel Solver ((n+1)\{i*}, (n+2)\{ix,iy}, (n+3)\{i1,i2,i3})!

Exploits the observation that many Top-60 lagging groups n have a completely different REF_OK topology
at n+1, n+2, or n+3 only +6..+35 mm higher (e.g. 853<-854 +6.8mm, 989<-990 +7.9mm, 499<-500 +12.0mm,
800<-801 +9.3mm, 919<-920 +8.0mm, 602<-603 +10.3mm, 789<-791 +16.8mm, 637<-638 +14.9mm).

For each neighbor n+k (k=1,2,3):
  1. Computes exact KKT dual-load graph via `backbone_mincut.analyze(gs[n+k])` (HiGHS threads=1).
  2. Selects k-tuples of squares that simultaneously sever BOTH X-wall-to-wall and Y-wall-to-wall
     positive-dual arches (or maximize joint cut disruption + dual stress).
  3. Starts from ZERO-OVERLAP (n+k) \ cut and runs deep free-angle buckling Exact-Hessian IPM
     (`max_iters=45, do_buckling=True`) + capped Sparse SOC-IPM (`steps=48, max_rad=0.0018`)!
  4. Immediately publishes strict wins via official 1000x2 certifier + L-shell cascade, and banks
     every novel D4 > 0.04 near-optimal topology (L < L_inc + 0.004) into `stones/` for RTX 5090!

Pure CPU (zero CUDA imports); safe to run concurrently alongside RTX 5090 campaigns!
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
OUT_DIR = Path(__file__).resolve().parent
STONE_DIR = GEN35 / 'stones'
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from backbone_mincut import analyze as kkt_analyze
from family_bricks import sat_max_overlap, rect_bbox
from cert_publish import CertifiedBookManager


def _worker_init():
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


def _select_peel_sets(q_don: np.ndarray, k: int, max_sets: int = 8) -> List[Tuple[Tuple[int, ...], str]]:
    """Select up to `max_sets` k-tuples from q_don prioritizing Joint X+Y KKT arch cuts."""
    n_don = len(q_don)
    bb = kkt_analyze(q_don, budget=2.0, radius=0.0004, threshold=1e-4)
    if bb is None:
        # Fallback: highest-angle-variance / boundary-adjacent squares
        ang = np.mod(q_don[:, 2], math.pi / 2.0)
        af = np.minimum(ang, math.pi / 2.0 - ang)
        idx = np.argsort(-af)[:max(6, k * 4)]
        out = []
        for s in range(min(max_sets, len(idx) - k + 1)):
            out.append((tuple(int(idx[s + j]) for j in range(k)), f'fb_{s}'))
        return out

    stress = bb.stress
    cx = list(map(int, bb.cut_x))
    cy = list(map(int, bb.cut_y))
    cx_set, cy_set = set(cx), set(cy)
    inter = sorted(cx_set & cy_set, key=lambda i: -stress[i])
    top_x = sorted(cx, key=lambda i: -stress[i])[:8]
    top_y = sorted(cy, key=lambda i: -stress[i])[:8]
    top_s = list(map(int, np.argsort(-stress)[:16]))

    # Also prioritize tilted squares with high stress (often keystones!)
    ang = np.mod(q_don[:, 2], math.pi / 2.0)
    is_tilt = (ang > 0.06) & (ang < math.pi / 2.0 - 0.06)
    tilt_hot = [int(i) for i in np.argsort(-stress) if is_tilt[i]][:10]

    cands = []
    seen = set()

    def _add(ids: Tuple[int, ...], label: str):
        s_ids = tuple(sorted(set(ids)))
        if len(s_ids) != k or s_ids in seen:
            return
        seen.add(s_ids)
        sx, sy = bb.survives(s_ids)
        cuts_both = int((not sx) and (not sy))
        cuts_one = int((not sx) or (not sy))
        sc = 100.0 * cuts_both + 20.0 * cuts_one + float(sum(stress[i] for i in s_ids)) + 0.3 * sum(int(is_tilt[i]) for i in s_ids)
        cands.append((sc, s_ids, label + ('_XY' if cuts_both else ('_1A' if cuts_one else ''))))

    if k == 1:
        for i in inter[:4]:
            _add((i,), 'INT')
        for i in top_x[:4]:
            _add((i,), 'CX')
        for i in top_y[:4]:
            _add((i,), 'CY')
        for i in tilt_hot[:4]:
            _add((i,), 'TK')
        for i in top_s[:4]:
            _add((i,), 'ST')
    elif k == 2:
        # Joint X + Y pairs!
        for ix in (inter[:2] + top_x[:4]):
            for iy in (inter[:2] + top_y[:4]):
                if ix != iy:
                    _add((ix, iy), 'CXY')
        # Adjacent high-stress tilted pairs (opens a 2-square cavity!)
        xy = q_don[:, :2]
        for a in tilt_hot[:6]:
            d = np.hypot(xy[:, 0] - xy[a, 0], xy[:, 1] - xy[a, 1])
            nbrs = [int(j) for j in np.argsort(d)[1:6] if stress[j] > 1e-4 or is_tilt[j]]
            if nbrs:
                _add((a, nbrs[0]), 'ADJ')
        # Top stress pairs
        for a in range(min(4, len(top_s))):
            for b in range(a + 1, min(6, len(top_s))):
                _add((top_s[a], top_s[b]), 'ST2')
    else:  # k == 3
        # Cut X + Cut Y + hottest tilted keystone
        for ix in (inter[:2] + top_x[:3]):
            for iy in (inter[:2] + top_y[:3]):
                for it in (tilt_hot[:3] + top_s[:3]):
                    if len({ix, iy, it}) == 3:
                        _add((ix, iy, it), 'CXYT')
        # 3-square cluster around hottest tilted keystone
        xy = q_don[:, :2]
        for a in tilt_hot[:4]:
            d = np.hypot(xy[:, 0] - xy[a, 0], xy[:, 1] - xy[a, 1])
            nbrs = [int(j) for j in np.argsort(d)[:3]]
            _add(tuple(nbrs), 'CL3')

    cands.sort(key=lambda x: -x[0])
    return [(ids, lbl) for _, ids, lbl in cands[:max_sets]]


def _peel_polish_worker(task: Tuple[int, int, np.ndarray, float, float, str]) -> Tuple[int, float, Optional[np.ndarray], str]:
    """Deep free-angle buckling Exact-Hessian IPM + Sparse SOC collapse from zero-overlap peeled seed."""
    n, n_don, q_seed, L_inc, L_ref, tag = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from family_bricks import sat_max_overlap as _smo

        best_q, best_L = None, 1e9
        q = q_seed.copy()

        # Pass 1: Deep free-angle buckling IPM (collapses the KKT vacancy across the whole arch!)
        fp, qp = ipm_exact_hessian_polish(q, w_base=0.0, h_base=0.0, max_iters=42, do_buckling=True)
        if qp is not None:
            qp_c, Lp_c = _precision_clearance(qp)
            if float(_smo(qp_c)) < 0.0 and Lp_c < best_L:
                best_q, best_L = qp_c, float(Lp_c)

        # Pass 2: If already within +12mm of L_inc, run wide-radius Sparse SOC to let macro-shear slide!
        if best_q is not None and best_L < L_inc + 0.012:
            q_soc = run_sparse_soc(
                best_q, steps=44, budget=18.0,
                initial_radius=0.0008, max_rad=0.0018, finish=True,
            )
            if q_soc is not None:
                qs_c, Ls_c = _precision_clearance(q_soc)
                if float(_smo(qs_c)) < 0.0 and Ls_c < best_L:
                    best_q, best_L = qs_c, float(Ls_c)
            # Second IPM pass after SOC shear (often unlocks another 2-5mm collapse!)
            if best_L < L_inc + 0.005:
                _, qp2 = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
                if qp2 is not None:
                    q2_c, L2_c = _precision_clearance(qp2)
                    if float(_smo(q2_c)) < 0.0 and L2_c < best_L:
                        best_q, best_L = q2_c, float(L2_c)
            if best_L < L_inc - 1e-9:
                q_soc2 = run_sparse_soc(
                    best_q, steps=52, budget=22.0,
                    initial_radius=0.0005, max_rad=0.0016, finish=True,
                )
                if q_soc2 is not None:
                    qs2, Ls2 = _precision_clearance(q_soc2)
                    if float(_smo(qs2)) < 0.0 and Ls2 < best_L:
                        best_q, best_L = qs2, float(Ls2)

        return (n, best_L, best_q, tag)
    except Exception:
        return (n, 1e9, None, tag)


def _simple_d4_dist(p: np.ndarray, q: np.ndarray) -> float:
    """Fast CPU-only angle-distribution + radial-histogram D4 proxy (avoids importing gpu_engine!)."""
    def _feat(a):
        c = np.abs(np.cos(a[:, 2])); s = np.abs(np.sin(a[:, 2])); hw = 0.5 * (c + s)
        x0, x1 = (a[:, 0] - hw).min(), (a[:, 0] + hw).max()
        y0, y1 = (a[:, 1] - hw).min(), (a[:, 1] + hw).max()
        L = max(x1 - x0, y1 - y0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        r = np.hypot((a[:, 0] - cx) / L, (a[:, 1] - cy) / L)
        ang = np.minimum(np.mod(a[:, 2], math.pi / 2), math.pi / 2 - np.mod(a[:, 2], math.pi / 2))
        h1, _ = np.histogram(ang, bins=18, range=(0.0, math.pi / 4))
        h2, _ = np.histogram(r[ang > 0.06], bins=10, range=(0.0, 0.75))
        return np.r_[h1 / len(a), h2 / max(1, len(a))]
    return float(np.sum(np.abs(_feat(p) - _feat(q))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=80)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--max-k', type=int, default=3)
    args = ap.parse_args()

    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()}

    ranked = []
    for n in range(100, 999):
        gap = (mgr.Ls[n] - ref[n]) / math.sqrt(n)
        if gap > 3e-5:
            ranked.append((gap, n))
    ranked.sort(reverse=True)
    targets = [n for _, n in ranked[:args.top]]

    print(f'=== GEN 40C KKT JOINT-XY ARCH-PEEL (CPU {args.workers}w) | targets={len(targets)} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)

    # Pre-build peel jobs in batches of 10 targets so certified wins publish live!
    total_wins = 0
    total_stones = 0
    t_all = time.time()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for b_start in range(0, len(targets), 8):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            mgr.reload()
            batch_ns = targets[b_start: b_start + 8]
            jobs = []
            for n in batch_ns:
                L_inc = float(mgr.Ls[n])
                rL = float(ref[n])
                for k in range(1, args.max_k + 1):
                    nd = n + k
                    if nd > 1000:
                        continue
                    L_don = float(mgr.Ls[nd])
                    # Only peel if donor isn't wildly larger (within 18mm*k + 12mm)
                    if L_don - L_inc > 0.015 * k + 0.014:
                        continue
                    q_don = mgr.gs[nd]
                    n_sets = 5 if k == 1 else (4 if k == 2 else 2)
                    peel_sets = _select_peel_sets(q_don, k, max_sets=n_sets)
                    for ids, lbl in peel_sets:
                        keep = np.ones(len(q_don), dtype=bool)
                        for idx in ids:
                            keep[idx] = False
                        q_seed = q_don[keep].copy()
                        if len(q_seed) == n:
                            jobs.append((n, nd, q_seed, L_inc, rL, f'KKTP_{nd}m{k}_{lbl}'))

            if not jobs:
                continue
            t0 = time.time()
            wins_by_n: Dict[int, Tuple[float, np.ndarray, str]] = {}
            best_by_n: Dict[int, float] = {}
            for rn, bL, bq, btg in ex.map(_peel_polish_worker, jobs):
                L_inc = float(mgr.Ls[rn])
                if bq is not None:
                    if rn not in best_by_n or bL < best_by_n[rn]:
                        best_by_n[rn] = bL
                    if bL < L_inc - 1e-6:
                        print(f'  *** KKT-PEEL WIN n={rn:4d} ({btg}) L={bL:.6f} (dL={(L_inc-bL)*1000:+.3f}mm)', flush=True)
                        if rn not in wins_by_n or bL < wins_by_n[rn][0]:
                            wins_by_n[rn] = (bL, bq, btg)
                    elif bL < L_inc + 0.0035:
                        d_p = _simple_d4_dist(bq, mgr.gs[rn])
                        if d_p > 0.08:
                            sp = STONE_DIR / f'g40c_n{rn}_{int(round((bL-L_inc)*1e6)):+d}u_{btg[:18]}.npz'
                            if not sp.exists():
                                np.savez_compressed(sp, arr=bq, L=bL, tag=btg)
                                total_stones += 1

            dt = time.time() - t0
            close_str = ', '.join(f'{rn}:{(mgr.Ls[rn]-best_by_n[rn])*1000:+.2f}mm' for rn in batch_ns if rn in best_by_n)
            print(f'  Batch {b_start//8 + 1}/{(len(targets)+7)//8} ({len(jobs)} jobs, {dt:.1f}s) | wins={len(wins_by_n)} | stones={total_stones} | {close_str}', flush=True)

            if wins_by_n:
                mgr.reload()
                cands = [(rn, bq, btg) for rn, (bL, bq, btg) in wins_by_n.items()]
                rep = mgr.try_certify_and_publish(cands, gen_tag='gen40c-kkt-peel', cascade_lshell=True, polish_cascade=True)
                if rep is not None:
                    total_wins += len(cands)

    print(f'=== GEN 40C KKT-PEEL DONE in {(time.time()-t_all)/60:.1f}m | wins={total_wins} | stones={total_stones} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)


if __name__ == '__main__':
    main()
