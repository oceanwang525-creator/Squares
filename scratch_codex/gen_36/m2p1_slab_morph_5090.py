"""Gen 36B: RTX 5090 B=512 m^2+1 Slab-Morphing & Pareto (w, m, g=1) Factory!

Targets ALL lagging m^2+1 groups (401, 530->577, 785, 842->901->962, 677, 626, 577, 442->485)
where EVERY world record is an exact symmetric (w + f) x (m + f) brick (N = w*m + 1, g = 1)
padded with (m - w) pure orthogonal columns!

Because the slab has only N = w*m + 1 (~260..480) squares instead of m^2 + 1 (~401..962),
RTX 5090 B=512 runs 3x-4x faster and explores 8+ distinct widths w in [12..20] seeded by:
  1. Direct cross-order donor slabs extracted from ALL current m^2+1 champions (401, 442, 577,
     626, 730, 785, 842), morphed via BOTH affine stretch AND König vertical-split splicing!
  2. Exact BrickCatalog g=1 donors at (w+-1, m+-2)
  3. Dense fine-grid Karimi sliding-lane lattices across 18.0°..26.6° + Liquid Crystal B=512!
  4. Fixed `ipm_exact_hessian_polish(max_iters=40, do_buckling=True)` -> pad to m^2+1 ->
     Capped Sparse SOC -> `CertifiedBookManager` with AUTOMATIC L-shell cascade!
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
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
sys.path[:0] = [
    str(HERE), str(GEN35), str(DATA), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, make_brick, rect_bbox, sat_max_overlap
from periodic_grow import _konig_mis_merge, _filter_in_box
from sqp_ipm_polish import ipm_exact_hessian_polish
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [
        str(HERE), str(GEN35), str(DATA), str(ROOT),
        str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
    ]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success


def _polish_slab_worker(task: Tuple[int, int, np.ndarray, float, str]) -> Tuple[float, Optional[np.ndarray], str]:
    w, m, q, f_inc, tag = task
    try:
        fp, qp = ipm_exact_hessian_polish(q, w_base=float(w), h_base=float(m), lock_x=False, max_iters=40, do_buckling=True)
        if qp is None:
            return 1e9, None, tag
        # Check strict clearance
        ov = float(sat_max_overlap(qp))
        if ov > 0.0:
            qp[:, :2] *= (1.0 + 1e-11) / (1.0 - ov)
        _, W, H = rect_bbox(qp)
        f_real = max(W - w, H - m)
        return float(f_real), qp, tag
    except Exception:
        return 1e9, None, tag


def extract_m2p1_champion_slabs(mgr: CertifiedBookManager) -> List[Tuple[int, int, float, np.ndarray]]:
    """Extract the minimal (w, m, g=1) vertical tilted slab from every champion m^2+1 group."""
    slabs = []
    for m in (20, 21, 24, 25, 27, 28, 29):
        n = m * m + 1
        if n not in mgr.gs:
            continue
        q = mgr.gs[n].copy()
        L = mgr.Ls[n]
        th = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
        ex = 0.5 * (np.abs(c) + np.abs(s))
        x = q[:, 0] - (q[:, 0] - ex).min()
        y = q[:, 1] - (q[:, 1] - ex).min()
        til = np.abs(th) > 0.04
        if not til.any():
            continue
        if (x[til].max() - x[til].min()) > (y[til].max() - y[til].min()):
            x, y = y, x
            th = -th
        if np.median(th[til]) < 0:
            x = L - x
            th = -th
        xlo = float((x[til] - ex[til]).min())
        xhi = float((x[til] + ex[til]).max())
        in_slab = (x - ex >= xlo - 0.12) & (x + ex <= xhi + 0.12)
        arr = np.column_stack([x[in_slab] - xlo, y[in_slab], th[in_slab]])
        w_s = int(round((xhi - xlo) - (L - m)))
        if len(arr) == w_s * m + 1:
            slabs.append((w_s, m, float(L - m), arr))
    return slabs


def morph_slab_donors(
    target_w: int,
    target_m: int,
    target_f: float,
    champ_slabs: List[Tuple[int, int, float, np.ndarray]],
    cat: BrickCatalog,
) -> List[dict]:
    """Build rich morphing donors of exact size N = target_w * target_m + 1 for (target_w, target_m, g=1)."""
    N_tgt = target_w * target_m + 1
    donors = []
    # 1. Exact or neighbor catalog bricks
    for dw in (-2, -1, 0, 1, 2):
        for dm in (-2, -1, 0, 1, 2):
            nw, nm = target_w + dw, target_m + dm
            if nw < 8 or nm < 12:
                continue
            key = (min(nw, nm), max(nw, nm), 1)
            if key in cat.by_shape:
                donors.extend(cat.by_shape[key][:2])

    # 2. Cross-order champion slabs morphed to (target_w, target_m)
    Wt = target_w + target_f
    Ht = target_m + target_f
    for wd, md, fd, arr_d in champ_slabs:
        Wd, Hd = wd + fd, md + fd
        # Method A: Vertical König split-splice when wd == target_w and |md - target_m| <= 3
        if wd == target_w and 1 <= abs(target_m - md) <= 3:
            dk = target_m - md
            c_bot = arr_d[(arr_d[:, 1] <= Ht * 0.55) & (arr_d[:, 1] >= 0.4)]
            c_top = arr_d.copy()
            c_top[:, 1] += dk
            c_top = c_top[(c_top[:, 1] >= Ht * 0.45) & (c_top[:, 1] <= Ht - 0.4)]
            for tol in (0.04, 0.12, 0.22):
                mis = _konig_mis_merge(c_bot, c_top, tol=tol)
                if abs(len(mis) - N_tgt) <= 4:
                    q_adj = _resize_exact_n(mis, N_tgt, Wt, Ht)
                    bm = make_brick(min(target_w, target_m), max(target_w, target_m), 1, q_adj, tag=f'kspl_{wd}x{md}', check_ov=False)
                    if bm is not None:
                        donors.append(bm)
                    break

        # Method B: Affine scale + exact N adjust from ANY nearby champion slab
        if abs(wd - target_w) <= 3 and abs(md - target_m) <= 5:
            q_s = arr_d.copy()
            q_s[:, 0] *= Wt / Wd
            q_s[:, 1] *= Ht / Hd
            q_adj = _resize_exact_n(q_s, N_tgt, Wt, Ht)
            bm = make_brick(min(target_w, target_m), max(target_w, target_m), 1, q_adj, tag=f'aff_{wd}x{md}', check_ov=False)
            if bm is not None:
                donors.append(bm)

    return donors[:16]


def _resize_exact_n(arr: np.ndarray, N_tgt: int, W: float, H: float) -> np.ndarray:
    """Adjust square count gently to exact N_tgt by trimming edge-orth or padding interior/edge slots."""
    q = arr.copy()
    if len(q) == N_tgt:
        return q
    if len(q) > N_tgt:
        # Prefer dropping squares closest to corners or with highest overlap
        from scipy.spatial import cKDTree
        extra = len(q) - N_tgt
        for _ in range(extra):
            tree = cKDTree(q[:, :2])
            d, _ = tree.query(q[:, :2], k=2)
            drop = int(np.argmin(d[:, 1]))
            q = np.delete(q, drop, axis=0)
        return q
    # len(q) < N_tgt: insert in largest clearance cavities inside [0.55, W-0.55] x [0.55, H-0.55]
    from scipy.spatial import cKDTree
    need = N_tgt - len(q)
    xs = np.linspace(0.55, W - 0.55, max(20, int(W * 2.5)))
    ys = np.linspace(0.55, H - 0.55, max(28, int(H * 2.5)))
    XX, YY = np.meshgrid(xs, ys)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    for _ in range(need):
        tree = cKDTree(q[:, :2])
        dists, nn = tree.query(pts, k=1)
        idx = int(np.argmax(dists))
        th = float(q[nn[idx], 2])
        q = np.vstack([q, [[float(pts[idx, 0]), float(pts[idx, 1]), th]]])
    return q


def pad_slab_to_square(q_slab: np.ndarray, w: int, m: int, f_val: float) -> np.ndarray:
    """Pad a valid (w+f) x (m+f) brick (N = w*m+1) with (m - w) pure orthogonal columns into [0, m+f]^2."""
    q = q_slab.copy()
    c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
    ex = 0.5 * (np.abs(c) + np.abs(s))
    q[:, 0] -= (q[:, 0] - ex).min()
    q[:, 1] -= (q[:, 1] - ex).min()
    W = float((q[:, 0] + ex).max())
    H = float((q[:, 1] + ex).max())
    # Ensure vertical orientation: W ~ w + f, H ~ m + f
    if (W > H) and (w < m):
        q = q[:, [1, 0, 2]].copy()
        q[:, 2] = -q[:, 2]
        c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
        ex = 0.5 * (np.abs(c) + np.abs(s))
        q[:, 0] -= (q[:, 0] - ex).min()
        q[:, 1] -= (q[:, 1] - ex).min()
        W = float((q[:, 0] + ex).max())
        H = float((q[:, 1] + ex).max())
    L_box = max(m + f_val, H, W + (m - w))
    cols = []
    for k in range(m - w):
        xc = W + 0.5 + 1e-8 + k
        for r in range(m):
            yc = 0.5 + r * (L_box - 1.0) / max(1, m - 1) if m > 1 else 0.5
            cols.append((xc, yc, 0.0))
    if cols:
        return np.vstack([q, np.asarray(cols, dtype=np.float64)])
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ms', type=int, nargs='*', default=[23, 20, 28, 29, 26, 25, 24, 21])
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--sweeps', type=int, default=9000)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    cat = BrickCatalog()
    cat.load()
    champ_slabs = extract_m2p1_champion_slabs(mgr)
    print(f'Extracted {len(champ_slabs)} champion m^2+1 slabs: {[(w, m, round(f, 5)) for w, m, f, _ in champ_slabs]}', flush=True)

    from family_gpu import FamilyGPUEngine
    from corner_soc_sparse import run_sparse_soc, _precision_clearance
    feng = FamilyGPUEngine()
    stop_path = ROOT / 'STOP_CODEX.txt'

    wins_log = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        for m in args.ms:
            if stop_path.exists():
                break
            n = m * m + 1
            L_inc = mgr.Ls[n]
            L_ref = mgr.ref.get(n, L_inc - 0.005)
            f_inc = L_inc - m
            f_ref = L_ref - m
            if f_inc - f_ref < 0.00015:
                print(f'm={m} n={n} already near ref ({f_inc:.5f} vs {f_ref:.5f}), skipping.', flush=True)
                continue

            # Productive slab widths: 13..19 (plus 12, 20 for m=20/21/23)
            widths = list(range(13, min(m, 19) + 1))
            if m <= 23 and 12 not in widths:
                widths.append(12)
            if m == 20 and 20 not in widths:
                widths.append(20)
            # Prioritize most productive widths (15, 16, 14, 17, 18, 13, ...)
            widths.sort(key=lambda w: abs(w - 15.5))

            print(f'\n=== TARGET m={m} n={n} (f_inc={f_inc:.6f} -> f_ref={f_ref:.6f}, gap={f_inc-f_ref:+.6f}) | widths={widths} ===', flush=True)
            for w in widths:
                if stop_path.exists():
                    break
                L_inc = mgr.Ls[n]
                f_inc = L_inc - m
                tb = time.monotonic()
                donors = morph_slab_donors(w, m, f_ref, champ_slabs, cat)
                res = feng.synthesize_brick_gpu(
                    min(w, m), max(w, m), 1,
                    target_f=max(0.495, f_ref - 0.001),
                    seed_bricks=donors, B=args.B, sa_sweeps=args.sweeps,
                )
                sel = [(fg, qg, tg) for fg, qg, tg in res[:8] if fg < f_inc + 0.014]
                jobs = [(min(w, m), max(w, m), qg, f_inc, tg) for _, qg, tg in sel]
                best_f, best_q, best_tg = 1e9, None, ''
                if jobs:
                    pol = list(pool.map(_polish_slab_worker, jobs))
                    for fp, qp, tg in pol:
                        if qp is not None and fp < best_f:
                            best_f, best_q, best_tg = fp, qp, tg
                dt = time.monotonic() - tb
                g0 = res[0][0] if res else 1.0
                print(f'  w={w:2d}x{m:2d} (N={w*m+1:3d}, donors={len(donors):2d}, {dt:4.1f}s) gpu={g0:.6f} pol={best_f:.6f} (df={f_inc-best_f:+.6f}) [{best_tg}]', flush=True)

                if best_q is not None:
                    # Register in catalog if Pareto!
                    nb = make_brick(min(w, m), max(w, m), 1, best_q, tag=f'g36s_{best_tg[:8]}', check_ov=True)
                    if nb is not None and cat.add(nb, check_ov=False):
                        cat.save()
                    if best_f < f_inc - 1e-8:
                        # Pad to full m x m square + finish with Sparse SOC -> Official Dual Cert + L-Shell Cascade!
                        full_q = pad_slab_to_square(best_q, w, m, best_f)
                        qc, Lc = _precision_clearance(full_q)
                        if sat_max_overlap(qc) <= 0.0:
                            q_soc = run_sparse_soc(qc, steps=48, budget=25.0, initial_radius=0.0005, max_rad=0.0014, finish=True)
                            if q_soc is not None:
                                qs, Ls_v = _precision_clearance(q_soc)
                                if sat_max_overlap(qs) <= 0.0 and Ls_v < Lc:
                                    qc, Lc = qs, Ls_v
                            rep = mgr.try_certify_and_publish(
                                [(n, qc, f'g36slab_{w}x{m}_{best_tg[:8]}')],
                                gen_tag='gen36slab', cascade_lshell=True, polish_cascade=True,
                            )
                            if rep:
                                wins_log.append(rep)
                                # Refresh champion slabs immediately!
                                champ_slabs = extract_m2p1_champion_slabs(mgr)

    (HERE / 'gen36_m2p1_slab_summary.json').write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t_start, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nGen 36 m^2+1 Slab Factory DONE in {time.monotonic()-t_start:.1f}s | best={mgr.path.name} ({mgr.worse_score})', flush=True)


if __name__ == '__main__':
    main()
