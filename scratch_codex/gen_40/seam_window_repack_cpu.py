"""Gen 40E (Track 4): Non-Convex Seam-Window Discrete MILP Repacker -> Infeasible SQP -> IPM -> Sparse SOC!

Attacks Top-40 lagging groups + near-optimal stepping stones (e.g. post-636-1B, post-401-0B) by:
  1. Extracting exact KKT dual-load graph (`backbone_mincut.analyze`) to locate high-stress seam
     junctions between orthogonal and tilted domains.
  2. Carving a 16..28-square non-convex cavity combining KKT arch squares + adjacent rattle squares.
  3. Pre-shrinking the frozen exterior by dL in {0.0015, 0.0035} (strictly below L_inc!).
  4. Generating 250..450 discrete cavity pose candidates across {0, +theta, -theta, theta+-3deg, pi/4}
     (fine lattice + half-cell glides + chirality swaps) that clear the frozen exterior within tol=0.032.
  5. Solving a Clique-Strengthened Maximum-Weight Independent Set via HiGHS MILP (`scipy.optimize.milp`,
     threads=1) rewarding novel discrete transitions (orth<->tilt swaps, chirality flips, half-cell glides)
     to pack >= k squares inside the pre-shrunk non-convex cavity!
  6. Relaxing every exact-n MILP repack globally via Track 1 `solve_infeasible_sqp` -> `ipm_exact_hessian`
     -> `run_sparse_soc`, certifying wins live via 1000x2 dual certifier and banking D4-novel stones!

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
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
OUT_DIR = Path(__file__).resolve().parent
STONE_DIR = GEN35 / 'stones'
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds, OptimizeWarning
from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree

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
    sys.path[:0] = [str(OUT_DIR), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success


def _box_norm(q: np.ndarray) -> Tuple[np.ndarray, float]:
    p = q.copy()
    c = np.abs(np.cos(p[:, 2])); s = np.abs(np.sin(p[:, 2])); hw = 0.5 * (c + s)
    p[:, 0] -= float((p[:, 0] - hw).min())
    p[:, 1] -= float((p[:, 1] - hw).min())
    L = float(max((p[:, 0] + hw).max(), (p[:, 1] + hw).max()))
    return p, L


def _sat_batch_overlap(cands: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """For each pose in cands (M,3), return max SAT overlap against all poses in ref (R,3)."""
    M = len(cands)
    out = np.full(M, -1e9, dtype=np.float64)
    if M == 0 or len(ref) == 0:
        return out
    t_c = cKDTree(cands[:, :2])
    t_r = cKDTree(ref[:, :2])
    sdm = t_c.sparse_distance_matrix(t_r, max_distance=1.42, output_type='coo_matrix')
    if sdm.nnz == 0:
        return out
    ii, jj = sdm.row, sdm.col
    dx = cands[ii, 0] - ref[jj, 0]
    dy = cands[ii, 1] - ref[jj, 1]
    ci, si = np.cos(cands[ii, 2]), np.sin(cands[ii, 2])
    cj, sj = np.cos(ref[jj, 2]), np.sin(ref[jj, 2])
    ext = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(-si * cj + ci * sj))
    sep = np.maximum(
        np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
        np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
    )
    ov = ext - sep
    np.maximum.at(out, ii, ov)
    return out


def _sat_self_conflicts(cands: np.ndarray, tol: float = 0.032) -> List[Tuple[int, int]]:
    """Return all pairs (i < j) in cands whose SAT overlap exceeds tol."""
    M = len(cands)
    if M < 2:
        return []
    pairs = cKDTree(cands[:, :2]).query_pairs(1.42 - tol, output_type='ndarray')
    if len(pairs) == 0:
        return []
    ii, jj = pairs[:, 0], pairs[:, 1]
    dx = cands[ii, 0] - cands[jj, 0]
    dy = cands[ii, 1] - cands[jj, 1]
    ci, si = np.cos(cands[ii, 2]), np.sin(cands[ii, 2])
    cj, sj = np.cos(cands[jj, 2]), np.sin(cands[jj, 2])
    ext = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(-si * cj + ci * sj))
    sep = np.maximum(
        np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
        np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
    )
    hit = (ext - sep) > tol
    return list(zip(ii[hit].tolist(), jj[hit].tolist()))


def _greedy_clique_cover(M: int, edges: List[Tuple[int, int]]) -> List[List[int]]:
    """Cover conflict graph edges with maximal cliques (dramatically tightens MILP LP relaxation!)."""
    adj = [set() for _ in range(M)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    uncovered = set(edges)
    cliques = []
    # Sort edges by sum of degrees descending
    order = sorted(edges, key=lambda e: -(len(adj[e[0]]) + len(adj[e[1]])))
    for u, v in order:
        if (u, v) not in uncovered:
            continue
        clq = [u, v]
        common = adj[u] & adj[v]
        while common:
            # Pick vertex maximizing degree inside common
            w = max(common, key=lambda x: len(adj[x] & common))
            clq.append(w)
            common &= adj[w]
        cliques.append(clq)
        for i in range(len(clq)):
            a = clq[i]
            for j in range(i + 1, len(clq)):
                b = clq[j]
                uncovered.discard((a, b) if a < b else (b, a))
    return cliques


def _solve_window_milp(
    cav_orig: np.ndarray,
    ext_frozen: np.ndarray,
    L_shrunk: float,
    theta_band: float,
    tol: float = 0.032,
    time_limit: float = 2.0,
) -> Optional[np.ndarray]:
    """Build discrete candidate set inside carved cavity and solve clique-strengthened MILP for >= k squares."""
    k = len(cav_orig)
    cands = []
    is_novel = []

    # 1. Original cavity poses (clipped to shrunk box) + half-cell/quarter-cell glides & angle flips!
    ang_set = [0.0, theta_band, -theta_band, max(0.05, theta_band - 0.05), min(math.pi / 4, theta_band + 0.05), math.pi / 4]
    for row in cav_orig:
        x, y, a = float(row[0]), float(row[1]), float(row[2])
        cands.append((x, y, a)); is_novel.append(0.0)
        for da_n in (0.0, theta_band, -theta_band, math.pi / 4):
            if abs(((a - da_n + math.pi / 4) % (math.pi / 2)) - math.pi / 4) > 0.06:
                cands.append((x, y, da_n)); is_novel.append(1.0)
        for dx, dy in ((0.45, 0.0), (-0.45, 0.0), (0.0, 0.45), (0.0, -0.45), (0.35, 0.35), (-0.35, -0.35), (0.35, -0.35), (-0.35, 0.35)):
            cands.append((x + dx, y + dy, a)); is_novel.append(0.8)

    # 2. Fine lattice inside cavity bounding box (step 0.40) at {0, +theta, -theta}
    x0, x1 = float(cav_orig[:, 0].min()) - 0.3, float(cav_orig[:, 0].max()) + 0.3
    y0, y1 = float(cav_orig[:, 1].min()) - 0.3, float(cav_orig[:, 1].max()) + 0.3
    xs = np.arange(max(0.5, x0), min(L_shrunk - 0.5, x1) + 0.01, 0.42)
    ys = np.arange(max(0.5, y0), min(L_shrunk - 0.5, y1) + 0.01, 0.42)
    for gx in xs:
        for gy in ys:
            for a_try in (0.0, theta_band, -theta_band):
                cands.append((float(gx), float(gy), float(a_try)))
                is_novel.append(1.0)

    cand_arr = np.asarray(cands, dtype=np.float64)
    nov_arr = np.asarray(is_novel, dtype=np.float64)

    # Filter against box walls (wtol = 0.022)
    hc = 0.5 * (np.abs(np.cos(cand_arr[:, 2])) + np.abs(np.sin(cand_arr[:, 2])))
    wtol = 0.022
    in_box = (
        (cand_arr[:, 0] - hc >= -wtol) & (cand_arr[:, 0] + hc <= L_shrunk + wtol) &
        (cand_arr[:, 1] - hc >= -wtol) & (cand_arr[:, 1] + hc <= L_shrunk + wtol)
    )
    cand_arr = cand_arr[in_box]
    nov_arr = nov_arr[in_box]
    if len(cand_arr) < k:
        return None

    # Filter against frozen exterior (ov <= tol)
    ext_ov = _sat_batch_overlap(cand_arr, ext_frozen)
    ok_ext = ext_ov <= tol
    cand_arr = cand_arr[ok_ext]
    nov_arr = nov_arr[ok_ext]
    ext_ov = ext_ov[ok_ext]
    if len(cand_arr) < k:
        return None

    # Deduplicate near-identical poses (within 0.08 in x,y and 0.05 rad)
    keep = []
    for i in range(len(cand_arr)):
        dup = False
        for j in keep:
            if abs(cand_arr[i, 0] - cand_arr[j, 0]) < 0.09 and abs(cand_arr[i, 1] - cand_arr[j, 1]) < 0.09:
                da = abs(((cand_arr[i, 2] - cand_arr[j, 2] + math.pi / 4) % (math.pi / 2)) - math.pi / 4)
                if da < 0.06:
                    dup = True
                    break
        if not dup:
            keep.append(i)
            if len(keep) >= 340:
                break
    cand_arr = cand_arr[keep]
    nov_arr = nov_arr[keep]
    ext_ov = ext_ov[keep]
    M = len(cand_arr)
    if M < k:
        return None

    edges = _sat_self_conflicts(cand_arr, tol=tol)
    cliques = _greedy_clique_cover(M, edges)

    # Build sparse constraint matrix for cliques + minimum novelty constraint (force >= 3 novel poses!)
    rows, cols, vals, ub = [], [], [], []
    r_idx = 0
    for clq in cliques:
        for u in clq:
            rows.append(r_idx); cols.append(u); vals.append(1.0)
        ub.append(1.0)
        r_idx += 1

    # Require sum(x_u) <= k (we want exact k squares, maximizing weight!) and >= 2 novel squares!
    for u in range(M):
        rows.append(r_idx); cols.append(u); vals.append(1.0)
    ub.append(float(k))
    r_idx += 1

    # -sum(nov_u * x_u) <= -2.0 (at least 2 genuinely new discrete poses!)
    for u in range(M):
        if nov_arr[u] > 0.5:
            rows.append(r_idx); cols.append(u); vals.append(-1.0)
    ub.append(-2.0)
    r_idx += 1

    A = csc_matrix((vals, (rows, cols)), shape=(r_idx, M))
    # Weight: 1.0 per square + clearance bonus - small overlap penalty + novelty bonus!
    w = 1.0 + 0.06 * nov_arr - 0.4 * np.maximum(0.0, ext_ov)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        res = milp(
            c=-w,
            integrality=np.ones(M, dtype=np.int32),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(A, -np.inf, np.asarray(ub, dtype=np.float64)),
            options={'time_limit': time_limit},
        )
    if res.x is None:
        return None
    sel = np.where(res.x > 0.5)[0]
    if len(sel) < k:
        return None
    return cand_arr[sel[:k]].copy()


def _repack_worker(task: Tuple[int, np.ndarray, float, float, str]) -> Tuple[int, float, Optional[np.ndarray], str, List[Tuple[float, np.ndarray, str]]]:
    """Carve 4 KKT seam-junction cavities, run MILP repack at pre-shrunk L, polish with SQP->IPM->SOC!"""
    n, q_in, L_inc, L_ref, src_tag = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, src_tag, [])
    try:
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from infeasible_corner_sqp import solve_infeasible_sqp
        from family_bricks import sat_max_overlap as _smo

        q, L0 = _box_norm(q_in)
        bb = kkt_analyze(q, budget=2.0, radius=0.0004, threshold=1e-4)
        ang = np.mod(q[:, 2], math.pi / 2.0)
        af = np.minimum(ang, math.pi / 2.0 - ang)
        is_tilt = af > 0.06
        theta_band = float(np.median(af[is_tilt])) if np.any(is_tilt) else math.radians(22.0)

        # Find seam-junction anchors: high KKT stress + near orth/tilt interface!
        xy = q[:, :2]
        stress = bb.stress if bb is not None else np.ones(n)
        cut_set = set(map(int, bb.cut_x)) | set(map(int, bb.cut_y)) if bb is not None else set()

        # Seam score: square has both tilted and orth neighbors within 2.5 units + high KKT stress
        tree = cKDTree(xy)
        anchors = []
        for i in range(n):
            nbrs = tree.query_ball_point(xy[i], 2.6)
            nt = sum(int(is_tilt[j]) for j in nbrs)
            no = len(nbrs) - nt
            if nt >= 2 and no >= 2:
                sc = float(stress[i]) * (2.5 if i in cut_set else 1.0) + 0.05 * min(nt, no)
                anchors.append((sc, i))
        anchors.sort(reverse=True)
        # Pick up to 4 spatially separated anchors (>= 4.5 units apart)
        picked_anchors = []
        for _, i in anchors:
            if all(math.hypot(xy[i, 0] - xy[j, 0], xy[i, 1] - xy[j, 1]) >= 4.5 for j in picked_anchors):
                picked_anchors.append(i)
                if len(picked_anchors) >= 4:
                    break
        if not picked_anchors:
            picked_anchors = [int(np.argmax(stress))]

        best_q, best_L, best_tag = None, 1e9, src_tag
        stones = []

        for ai, anc in enumerate(picked_anchors):
            d_anc = np.hypot(xy[:, 0] - xy[anc, 0], xy[:, 1] - xy[anc, 1])
            for k_cav, dL_shrink in ((20, 0.0018), (26, 0.0035)):
                # Non-convex cavity: 60% closest stressed/seam squares + 40% adjacent rattle (low-stress) squares!
                near_idx = np.argsort(d_anc)[:min(n, k_cav * 2)]
                # Sort near_idx so anchor + close seam + nearby rattle are included cleanly
                cav_ids = list(near_idx[:int(0.65 * k_cav)])
                rem_near = [int(j) for j in near_idx[int(0.65 * k_cav):] if stress[j] < 0.05]
                cav_ids.extend(rem_near[:k_cav - len(cav_ids)])
                for j in near_idx:
                    if len(cav_ids) >= k_cav:
                        break
                    if int(j) not in cav_ids:
                        cav_ids.append(int(j))
                cav_mask = np.zeros(n, dtype=bool)
                cav_mask[cav_ids] = True
                cav_orig = q[cav_mask].copy()
                ext = q[~cav_mask].copy()

                # Pre-shrink exterior cleanly by dL_shrink!
                L_sh = L0 - dL_shrink
                xc = float(cav_orig[:, 0].mean())
                yc = float(cav_orig[:, 1].mean())
                # Shift right/top exterior inward by -dL_shrink to close the outer box to L_sh!
                ext[ext[:, 0] > xc, 0] -= dL_shrink
                ext[ext[:, 1] > yc, 1] -= dL_shrink
                he = 0.5 * (np.abs(np.cos(ext[:, 2])) + np.abs(np.sin(ext[:, 2])))
                ext[:, 0] = np.clip(ext[:, 0], he, L_sh - he)
                ext[:, 1] = np.clip(ext[:, 1], he, L_sh - he)
                # Shift cavity initial poses slightly toward center
                cav_orig[:, 0] = np.clip(cav_orig[:, 0] - 0.5 * dL_shrink, 0.5, L_sh - 0.5)
                cav_orig[:, 1] = np.clip(cav_orig[:, 1] - 0.5 * dL_shrink, 0.5, L_sh - 0.5)

                repacked = _solve_window_milp(cav_orig, ext, L_sh, theta_band, tol=0.032, time_limit=1.8)
                if repacked is None:
                    continue

                full = np.vstack([ext, repacked])
                ov0 = float(_smo(full))
                if ov0 > 0.055:
                    continue

                # Relax full field via Track 1 infeasible SQP -> IPM -> Sparse SOC!
                q_sqp = solve_infeasible_sqp(
                    full, max(L_ref - 0.0005, L_inc - dL_shrink), steps=36, budget=15.0,
                    max_rad=0.002, initial_radius=0.0012, finish=True,
                )
                if q_sqp is None or float(_smo(q_sqp)) > 1e-8:
                    continue
                q_c, L_c = _precision_clearance(q_sqp)
                if float(_smo(q_c)) >= 0.0:
                    continue
                if L_c < L_inc + 0.004:
                    _, qp = ipm_exact_hessian_polish(q_c, w_base=0.0, h_base=0.0, max_iters=28, do_buckling=True)
                    if qp is not None:
                        qp_c, Lp_c = _precision_clearance(qp)
                        if float(_smo(qp_c)) < 0.0 and Lp_c < L_c:
                            q_c, L_c = qp_c, float(Lp_c)
                if L_c < L_inc + 0.0025:
                    qs = run_sparse_soc(q_c, steps=36, budget=14.0, initial_radius=0.00045, max_rad=0.0012, finish=True)
                    if qs is not None:
                        qs_c, Ls_c = _precision_clearance(qs)
                        if float(_smo(qs_c)) < 0.0 and Ls_c < L_c:
                            q_c, L_c = qs_c, float(Ls_c)
                tag_hit = f'MILP_{src_tag}_a{ai}_k{k_cav}'
                if L_c < best_L:
                    best_L, best_q, best_tag = float(L_c), q_c, tag_hit
                if L_c < L_inc + 0.002:
                    stones.append((float(L_c), q_c, tag_hit))

        return (n, best_L, best_q, best_tag, stones)
    except Exception:
        return (n, 1e9, None, src_tag, [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=45)
    ap.add_argument('--workers', type=int, default=14)
    args = ap.parse_args()

    STONE_DIR.mkdir(parents=True, exist_ok=True)
    mgr = CertifiedBookManager()
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()}

    ranked = sorted([((mgr.Ls[n] - ref[n]) / math.sqrt(n), n) for n in range(100, 1001) if (mgr.Ls[n] - ref[n]) > 2e-4], reverse=True)
    targets = [n for _, n in ranked[:args.top]]

    jobs = []
    for n in targets:
        jobs.append((n, mgr.gs[n], float(mgr.Ls[n]), float(ref[n]), 'INC'))
    # Also include high-heterogeneity legacy stones post-636-1B & post-401-0B!
    for sp, sn, stg in (
        (ROOT / 'scratch_astra' / 'gen_10' / 'stonesgpu' / 'post-636-1B.npz', 636, 'ST636B'),
        (ROOT / 'scratch_astra' / 'gen_10' / 'stonesgpu' / 'post-401-0B.npz', 401, 'ST401B'),
    ):
        if sp.is_file():
            z = np.load(sp)
            arr = z['arr'] if 'arr' in z else (z['q'] if 'q' in z else z[list(z.keys())[0]])
            if arr.ndim == 2 and arr.shape == (sn, 3):
                jobs.append((sn, arr.astype(np.float64), float(mgr.Ls[sn]), float(ref[sn]), stg))

    print(f'=== GEN 40E TRACK-4 SEAM-WINDOW MILP REPACK (CPU {args.workers}w) | jobs={len(jobs)} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)
    t0 = time.time()
    wins = []
    n_stones = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for rn, bL, bq, btg, st_list in ex.map(_repack_worker, jobs):
            L_inc = float(mgr.Ls[rn])
            if bq is not None:
                dL_mm = (L_inc - bL) * 1000.0
                if bL < L_inc - 1e-6:
                    print(f'  *** TRACK-4 MILP WIN n={rn:4d} ({btg}) L={bL:.6f} (dL={dL_mm:+.3f}mm)', flush=True)
                    wins.append((rn, bq, btg))
                elif dL_mm > -2.5:
                    print(f'  [near] n={rn:4d} ({btg}) dL={dL_mm:+.3f}mm', flush=True)
            for sL, sq, stg in st_list:
                sp = STONE_DIR / f'g40e_n{rn}_{int(round((sL-L_inc)*1e6)):+d}u_{stg[:16]}.npz'
                if not sp.exists():
                    np.savez_compressed(sp, arr=sq, L=sL, tag=stg)
                    n_stones += 1

    if wins:
        mgr.reload()
        mgr.try_certify_and_publish(wins, gen_tag='gen40e-milp-seam', cascade_lshell=True, polish_cascade=True)
    print(f'=== GEN 40E MILP SEAM-WINDOW DONE in {(time.time()-t0)/60:.1f}m | wins={len(wins)} | stones={n_stones} | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)


if __name__ == '__main__':
    main()
