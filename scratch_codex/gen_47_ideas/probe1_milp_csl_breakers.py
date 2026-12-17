"""Probe 1: Sparse Clique-MILP + Small-Angle CSL (+-Cross / L-Mono / Dual-Sign L)
for Integer-Box Breakers (133, 274, 605, 1000) and top lagging groups (303, 602).
Single-threaded CPU (<12s), zero GPU, scratch-only.
"""
from __future__ import annotations
import json, math, os, sys, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / '.public-merge-inputs'), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csc_matrix
from scipy.optimize import milp, LinearConstraint, Bounds

from family_bricks import sat_max_overlap, rect_bbox
from periodic_grow import _konig_mis_merge


def pair_overlaps(arr: np.ndarray, tol: float = 0.0):
    """Return arrays (i, j, ov) for all pairs with SAT overlap > tol."""
    n = len(arr)
    if n <= 1:
        return np.empty(0, int), np.empty(0, int), np.empty(0, float)
    pairs = cKDTree(arr[:, :2]).query_pairs(1.415, output_type='ndarray')
    if len(pairs) == 0:
        return np.empty(0, int), np.empty(0, int), np.empty(0, float)
    i, j = pairs[:, 0], pairs[:, 1]
    dx = arr[i, 0] - arr[j, 0]
    dy = arr[i, 1] - arr[j, 1]
    ci, si = np.cos(arr[i, 2]), np.sin(arr[i, 2])
    cj, sj = np.cos(arr[j, 2]), np.sin(arr[j, 2])
    co = ci * cj + si * sj
    so = si * cj - ci * sj
    rad = 0.5 * (1.0 + np.abs(co) + np.abs(so))
    sep = np.maximum(
        np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
        np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)),
    )
    ov = rad - sep
    m = ov > tol
    return i[m], j[m], ov[m]


def solve_budgeted_clique_milp(
    cand: np.ndarray,
    hard_tol: float = 0.025,
    soft_tol: float = 0.0005,
    ov_budget: float = 0.06,
    ov_weight: float = 4.0,
    time_limit: float = 0.25,
):
    """Exact Sparse Clique-MILP with budgeted soft seam overlaps!
    - Vertices with degree 0 in total conflict graph (ov > soft_tol) are fixed to 1.
    - Hard edges (ov > hard_tol): covered by greedy maximal cliques sum_{v in C} x_v <= 1.
    - Soft edges (soft_tol < ov <= hard_tol): binary y_e >= x_u + x_v - 1,
      sum ov_e * y_e <= ov_budget, penalized in objective by ov_weight * ov_e.
    """
    n = len(cand)
    if n == 0:
        return cand, 0.0, 0
    ii, jj, ov = pair_overlaps(cand, tol=soft_tol)
    if len(ii) == 0:
        return cand, 0.0, 0

    # Active seam vertices
    active_mask = np.zeros(n, dtype=bool)
    active_mask[ii] = True
    active_mask[jj] = True
    fixed_idx = np.flatnonzero(~active_mask)
    seam_idx = np.flatnonzero(active_mask)
    m_v = len(seam_idx)
    remap = np.full(n, -1, dtype=int)
    remap[seam_idx] = np.arange(m_v)

    u = remap[ii]
    v = remap[jj]
    hard_m = ov > hard_tol
    soft_m = ~hard_m

    # Greedy maximal clique cover on hard edges
    adj = [set() for _ in range(m_v)]
    hard_edges = []
    for a, b in zip(u[hard_m], v[hard_m]):
        a, b = int(a), int(b)
        adj[a].add(b)
        adj[b].add(a)
        hard_edges.append((a, b))

    uncovered = set((min(a, b), max(a, b)) for a, b in hard_edges)
    cliques = []
    while uncovered:
        a, b = next(iter(uncovered))
        clq = [a, b]
        common = adj[a].intersection(adj[b])
        while common:
            # pick node in common with highest degree inside common
            best_w = max(common, key=lambda w: len(adj[w].intersection(common)))
            clq.append(best_w)
            common = common.intersection(adj[best_w])
        cliques.append(clq)
        for p_idx in range(len(clq)):
            for q_idx in range(p_idx + 1, len(clq)):
                e = (min(clq[p_idx], clq[q_idx]), max(clq[p_idx], clq[q_idx]))
                uncovered.discard(e)

    soft_u = u[soft_m]
    soft_v = v[soft_m]
    soft_ov = ov[soft_m]
    m_e = len(soft_u)

    n_vars = m_v + m_e
    c = np.zeros(n_vars, dtype=np.float64)
    c[:m_v] = -1.0
    if m_e > 0:
        c[m_v:] = ov_weight * soft_ov

    rows, cols, vals = [], [], []
    ub_list = []
    row_id = 0

    # Clique constraints
    for clq in cliques:
        for node in clq:
            rows.append(row_id); cols.append(node); vals.append(1.0)
        ub_list.append(1.0)
        row_id += 1

    # Soft edge constraints: x_u + x_v - y_e <= 1
    for k in range(m_e):
        rows.append(row_id); cols.append(int(soft_u[k])); vals.append(1.0)
        rows.append(row_id); cols.append(int(soft_v[k])); vals.append(1.0)
        rows.append(row_id); cols.append(m_v + k); vals.append(-1.0)
        ub_list.append(1.0)
        row_id += 1

    # Overlap budget constraint: sum soft_ov[k] * y_k <= ov_budget
    if m_e > 0 and ov_budget >= 0.0:
        for k in range(m_e):
            rows.append(row_id); cols.append(m_v + k); vals.append(float(soft_ov[k]))
        ub_list.append(float(ov_budget))
        row_id += 1

    A = csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars))
    lb = np.full(row_id, -np.inf, dtype=np.float64)
    ub = np.array(ub_list, dtype=np.float64)
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(0.0, 1.0)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(A, lb, ub),
        options={'time_limit': time_limit, 'mip_rel_gap': 0.0},
    )
    if res.x is None:
        return cand[fixed_idx], 0.0, m_v
    sel_seam = seam_idx[res.x[:m_v] > 0.5]
    sel = np.concatenate([fixed_idx, sel_seam])
    out = cand[sel]
    max_ov = sat_max_overlap(out)
    return out, max_ov, m_v


def make_4corner_aa(L: float, kx: int, ky: int) -> np.ndarray:
    m = int(math.floor(L))
    xs = np.concatenate([0.5 + np.arange(kx), L - 0.5 - np.arange(m - kx)])
    ys = np.concatenate([0.5 + np.arange(ky), L - 0.5 - np.arange(m - ky)])
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    return np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)])


def make_lattice(L: float, theta: float, u0: float, v0: float, wall_tol: float = 0.002) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    rad = 0.5 * (abs(ct) + abs(st))
    lo, hi = rad - wall_tol, L - rad + wall_tol
    cs = np.array([[lo, lo], [hi, lo], [lo, hi], [hi, hi]])
    us = cs[:, 0] * ct + cs[:, 1] * st
    vs = -cs[:, 0] * st + cs[:, 1] * ct
    ua = np.arange(math.floor(us.min()) - 1, math.ceil(us.max()) + 2, 1.0) + u0
    va = np.arange(math.floor(vs.min()) - 1, math.ceil(vs.max()) + 2, 1.0) + v0
    UU, VV = np.meshgrid(ua, va, indexing='ij')
    X = UU * ct - VV * st
    Y = UU * st + VV * ct
    ok = (X >= lo) & (X <= hi) & (Y >= lo) & (Y <= hi)
    return np.column_stack([X[ok], Y[ok], np.full(ok.sum(), theta)])


def main():
    t0 = time.perf_counter()
    # CSL Pythagorean + small-angle sequence!
    # 2*atan(b/a): (10,1)=11.42d, (9,1)=12.68d, (8,1)=14.25d, (7,1)=16.26d, (6,1)=18.92d, (5,1)=22.62d, (9,2)=25.06d, (4,1)=28.07d
    csl_degs = [11.42, 12.68, 13.5, 14.25, 15.0, 15.6, 16.26, 17.0, 17.6, 18.43, 18.92, 20.56, 22.62, 24.5, 26.57]

    targets = [
        # (n, L_try, L_inc, L_ref, note)
        (133, 11.995, 12.000000, 12.000000, '12^2-11 int-breaker'),
        (274, 16.995, 17.000000, 17.000000, '17^2-15 int-breaker'),
        (605, 24.996, 25.000000, 24.999126, '25^2-20 int-breaker'),
        (1000, 31.996, 32.000000, 31.998171, '32^2-24 int-breaker'),
        (303, 17.894, 17.901789, 17.895924, '#1 gap vs ref'),
        (602, 24.962, 24.970897, 24.964302, '#4 gap vs ref'),
    ]

    print('=== PROBE 1: Small-Angle CSL (+-Cross / L-Mono) & 3-Domain Clique-MILP ===')
    for n_tgt, L_try, L_inc, L_ref, note in targets:
        m = int(math.floor(L_try))
        best_mono = (0, 1.0, '')
        best_dual = (0, 1.0, '')
        t_g = time.perf_counter()

        # 1) Fast exact Konig screen for single-crystal (+-Cross / L-Mono) at small CSL angles!
        # Notice: symmetric +-cross centers (u0, v0) near box center (L/2, L/2)!
        kx_cands = sorted(set([m // 2, m // 2 - 1, max(1, m // 3), max(1, m // 4)]))
        for deg in csl_degs:
            if m <= 14 and deg < 18.0:
                continue
            if m >= 24 and deg > 23.0:
                continue
            th = math.radians(deg)
            ct, st = math.cos(th), math.sin(th)
            # Center-aligned phase + half-shifted phase
            uc = (0.5 * L_try) * ct + (0.5 * L_try) * st
            vc = -(0.5 * L_try) * st + (0.5 * L_try) * ct
            phases = [(uc % 1.0, vc % 1.0), ((uc + 0.5) % 1.0, (vc + 0.5) % 1.0),
                      ((uc + 0.5) % 1.0, vc % 1.0)]
            for pi, (u0, v0) in enumerate(phases):
                B = make_lattice(L_try, th, u0, v0, wall_tol=0.002)
                for kx in kx_cands:
                    A = make_4corner_aa(L_try, kx, kx)
                    q = _konig_mis_merge(A, B, tol=0.001)
                    if len(q) > best_mono[0]:
                        ov = sat_max_overlap(q)
                        best_mono = (len(q), ov, f'MONO_k{kx}_a{deg:.2f}_p{pi}')
                    # Also try budgeted MILP when within 2 squares of target!
                    if len(q) >= n_tgt - 2:
                        qm, ovm, nseam = solve_budgeted_clique_milp(
                            np.vstack([A, B]), hard_tol=0.025, soft_tol=0.0005,
                            ov_budget=0.08, time_limit=0.15
                        )
                        if len(qm) > best_mono[0] or (len(qm) == best_mono[0] and ovm < best_mono[1]):
                            best_mono = (len(qm), ovm, f'MILP_MONO_k{kx}_a{deg:.2f}_p{pi}(s={nseam})')

        # 2) True 3-Domain Simultaneous Clique-MILP: AA + (+th) on left/top + (-th) on bottom/right!
        # No greedy pairwise merging! HiGHS resolves ALL 3 domains simultaneously!
        for deg in [13.5, 14.25, 15.0, 16.26, 17.5, 18.92, 20.56, 22.62, 24.5]:
            if m <= 14 and deg < 18.0:
                continue
            if m >= 24 and deg > 21.0:
                continue
            th = math.radians(deg)
            B1 = make_lattice(L_try, th, 0.25, 0.25, wall_tol=0.002)
            # Clip B1 to left band (x < 0.42*L) and B2 (-th) to bottom band (y < 0.42*L)
            B1s = B1[B1[:, 0] <= 0.42 * L_try]
            B2 = make_lattice(L_try, -th, 0.25, 0.25, wall_tol=0.002)
            B2s = B2[B2[:, 1] <= 0.42 * L_try]
            A = make_4corner_aa(L_try, 2, 2)  # small BL pocket + giant TR AA core!
            # Wait: check pure Konig pairwise vs Simultaneous 3-Domain Clique-MILP!
            cand3 = np.vstack([A, B1s, B2s])
            qm, ovm, nseam = solve_budgeted_clique_milp(
                cand3, hard_tol=0.025, soft_tol=0.0005, ov_budget=0.08, time_limit=0.15
            )
            if len(qm) > best_dual[0] or (len(qm) == best_dual[0] and ovm < best_dual[1]):
                best_dual = (len(qm), ovm, f'MILP_3DOM_a{deg:.2f}(s={nseam})')

        dt = time.perf_counter() - t_g
        print(f'n={n_tgt:4d} @ L={L_try:.3f} (inc={L_inc:.5f}, ref={L_ref:.5f}, {note}) [{dt:.2f}s]')
        print(f'   MONO/CROSS best: cnt={best_mono[0]:4d} (gap={best_mono[0]-n_tgt:+d}) ov={best_mono[1]:.5f} [{best_mono[2]}]')
        print(f'   3-DOM MILP best: cnt={best_dual[0]:4d} (gap={best_dual[0]-n_tgt:+d}) ov={best_dual[1]:.5f} [{best_dual[2]}]')

    print(f'Total elapsed: {time.perf_counter() - t0:.2f}s')

if __name__ == '__main__':
    main()
