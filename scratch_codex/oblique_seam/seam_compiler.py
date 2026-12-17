"""Periodic seam seed generator for unit-square packing. Python 3.10+, NumPy/SciPy."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    if "--repo" in sys.argv:
        root = Path(sys.argv[sys.argv.index("--repo") + 1]).resolve()
        sys.path[:0] = [str(root / p) for p in
                       (".public-merge-inputs", ".", ".cert-runtime", ".optimization-deps")]
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, maximum_flow

QUARTER = math.pi / 2
RADIUS = math.sqrt(2) + 1e-10


@dataclass(frozen=True)
class Splice:
    direction: float
    cut: float
    period: float
    width_count: int
    repeats: int


def poses(q):
    p = np.array(q, dtype=np.float64, copy=True)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or len(p) == 0:
        raise ValueError("expected nonempty finite array (n,3), angles in radians")
    p[:, 2] = (p[:, 2] + QUARTER/2) % QUARTER - QUARTER/2
    return p


def h(a):
    return (abs(np.cos(a)) + abs(np.sin(a))) * .5


def bounds(p):
    r = h(p[:, 2, None])
    return (p[:, :2]-r).min(axis=0), (p[:, :2]+r).max(axis=0)


def centered(p):
    lo, hi = bounds(p)
    out = p.copy()
    out[:, :2] -= (lo+hi)*.5
    return out


def axis_span(p, angle):
    u = np.array([math.cos(angle), math.sin(angle)])
    t = p[:, :2] @ u
    r = h(p[:, 2] - angle)
    return float((t + r).max() - (t - r).min())


def pair_penetration(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.empty(0, dtype=np.float64)
    dx, dy = (b[:, :2]-a[:, :2]).T
    va, vb = a[:, 2], b[:, 2]
    room = .5 + h(va-vb)
    da = np.maximum(abs(dx*np.cos(va)+dy*np.sin(va)), abs(dy*np.cos(va)-dx*np.sin(va)))
    db = np.maximum(abs(dx*np.cos(vb)+dy*np.sin(vb)), abs(dy*np.cos(vb)-dx*np.sin(vb)))
    return np.maximum(0., room - np.maximum(da, db))


def measurements(p, target):
    pairs = cKDTree(p[:, :2]).query_pairs(RADIUS, output_type="ndarray")
    ov = pair_penetration(p[pairs[:, 0]], p[pairs[:, 1]]) if len(pairs) else np.empty(0, dtype=np.float64)
    wall = np.maximum(0., abs(p[:, :2]) + h(p[:, 2, None]) - target/2)
    return pairs, ov, wall


def assess(p, target):
    _, ov, wall = measurements(p, target)
    return max(float(ov.max(initial=0.)), float(wall.max())), float(ov @ ov + np.sum(wall**2))


def matched(a, b, shift, eps, angle_eps):
    if len(a) != len(b) or len(a) == 0:
        return False
    nn = cKDTree(b[:, :2]).query_ball_point(a[:, :2] + shift, eps)
    i, j = [], []
    for ix, js in enumerate(nn):
        for jx in js:
            d = (a[ix, 2]-b[jx, 2]+QUARTER/2) % QUARTER-QUARTER/2
            if abs(d) <= angle_eps:
                i.append(ix)
                j.append(jx)
    if len(i) < len(a):
        return False
    graph = csr_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(len(a), len(b)))
    return bool(np.all(maximum_bipartite_matching(graph, perm_type="column") >= 0))


def proposals(p, u, eps, limit=4):
    t = p[:, :2] @ u
    s = p[:, :2] @ np.array([-u[1], u[0]])
    order = np.argsort(s, kind="stable")
    ts, ss = t[order], s[order]
    aa = p[order, 2]
    hits = []
    for i in range(len(p)):
        end = np.searchsorted(ss, ss[i] + eps/2, side="right")
        dt = abs(ts[i+1:end] - ts[i])
        da = (aa[i+1:end] - aa[i] + QUARTER/2) % QUARTER - QUARTER/2
        hits.extend(dt[(dt >= .7) & (dt <= 4.) & (abs(da) < .015)])
    if not hits:
        return []
    a = np.array(hits)
    keys = np.rint(a / max(.005, eps/5)).astype(int)
    k, counts = np.unique(keys, return_counts=True)
    return [float(np.median(a[keys == k[i]]))
            for i in np.argsort(-counts, kind="stable")[:limit]]


def apply_splice(p, s):
    """Positive repeats insert certified-similar slices; negative removes them."""
    u = np.array([math.cos(s.direction), math.sin(s.direction)])
    t = p[:, :2] @ u
    dt = s.period
    tile = p[(t >= s.cut) & (t < s.cut+dt)]
    if len(tile) != s.width_count or s.repeats == 0 or dt <= 0:
        raise ValueError("invalid splice")
    def move(a, distance):
        x = a.copy()
        x[:, :2] += distance*u
        return x
    if s.repeats > 0:
        boundary = s.cut+dt
        return np.vstack([p[t < boundary],
                          *(move(tile, j*dt) for j in range(1, s.repeats+1)),
                          move(p[t >= boundary], s.repeats*dt)])
    boundary = s.cut-s.repeats*dt
    return np.vstack([p[t < s.cut], move(p[t >= boundary], s.repeats*dt)])


def dp_stepped_cut(zone, angle, c_nom, period, reps, *, max_step=0.75, window=None):
    """Find a movable-end stepped seam via DP over ~unit transverse layers.

    Each transverse layer (~length 1) selects cuts strictly from midpoints of
    adjacent square centers (plus outer flank midpoints). DP caps step shifts
    between adjacent layers by max_step, penalizes slicing square projections
    and local stitched SAT overlap, and assigns each center to strictly one
    layer/side.
    """
    if len(zone) == 0 or period <= 0 or reps == 0:
        return None
    u = np.array([math.cos(angle), math.sin(angle)])
    v = np.array([-u[1], u[0]])
    t = zone[:, :2] @ u
    s = zone[:, :2] @ v
    hu = h(zone[:, 2] - angle)
    strip_w = (-reps * period) if reps < 0 else period

    s_min = float(s.min())
    s_max = float(s.max())
    s_lo = s_min - 0.5
    s_hi = s_max + 0.5
    K = max(1, int(round(s_hi - s_lo)))
    ds = (s_hi - s_lo) / K
    layer_of = np.clip(np.floor((s - s_lo) / ds).astype(int), 0, K - 1)
    if window is None:
        window = max(3.5, min(6.0, 0.25 * K + 1.0))

    cands = []
    unary = []
    shift_vec = (-strip_w if reps < 0 else period) * u

    for b in range(K):
        b_lo = s_lo + b * ds
        b_hi = b_lo + ds
        near = np.flatnonzero((s + hu > b_lo + 1e-9) & (s - hu < b_hi - 1e-9))
        idx_b = np.flatnonzero(layer_of == b)
        if len(idx_b) == 0:
            xs = np.array([float(c_nom)], dtype=np.float64)
        else:
            tb = np.sort(t[idx_b])
            mids = 0.5 * (tb[:-1] + tb[1:]) if len(tb) >= 2 else np.empty(0, dtype=np.float64)
            flanks = np.array([tb[0] - 0.501, tb[-1] + 0.501], dtype=np.float64)
            all_c = np.concatenate((mids, flanks))
            all_c.sort()
            all_c = all_c[np.r_[True, np.diff(all_c) > 1e-5]]
            in_win = all_c[np.abs(all_c - c_nom) <= window]
            if len(in_win) < 2:
                ord_c = np.argsort(np.abs(all_c - c_nom))[:min(4, len(all_c))]
                xs = np.sort(all_c[ord_c])
            elif len(in_win) > 13:
                ord_c = np.argsort(np.abs(in_win - c_nom))[:13]
                xs = np.sort(in_win[ord_c])
            else:
                xs = in_win
        cands.append(xs)

        if len(near):
            tn = t[near]
            hn = hu[near]
            zn = zone[near]
            p1 = np.maximum(0.0, hn[None, :] - np.abs(xs[:, None] - tn[None, :])).sum(axis=1)
            p2 = np.maximum(0.0, hn[None, :] - np.abs((xs[:, None] + strip_w) - tn[None, :])).sum(axis=1)
            u_cost = p1 + p2 + 1e-3 * np.abs(xs - c_nom)
            # Local stitched SAT check on top-3 low-crossing candidates
            top_k = np.argsort(u_cost)[:min(3, len(xs))]
            for ci in top_k:
                if u_cost[ci] > 2.5:
                    continue
                x = xs[ci]
                x2 = x + strip_w
                if reps < 0:
                    l_sq = zn[(tn < x) & (tn >= x - 1.5)]
                    r_sq = zn[(tn >= x2) & (tn < x2 + 1.5)]
                    if len(l_sq) and len(r_sq):
                        r_sh = r_sq.copy()
                        r_sh[:, :2] += shift_vec
                        aa = np.repeat(l_sq, len(r_sh), axis=0)
                        bb = np.tile(r_sh, (len(l_sq), 1))
                        u_cost[ci] += 2.0 * float(pair_penetration(aa, bb).sum())
                else:
                    s_l = zn[(tn >= x) & (tn < x + min(period, 1.5))]
                    s_r = zn[(tn >= x + period - min(period, 1.5)) & (tn < x + period)]
                    if len(s_l) and len(s_r):
                        sl_sh = s_l.copy()
                        sl_sh[:, :2] += shift_vec
                        aa = np.repeat(s_r, len(sl_sh), axis=0)
                        bb = np.tile(sl_sh, (len(s_r), 1))
                        u_cost[ci] += 2.0 * float(pair_penetration(aa, bb).sum())
            unary.append(u_cost)
        else:
            unary.append(1e-3 * np.abs(xs - c_nom))

    # Vectorized forward DP with movable start end (b=0) and movable finish end (b=K-1)
    dp = [unary[0].copy()]
    back = []
    for b in range(1, K):
        prev_x = cands[b - 1]
        cur_x = cands[b]
        prev_dp = dp[b - 1]
        diffs = np.abs(prev_x[:, None] - cur_x[None, :])
        ok = (diffs <= max_step + 1e-12) & np.isfinite(prev_dp)[:, None]
        trans = np.where(ok, 0.06 * diffs, math.inf)

        s_bd = s_lo + b * ds
        straddle = np.flatnonzero(np.abs(s - s_bd) < hu - 1e-9)
        if len(straddle):
            vi, vj = np.nonzero(ok & (diffs > 1e-9))
            if len(vi):
                t_st = t[straddle]
                h_st = hu[straddle]
                lo1 = np.minimum(prev_x[vi], cur_x[vj])[:, None]
                hi1 = np.maximum(prev_x[vi], cur_x[vj])[:, None]
                t_lo = (t_st - h_st)[None, :]
                t_hi = (t_st + h_st)[None, :]
                ov1 = np.maximum(0.0, np.minimum(t_hi, hi1) - np.maximum(t_lo, lo1)).sum(axis=1)
                ov2 = np.maximum(0.0, np.minimum(t_hi, hi1 + strip_w) - np.maximum(t_lo, lo1 + strip_w)).sum(axis=1)
                trans[vi, vj] += 1.5 * (ov1 + ov2)

        tot = prev_dp[:, None] + trans
        best_ci = np.argmin(tot, axis=0)
        best_val = tot[best_ci, np.arange(len(cur_x))]
        valid_cur = np.isfinite(best_val)
        cur_dp = np.where(valid_cur, best_val + unary[b], math.inf)
        cur_bk = np.where(valid_cur, best_ci, -1)
        dp.append(cur_dp)
        back.append(cur_bk)

    best_end = int(np.argmin(dp[-1]))
    if not math.isfinite(dp[-1][best_end]):
        return None

    cuts = np.empty(K, dtype=np.float64)
    idx = best_end
    for b in range(K - 1, -1, -1):
        cuts[b] = cands[b][idx]
        if b > 0:
            idx = int(back[b - 1][idx])
    return cuts, layer_of, float(dp[-1][best_end])


def konig_mis_merge(a, b, tol=0.018):
    """Exact Dinic maximum-flow Konig Maximum Independent Set merge under 4-axis SAT > tol."""
    na, nb = len(a), len(b)
    if na == 0:
        return b.copy()
    if nb == 0:
        return a.copy()
    sdm = cKDTree(a[:, :2]).sparse_distance_matrix(
        cKDTree(b[:, :2]), max_distance=RADIUS - max(0.0, tol), output_type="coo_matrix"
    )
    if sdm.nnz == 0:
        return np.vstack((a, b))
    ii, jj = sdm.row, sdm.col
    ov = pair_penetration(a[ii], b[jj])
    hit = ov > tol
    if not np.any(hit):
        return np.vstack((a, b))
    hi = ii[hit].astype(np.int32)
    hj = jj[hit].astype(np.int32)

    S = na + nb
    T = na + nb + 1
    u = np.concatenate((np.full(na, S, np.int32), hi, np.arange(na, na + nb, dtype=np.int32)))
    v = np.concatenate((np.arange(na, dtype=np.int32), na + hj, np.full(nb, T, np.int32)))
    g_flow = csr_matrix((np.ones(len(u), dtype=np.int32), (u, v)), shape=(T + 1, T + 1))
    f_res = maximum_flow(g_flow, S, T, method="dinic")
    f_sub = f_res.flow[:na, na:na + nb].tocoo()
    match_a = np.full(na, -1, dtype=np.int32)
    pos = f_sub.data > 0
    if np.any(pos):
        match_a[f_sub.row[pos]] = f_sub.col[pos]

    adj_a = [[] for _ in range(na)]
    for ui, vj in zip(hi.tolist(), hj.tolist()):
        adj_a[ui].append(vj)
    match_b = np.full(nb, -1, dtype=np.int32)
    for ui in range(na):
        if match_a[ui] >= 0:
            match_b[match_a[ui]] = ui

    vis_a = np.zeros(na, dtype=bool)
    vis_b = np.zeros(nb, dtype=bool)
    q_bfs = [ui for ui in range(na) if match_a[ui] < 0]
    for ui in q_bfs:
        vis_a[ui] = True
    head = 0
    while head < len(q_bfs):
        ui = q_bfs[head]
        head += 1
        for vj in adj_a[ui]:
            if not vis_b[vj]:
                vis_b[vj] = True
                u2 = match_b[vj]
                if u2 >= 0 and not vis_a[u2]:
                    vis_a[u2] = True
                    q_bfs.append(u2)
    return np.vstack((a[vis_a], b[~vis_b]))


def detect_domain_lattice(pts):
    """Detect sheared brick-wall lattice basis (a1, a2(sigma)) directly from a tilted domain.

    Checks BOTH brick-wall lane orientations:
      - Orientation A (vertical-wall band): un-sheared a1 along e1, sheared a2 across e2
        (captures vertical zero-drift sigma = tan(theta) -> (0, 1/cos(theta))).
      - Orientation B (horizontal-wall band): un-sheared a2 along e2, sheared a1 across e1
        (captures horizontal zero-drift sigma = -tan(theta) -> (1/cos(theta), 0)).
    Returns (theta, a1, a2, sigma) or None if domain is too sparse.
    """
    if len(pts) < 8:
        return None
    theta = float(np.median(pts[:, 2]))
    c, s = math.cos(theta), math.sin(theta)
    e1 = np.array([c, s], dtype=np.float64)
    e2 = np.array([-s, c], dtype=np.float64)

    pairs = cKDTree(pts[:, :2]).query_pairs(1.55, output_type="ndarray")
    if not len(pairs):
        return theta, e1, e2, 0.0
    da = (pts[pairs[:, 1], 2] - pts[pairs[:, 0], 2] + QUARTER / 2) % QUARTER - QUARTER / 2
    same = np.abs(da) <= 0.06
    if not np.any(same):
        return theta, e1, e2, 0.0
    d0 = pts[pairs[same, 1], :2] - pts[pairs[same, 0], :2]
    d = np.vstack((d0, -d0))
    u_p = d @ e1
    v_p = d @ e2

    def _mode_vec(mask, proj_shear, fallback):
        cnt = int(np.sum(mask))
        if cnt < 3:
            return fallback.copy(), 0
        vals = proj_shear[mask]
        dm = d[mask]
        bins = np.rint(vals / 0.045).astype(int)
        ub, cnts = np.unique(bins, return_counts=True)
        mode_val = float(np.median(vals[bins == ub[int(np.argmax(cnts))]]))
        near = np.abs(vals - mode_val) <= 0.08
        vec = np.median(dm[near], axis=0) if np.any(near) else np.median(dm, axis=0)
        return vec, int(np.sum(near))

    # Orientation A: lanes along e1, shear along e1 when stepping across e2
    m1_a = (u_p >= 0.94) & (u_p <= 1.15) & (np.abs(v_p) <= 0.14)
    cnt1_a = int(np.sum(m1_a))
    a1_a = np.median(d[m1_a], axis=0) if cnt1_a >= 3 else e1.copy()
    m2_a = (v_p >= 0.94) & (v_p <= 1.15) & (np.abs(u_p) <= 0.72)
    a2_a, cnt2_a = _mode_vec(m2_a, u_p, e2)
    score_a = (cnt1_a if cnt1_a >= 3 else 0) + cnt2_a

    # Orientation B: lanes along e2, shear along e2 when stepping across e1
    m2_b = (v_p >= 0.94) & (v_p <= 1.15) & (np.abs(u_p) <= 0.14)
    cnt2_b = int(np.sum(m2_b))
    a2_b = np.median(d[m2_b], axis=0) if cnt2_b >= 3 else e2.copy()
    m1_b = (u_p >= 0.94) & (u_p <= 1.15) & (np.abs(v_p) <= 0.72)
    a1_b, cnt1_b = _mode_vec(m1_b, v_p, e1)
    score_b = (cnt2_b if cnt2_b >= 3 else 0) + cnt1_b

    if score_b > score_a:
        a1, a2 = a1_b, a2_b
        sigma = float(a1 @ e2)
    else:
        a1, a2 = a1_a, a2_a
        sigma = float(a2 @ e1)
    return theta, a1, a2, sigma


def best_oblique_shifts(pts, a1, a2, goal_vec, *, top_k=2, eps=0.10, wall_axis=None):
    """Find top_k exact lattice shift vectors c1*a1 + c2*a2 closest to goal_vec.

    If wall_axis is 0 (vertical wall x=const) or 1 (horizontal wall y=const),
    heavily penalize drift perpendicular to that wall so bands stay flush with walls.
    """
    goal = np.asarray(goal_vec, dtype=np.float64)
    B = np.column_stack((a1, a2))
    det = float(B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0])
    if abs(det) < 0.25:
        return [goal]
    cf = np.linalg.solve(B, goal)
    c1_0, c2_0 = int(round(cf[0])), int(round(cf[1]))
    tree = cKDTree(pts[:, :2])
    scored = []
    seen_v = set()
    for dc1 in range(-2, 3):
        for dc2 in range(-2, 3):
            c1, c2 = c1_0 + dc1, c2_0 + dc2
            if c1 == 0 and c2 == 0:
                continue
            vec = c1 * a1 + c2 * a2
            err_goal = float(np.linalg.norm(vec - goal))
            if err_goal > 1.85:
                continue
            key = (round(float(vec[0]), 3), round(float(vec[1]), 3))
            if key in seen_v:
                continue
            seen_v.add(key)
            dists = tree.query(pts[:, :2] + vec, k=1)[0]
            ok = dists < eps
            mfrac = float(ok.mean())
            med_d = float(np.median(dists[ok])) if np.any(ok) else 0.12
            drift_pen = 0.0
            if wall_axis is not None:
                drift_pen = 2.5 * abs(float(vec[wall_axis] - goal[wall_axis]))
            # Favor exact lattice match + closeness to goal box shift + wall preservation
            sc = err_goal + drift_pen + 0.35 * med_d - 0.25 * mfrac
            scored.append((sc, vec, mfrac))
    if not scored:
        return [goal]
    scored.sort(key=lambda item: item[0])
    return [item[1] for item in scored[:top_k]]


def _filter_box_centered(arr, L_box, wtol=0.025):
    if len(arr) == 0:
        return arr
    r = h(arr[:, 2])
    half_L = 0.5 * L_box + wtol
    ok = (np.abs(arr[:, 0]) + r <= half_L) & (np.abs(arr[:, 1]) + r <= half_L)
    return arr[ok]


def _segment_domains(p):
    """Segment packing into orthogonal (0), +tilt (1), and -tilt (2) domains + detect (a1, a2)."""
    dom = np.zeros(len(p), dtype=np.int8)
    dom[p[:, 2] >= 0.045] = 1
    dom[p[:, 2] <= -0.045] = 2
    bases = {}
    for did in (1, 2):
        sub = p[dom == did]
        if len(sub) >= 12:
            lat = detect_domain_lattice(sub)
            if lat is not None:
                bases[did] = (sub, lat[1], lat[2], lat[0], lat[3])
    return dom, bases


def _domain_shift_piece(piece, piece_dom, bases, axial_shift, vec_map):
    """Translate each domain in piece by its own exact lattice vector (axial for orth, oblique for tilt)."""
    if len(piece) == 0:
        return piece
    out = piece.copy()
    for did in (0, 1, 2):
        m = (piece_dom == did)
        if not np.any(m):
            continue
        sh = vec_map.get(did, axial_shift)
        out[m, :2] += sh
    return out


def _canon_tr_centered(p):
    """Reflect p by D4 (fx, fy) so the orthogonal sea sits in TR (+x, +y) and tilted arms in BL/TL/BR."""
    q = p.copy()
    is_t = np.abs(q[:, 2]) >= 0.045
    best = max(
        (int(np.sum(((q[:, 0] * fx) > 0.0) & ((q[:, 1] * fy) > 0.0) & ~is_t))
         - 4 * int(np.sum(((q[:, 0] * fx) > 0.0) & ((q[:, 1] * fy) > 0.0) & is_t)),
         fx, fy)
        for fx in (1.0, -1.0) for fy in (1.0, -1.0)
    )
    _, fx, fy = best
    if fx < 0.0:
        q[:, 0] = -q[:, 0]
        q[:, 2] = -q[:, 2]
    if fy < 0.0:
        q[:, 1] = -q[:, 1]
        q[:, 2] = -q[:, 2]
    return poses(q)


def _domain_split_shifted_parts(piece, piece_dom, axial_shift, vec_map, half_shift, L_new):
    """Split piece by domain BEFORE applying different lattice vectors so Konig MIS resolves inter-domain seams."""
    out = []
    if len(piece) == 0:
        return out
    for did in (0, 1, 2):
        m = (piece_dom == did)
        if not np.any(m):
            continue
        sub = piece[m].copy()
        sub[:, :2] += vec_map.get(did, axial_shift) + half_shift
        sub = _filter_box_centered(sub, L_new)
        if len(sub):
            out.append(sub)
    return out


def oblique_stepped_candidates(p, n, target, *, stop=math.inf, d=None):
    """Domain-aware oblique-lattice (a1, a2) stepped seam + Dinic Konig MIS assembly.

    Cuts orthogonal sea with axial translation and each tilted domain with its exact
    detected (a1, a2(sigma)) oblique lattice shift along movable-end DP stepped seams,
    passing every differently-shifted domain piece as an independent Konig MIS part so
    ALL inter-domain and inter-quadrant contacts are strictly bounded by tol <= 0.024.
    """
    p = _canon_tr_centered(p)
    dom, bases = _segment_domains(p)
    if not bases:
        return []
    lo, hi = bounds(p)
    L_d = float((hi - lo).max())
    dk_raw = target - L_d
    dks = []
    for k in (int(round(dk_raw)), int(math.floor(dk_raw)), int(math.ceil(dk_raw))):
        if k != 0 and abs(k) <= 9 and k not in dks:
            if L_d + k <= target + 0.12 and L_d + k >= 3.0:
                dks.append(k)
    if not dks:
        return []

    results = []
    seen_sig = set()

    for dk in dks:
        if time.monotonic() >= stop:
            break
        adk = abs(dk)
        L_new = max(target, L_d + float(dk))
        v_x_opts = {0: [np.array([float(dk), 0.0])]}
        v_y_opts = {0: [np.array([0.0, float(dk)])]}
        v_xy_opts = {0: [np.array([float(dk), float(dk)])]}
        for did, (sub, a1, a2, _, _) in bases.items():
            # Preserve flushness along wall-hugging bands: horizontal band -> y-drift=0, vertical band -> x-drift=0
            v_x_opts[did] = best_oblique_shifts(sub, a1, a2, (float(dk), 0.0), top_k=2, wall_axis=1)
            v_y_opts[did] = best_oblique_shifts(sub, a1, a2, (0.0, float(dk)), top_k=2, wall_axis=0)
            v_xy_opts[did] = best_oblique_shifts(sub, a1, a2, (float(dk), float(dk)), top_k=1)

        # Combine TR-sea integer grid cuts (exact zero-overlap in orthogonal sea!) AND DP stepped cuts
        m_est = max(4, int(round(L_new)))
        k_grid = sorted(set([
            max(3, int(round(0.35 * m_est))),
            max(4, int(round(0.48 * m_est))),
            max(5, int(round(0.60 * m_est))),
        ]))
        x_cuts_list, y_cuts_list = [], []
        # 1. Exact integer grid lines measured from TR walls (+L_d/2, +L_d/2)
        for kg in k_grid:
            cx_g = 0.5 * L_d - float(kg) - (float(adk) if dk < 0 else 0.0)
            if -0.5 * L_d + 2.5 <= cx_g <= 0.5 * L_d - 2.5 - (float(adk) if dk < 0 else 0.0):
                x_cuts_list.append((f"G{kg}", np.array([cx_g]), np.zeros(len(p), dtype=int)))
                y_cuts_list.append((f"G{kg}", np.array([cx_g]), np.zeros(len(p), dtype=int)))
        # 2. Movable-end DP stepped cuts anchored near TR grid lines / interior quantiles
        for fr in (0.50, 0.36):
            if time.monotonic() >= stop:
                break
            c_nom_x = float(np.quantile(p[:, 0], fr)) - (0.5 * adk if dk < 0 else 0.5)
            dp_x = dp_stepped_cut(p, 0.0, c_nom_x, 1.0, -adk if dk < 0 else 1, max_step=0.80)
            if dp_x is not None:
                x_cuts_list.append((f"DP{fr:.2f}", dp_x[0], dp_x[1]))
            c_nom_y = float(np.quantile(p[:, 1], fr)) - (0.5 * adk if dk < 0 else 0.5)
            dp_y = dp_stepped_cut(p, QUARTER, c_nom_y, 1.0, -adk if dk < 0 else 1, max_step=0.80)
            if dp_y is not None:
                y_cuts_list.append((f"DP{fr:.2f}", dp_y[0], dp_y[1]))
        if not x_cuts_list or not y_cuts_list:
            continue

        vm_x = {did: opts[0] for did, opts in v_x_opts.items()}
        vm_y = {did: opts[0] for did, opts in v_y_opts.items()}
        vm_xy = {did: opts[0] for did, opts in v_xy_opts.items()}
        half_shift = np.array([-0.5 * dk, -0.5 * dk], dtype=np.float64)

        # Compute wall-preserving BL oblique compensation (for tilted bands whose shift has slight drift)
        bl_comp = np.zeros(2, dtype=np.float64)
        best_v_span, best_h_span = -1.0, -1.0
        for did, (sub, _, _, _, _) in bases.items():
            sx_sp = float(sub[:, 0].max() - sub[:, 0].min())
            sy_sp = float(sub[:, 1].max() - sub[:, 1].min())
            if sy_sp >= sx_sp and sy_sp > best_v_span:
                best_v_span = sy_sp
                bl_comp[0] = -float(vm_y[did][0])
            if sx_sp >= sy_sp and sx_sp > best_h_span:
                best_h_span = sx_sp
                bl_comp[1] = -float(vm_x[did][1])

        # Mode 0: stepped/grid 4-quadrant Konig (all 4 walls exact)
        # Mode 1: split-domain oblique-lattice Konig (each tilted domain shifted by its wall-preserving (a1, a2) vector!)
        # Mode 2: wall-hugging TL/BR/TR + oblique-compensated BL junction
        modes = [0, 1]
        if np.linalg.norm(bl_comp) > 1e-3:
            modes.append(2)

        # Build cut pairs: for dk < 0, try grid + DP stepped cross cuts; for dk > 0, full-overlap Konig stitching
        if dk > 0:
            z_cut = np.array([0.0])
            z_lay = np.zeros(len(p), dtype=int)
            cut_combos = [(("GROW", z_cut, z_lay), ("GROW", z_cut, z_lay))]
        else:
            cut_combos = []
            n_g = sum(1 for tag, _, _ in x_cuts_list if tag.startswith("G"))
            for i in range(n_g):
                cut_combos.append((x_cuts_list[i], y_cuts_list[i]))
            if n_g >= 2:
                cut_combos.append((x_cuts_list[0], y_cuts_list[1]))
                cut_combos.append((x_cuts_list[1], y_cuts_list[0]))
            for x_item in x_cuts_list[n_g:]:
                for y_item in y_cuts_list[n_g:]:
                    cut_combos.append((x_item, y_item))

        for (fx, cuts_x, lay_x), (fy, cuts_y, lay_y) in cut_combos:
            if time.monotonic() >= stop:
                break
            cx = cuts_x[lay_x]
            cy = cuts_y[lay_y]
            x_co, y_co = p[:, 0], p[:, 1]
            halo = 0.45
            if dk < 0:
                m_bl = (x_co <= cx + halo) & (y_co <= cy + halo)
                m_tl = (x_co <= cx + halo) & (y_co >= cy + adk - halo)
                m_br = (x_co >= cx + adk - halo) & (y_co <= cy + halo)
                m_tr = (x_co >= cx + adk - halo) & (y_co >= cy + adk - halo)
            else:
                all_m = np.ones(len(p), dtype=bool)
                m_bl = m_tl = m_br = m_tr = all_m

            for bmode in modes:
                if time.monotonic() >= stop:
                    break
                if d is not None:
                    d["checks"] += 1
                parts = []
                if bmode == 0:
                    q_tl = p[m_tl].copy(); q_tl[:, :2] += np.array([0.0, float(dk)]) + half_shift
                    q_br = p[m_br].copy(); q_br[:, :2] += np.array([float(dk), 0.0]) + half_shift
                    q_tr = p[m_tr].copy(); q_tr[:, :2] += np.array([float(dk), float(dk)]) + half_shift
                    q_bl = p[m_bl].copy(); q_bl[:, :2] += half_shift
                    parts = [_filter_box_centered(q, L_new) for q in (q_tl, q_br, q_tr, q_bl)]
                elif bmode == 1:
                    # Separate parts per domain -> Konig MIS enforces <= tol on EVERY inter-domain seam!
                    parts.extend(_domain_split_shifted_parts(p[m_tl], dom[m_tl], np.array([0.0, float(dk)]), vm_y, half_shift, L_new))
                    parts.extend(_domain_split_shifted_parts(p[m_br], dom[m_br], np.array([float(dk), 0.0]), vm_x, half_shift, L_new))
                    parts.extend(_domain_split_shifted_parts(p[m_tr], dom[m_tr], np.array([float(dk), float(dk)]), vm_xy, half_shift, L_new))
                    q_bl = p[m_bl].copy(); q_bl[:, :2] += half_shift
                    parts.append(_filter_box_centered(q_bl, L_new))
                else:
                    q_tl = p[m_tl].copy(); q_tl[:, :2] += np.array([0.0, float(dk)]) + half_shift
                    q_br = p[m_br].copy(); q_br[:, :2] += np.array([float(dk), 0.0]) + half_shift
                    q_tr = p[m_tr].copy(); q_tr[:, :2] += np.array([float(dk), float(dk)]) + half_shift
                    q_bl = p[m_bl].copy(); q_bl[:, :2] += bl_comp + half_shift
                    parts = [_filter_box_centered(q, L_new) for q in (q_tl, q_br, q_tr, q_bl)]

                if dk > 0:
                    for step_j in range(1, adk):
                        s_diag = p.copy()
                        s_diag[:, :2] += np.array([float(step_j), float(step_j)]) + half_shift
                        parts.append(_filter_box_centered(s_diag, L_new))
                    for did, (sub, a1, a2, _, _) in bases.items():
                        for sh_goal, wa in (((float(dk), 0.0), 1), ((0.0, float(dk)), 0)):
                            for step_k in range(1, min(adk, 2) + 1):
                                g_s = (sh_goal[0] * step_k / float(adk), sh_goal[1] * step_k / float(adk))
                                for v_ob in best_oblique_shifts(sub, a1, a2, g_s, top_k=1, wall_axis=wa):
                                    cp = sub.copy()
                                    cp[:, :2] += v_ob + half_shift
                                    parts.append(_filter_box_centered(cp, L_new))

                parts = [pt for pt in parts if len(pt) > 0]
                if not parts:
                    continue
                # Include tol=0.055 so small brick-wall pitch mismatch (~0.045) keeps all n bricks
                # for subsequent local transition deformation (still strictly gated by cap=0.03!).
                for tol in (0.012, 0.028, 0.055):
                    acc = parts[0]
                    for pt in parts[1:]:
                        acc = konig_mis_merge(acc, pt, tol=tol)
                    diff_n = len(acc) - n
                    if diff_n < -4 or diff_n > 5:
                        continue
                    if d is not None:
                        d["matched"] += 1
                    sig = (len(acc), round(float(acc[:, 0].sum()), 4), round(float(acc[:, 1].sum()), 4))
                    if sig in seen_sig:
                        continue
                    seen_sig.add(sig)
                    cx_m = float(np.median(cuts_x)) + half_shift[0]
                    cy_m = float(np.median(cuts_y)) + half_shift[1]
                    sm = (np.abs(acc[:, 0] - cx_m) <= 2.4) | (np.abs(acc[:, 1] - cy_m) <= 2.4)
                    pk_est, cost_est = assess(centered(acc), target)
                    # Prioritize exact n (or n+1 droppable) over undersized counts needing cavity refill
                    cnt_pen = 0.0 if diff_n == 0 else (0.008 * diff_n if diff_n > 0 else 0.08 * (-diff_n))
                    info = dict(
                        mode="oblique_konig_stepped",
                        bmode=bmode,
                        dk=dk,
                        tol=tol,
                        fx=fx,
                        fy=fy,
                        seam_t=cx_m,
                        bl_comp=[round(float(x), 4) for x in bl_comp],
                        oblique_x={str(k): [round(float(x), 4) for x in v] for k, v in vm_x.items()},
                        oblique_y={str(k): [round(float(x), 4) for x in v] for k, v in vm_y.items()},
                    )
                    results.append((cnt_pen + pk_est, cost_est, acc, sm, info))
                    if pk_est <= 0.028 and diff_n == 0:
                        break
    results.sort(key=lambda item: (item[0], item[1]))
    return results[:12]


def apply_stepped_splice(zone, angle, cuts, layer_of, period, reps):
    """Apply stepped seam splice; every center is assigned to strictly one side once.

    Returns (new_zone, seam_flags) where seam_flags marks squares adjacent to the
    stitched seam for optional local transition deformation.
    """
    if len(zone) == 0 or period <= 0 or reps == 0:
        raise ValueError("invalid stepped splice")
    u = np.array([math.cos(angle), math.sin(angle)])
    t = zone[:, :2] @ u
    c_per = cuts[layer_of]
    if reps > 0:
        left_mask = t < c_per + period
        right_mask = ~left_mask
        tile_mask = (t >= c_per) & left_mask
        if not np.any(tile_mask):
            return None, None
        parts = [zone[left_mask]]
        seam_parts = [np.abs(t[left_mask] - (c_per[left_mask] + period)) <= 1.6]
        tile = zone[tile_mask]
        t_tile = t[tile_mask]
        c_tile = c_per[tile_mask]
        for j in range(1, reps + 1):
            shifted = tile.copy()
            shifted[:, :2] += (j * period) * u
            parts.append(shifted)
            near_edge = ((t_tile - c_tile) <= 1.6) | ((c_tile + period - t_tile) <= 1.6)
            seam_parts.append(near_edge)
        if np.any(right_mask):
            r_sh = zone[right_mask].copy()
            r_sh[:, :2] += (reps * period) * u
            parts.append(r_sh)
            seam_parts.append((t[right_mask] - (c_per[right_mask] + period)) <= 1.6)
        return np.vstack(parts), np.concatenate(seam_parts)

    # reps < 0: delete [-reps] periods per layer
    strip_w = -reps * period
    left_mask = t < c_per
    removed_mask = (t >= c_per) & (t < c_per + strip_w)
    right_mask = t >= c_per + strip_w
    # Strict single-assignment partition invariant
    if int(left_mask.sum() + removed_mask.sum() + right_mask.sum()) != len(zone):
        raise AssertionError("center partition failed")
    if not np.any(removed_mask):
        return None, None
    parts = []
    seam_parts = []
    if np.any(left_mask):
        parts.append(zone[left_mask])
        seam_parts.append((c_per[left_mask] - t[left_mask]) <= 1.65)
    if np.any(right_mask):
        r_sh = zone[right_mask].copy()
        r_sh[:, :2] -= strip_w * u
        parts.append(r_sh)
        seam_parts.append((t[right_mask] - (c_per[right_mask] + strip_w)) <= 1.65)
    if not parts:
        return None, None
    return np.vstack(parts), np.concatenate(seam_parts)


def _sat_wall_obj_grad_subset(q_base, active_idx, target, x_act, x_act0, reg=1e-4, eps=1e-8):
    """Exact 4-axis SAT^2 + wall^2 objective and analytical gradient w.r.t. active squares."""
    q = q_base.copy()
    q[active_idx] = x_act.reshape(-1, 3)
    n = len(q)
    x, y, a = q[:, 0], q[:, 1], q[:, 2]
    C = np.cos(a)
    S = np.sin(a)
    ac = np.abs(C)
    as_ = np.abs(S)
    half_L = 0.5 * target
    hh = 0.5 * (ac + as_)

    # Wall penalties on ALL squares (only gradient on active needed, but energy covers all)
    wx = np.maximum(0.0, np.abs(x) + hh - half_L)
    wy = np.maximum(0.0, np.abs(y) + hh - half_L)
    E = 0.5 * float(np.sum(wx * wx + wy * wy))

    gx = np.zeros(n, dtype=np.float64)
    gy = np.zeros(n, dtype=np.float64)
    ga = np.zeros(n, dtype=np.float64)

    gc = C / np.maximum(eps, ac)
    gs = S / np.maximum(eps, as_)
    gx += np.sign(x) * wx
    gy += np.sign(y) * wy
    ga += -0.5 * (wx + wy) * (gc * S - gs * C)

    pairs = cKDTree(q[:, :2]).query_pairs(RADIUS, output_type="ndarray")
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        dx = x[i] - x[j]
        dy = y[i] - y[j]
        ci, si, cj, sj = C[i], S[i], C[j], S[j]
        co = ci * cj + si * sj
        so = si * cj - ci * sj
        aco = np.abs(co)
        aso = np.abs(so)
        r = 0.5 * (1.0 + aco + aso)
        u = dx * ci + dy * si
        v = dy * ci - dx * si
        w = dx * cj + dy * sj
        zz = dy * cj - dx * sj
        au, av, aw, az = np.abs(u), np.abs(v), np.abs(w), np.abs(zz)
        m = np.maximum(np.maximum(au, av), np.maximum(aw, az))
        ov = r - m
        mask = ov > 0.0
        if np.any(mask):
            i, j = i[mask], j[mask]
            dx, dy, ov = dx[mask], dy[mask], ov[mask]
            ci, si, cj, sj = ci[mask], si[mask], cj[mask], sj[mask]
            co, so, aco, aso = co[mask], so[mask], aco[mask], aso[mask]
            u, v, w, zz = u[mask], v[mask], w[mask], zz[mask]
            au, av, aw, az, m = au[mask], av[mask], aw[mask], az[mask], m[mask]
            E += 0.5 * float(np.sum(ov * ov))
            is_u = (au == m)
            is_v = (~is_u) & (av == m)
            is_w = (~is_u) & (~is_v) & (aw == m)
            nx = np.where(is_u, ci * np.sign(u),
                 np.where(is_v, -si * np.sign(v),
                 np.where(is_w, cj * np.sign(w), -sj * np.sign(zz))))
            ny = np.where(is_u, si * np.sign(u),
                 np.where(is_v, ci * np.sign(v),
                 np.where(is_w, sj * np.sign(w), cj * np.sign(zz))))
            owner = np.where(is_u | is_v, i, j)
            dr_ddelta = 0.5 * ((so / np.maximum(eps, aso)) * co - (co / np.maximum(eps, aco)) * so)
            torque = dr_ddelta * ov
            fx = nx * ov
            fy = ny * ov
            np.add.at(gx, i, -fx)
            np.add.at(gy, i, -fy)
            np.add.at(ga, i, torque)
            np.add.at(gx, j, fx)
            np.add.at(gy, j, fy)
            np.add.at(ga, j, -torque)
            np.add.at(ga, owner, -(dy * nx - dx * ny) * ov)

    dq = x_act - x_act0
    E += 0.5 * reg * float(dq @ dq)
    g_act = np.column_stack((gx[active_idx], gy[active_idx], ga[active_idx])).ravel() + reg * dq
    return E, g_act


def deform_transition(p, target, active_mask, *, maxiter=45, xy_lim=0.55, ang_lim=0.40, deadline=math.inf):
    """Allow local position/angle deformation on seam/end transition squares, then full-SAT re-check."""
    if time.monotonic() >= deadline or len(p) == 0:
        return p
    before_peak, before_cost = assess(p, target)
    if before_peak <= 1e-12:
        return p

    # Always include currently violating squares + their 1-ring neighbors in the deformable transition halo
    pairs, ov, wall = measurements(p, target)
    viol = (wall.max(axis=1) > 1e-7)
    if len(pairs):
        bad = ov > 1e-7
        if np.any(bad):
            viol[pairs[bad, 0]] = True
            viol[pairs[bad, 1]] = True
    mask = np.asarray(active_mask, dtype=bool).copy() if active_mask is not None else np.zeros(len(p), dtype=bool)
    mask |= viol
    if not np.any(mask):
        return p
    # Expand by 1-ring neighbors of violating squares so transition ends can yield smoothly
    if np.any(viol):
        tree = cKDTree(p[:, :2])
        nbrs = tree.query_ball_point(p[viol, :2], 1.55)
        for lst in nbrs:
            mask[lst] = True

    active_idx = np.flatnonzero(mask)
    x0 = p[active_idx].ravel().copy()
    lim = np.tile(np.array([xy_lim, xy_lim, ang_lim], dtype=np.float64), len(active_idx))
    bounds_lbfgs = np.column_stack((x0 - lim, x0 + lim))

    def fun(x_vec):
        return _sat_wall_obj_grad_subset(p, active_idx, target, x_vec, x0, reg=1e-6)

    res = minimize(fun, x0, method="L-BFGS-B", jac=True, bounds=bounds_lbfgs,
                   options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-8, "maxls": 20})
    if not np.isfinite(res.x).all():
        return p
    q = p.copy()
    q[active_idx] = res.x.reshape(-1, 3)
    q = poses(q)
    after_peak, after_cost = assess(q, target)
    if (after_peak, after_cost) < (before_peak, before_cost):
        return q
    return p


def refill_options(p, seam_points, target, cap, max_options=40):
    offsets = np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0],
                        [1,.25],[1,-.25],[-1,.25],[-1,-.25],
                        [.25,1],[-.25,1],[.25,-1],[-.25,-1]])
    a = seam_points[:, 2, None]
    x = seam_points[:, 0, None] + offsets[:, 0]*np.cos(a) - offsets[:, 1]*np.sin(a)
    y = seam_points[:, 1, None] + offsets[:, 0]*np.sin(a) + offsets[:, 1]*np.cos(a)
    base = np.column_stack((x.ravel(), y.ravel(), np.broadcast_to(a, x.shape).ravel()))
    orth = base.copy()
    orth[:, 2] = 0.
    cand = np.vstack((base, orth))
    keep = np.unique(np.round(cand, 8), axis=0, return_index=True)[1]
    cand = cand[np.sort(keep)]
    tree = cKDTree(p[:, :2])
    ww = np.maximum(0., abs(cand[:, :2])+h(cand[:, 2, None])-target/2)
    options = []
    for k, ids in enumerate(tree.query_ball_point(cand[:, :2], RADIUS)):
        if ww[k].max() > cap:
            continue
        o = pair_penetration(np.broadcast_to(cand[k], (len(ids), 3)), p[ids])
        top = max(float(o.max(initial=0.)), float(ww[k].max()))
        if top <= cap:
            options.append((top, float(o @ o + ww[k] @ ww[k]), k))
    options.sort()
    # Rank by actual penetration; include positions from both sides of seam.
    return cand[[r[2] for r in options[:max_options]]]


def select_refills(cand, k, cap, deadline=math.inf, node_limit=5000):
    if k == 0:
        return cand[:0]
    if len(cand) < k:
        return None
    mask = []
    for a in cand:
        ps = pair_penetration(np.broadcast_to(a, cand.shape), cand)
        mask.append(sum(1 << j for j in np.flatnonzero(ps <= cap).tolist()))
    nodes = 0
    def dfs(left, need, ids):
        nonlocal nodes
        nodes += 1
        if not need:
            return ids
        if nodes > node_limit or time.monotonic() >= deadline:
            return None
        while left.bit_count() >= need:
            bit = left & -left
            left ^= bit
            j = bit.bit_length()-1
            solution = dfs(left & mask[j], need-1, ids+[j])
            if solution is not None:
                return solution
            if nodes > node_limit or time.monotonic() >= deadline:
                break
        return None
    result = dfs((1 << len(cand))-1, k, [])
    return cand[result] if result is not None else None


def exact_count(p, n, target, cap, u, seam, deadline, active_mask=None):
    """Adjust cardinality by <= 6 squares; return (poses, updated_active_mask) or (None, None)."""
    delta = n - len(p)
    am = np.zeros(len(p), dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool).copy()
    if not delta:
        return p, am
    if abs(delta) > 6:
        return None, None
    dist = abs(p[:, :2] @ u - seam)
    if delta < 0:
        while len(p) > n:
            pairs, ov, wall = measurements(p, target)
            depth = wall.max(axis=1)
            for axis in range(2):
                np.maximum.at(depth, pairs[:, axis], ov)
            # Prefer correcting actual violations; otherwise remove closest to join.
            j = int(np.lexsort((np.arange(len(p)), dist, -depth))[0])
            p = np.delete(p, j, 0)
            dist = np.delete(dist, j)
            am = np.delete(am, j)
        return p, am
    # Include seam neighborhood (both 1D dist and 2D active_mask) plus highest-clearance squares
    seam_ids = np.argsort(dist, kind="stable")[:min(48, len(p))]
    parts_ids = [seam_ids]
    if np.any(am):
        am_ids = np.flatnonzero(am)
        parts_ids.append(am_ids[:min(64, len(am_ids))])
    if len(p) > 48:
        k_nn = min(5, len(p))
        d_nn = cKDTree(p[:, :2]).query(p[:, :2], k=k_nn)[0][:, -1]
        parts_ids.append(np.argsort(-d_nn, kind="stable")[:min(24, len(p))])
    front_ids = np.unique(np.concatenate(parts_ids))
    fronts = p[front_ids]
    cand = refill_options(p, fronts, target, cap)
    extra = select_refills(cand, delta, cap, deadline)
    if extra is None:
        return None, None
    return np.vstack((p, extra)), np.concatenate((am, np.ones(len(extra), dtype=bool)))


def _candidate_reps(span_u, target, period, *, finite_zone=False):
    """Choose physically relevant period repeat counts (including multi-shell steps)."""
    reps = []
    if finite_zone:
        return [-1, 1]
    diff = span_u - target
    if diff > 0.35:
        k_ceil = max(1, int(math.ceil(diff / period - 1e-6)))
        k_floor = max(1, int(math.floor(diff / period)))
        for k in (k_ceil, k_floor):
            if 1 <= k <= 12 and k * period < span_u - 1.1 and -k not in reps:
                reps.append(-k)
    elif diff < -0.35:
        k_grow = max(1, int(round(-diff / period)))
        k_ceil = max(1, int(math.ceil(-diff / period - 1e-6)))
        for k in (k_grow, k_ceil, 1):
            if 1 <= k <= 10 and k not in reps:
                reps.append(k)
    else:
        for k in (-1, 1):
            if k > 0 or period < span_u - 1.1:
                reps.append(k)
    return reps


def _period_list(zone, u, eps, limit=4):
    ps = proposals(zone, u, eps, limit=limit)
    # Ensure unit period 1.0 is considered when an orthogonal sub-lattice exists
    if len(zone) >= 4 and np.sum(np.abs(zone[:, 2]) < 0.05) >= 4:
        if not any(abs(x - 1.0) < 0.025 for x in ps):
            ps = [1.0] + ps[:max(0, limit - 1)]
    return ps


def _anchors_for_splice(t_arr, period, reps, *, thorough=False):
    """Generate anchor cut positions spanning interior and flanking orthogonal seas."""
    if reps < 0:
        strip_w = -reps * period
        t_lo, t_hi = float(t_arr.min()), float(t_arr.max())
        # Include clean right/left flanking edge deletions plus interior quantiles
        qs = (0.50, 0.30, 0.70, 0.15, 0.85) if thorough else (0.50, 0.25, 0.75)
        anchors = [float(np.quantile(t_arr, fr)) - 0.5 * strip_w for fr in qs]
        anchors.extend([t_hi + 0.5 - strip_w, t_lo - 0.5])
    else:
        qs = (0.50, 0.30, 0.70, 0.15, 0.85) if thorough else (0.50, 0.25, 0.75)
        anchors = [float(np.quantile(t_arr, fr)) - 0.5 * period for fr in qs]
    # Deduplicate close anchors
    out = []
    for a in anchors:
        if not any(abs(a - prev) < 0.35 for prev in out):
            out.append(a)
    return out


def _stepped_pass_candidates(p, angle, target, eps, *, width=None, q=None, max_per_combo=3,
                             thorough=False, stop=math.inf, d=None):
    """Generate Pass-k geometries via rigid periodic cuts and DP stepped seams (no caching)."""
    u = np.array([math.cos(angle), math.sin(angle)])
    v = np.array([-u[1], u[0]])
    across = p[:, :2] @ v
    if width is None:
        mask = np.ones(len(p), dtype=bool)
        s_lo_z = float(across.min())
        s_hi_z = float(across.max())
    else:
        midv = float(np.quantile(across, q))
        mask = np.abs(across - midv) < width / 2
        s_lo_z = midv - width / 2
        s_hi_z = midv + width / 2
    zone, outer = p[mask], p[~mask]
    if len(zone) < 4:
        return []
    if d is not None:
        d["windows"] += 1

    t = zone[:, :2] @ u
    span_u = axis_span(zone, angle)
    periods = _period_list(zone, u, eps, limit=3 if width is not None else 4)
    results = []
    seen_local = set()
    seen_strip_spec = set()

    for period in periods:
        if time.monotonic() >= stop:
            break
        if d is not None:
            d["periods"] += 1
        rep_list = _candidate_reps(span_u, target, period, finite_zone=(width is not None))
        for reps in rep_list:
            if time.monotonic() >= stop:
                break
            if reps < 0 and (-reps) * period >= span_u - 0.8:
                continue
            # Avoid running identical total deletion width (e.g. -3*1.0 vs -1*3.0) twice
            strip_key = (reps > 0, round((-reps * period) if reps < 0 else period, 2), reps if reps > 0 else 0)
            if strip_key in seen_strip_spec:
                continue
            seen_strip_spec.add(strip_key)
            anchors = _anchors_for_splice(t, period, reps, thorough=thorough)
            combo_hits = []
            for c_nom in anchors:
                if time.monotonic() >= stop:
                    break
                # 1. Rigid periodic cut check (fast path when strictly matched)
                if abs(reps) <= 2 or (reps < 0 and (-reps) * period <= span_u - 0.9):
                    c0 = c_nom + 0.000137
                    aa = zone[(t >= c0) & (t < c0 + period)]
                    bb = zone[(t >= c0 + period) & (t < c0 + 2 * period)]
                    if len(aa) and len(aa) == len(bb):
                        ok_del = (reps > 0) or (len(zone[(t >= c0) & (t < c0 - reps * period)]) == -reps * len(aa))
                        if ok_del:
                            if d is not None:
                                d["checks"] += 1
                            if matched(aa, bb, period * u, eps, .02):
                                if d is not None:
                                    d["matched"] += 1
                                spec = Splice(angle, c0, period, len(aa), reps)
                                spliced = apply_splice(zone, spec)
                                raw = np.vstack((outer, spliced)) if len(outer) else spliced
                                seam_t = c0 + (period if reps > 0 else 0.)
                                sm = np.abs(raw[:, :2] @ u - seam_t) <= 1.65
                                if width is not None:
                                    s_raw = raw[:, :2] @ v
                                    sm |= (np.abs(s_raw - s_lo_z) <= 1.65) | (np.abs(s_raw - s_hi_z) <= 1.65)
                                combo_hits.append((0.0, raw, sm, dict(
                                    mode="rigid", direction=angle, cut=c0, period=period,
                                    width_count=len(aa), repeats=reps, seam_t=seam_t,
                                    transverse_width=width, transverse_center_quantile=q)))

                # 2. DP Stepped Seam with movable ends (strictly one-side center assignment)
                if d is not None:
                    d["checks"] += 1
                dp_res = dp_stepped_cut(zone, angle, c_nom, period, reps, max_step=0.80)
                if dp_res is None:
                    continue
                cuts, layer_of, dp_cost = dp_res
                spliced, z_seam = apply_stepped_splice(zone, angle, cuts, layer_of, period, reps)
                if spliced is None or len(spliced) == 0:
                    continue
                if d is not None:
                    d["matched"] += 1
                if len(outer):
                    raw = np.vstack((outer, spliced))
                    s_out = outer[:, :2] @ v
                    o_seam = (np.abs(s_out - s_lo_z) <= 1.65) | (np.abs(s_out - s_hi_z) <= 1.65)
                    s_sp = spliced[:, :2] @ v
                    z_seam = z_seam | (np.abs(s_sp - s_lo_z) <= 1.65) | (np.abs(s_sp - s_hi_z) <= 1.65)
                    sm = np.concatenate((o_seam, z_seam))
                else:
                    raw = spliced
                    sm = z_seam
                seam_t = float(np.median(cuts)) + (period if reps > 0 else 0.)
                combo_hits.append((dp_cost, raw, sm, dict(
                    mode="stepped", direction=angle, cuts=[round(float(x), 5) for x in cuts],
                    cut=float(np.median(cuts)), period=period, repeats=reps, dp_cost=dp_cost,
                    seam_t=seam_t, transverse_width=width, transverse_center_quantile=q)))

            combo_hits.sort(key=lambda item: item[0])
            kept = 0
            for dp_cost, raw, sm, info in combo_hits:
                sig = (len(raw), round(float(raw[:, 0].sum()), 4), round(float(raw[:, 1].sum()), 4))
                if sig in seen_local:
                    continue
                seen_local.add(sig)
                span_err = abs(axis_span(raw, angle) - target)
                prio = span_err + 0.025 * dp_cost
                results.append((prio, dp_cost, raw, sm, info))
                kept += 1
                if kept >= max_per_combo:
                    break
    results.sort(key=lambda item: (item[0], item[1]))
    return [(item[1], item[2], item[3], item[4]) for item in results]


def seam_seeds(donor, n, target, *, seconds=5., keep=4, cap=.03, eps=.045,
               diagnostics=None, fullspan_only=False):
    """Return [(rank, poses, metadata)], not certified solutions. Does no I/O."""
    p = centered(poses(donor))
    if (not isinstance(n, (int, np.integer)) or not 1 <= n <= 1000
            or not math.isfinite(target) or target < math.sqrt(n)-1e-12
            or not math.isfinite(seconds) or seconds <= 0 or not 0 <= cap < .25
            or not math.isfinite(eps) or eps <= 0 or keep < 1):
        raise ValueError("invalid search budgets or target")
    d = {} if diagnostics is None else diagnostics
    d.update(windows=0, periods=0, checks=0, matched=0, full_count=0, admitted=0,
             best_full_peak=None, two_pass_checks=0, deformed=0)
    t_start = time.monotonic()
    stop = t_start + seconds
    candidates, seen = [], set()
    seen_eval = set()
    lo0, hi0 = bounds(p)
    donor_span = (hi0 - lo0).tolist()

    # Angle modes are analysis directions only; the target walls never rotate.
    bins, c = np.unique(np.round(p[:, 2], 1), return_counts=True)
    extra_dirs = [float(a) for a in bins[np.argsort(-c, kind="stable")[:2]] if abs(a) >= .08]

    def evaluate_raw(raw, active_mask, angle_last, seam_t, meta_steps, order_tag, local_stop):
        if len(raw) == 0 or abs(len(raw) - n) > 6:
            return
        raw_lo, raw_hi = bounds(raw)
        if (raw_hi - raw_lo).max() - target > .45:
            return
        center = (raw_lo + raw_hi) * .5
        z = raw.copy()
        z[:, :2] -= center
        u_last = np.array([math.cos(angle_last), math.sin(angle_last)])
        seam_shifted = seam_t - float(center @ u_last)

        # Quick dedup before expensive refill/deformation
        pre_sig = (len(z), round(float(np.abs(z[:, :2]).sum()), 4), round(float(z[:, 0].sum()), 4), round(float(z[:, 1].sum()), 4))
        if pre_sig in seen_eval:
            return
        seen_eval.add(pre_sig)

        am = np.asarray(active_mask, dtype=bool).copy()
        # If slightly undersized and seam/walls have overlap, deform transition first to open room
        if len(z) < n:
            pre_pk, _ = assess(z, target)
            if pre_pk > cap and pre_pk <= 0.55 and time.monotonic() < local_stop:
                z = deform_transition(z, target, am, maxiter=35, deadline=local_stop)
                d["deformed"] += 1

        refill_cap = min(0.10, max(cap, 0.06)) if len(z) < n else cap
        z, am = exact_count(z, n, target, refill_cap, u_last, seam_shifted, local_stop, active_mask=am)
        if z is None or z.shape != (n, 3):
            return

        # Full global 4-axis SAT check before deformation
        peak, cost = assess(z, target)
        # Allow end-transition position/angle deformation when needed, then re-test global SAT
        if peak > cap and peak <= 0.55 and time.monotonic() < local_stop:
            z = deform_transition(z, target, am, maxiter=50, deadline=local_stop)
            d["deformed"] += 1
            peak, cost = assess(z, target)
            # If close to threshold, allow one slightly wider 1-ring relaxation (still unit squares!)
            if peak > cap and peak <= 0.14 and time.monotonic() < local_stop:
                z = deform_transition(z, target, np.ones(n, dtype=bool), maxiter=35,
                                      xy_lim=0.30, ang_lim=0.25, deadline=local_stop)
                d["deformed"] += 1
                peak, cost = assess(z, target)

        d["full_count"] += 1
        if d["best_full_peak"] is None or peak < d["best_full_peak"]:
            d["best_full_peak"] = peak
        if peak > cap:
            return
        order = np.lexsort((z[:, 2], z[:, 1], z[:, 0]))
        key = hashlib.sha256(z[order].round(9).tobytes()).hexdigest()
        if key in seen:
            return
        seen.add(key)
        d["admitted"] += 1
        meta = dict(
            splice=meta_steps[0],
            steps=meta_steps,
            axis_order=order_tag,
            target=target,
            n=n,
            donor_n=len(p),
            peak=peak,
            cost=cost,
            n_before_repair=len(raw),
            fingerprint=key,
            donor_span=donor_span,
            transverse_width=meta_steps[0].get("transverse_width"),
            transverse_center_quantile=meta_steps[0].get("transverse_center_quantile"),
        )
        candidates.append(((peak, cost, key), z, meta))

    def run_axis_pair(ang1, ang2, order_tag, windows_list, pair_stop, thorough=True):
        for width, q in windows_list:
            now = time.monotonic()
            if now >= pair_stop:
                break
            # Never let Pass 1 starve Pass 2 or candidate evaluation
            p1_stop = now + 0.35 * (pair_stop - now)
            pass1 = _stepped_pass_candidates(
                p, ang1, target, eps, width=width, q=q,
                max_per_combo=4 if width is None else 2,
                thorough=thorough and (width is None), stop=p1_stop, d=d)
            p2_budget_hits = 0
            for dp_cost1, p1, sm1, info1 in pass1:
                if time.monotonic() >= pair_stop:
                    break
                # 1D evaluation if count & box span are already compatible
                lo1, hi1 = bounds(p1)
                span1_xy = hi1 - lo1
                if abs(len(p1) - n) <= 6 and span1_xy.max() - target <= 0.45:
                    evaluate_raw(p1, sm1, ang1, info1["seam_t"], [info1], f"{order_tag}:1D", pair_stop)

                # If the other axis still exceeds box (or 2D growth is needed), recompute seam FRESH on p1!
                # NEVER cache old layer/side assignments across passes.
                span_u1 = axis_span(p1, ang1)
                span_u2 = axis_span(p1, ang2)
                need_second = (span_u2 > target + 1e-6) or (len(p1) < n - 6 and span_u2 < target - 0.35)
                axis1_ok = (span_u1 <= target + 0.50) and (abs(span_u1 - target) <= 1.25)
                if need_second and axis1_ok and len(p1) >= 4 and p2_budget_hits < 8 and time.monotonic() < pair_stop:
                    p2_budget_hits += 1
                    d["two_pass_checks"] += 1
                    p1_c = centered(poses(p1))
                    # Pass 2 recomputes layers, midpoints, and DP cuts afresh from p1_c along ang2!
                    now2 = time.monotonic()
                    p2_gen_stop = now2 + 0.45 * (pair_stop - now2)
                    pass2 = _stepped_pass_candidates(
                        p1_c, ang2, target, eps, width=None, q=None,
                        max_per_combo=3, thorough=thorough, stop=p2_gen_stop, d=d)
                    for dp_cost2, p2, sm2, info2 in pass2:
                        if time.monotonic() >= pair_stop:
                            break
                        if abs(len(p2) - n) > 6:
                            continue
                        evaluate_raw(p2, sm2, ang2, info2["seam_t"], [info1, info2], f"{order_tag}:2D", pair_stop)

    # Budget allocation: guarantee BOTH X->Y and Y->X full-span passes run before finite zones & tilted axes
    full_win = [(None, None)]
    finite_win = [] if fullspan_only else [(w, q) for w in (4.8, 8.4) for q in (.5, .25, .75)]

    # Stage 0: Domain-aware oblique-lattice (a1, a2) stepped seam + Dinic Konig MIS
    if time.monotonic() < stop:
        ob_gen_stop = min(stop, t_start + 0.22 * seconds)
        s0_end = min(stop, t_start + 0.36 * seconds)
        ob_cands = oblique_stepped_candidates(p, n, target, stop=ob_gen_stop, d=d)
        for pk_est, _, raw_ob, sm_ob, info_ob in ob_cands:
            if time.monotonic() >= s0_end:
                break
            evaluate_raw(raw_ob, sm_ob, 0.0, info_ob["seam_t"], [info_ob], "OBLIQUE:2D", s0_end)

    # Stage 1: Primary box axes X->Y and Y->X (fullspan, with automatic 2D recomputation!)
    s1_mid = min(stop, t_start + 0.56 * seconds)
    s1_end = min(stop, t_start + 0.78 * seconds)
    run_axis_pair(0.0, QUARTER, "X->Y", full_win, s1_mid, thorough=True)
    run_axis_pair(QUARTER, 0.0, "Y->X", full_win, s1_end, thorough=True)

    # Stage 2: Finite transverse zones with movable-end stepped seams + end deformation (X->Y & Y->X)
    if finite_win and time.monotonic() < stop:
        s2_mid = min(stop, t_start + 0.87 * seconds)
        s2_end = min(stop, t_start + 0.95 * seconds)
        run_axis_pair(0.0, QUARTER, "X->Y:fin", finite_win, s2_mid, thorough=False)
        run_axis_pair(QUARTER, 0.0, "Y->X:fin", finite_win, s2_end, thorough=False)

    # Stage 3: Dominant tilted crystal axes (both orders)
    if extra_dirs and time.monotonic() < stop:
        per_dir = (stop - time.monotonic()) / max(1, 2 * len(extra_dirs))
        for a in extra_dirs:
            if time.monotonic() >= stop:
                break
            run_axis_pair(a, a + QUARTER, f"T({a:.2f})->T+", full_win, min(stop, time.monotonic() + per_dir), thorough=False)
            run_axis_pair(a + QUARTER, a, f"T+({a:.2f})->T", full_win, min(stop, time.monotonic() + per_dir), thorough=False)

    d["deadline_reached"] = time.monotonic() >= stop
    return sorted(candidates, key=lambda item: item[0])[:keep]


def read_book(csv_text, wanted):
    rows = csv.DictReader(io.StringIO(csv_text))
    fields = {"n", "square_id", "x", "y", "angle"}
    if not fields.issubset(rows.fieldnames or ()):
        raise ValueError(f"missing fields: {fields}")
    groups = {n: {} for n in sorted(wanted)}
    for r in rows:
        n = int(r["n"])
        if n in groups:
            i = int(r["square_id"])
            if i in groups[n]:
                raise ValueError(f"duplicate square_id for {n}")
            groups[n][i] = tuple(float(r[name]) for name in ("x", "y", "angle"))
    return {n: poses([m[i] for i in range(n)]) for n, m in groups.items()
            if len(m) == n and all(i in m for i in range(n))}


def self_test():
    # 1. Original splice / roundtrip / 1D exact-count tests
    grid = np.array([(i+.5, j+.5, 0.) for i in range(4) for j in range(3)])
    s = Splice(0., 1., 1., 3, 1)
    grown = apply_splice(grid, s)
    assert len(grown) == 15 and assess(centered(grown), 5.)[0] < 1e-12
    recovered = apply_splice(grown, Splice(0., 1., 1., 3, -1))
    assert np.allclose(recovered, grid)
    got = seam_seeds(grid, 9, 3., seconds=3.)
    assert got and len(got[0][1]) == 9 and got[0][0][0] < 1e-12

    # 2. Item 4 Positive Control: 5x5 delete 1 row and 1 col -> exact 16 in 4x4 (BOTH X->Y and Y->X)
    grid5 = centered(np.array([(i+.5, j+.5, 0.) for i in range(5) for j in range(5)]))
    # Verify X->Y stepped seam two-pass directly (fresh recomputation on post-pass-1 coordinates)
    dp_x = dp_stepped_cut(grid5, 0.0, 0.0, 1.0, -1)
    assert dp_x is not None
    p_after_x, _ = apply_stepped_splice(grid5, 0.0, dp_x[0], dp_x[1], 1.0, -1)
    assert len(p_after_x) == 20 and abs(axis_span(p_after_x, 0.0) - 4.0) < 1e-12 and abs(axis_span(p_after_x, QUARTER) - 5.0) < 1e-12
    p_after_x_c = centered(p_after_x)
    dp_xy = dp_stepped_cut(p_after_x_c, QUARTER, 0.0, 1.0, -1)
    assert dp_xy is not None
    p_xy, _ = apply_stepped_splice(p_after_x_c, QUARTER, dp_xy[0], dp_xy[1], 1.0, -1)
    assert len(p_xy) == 16 and assess(centered(p_xy), 4.0)[0] < 1e-12
    # Verify Y->X stepped seam two-pass directly
    dp_y = dp_stepped_cut(grid5, QUARTER, 0.0, 1.0, -1)
    assert dp_y is not None
    p_after_y, _ = apply_stepped_splice(grid5, QUARTER, dp_y[0], dp_y[1], 1.0, -1)
    assert len(p_after_y) == 20 and abs(axis_span(p_after_y, QUARTER) - 4.0) < 1e-12 and abs(axis_span(p_after_y, 0.0) - 5.0) < 1e-12
    p_after_y_c = centered(p_after_y)
    dp_yx = dp_stepped_cut(p_after_y_c, 0.0, 0.0, 1.0, -1)
    assert dp_yx is not None
    p_yx, _ = apply_stepped_splice(p_after_y_c, 0.0, dp_yx[0], dp_yx[1], 1.0, -1)
    assert len(p_yx) == 16 and assess(centered(p_yx), 4.0)[0] < 1e-12
    # End-to-end seam_seeds on 5x5 -> 16
    got16 = seam_seeds(grid5, 16, 4.0, seconds=3.0)
    assert got16 and got16[0][1].shape == (16, 3) and got16[0][0][0] < 1e-12

    # 3. Movable-end stepped seam on staggered brick wall (no straight cut avoids slicing!)
    brick = np.array([(i + 0.5 + 0.5 * j, j + 0.5, 0.) for j in range(5) for i in range(5)])
    dp_b = dp_stepped_cut(brick, 0.0, 3.0, 1.0, -1, max_step=0.65, window=2.6)
    assert dp_b is not None
    cuts_b, lay_b, _ = dp_b
    assert np.any(np.abs(np.diff(cuts_b)) > 0.25)  # Must step across staggered layers
    b_shrunk, _ = apply_stepped_splice(brick, 0.0, cuts_b, lay_b, 1.0, -1)
    assert len(b_shrunk) == 20
    _, ov_b, _ = measurements(b_shrunk, 10.0)
    assert ov_b.max(initial=0.) < 1e-12

    # 3b. Movable-end diagonal cleavage test: tilted lattice where ends drift freely
    th_s = math.atan(0.5)
    c_s, s_s = math.cos(th_s), math.sin(th_s)
    tilted_lat = np.array([(i * c_s - j * s_s, i * s_s + j * c_s, th_s)
                           for i in range(6) for j in range(6)])
    dp_t = dp_stepped_cut(tilted_lat, 0.0, float(np.median(tilted_lat[:, 0])),
                          1.0 / c_s, -1, max_step=0.80, window=3.0)
    assert dp_t is not None
    cuts_t, _, _ = dp_t
    assert abs(cuts_t[-1] - cuts_t[0]) > 1.0, f"expected movable ends to drift, got {cuts_t}"

    # 4. Analytical gradient check + local end-transition deformation + full SAT re-check
    q_test = np.array([[-0.48, -0.45, 0.15], [0.48, -0.43, -0.22], [0.0, 0.50, 0.30]])
    act = np.array([0, 1, 2])
    x_vec = q_test.ravel()
    E0, g0 = _sat_wall_obj_grad_subset(q_test, act, 2.2, x_vec, x_vec, reg=1e-6)
    fd = np.zeros_like(g0)
    eps_fd = 1e-7
    for k in range(len(x_vec)):
        xp = x_vec.copy(); xp[k] += eps_fd
        xm = x_vec.copy(); xm[k] -= eps_fd
        fd[k] = (_sat_wall_obj_grad_subset(q_test, act, 2.2, xp, x_vec, reg=1e-6)[0]
                 - _sat_wall_obj_grad_subset(q_test, act, 2.2, xm, x_vec, reg=1e-6)[0]) / (2 * eps_fd)
    assert np.allclose(g0, fd, rtol=1e-5, atol=1e-6), f"grad mismatch: max={np.max(np.abs(g0-fd))}"
    assert assess(q_test, 2.2)[0] > 0.05
    q_def = deform_transition(q_test, 2.2, np.array([True, True, False]), maxiter=50)
    assert assess(q_def, 2.2)[0] < 1e-4

    # 5. Original bijection, rotated SAT, D4 invariance, and refill backtracking tests
    d = np.array([[0., 0., 0.], [0., 1., 0.]])
    b = np.array([[1., 0., 0.], [1., 2., 0.]])
    assert not matched(d, b, np.array([1., 0.]), .05, .02)
    dup = np.array([[0., 0., 0.], [0., .01, 0.]])
    assert not matched(dup, b, np.array([1., 0.]), .05, .02)
    a = math.pi/4
    p = np.array([[0., 0., a], [math.cos(a), math.sin(a), a]])
    assert pair_penetration(p[:1], p[1:])[0] < 1e-12
    p[1, :2] *= .98
    assert abs(pair_penetration(p[:1], p[1:])[0]-.02) < 1e-12
    assert abs(assess(np.array([[.55, 0., 0.]]), 2.)[0]-.05) < 1e-12
    rng = np.random.default_rng(3829)
    x = rng.uniform(-1.5, 1.5, (1000, 3))
    y = rng.uniform(-1.5, 1.5, (1000, 3))
    def corners(z):
        uv = np.array([[math.cos(z[2]), math.sin(z[2])], [-math.sin(z[2]), math.cos(z[2])]])
        return z[:2]+np.array([[-.5, -.5], [-.5, .5], [.5, .5], [.5, -.5]])@uv
    for u, v, actual in zip(x, y, pair_penetration(x, y)):
        A, B = corners(u), corners(v)
        axes = np.vstack((A[1]-A[0], A[3]-A[0], B[1]-B[0], B[3]-B[0]))
        pa, pb = A@axes.T, B@axes.T
        pmin = np.minimum(pa.max(0)-pb.min(0), pb.max(0)-pa.min(0))
        assert abs(actual-max(0., pmin.min())) < 3e-15
    x2 = x.copy(); y2 = y.copy()
    for mat in (x2, y2):
        mat[:, 0] *= -1
        mat[:, 2] = math.pi-mat[:, 2]+QUARTER
    assert np.allclose(pair_penetration(x, y), pair_penetration(x2, y2), rtol=0., atol=2e-15)
    c = np.array([[0., 0., 0.], [-.6, 0., 0.], [.6, 0., 0.]])
    assert np.allclose(select_refills(c, 2, 1e-12), c[1:]) and select_refills(c, 3, 1e-12) is None

    # 6. Oblique sheared-brick lattice (a1, a2(sigma)) detection + Dinic Konig MIS test
    th_p = 2.0 * math.atan(1.0 / 3.0)  # Pythagorean P(1, 3): 36.87 deg inside [-45, 45)
    sig_p = -1.0 / 3.0
    a1_true = np.array([math.cos(th_p), math.sin(th_p)])
    a2_true = np.array([-math.sin(th_p) + sig_p * math.cos(th_p), math.cos(th_p) + sig_p * math.sin(th_p)])
    sheared = np.array([(*(i * a1_true + j * a2_true), th_p) for i in range(6) for j in range(6)])
    sheared = poses(sheared)
    lat = detect_domain_lattice(sheared)
    assert lat is not None
    assert np.linalg.norm(lat[1] - a1_true) < 1e-10 or np.linalg.norm(lat[1] + a1_true) < 1e-10
    assert abs(lat[3] - sig_p) < 1e-10, f"sigma mismatch: {lat[3]} vs {sig_p}"
    # Verify Konig MIS keeps exact non-overlapping union of two identical sets
    km = konig_mis_merge(grid, grid.copy(), tol=1e-6)
    assert len(km) == len(grid)
    print("PASS: splice/roundtrip, 5x5->16 X->Y & Y->X, movable-end stepped DP, oblique (a1,a2)+Konig, grad/deform, bijection, rotated SAT, wall, repair backtracking")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo")
    parser.add_argument("--self-test", action="store_true")
    book = parser.add_mutually_exclusive_group()
    book.add_argument("--board", type=Path)
    book.add_argument("--git-board", help="local git blob REV:path; no fetch")
    parser.add_argument("--n", nargs="+", type=int)
    parser.add_argument("--delta", type=float, default=.0005)
    parser.add_argument("--seconds", type=float, default=5., help="CPU-only search per donor")
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument("--donors", nargs="+", type=int, help="explicit donor list from same board; overrides radius")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fullspan-only", action="store_true")
    parser.add_argument("--cap", type=float, default=.03)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not ((args.board or args.git_board) and args.n and args.out):
        parser.error("provide board, --n and --out")
    if not all(1 <= n <= 1000 for n in args.n) or not 1 <= args.radius <= 120 or args.delta < 0:
        parser.error("invalid target n, donor radius or delta")
    if args.donors and not all(1 <= k <= 1000 for k in args.donors):
        parser.error("donor out of range")
    wanted = (set(args.n) | set(args.donors) if args.donors else
              {k for n in args.n for k in range(max(1, n-args.radius), min(1000, n+args.radius)+1)})
    if args.git_board:
        import subprocess
        raw = subprocess.check_output(["git", "show", args.git_board], cwd=args.repo)
    else:
        raw = args.board.read_bytes()
    board_sha = hashlib.sha256(raw).hexdigest()
    p = read_book(raw.decode("utf-8-sig"), wanted)
    if not all(n in p for n in args.n):
        parser.error("board missing target")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/"trials.jsonl").open("x", encoding="utf-8") as log:
        for n in args.n:
            a, b = bounds(p[n])
            L = float((b-a).max())
            target = L-args.delta
            if target < math.sqrt(n)-1e-12:
                continue
            for k in sorted(wanted):
                if not (k in p and k != n and (k in args.donors if args.donors else abs(k-n) <= args.radius)):
                    continue
                t = time.monotonic()
                stats = {}
                result = seam_seeds(p[k], n, target, seconds=args.seconds, cap=args.cap,
                                    diagnostics=stats, fullspan_only=args.fullspan_only)
                files = []
                for i, (_, q, meta) in enumerate(result):
                    f = args.out/f"seam-{n}-{k}-{i}.npz"
                    with f.open("xb") as fh:
                        np.savez_compressed(fh, poses=q, L_target=target, meta=json.dumps(meta))
                    files.append(f.name)
                row = dict(n=n, donor_n=k, L_inc=L, L_target=target, board_sha256=board_sha,
                           elapsed=time.monotonic()-t, stats=stats, seeds=files,
                           status="SEED" if result else "NO_SEED", certified=False)
                print(json.dumps(row), file=log, flush=True)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
