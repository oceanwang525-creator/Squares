"""Gen 52: Soft-Tolerance Triple-Donor König + 2D Segment-Tree Compact Cropper + Rectangular Defect Lifter.

Absorbs the 3 strongest algorithmic gems from Squares Triple Engine (0.1.0) and fuses them with
v21.2's RTX 5090 FP64 ALM-LBFGS + 24-worker SQP/IPM/SOC elastic relaxation pipeline:
  1. `compact_k_subset(q, k)` & `max_count_crop_origin(q, T)`:
     Exact O(N log N) binary search + 2D sweep-line segment tree to extract the minimum-side
     k-square subset (or maximum-cardinality translated crop window in [0, T]^2).
  2. `soft_triple_konig_solve(A, B, C, target, tol=0.016, ...)` + dual-contact SAT snapping:
     3-color SAT conflict graph + connected-component decomposition + clique-cover upper bound
     (`_third_into_cliques`) + bounded branch-and-bound on third-color seam patch C (<= 14 tiles),
     unlocked for elastic soft seams (tol in [1e-10, 0.028]) so shrunken boxes reach exact count n!
  3. `rect_defect_lift_candidates(q_win, Ls_book)`:
     Zero-warp integer-border lifting of any rectangular defect motif (u+f) x (v+f) across k<=31.

Pure CPU/NumPy/SciPy (ZERO CUDA imports — safe inside multiprocessing spawn workers!).
"""
from __future__ import annotations

import hashlib
import math
import operator
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
from scipy.spatial import cKDTree

PAIRS = ((0, 1), (0, 2), (1, 2))
LETTERS = 'ABC'


def half_ext(angles: np.ndarray) -> np.ndarray:
    return 0.5 * (np.abs(np.cos(angles)) + np.abs(np.sin(angles)))


def _as_poses(p) -> np.ndarray:
    x = np.asarray(p, dtype=np.float64)
    if x.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
        raise ValueError('expected finite poses of shape (N, 3)')
    return np.ascontiguousarray(x)


def _penetrations(q: np.ndarray, r: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    if len(i) == 0:
        return np.empty(0, dtype=np.float64)
    dx = r[j, 0] - q[i, 0]
    dy = r[j, 1] - q[i, 1]
    ai, aj = q[i, 2], r[j, 2]
    c1, s1 = np.cos(ai), np.sin(ai)
    c2, s2 = np.cos(aj), np.sin(aj)
    proj = np.maximum.reduce((
        np.abs(c1 * dx + s1 * dy),
        np.abs(s1 * dx - c1 * dy),
        np.abs(c2 * dx + s2 * dy),
        np.abs(s2 * dx - c2 * dy),
    ))
    return 0.5 * (1.0 + np.abs(np.cos(ai - aj)) + np.abs(np.sin(ai - aj))) - proj


def sat_check(poses: np.ndarray) -> Tuple[float, float]:
    """Unanchored smallest axis-parallel bounding-square side and max pairwise SAT penetration."""
    q = _as_poses(poses)
    if len(q) == 0:
        return 0.0, 0.0
    ext = half_ext(q[:, 2])[:, None]
    side = float(np.max((q[:, :2] + ext).max(0) - (q[:, :2] - ext).min(0)))
    ij = cKDTree(q[:, :2]).query_pairs(math.sqrt(2.0) + 1e-12, output_type='ndarray')
    peak = max(0.0, float(_penetrations(q, q, ij[:, 0], ij[:, 1]).max(initial=0.0))) if len(ij) else 0.0
    return side, peak


def sat_stress(q: np.ndarray, L: float) -> Tuple[np.ndarray, float]:
    """Exact per-square SAT pairwise + wall protrusion stress for normalized [0, L]^2 poses."""
    n = len(q)
    stress = np.zeros(n, dtype=np.float64)
    if n == 0:
        return stress, 0.0
    r = half_ext(q[:, 2])
    wov = (
        np.maximum(0.0, r - q[:, 0]) + np.maximum(0.0, q[:, 0] + r - L)
        + np.maximum(0.0, r - q[:, 1]) + np.maximum(0.0, q[:, 1] + r - L)
    )
    stress += 2.0 * wov
    max_ov = float(wov.max())
    ij = cKDTree(q[:, :2]).query_pairs(1.42, output_type='ndarray')
    if len(ij):
        ov = np.maximum(0.0, _penetrations(q, q, ij[:, 0], ij[:, 1]))
        mv = float(ov.max())
        if mv > max_ov:
            max_ov = mv
        np.add.at(stress, ij[:, 0], ov)
        np.add.at(stress, ij[:, 1], ov)
    return stress, max_ov


# ---------------------------------------------------------------------------
# 1. Exact O(N log N) 2D Sweep-Line Segment-Tree Compact Subset & Max Crop
# ---------------------------------------------------------------------------

def _witness_box(lo: np.ndarray, hi: np.ndarray, T: float, k: int) -> Optional[np.ndarray]:
    """Find indices of >= k tiles completely contained in some translated [x, x+T] x [y, y+T] box."""
    lower = hi - T
    upper = lo
    ok = np.all(lower <= upper + 1e-12, axis=1)
    ids = np.flatnonzero(ok)
    if len(ids) < k:
        return None
    yy = np.unique(np.r_[lower[ids, 1], upper[ids, 1]])
    if len(yy) == 0:
        return None
    ys = np.searchsorted(yy, lower[ids, 1])
    ye = np.searchsorted(yy, upper[ids, 1])
    size = 1 << max(0, len(yy) - 1).bit_length()
    count = [0] * (2 * size)
    add = [0] * (2 * size)

    def upd(i: int, L: int, R: int, a: int, b: int, d: int):
        if a <= L and R <= b:
            add[i] += d
            count[i] += d
            return
        M = (L + R) // 2
        if a <= M:
            upd(i * 2, L, M, a, b, d)
        if b > M:
            upd(i * 2 + 1, M + 1, R, a, b, d)
        count[i] = add[i] + max(count[i * 2], count[i * 2 + 1])

    sweep: Dict[float, Tuple[List[int], List[int]]] = {}
    for j, (lx, hx) in enumerate(zip(lower[ids, 0], upper[ids, 0])):
        fl, fh = float(lx), float(hx)
        if fl not in sweep:
            sweep[fl] = ([], [])
        sweep[fl][0].append(j)
        if fh not in sweep:
            sweep[fh] = ([], [])
        sweep[fh][1].append(j)

    for x in sorted(sweep):
        starts, stops = sweep[x]
        for j in starts:
            upd(1, 0, size - 1, int(ys[j]), int(ye[j]), 1)
        if count[1] >= k:
            idx = 1
            while idx < size:
                idx = idx * 2 if count[idx * 2] >= count[idx * 2 + 1] else idx * 2 + 1
            y = yy[idx - size]
            take = np.flatnonzero(
                ok
                & (lower[:, 0] <= x + 1e-12)
                & (upper[:, 0] >= x - 1e-12)
                & (lower[:, 1] <= y + 1e-12)
                & (upper[:, 1] >= y - 1e-12)
            )
            if len(take) >= k:
                return take[:k]
        for j in stops:
            upd(1, 0, size - 1, int(ys[j]), int(ye[j]), -1)
    return None


def compact_k_subset(q: np.ndarray, k: int, *, max_steps: int = 28, tolerance: float = 1e-8) -> np.ndarray:
    """Select an exact k-subset of fixed poses minimizing the enclosing square side length."""
    q = _as_poses(q)
    if k == len(q):
        return q.copy()
    if not (1 <= k < len(q)):
        raise ValueError(f'expected 1 <= k <= len(q), got k={k}, N={len(q)}')
    h = half_ext(q[:, 2])[:, None]
    lo = q[:, :2] - h
    hi = q[:, :2] + h
    choice = np.arange(k)
    upper = float(np.max(hi[choice].max(0) - lo[choice].min(0))) + 1e-11
    lower = max(1.0, math.sqrt(float(k)) * 0.92)
    for _ in range(max_steps):
        if upper - lower <= tolerance:
            break
        t = 0.5 * (lower + upper)
        chosen = _witness_box(lo, hi, t, k)
        if chosen is None:
            lower = t
        else:
            upper = t
            choice = chosen
    return q[choice].copy()


def max_count_crop_origin(q: np.ndarray, T: float) -> Optional[np.ndarray]:
    """Find translated origin (ox, oy) maximizing complete tiles contained inside [ox, ox+T] x [oy, oy+T]."""
    q = _as_poses(q)
    if len(q) == 0:
        return None
    h = half_ext(q[:, 2])[:, None]
    lo = q[:, :2] - h
    hi = q[:, :2] + h
    L_lo, R_hi = 1, len(q)
    last = None
    while L_lo <= R_hi:
        mid = (L_lo + R_hi) // 2
        z = _witness_box(lo, hi, T, mid)
        if z is None:
            R_hi = mid - 1
        else:
            L_lo = mid + 1
            last = z
    if last is None:
        return None
    low = (hi[last] - T).max(0)
    high = lo[last].min(0)
    return 0.5 * (low + high)


# ---------------------------------------------------------------------------
# 2. Soft-Tolerance 3-Color Joint König Branch-and-Bound + Clique Upper Bound
# ---------------------------------------------------------------------------

def _cross_graph(q: np.ndarray, r: np.ndarray, tol: float) -> csr_matrix:
    n, m = len(q), len(r)
    if not n or not m:
        return csr_matrix((n, m), dtype=np.int8)
    e = cKDTree(q[:, :2]).sparse_distance_matrix(
        cKDTree(r[:, :2]), math.sqrt(2.0) + 1e-9, output_type='coo_matrix'
    )
    ii, jj = e.row, e.col
    if len(ii) == 0:
        return csr_matrix((n, m), dtype=np.int8)
    conflict = _penetrations(q, r, ii, jj) > tol
    cnt = int(conflict.sum())
    if cnt == 0:
        return csr_matrix((n, m), dtype=np.int8)
    return csr_matrix((np.ones(cnt, dtype=np.int8), (ii[conflict], jj[conflict])), shape=(n, m))


def _maxmatch(g: csr_matrix) -> np.ndarray:
    if not g.shape[0] or not g.shape[1] or g.nnz == 0:
        return np.full(g.shape[0], -1, dtype=int)
    return maximum_bipartite_matching(g, perm_type='column')


def _recover_mis(g: csr_matrix, match: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    n, m = g.shape
    if match is None:
        match = _maxmatch(g)
    zl = match < 0
    zr = np.zeros(m, dtype=bool)
    rev = np.full(m, -1, dtype=int)
    matched_l = np.flatnonzero(~zl)
    if len(matched_l):
        rev[match[matched_l]] = matched_l
    todo = deque(np.flatnonzero(zl).tolist())
    while todo:
        u = todo.popleft()
        for v in g.indices[g.indptr[u]:g.indptr[u + 1]]:
            if zr[v] or match[u] == v:
                continue
            zr[v] = True
            w = rev[v]
            if w >= 0 and not zl[w]:
                zl[w] = True
                todo.append(w)
    return np.flatnonzero(zl), np.flatnonzero(~zr)


def _third_into_cliques(m: np.ndarray, ca: csr_matrix, cb: csr_matrix) -> np.ndarray:
    """Attach third-color vertices into canonical AB matching cliques to tighten B&B upper bound."""
    n = ca.shape[1]
    rev = np.full(cb.shape[1], -1, dtype=int)
    hits = np.flatnonzero(m >= 0)
    if len(hits):
        rev[m[hits]] = hits
    rr, cc = [], []
    for t in range(ca.shape[0]):
        neighb = set(cb.indices[cb.indptr[t]:cb.indptr[t + 1]])
        for a in ca.indices[ca.indptr[t]:ca.indptr[t + 1]]:
            if m[a] < 0 or m[a] in neighb:
                rr.append(t)
                cc.append(int(a))
        for b in neighb:
            if rev[b] < 0:
                rr.append(t)
                cc.append(n + int(b))
    if not rr:
        return np.empty(0, dtype=int)
    graph = csr_matrix((np.ones(len(rr), dtype=np.int8), (rr, cc)), shape=(ca.shape[0], n + cb.shape[1]))
    return np.flatnonzero(_maxmatch(graph) >= 0)


def _bits(inds) -> int:
    ans = 0
    for x in inds:
        ans |= 1 << int(x)
    return ans


def _indices_from_bits(bits: int, n: int) -> np.ndarray:
    if bits == 0:
        return np.empty(0, dtype=int)
    packed = np.frombuffer(bits.to_bytes((n + 7) // 8, 'little'), dtype=np.uint8)
    return np.flatnonzero(np.unpackbits(packed, bitorder='little', count=n))


def _greedy_independent_at_tol(q: np.ndarray, tol: float) -> np.ndarray:
    q = _as_poses(q)
    if len(q) <= 1:
        return q.copy()
    ij = cKDTree(q[:, :2]).query_pairs(math.sqrt(2.0) + 1e-9, output_type='ndarray')
    if len(ij) == 0:
        return q.copy()
    ee = ij[_penetrations(q, q, ij[:, 0], ij[:, 1]) > tol]
    if len(ee) == 0:
        return q.copy()
    er = np.ones(len(ee), dtype=bool)
    keep = np.ones(len(q), dtype=bool)
    while er.any():
        d = np.bincount(ee[er].ravel(), minlength=len(q))
        i = int(np.argmax(d))
        keep[i] = False
        er &= (ee[:, 0] != i) & (ee[:, 1] != i)
    return q[keep].copy()


def soft_triple_konig_solve(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    target: float,
    *,
    tol: float = 0.016,
    time_limit: float = 0.35,
    node_limit: int = 512,
    goal: Optional[int] = None,
) -> dict:
    """Exact/bounded 3-color König MIS solver unlocked for elastic soft seams (tol up to 0.03)."""
    start = time.perf_counter()
    if not (0.0 <= tol <= 0.035):
        raise ValueError(f'soft tol out of range: {tol}')
    q = [_greedy_independent_at_tol(x, tol) for x in (a, b, c)]
    ns = [len(x) for x in q]
    offsets = np.cumsum([0] + ns)
    graphs = {(i, j): _cross_graph(q[i], q[j], tol) for i, j in PAIRS}

    def graph(i: int, j: int) -> csr_matrix:
        return graphs[i, j] if i < j else graphs[j, i].T.tocsr()

    pair_bounds: Dict[str, int] = {}
    witnesses = {}
    extended = {}
    for i, j in PAIRS:
        g = graph(i, j)
        m = _maxmatch(g)
        x, y = _recover_mis(g, m)
        k = 3 - i - j
        extended[i, j] = _third_into_cliques(m, graph(k, i), graph(k, j))
        pair_bounds[LETTERS[i] + LETTERS[j]] = len(x) + len(y)
        w = [np.empty(0, dtype=int) for _ in range(3)]
        w[i] = x
        w[j] = y
        witnesses[i, j] = w

    blocks = [
        [csr_matrix((ns[i], ns[i]), dtype=np.int8) if i == j else graph(i, j) for j in range(3)]
        for i in range(3)
    ]
    full = bmat(blocks, format='csr')
    cc, labels = connected_components(full, directed=False)
    clabel = [labels[offsets[i]:offsets[i + 1]] for i in range(3)]

    def bycomp(lbl, gid):
        res = [[] for _ in range(cc)]
        for idx in gid:
            res[int(lbl[idx])].append(int(idx))
        return res

    local = [bycomp(clabel[k], range(ns[k])) for k in range(3)]
    pairlocal = {p: [bycomp(clabel[k], w[k]) for k in range(3)] for p, w in witnesses.items()}
    extlocal = {p: np.bincount(clabel[3 - p[0] - p[1]][z], minlength=cc) for p, z in extended.items()}

    states = []
    for d in range(cc):
        ids = [np.asarray(local[k][d], dtype=int) for k in range(3)]
        counts = [len(z) for z in ids]
        best = -1
        w_best = None
        upper = sum(counts)
        for i, j in PAIRS:
            w = [np.asarray(pairlocal[i, j][k][d], dtype=int) for k in range(3)]
            val = len(w[i]) + len(w[j])
            upper = min(upper, val + counts[3 - i - j] - int(extlocal[i, j][d]))
            if val > best:
                best = val
                w_best = w
        states.append(dict(ids=ids, best=best, upper=upper, w=w_best))

    init = sum(s['best'] for s in states)
    total = init
    nodes = 0
    status = 'optimal'
    deadline = start + time_limit

    for s in sorted(states, key=lambda z: (min(map(len, z['ids'])), z['upper'] - z['best'])):
        if s['upper'] == s['best']:
            continue
        if goal is not None and total >= goal:
            status = 'goal_reached'
            break
        if nodes >= node_limit:
            status = 'node_limit'
            break
        if time.perf_counter() >= deadline:
            status = 'time_limit'
            break
        ids = s['ids']
        k = min(range(3), key=lambda v: (len(ids[v]), -v))
        i, j = [v for v in range(3) if v != k]
        ia, ib, ic = ids[i], ids[j], ids[k]
        na, nb, nc = len(ia), len(ib), len(ic)
        if nc == 0:
            continue
        base = graph(i, j)[ia, :][:, ib].tocsr()
        ca = graph(k, i)[ic, :][:, ia].tocsr()
        cb = graph(k, j)[ic, :][:, ib].tocsr()
        ma = [_bits(ca.indices[ca.indptr[v]:ca.indptr[v + 1]]) for v in range(nc)]
        mb = [_bits(cb.indices[cb.indptr[v]:cb.indptr[v + 1]]) for v in range(nc)]
        order = sorted(
            range(nc),
            key=lambda v: (
                -(sum((ma[v] & ma[w]).bit_count() + (mb[v] & mb[w]).bit_count() for w in range(nc) if w != v) if nc <= 64 else 0),
                ma[v].bit_count() + mb[v].bit_count(),
                v,
            ),
        )
        ones_a = (1 << na) - 1
        ones_b = (1 << nb) - 1

        def evaluate(za: int, zb: int, zc: int) -> int:
            nonlocal nodes, total
            nodes += 1
            aa = _indices_from_bits(ones_a ^ za, na)
            bb = _indices_from_bits(ones_b ^ zb, nb)
            sg = base[aa, :][:, bb]
            match = _maxmatch(sg)
            val = len(aa) + len(bb) - int(np.count_nonzero(match >= 0)) + zc.bit_count()
            if val > s['best']:
                a1, b1 = _recover_mis(sg, match)
                w = [None, None, None]
                w[i] = ia[aa[a1]]
                w[j] = ib[bb[b1]]
                w[k] = ic[_indices_from_bits(zc, nc)]
                total += int(val) - s['best']
                s['best'] = int(val)
                s['w'] = w
            return int(val)

        comp_id = int(clabel[i][ia[0]]) if na > 0 else int(clabel[j][ib[0]])
        rootcap = len(pairlocal[i, j][i][comp_id]) + len(pairlocal[i, j][j][comp_id])
        all_a = all_b = 0
        for v in range(nc):
            all_a |= ma[v]
            all_b |= mb[v]
        evaluate(all_a, all_b, (1 << nc) - 1)
        if s['best'] >= s['upper']:
            continue

        stack = [(0, 0, 0, 0, rootcap, s['upper'])]
        while stack:
            if s['best'] >= s['upper']:
                stack.clear()
                break
            if goal is not None and total >= goal:
                status = 'goal_reached'
                break
            if nodes >= node_limit:
                status = 'node_limit'
                break
            if time.perf_counter() >= deadline:
                status = 'time_limit'
                break
            pos, za, zb, zc, known, ub = stack.pop()
            if ub <= s['best']:
                continue
            f = known if known is not None else evaluate(za, zb, zc)
            ub = min(ub, f + nc - pos)
            if ub <= s['best'] or pos == nc:
                continue
            v = order[pos]
            if min(ub, f + nc - pos - 1) > s['best']:
                stack.append((pos + 1, za, zb, zc, f, min(ub, f + nc - pos - 1)))
            stack.append((pos + 1, za | ma[v], zb | mb[v], zc | (1 << v), None, ub))
        s['upper'] = max([s['best']] + [x[-1] for x in stack])
        if status != 'optimal':
            break

    upper = sum(s['upper'] for s in states)
    if total == upper:
        status = 'optimal'
    ind = [sorted(int(t) for s in states for t in s['w'][k]) for k in range(3)]
    poses = np.vstack([p[idx, :] for p, idx in zip(q, ind) if len(idx)]) if total > 0 else np.empty((0, 3))
    return dict(
        poses=poses,
        count=int(total),
        upper_bound=int(upper),
        status=status,
        pair_bounds=pair_bounds,
        nodes=int(nodes),
        elapsed=time.perf_counter() - start,
    )


# ---------------------------------------------------------------------------
# 3. Soft Triple-Donor Registration with Dual-Contact SAT Snapping
# ---------------------------------------------------------------------------

def _d4_transform(q: np.ndarray, h: int) -> np.ndarray:
    out = q.copy()
    x = out[:, 0].copy()
    y = out[:, 1].copy()
    a = out[:, 2].copy()
    if h & 4:
        x = -x
        a = math.pi - a
    k = h & 3
    if k == 1:
        out[:, 0], out[:, 1] = -y, x
    elif k == 2:
        out[:, 0], out[:, 1] = -x, -y
    elif k == 3:
        out[:, 0], out[:, 1] = y, -x
    else:
        out[:, 0], out[:, 1] = x, y
    out[:, 2] = (a + k * math.pi * 0.5 + math.pi * 0.25) % (math.pi * 0.5) - math.pi * 0.25
    return out


def _clip_box(q: np.ndarray, T: float, margin: float = 0.008) -> np.ndarray:
    if len(q) == 0:
        return q.copy()
    h = half_ext(q[:, 2])[:, None]
    ok = np.all((q[:, :2] >= h - margin) & (q[:, :2] <= T - h + margin), axis=1)
    return q[ok].copy()


def _pose_fingerprint(q: np.ndarray) -> bytes:
    z = np.round(q, 5)
    idx = np.lexsort((z[:, 2], z[:, 1], z[:, 0]))
    z = z[idx]
    z[z == 0] = 0.0
    return hashlib.blake2s(z.tobytes(), digest_size=10).digest()


def _donor_variants(q: np.ndarray, T: float, limit: int, rng: np.random.Generator, margin: float = 0.008) -> List[np.ndarray]:
    if len(q) == 0:
        return []
    regs = []
    seen = set()
    crop = max_count_crop_origin(q, T + 2.0 * margin)
    anchors = ((0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.5, 0.5))
    for k in range(8):
        if crop is not None:
            q0 = q.copy()
            q0[:, :2] -= crop + 0.5 * T
            opt = _d4_transform(q0, k)
            opt[:, :2] += 0.5 * T
            opt = _clip_box(opt, T, margin=margin)
            if len(opt):
                fp = _pose_fingerprint(opt)
                if fp not in seen:
                    seen.add(fp)
                    regs.append((len(opt), k, opt))
        z = _d4_transform(q, k)
        h = half_ext(z[:, 2])[:, None]
        lo = (z[:, :2] - h).min(0)
        hi = (z[:, :2] + h).max(0)
        for ax, ay in anchors:
            v = z.copy()
            v[:, 0] += -lo[0] + ax * (T - (hi[0] - lo[0]))
            v[:, 1] += -lo[1] + ay * (T - (hi[1] - lo[1]))
            v = _clip_box(v, T, margin=margin)
            if len(v):
                fp = _pose_fingerprint(v)
                if fp not in seen:
                    seen.add(fp)
                    regs.append((len(v), k, v))
    if not regs:
        return []
    # Always preserve canonical k=0 opposite-corner anchors (BL, TR, TL, BR) first for cross-shell self-stitching!
    picked = []
    used = set()
    for i, (cnt, k_v, arr_v) in enumerate(regs):
        if k_v == 0 and len(picked) < min(4, limit):
            picked.append(arr_v)
            used.add(i)
    tie = rng.random(len(regs))
    order = sorted(range(len(regs)), key=lambda i: (-regs[i][0], tie[i]))
    seen_k = {0} if picked else set()
    for i in order:
        if len(picked) >= limit:
            break
        if i not in used and regs[i][1] not in seen_k:
            picked.append(regs[i][2])
            used.add(i)
            seen_k.add(regs[i][1])
    for i in order:
        if len(picked) >= limit:
            break
        if i not in used:
            picked.append(regs[i][2])
            used.add(i)
    return picked[:limit]


def _dual_contact_snaps(c: np.ndarray, sel: np.ndarray, E_ab: np.ndarray, ab: Tuple[np.ndarray, np.ndarray], tol: float, limit: int = 3) -> List[np.ndarray]:
    """Solve 2x2 non-parallel SAT contact snapping equations to slide patch C cleanly into A+B seam gaps."""
    if len(c) == 0 or len(sel) == 0 or len(E_ab) == 0:
        return []
    aa, bb = ab
    mids = 0.5 * (aa[E_ab[:, 0], :2] + bb[E_ab[:, 1], :2])
    cap = np.unique(np.linspace(0, len(mids) - 1, min(10, len(mids)), dtype=int))
    ids = np.unique(cKDTree(c[:, :2]).query(mids[cap])[1])
    grab = cKDTree(sel[:, :2])
    candidates = []
    # Allow slight soft-seam nesting (-0.35 * tol) so ALM easily relaxes the snapped seam!
    clearance = -0.35 * tol
    for ix in ids:
        s = c[int(ix)]
        hs = []
        for j in grab.query_ball_point(s[:2], 1.8):
            r = sel[int(j)]
            d = s[:2] - r[:2]
            angs = (s[2], s[2] + math.pi * 0.5, r[2], r[2] + math.pi * 0.5)
            ax = np.stack([np.cos(angs), np.sin(angs)], axis=1)
            proj = ax @ d
            g = np.abs(proj) - (0.5 + float(half_ext(np.array([s[2] - r[2]]))[0]))
            k = int(np.argmax(g))
            u = ax[k] * (1.0 if proj[k] >= 0.0 else -1.0)
            if abs(float(g[k])) < 0.55:
                hs.append((u, -float(g[k]) + clearance, int(j)))
        for zi, (u, du, i1) in enumerate(hs):
            for v, dv, j1 in hs[zi + 1:]:
                if i1 == j1:
                    continue
                M = np.array([u, v], dtype=np.float64)
                if abs(float(np.linalg.det(M))) < 0.30:
                    continue
                shift = np.linalg.solve(M, np.array([du, dv], dtype=np.float64))
                mag = float(np.linalg.norm(shift))
                if 1e-5 < mag < 0.45:
                    candidates.append((mag, shift))
    res = []
    seen = set()
    for _, sh in sorted(candidates, key=lambda x: x[0]):
        k = (round(float(sh[0]), 4), round(float(sh[1]), 4))
        if k not in seen:
            seen.add(k)
            res.append(sh)
            if len(res) >= limit:
                break
    return res


def _select_seam_patch(c: np.ndarray, sel: np.ndarray, E_ab: np.ndarray, ab: Tuple[np.ndarray, np.ndarray], patch_k: int, tol: float, rng: np.random.Generator) -> np.ndarray:
    """Select <= patch_k tiles from C across 1-2 separated high-net-gain seam sites."""
    if len(c) <= patch_k:
        return c.copy()
    g_cs = _cross_graph(c, sel, tol)
    masks = [0] * len(c)
    deg = np.zeros(len(c), dtype=int)
    for u in range(len(c)):
        cols = g_cs.indices[g_cs.indptr[u]:g_cs.indptr[u + 1]]
        deg[u] = len(cols)
        m = 0
        for v in cols:
            m |= 1 << int(v)
        masks[u] = m

    if len(E_ab):
        aa, bb = ab
        mp = 0.5 * (aa[E_ab[:, 0], :2] + bb[E_ab[:, 1], :2])
        _, near = cKDTree(mp).query(c[:, :2], k=1)
        dd = np.linalg.norm(mp[near] - c[:, :2], axis=1)
    else:
        dd = np.zeros(len(c), dtype=np.float64)

    tr = cKDTree(c[:, :2])
    kn = min((patch_k + 1) // 2, len(c))
    _, nb = tr.query(c[:, :2], k=kn)
    if kn == 1:
        nb = nb[:, None]

    def local_net(ix) -> int:
        m = 0
        for j in ix:
            m |= masks[int(j)]
        return len(ix) - m.bit_count()

    scores = np.array([local_net(nn) for nn in nb], dtype=int)
    pool = np.lexsort((rng.random(len(c)), dd, deg, -scores))[:min(28, len(c))]
    best_rank = None
    best_ids = None
    for ii, i in enumerate(pool):
        ids = [int(x) for x in nb[i]]
        rk = (local_net(ids), 1, -float(dd[i]))
        if best_rank is None or rk > best_rank:
            best_rank, best_ids = rk, ids
        for j in pool[ii + 1:]:
            if float(np.linalg.norm(c[i, :2] - c[j, :2])) < 2.2:
                continue
            ids2 = list(dict.fromkeys(ids + [int(x) for x in nb[j]]))[:patch_k]
            rk2 = (local_net(ids2), 2, -float(dd[i] + dd[j]))
            if rk2 > best_rank:
                best_rank, best_ids = rk2, ids2
    return c[best_ids].copy()


def generate_soft_triple_seeds(
    n_target: int,
    L_inc: float,
    donors: List[np.ndarray],
    *,
    seconds: float = 1.6,
    max_seeds: int = 6,
    patch_size: int = 12,
    seed: int = 2026,
) -> List[np.ndarray]:
    """Generate exact-n, STRICTLY SHRUNKEN (Lq < L_inc - 0.0002), localized-seam soft triple-König seeds!

    Supports both distinct-donor triples (A, B, C) AND cross-shell self-shifted dual-axis triples
    (D_small@BL, D_small@TR, C_third) to bridge 2-donor seam deficits (e.g. 802/804 -> 804/804)!
    """
    if len(donors) < 2:
        return []
    t0 = time.perf_counter()
    deadline = t0 + seconds
    rng = np.random.default_rng(seed ^ (n_target * 1315423911 & 0xFFFFFFFF))

    # Tight shrunken target boxes (margin=0.0010 prevents trivial incumbent pass-through!)
    T_list = [L_inc - 0.0012, L_inc - 0.0030]
    tol_list = [0.016, 0.023]

    raw_hits: List[Tuple[float, np.ndarray]] = []
    seen_fp = set()

    # Keep surplus n+1 / n+2 donor self-triples (i=0, 1) GUARANTEED at front (never dropped by shuffle!)
    triples_lead = []
    triples_pri = []
    triples_sec = []
    nd = len(donors)
    for i in range(nd):
        if len(donors[i]) != n_target:
            for k in range(nd):
                if k != i:
                    if i <= 1 and k <= 2:
                        triples_lead.append((i, i, k))
                    else:
                        triples_pri.append((i, i, k))
    for i in range(min(nd, 4)):
        for j in range(i + 1, min(nd, 5)):
            for k in range(nd):
                if k != i and k != j:
                    triples_sec.append((i, j, k))
    rng.shuffle(triples_pri)
    rng.shuffle(triples_sec)
    triples = triples_lead[:4] + triples_pri[:5] + triples_sec[:5]

    for T in T_list:
        if time.perf_counter() >= deadline or len(raw_hits) >= max_seeds * 2:
            break
        # Precompute & cache variants ONCE per donor at this T (saves 10x redundant crop sweeps!)
        var_ab: Dict[int, List[np.ndarray]] = {}
        var_c: Dict[int, List[np.ndarray]] = {}
        for di in range(nd):
            if time.perf_counter() >= deadline:
                break
            var_ab[di] = _donor_variants(donors[di], T, limit=4, rng=rng, margin=0.0010)
            var_c[di] = var_ab[di][:2]
        for tol in tol_list:
            if time.perf_counter() >= deadline or len(raw_hits) >= max_seeds * 2:
                break
            for ia_d, ib_d, ic_d in triples:
                if time.perf_counter() >= deadline:
                    break
                same_ab = (ia_d == ib_d)
                va = var_ab.get(ia_d, [])
                vb = var_ab.get(ib_d, [])
                vc = var_c.get(ic_d, [])
                if not va or not vb or not vc:
                    continue

                # Rank (A, B) pairs by soft König capacity (skip identical A==B copies when same_ab)
                pair_list = []
                for ia_idx, A in enumerate(va):
                    for ib_idx, B in enumerate(vb):
                        if same_ab and ib_idx <= ia_idx:
                            continue
                        g_ab = _cross_graph(A, B, tol)
                        m_ab = _maxmatch(g_ab)
                        cap = len(A) + len(B) - int(np.count_nonzero(m_ab >= 0))
                        if cap >= n_target - patch_size:
                            pair_list.append((cap, A, B, g_ab, m_ab))
                pair_list.sort(key=lambda x: -x[0])

                for cap, A, B, g_ab, m_ab in pair_list[:2]:
                    if time.perf_counter() >= deadline:
                        break
                    a1, b1 = _recover_mis(g_ab, m_ab)
                    sol_ab = np.vstack((A[a1], B[b1])) if (len(a1) or len(b1)) else np.empty((0, 3))
                    coo = g_ab.tocoo()
                    E_ab = np.column_stack((coo.row, coo.col)) if coo.nnz else np.empty((0, 2), dtype=int)

                    best_c = None
                    for ic_idx, C0 in enumerate(vc[:2]):
                        shifts = [np.zeros(2, dtype=np.float64)]
                        if ic_idx == 0:
                            shifts.extend(_dual_contact_snaps(C0, sol_ab, E_ab, (A, B), tol, limit=1))
                        for sh in shifts:
                            C_tr = C0.copy()
                            C_tr[:, :2] += sh
                            C_cl = _clip_box(C_tr, T, margin=0.0012)
                            if len(C_cl) == 0:
                                continue
                            patch_c = _select_seam_patch(C_cl, sol_ab, E_ab, (A, B), patch_size, tol, rng)
                            g_cs = _cross_graph(patch_c, sol_ab, tol)
                            net = len(patch_c) - len(set(g_cs.tocoo().col.tolist()))
                            if best_c is None or net > best_c[0]:
                                best_c = (net, patch_c)
                    if best_c is None:
                        continue
                    C_patch = best_c[1]
                    # Evaluate exact 3-color joint König (and also keep overfull AB if >= n_target!)
                    rem_t = max(0.04, min(0.18, deadline - time.perf_counter()))
                    res = soft_triple_konig_solve(
                        A, B, C_patch, T,
                        tol=tol, time_limit=rem_t, node_limit=384, goal=n_target + 3,
                    )
                    cand_poses_list = []
                    if res['count'] >= n_target:
                        cand_poses_list.append(res['poses'])
                    if cap >= n_target and (res['count'] < n_target or res['count'] == cap):
                        cand_poses_list.append(sol_ab)
                    # A 1D seam across an m x m box touches O(sqrt(n)) squares (not O(n))!
                    max_seam_nbad = max(48, int(6.5 * math.sqrt(float(n_target))))
                    for q_raw in cand_poses_list:
                        q_out = q_raw if len(q_raw) == n_target else compact_k_subset(q_raw, n_target)
                        # Normalize to [0, W] x [0, H] and enforce STRICT shrinking (Lq <= L_inc - 0.0002)!
                        h = half_ext(q_out[:, 2])[:, None]
                        lo = (q_out[:, :2] - h).min(0)
                        q_out = q_out.copy()
                        q_out[:, :2] -= lo
                        hi = (q_out[:, :2] + h).max(0)
                        Lq = float(max(hi[0], hi[1]))
                        if Lq > L_inc - 0.00020:
                            continue
                        st, ov = sat_stress(q_out, Lq)
                        nbad = int((st > 1e-4).sum())
                        if ov > 0.028 or nbad > max_seam_nbad:
                            continue
                        fp = _pose_fingerprint(q_out)
                        if fp in seen_fp:
                            continue
                        seen_fp.add(fp)
                        score = (Lq - L_inc) + 0.08 * ov + 0.00005 * nbad
                        raw_hits.append((score, q_out))

    raw_hits.sort(key=lambda x: x[0])
    return [q for _, q in raw_hits[:max_seeds]]


# ---------------------------------------------------------------------------
# 4. Exact Zero-Warp Rectangular Defect Motif Lifter (u+f) x (v+f) -> k+f
# ---------------------------------------------------------------------------

def rect_defect_lift_candidates(
    q_motif: np.ndarray,
    Ls_book: Dict[int, float],
    *,
    min_gain: float = 1e-6,
    max_hits: int = 8,
) -> List[Tuple[int, np.ndarray, float, str]]:
    """Tile integer orthogonal borders around any feasible (u+f) x (v+f) motif for all k<=31 beating Ls_book."""
    q = _as_poses(q_motif)
    if len(q) < 4:
        return []
    r = half_ext(q[:, 2])
    lo = (q[:, :2] - r[:, None]).min(0)
    hi = (q[:, :2] + r[:, None]).max(0)
    spans = hi - lo
    u, v = int(math.floor(float(spans[0]) + 1e-11)), int(math.floor(float(spans[1]) + 1e-11))
    if u < 2 or v < 2:
        return []
    f = max(0.0, float(spans[0]) - u, float(spans[1]) - v) + 1e-10
    if not (0.0 <= f < 1.0):
        return []
    _, ov0 = sat_check(q)
    if ov0 > 1e-9:
        return []
    z = q.copy()
    z[:, :2] -= lo
    d_def = len(z) - u * v
    hits = []
    for k in range(max(u, v) + 1, 32):
        n_new = k * k + d_def
        if not (50 <= n_new <= 1000) or n_new not in Ls_book:
            continue
        L_est = float(k) + f
        if L_est >= float(Ls_book[n_new]) - min_gain:
            continue
        right = np.array(
            [(u + f + i + 0.5, j + 0.5, 0.0) for i in range(k - u) for j in range(k)],
            dtype=np.float64,
        ).reshape(-1, 3)
        upper = np.array(
            [(j + 0.5, v + f + i + 0.5, 0.0) for i in range(k - v) for j in range(u)],
            dtype=np.float64,
        ).reshape(-1, 3)
        lifted = np.vstack((z, right, upper))
        L_chk, ov_chk = sat_check(lifted)
        if len(lifted) == n_new and ov_chk <= 1e-9 and L_chk < float(Ls_book[n_new]) - min_gain:
            dg = (float(Ls_book[n_new]) - L_chk) / math.sqrt(n_new)
            hits.append((dg, n_new, lifted, L_chk, f'rlift_{len(z)}_to_{n_new}'))
    hits.sort(key=lambda x: -x[0])
    return [(n_new, arr, L_chk, tg) for _, n_new, arr, L_chk, tg in hits[:max_hits]]
