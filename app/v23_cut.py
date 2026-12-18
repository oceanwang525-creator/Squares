"""v23 CPU feeder: spatially biased contact-graph cuts between two unit-square packings.

Poses are (center x, center y, radians). Inputs may have arbitrary origin.
Outputs are exact-count seeds in a smaller [0, L]^2 box, never certificates.
Only centers are displaced. The GPU/CPU restoration and official judges still
have to resolve and verify all contacts.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from scipy.spatial import cKDTree


def _radius(q):
    a = q[:, 2]
    return 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))


def _penetration(a, b, i, j):
    """Signed overlap on the least-overlapping of all four face normals."""
    x, y = (a[i, :2] - b[j, :2]).T
    u, v = a[i, 2], b[j, 2]
    c, s, d, t = np.cos(u), np.sin(u), np.cos(v), np.sin(v)
    sep = np.maximum.reduce((np.abs(x*c+y*s), np.abs(y*c-x*s),
                             np.abs(x*d+y*t), np.abs(y*d-x*t)))
    return 0.5 * (1 + np.abs(c*d+s*t) + np.abs(s*d-c*t)) - sep


def _fit(q, side, sym, anchor):
    """Reflect/swap axes, align walls, contract close donors, crop distant ones."""
    q = q.copy()
    if sym & 1:
        q[:, [0, 1]] = q[:, [1, 0]]
        q[:, 2] *= -1
    for axis in range(2):
        if sym & (2 << axis):
            q[:, axis] *= -1
            q[:, 2] *= -1
    q[:, 2] = (q[:, 2] + math.pi / 4) % (math.pi / 2) - math.pi / 4
    r = _radius(q)[:, None]
    xy = q[:, :2]
    xy -= np.min(xy - r, axis=0)
    span = np.max(xy + r, axis=0)
    if np.max(span - side) <= min(0.12, 0.013 * (side - 1.5)):
        # Match each face that was against a wall, accounting for tile angle.
        xy -= (xy - r) * (np.maximum(span - side, 0) / np.maximum(span - 2*r, 1e-8))
        xy += anchor * np.maximum(side - span, 0)
    else:
        xy += anchor * (side - span)
        q = q[np.all((xy >= r - 1e-10) & (xy <= side - r + 1e-10), axis=1)]
    return q


def _cut(pa, pb, i, j, overlap, tol):
    """Maximum-count two-color selection, then maximize bias minus soft conflicts.

    Retain A vertices on the source side and B on the sink side. Each selected
    A-B pair pays its directed edge cost. A hard conflict costs more than
    removing either endpoint. Gaining one vertex outweighs all secondary costs.
    """
    na, nb = len(pa), len(pb)
    source, sink = na + nb, na + nb + 1
    soft = np.rint(24 * np.maximum(0, np.minimum(overlap / tol, 1)) ** 2).astype(np.int64)
    hard = overlap > tol
    base = int(np.abs(pa).sum() + np.abs(pb).sum() + soft[~hard].sum()) + 1
    soft[hard] = base + 1 + int(max(pa.max(initial=0), pb.max(initial=0)))
    rows = np.concatenate((np.full(na, source), na + np.arange(nb), i))
    cols = np.concatenate((np.arange(na), np.full(nb, sink), na + j))
    cap = np.concatenate((base + pa, base + pb, soft))
    if cap.max() > 2**31 - 1:
        raise OverflowError("contact graph too large for SciPy maximum_flow")
    graph = csr_matrix((cap, (rows, cols)), shape=(sink + 1, sink + 1))
    graph.eliminate_zeros()
    residual = graph - maximum_flow(graph, source, sink).flow
    residual.eliminate_zeros()
    reach = np.zeros(sink + 1, dtype=bool)
    reach[breadth_first_order(residual, source, directed=True, return_predecessors=False)] = True
    return reach[:na], ~reach[na:source]


def _stress(q):
    pairs = cKDTree(q[:, :2]).query_pairs(1.415, output_type="ndarray")
    i, j = pairs.T
    ov = np.maximum(0, _penetration(q, q, i, j))
    return (float(ov.max(initial=0)),
            np.bincount(i, weights=ov**2, minlength=len(q)) +
            np.bincount(j, weights=ov**2, minlength=len(q)))


def _hybrid(a, b, edges, side, rng, tol):
    i, j = edges.row, edges.col
    ov = _penetration(a, b, i, j)
    # A smooth random chord moves the seam between successive maximum cuts.
    phi = rng.uniform(0, 2 * math.pi)
    u = np.array([math.cos(phi), math.sin(phi)])
    shift = rng.uniform(-0.19, 0.19)

    def bias(q):
        return np.rint(np.clip(((q[:, :2] / side - 0.5) @ u + shift) * 96, -32, 32)).astype(np.int64)

    ia, ib = _cut(bias(a), -bias(b), i, j, ov, tol)
    if min(ia.sum(), ib.sum()) < 2:
        return None
    # Reject cuts that only exchange copies at nearly identical poses.
    delta = np.abs((a[i, 2] - b[j, 2] + math.pi/4) % (math.pi/2) - math.pi/4)
    same = (edges.data < 0.028) & (delta < 0.025)
    new_a, new_b = ia.copy(), ib.copy()
    new_a[i[same]] = False
    new_b[j[same]] = False
    novelty = min(int(new_a.sum()), int(new_b.sum()))
    if novelty < 2:
        return None
    q = np.vstack((a[ia], b[ib]))
    if not len(a) <= len(q) <= len(a) + 4:
        return None
    peak, st = _stress(q)
    while len(q) > len(a):
        q = np.delete(q, int(st.argmax()), axis=0)
        peak, st = _stress(q)
    if peak > 0.027 or not np.isfinite(q).all():
        return None
    # Prefer coherent low-strain seams with meaningful geometry from both parents.
    rank = peak + math.sqrt(float(st.sum()) / len(q)) - 0.002 * min(1, novelty / 12)
    return rank, q


def generate_cut_seeds(n_target, L_inc, donors, *, seconds=0.35, max_seeds=4, seed=2026):
    """Incumbent first, then optional neighbors/elites. Wall time is a soft budget."""
    if not donors or max_seeds <= 0 or seconds <= 0 or n_target < 6:
        return []
    if not math.isfinite(L_inc) or L_inc < math.sqrt(n_target) + 1e-8:
        return []
    deadline = time.monotonic() + seconds
    rng = np.random.default_rng(int(seed) ^ int(n_target))
    candidates = []
    seen = set()
    pool = []
    for donor in donors:
        q = np.asarray(donor, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 3 or not 1 <= len(q) <= 1000 or not np.isfinite(q).all():
            raise ValueError("expected finite (m, 3) poses with 1 <= m <= 1000")
        pool.append(q)
    if len(pool[0]) != n_target:
        raise ValueError("the first donor must be the n_target incumbent")
    side = L_inc - float(rng.choice([0.0006, 0.0012, 0.0024]))
    a = _fit(pool[0], side, 0, 0.5)
    if len(a) != n_target:
        return []
    tree = cKDTree(a[:, :2])
    for sym in rng.permutation(8):
        for k in rng.permutation(len(pool)):
            if time.monotonic() >= deadline or len(candidates) >= 3 * max_seeds:
                break
            if k == 0 and sym == 0:
                continue
            anchor = rng.integers(0, 2, size=2)
            b = _fit(pool[k], side, sym, anchor)
            if len(b) < 2:
                continue
            edges = tree.sparse_distance_matrix(cKDTree(b[:, :2]), 1.415, output_type="coo_matrix")
            item = _hybrid(a, b, edges, side, rng, float(rng.choice([0.007, 0.015, 0.026])))
            if item is None:
                continue
            rank, q = item
            poses = np.rint(q * 10000).astype(np.int32)
            fp = poses[np.lexsort(poses.T)].tobytes()
            if fp in seen:
                continue
            seen.add(fp)
            candidates.append((rank, q))
    candidates.sort(key=lambda item: item[0])
    return [q for _, q in candidates[:max_seeds]]
