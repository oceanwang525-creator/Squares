"""Recover patches from periodic donors that miss the target by a few tiles.

A donor that is too short by one tile can still replace large regions of
the incumbent.  Cut against the full incumbent with a patch-specific bias,
then relax the new seam contacts with simultaneous SAT projections.  These
are heuristic seeds only.  All units are square side lengths and radians.
"""
import math
import time
import numpy as np
from scipy.spatial import cKDTree

from v23_cut import _cut, _stress
from v23_periodic import _canonical, _center, _index, _radius, _same, _sat, _stitch


def _fit(q, side):
    """Center and spread box excess over all rows, preserving unit sizes."""
    a, _ = _center(q)
    h = _radius(a)[:, None]
    span = (a[:, :2] + h).max(0) - (a[:, :2] - h).min(0)
    a[:, :2] *= np.minimum(1., (side - 2*h) / np.maximum(1.e-9, span - 2*h))
    return a


def _relax(q, side, rounds=14):
    """Parallel separation on the least-penetrated face with wall projection."""
    a = q.copy()
    xy = a[:, :2]
    box = side/2 - _radius(a)[:, None]
    np.clip(xy, -box, box, out=xy)
    i, j = cKDTree(xy).query_pairs(1.56, output_type='ndarray').T
    c = np.cos(a[:, 2])
    s = np.sin(a[:, 2])
    h = .5*(1. + np.abs(c[i]*c[j] + s[i]*s[j]) + np.abs(c[i]*s[j] - s[i]*c[j]))
    u = np.array([c[i], -s[i], c[j], -s[j]])
    v = np.array([s[i], c[i], s[j], c[j]])
    for _ in range(rounds):
        dx, dy = (xy[i] - xy[j]).T
        d = u*dx + v*dy
        k = np.abs(d).argmax(0)
        ix = (k, np.arange(len(i)))
        overlap = h - np.abs(d[ix])
        active = overlap > 1.e-8
        if not active.any():
            break
        push = np.sign(d[ix][active]) * overlap[active] * .41
        ii, jj = i[active], j[active]
        for ax, basis in enumerate((u, v)):
            w = basis[ix][active]*push
            xy[:, ax] += (np.bincount(ii, weights=w, minlength=len(a))
                          - np.bincount(jj, weights=w, minlength=len(a)))
        np.clip(xy, -box, box, out=xy)
    return a


def _exchange(a, b, tree, L, tol, rng):
    """Anchor the donor bias at a genuinely different location or corner."""
    dist = tree.query(b[:, :2])[0]
    changed = np.flatnonzero(dist > .10)
    if len(changed) < 4:
        return None
    anchor = b[rng.choice(changed), :2]
    scale = rng.uniform(.24, .72)*L
    def weights(q):
        z = np.linalg.norm(q[:, :2] - anchor, axis=1)
        return np.clip(np.rint((scale-z)*9.), -48, 48).astype(np.int64)
    edges = tree.sparse_distance_matrix(cKDTree(b[:, :2]), 1.415, output_type='coo_matrix')
    i, j = edges.row, edges.col
    ov = _sat(a, b, i, j)
    ia, ib = _cut(-weights(a), weights(b), i, j, ov, tol)
    novel = int(ib[changed].sum())
    if novel < 4 or ia.sum() < 4:
        return None
    q = np.vstack((a[ia], b[ib]))
    if len(q) < len(a) or len(q) > len(a)+3:
        return None
    while len(q) > len(a):
        _, st = _stress(q)
        q = np.delete(q, int(st.argmax()), axis=0)
    return q, novel


def generate_seam(n, L, donors, *, seconds=.65, max_seeds=8, seed=2026):
    if not donors or seconds <= 0 or max_seeds <= 0 or n < 12 or not math.isfinite(L) or L <= math.sqrt(n):
        return []
    start = time.monotonic()
    deadline = start + seconds
    rng = np.random.default_rng(seed)
    side = L - rng.uniform(.0006,.0024)
    a = np.asarray(donors[0], dtype=float)
    if a.shape != (n,3) or not np.isfinite(a).all():
        return []
    a = _fit(a,side)
    tree = cKDTree(a[:, :2])
    seen = [_index(a)]
    candidates = []
    sources = []
    for raw in donors[1:]:
        q = np.asarray(raw, dtype=float)
        if q.ndim != 2 or q.shape[1] != 3 or not len(q) or not np.isfinite(q).all():
            continue
        q, old = _canonical(q)
        d = round(L-old)
        if abs(d) <= 7 and abs(L-old-d) < .045:
            sources.append((q,old,d))
    for variant in (0,1,2):
        if variant:
            rng.shuffle(sources)
        for q,old,d in sources:
            if time.monotonic() >= deadline:
                break
            out = _stitch(q,old,d,n,.022,variant,rng,deadline) if d else q
            if not n-5 <= len(out) <= n+1:
                continue
            b = _fit(out,side)
            for sym in rng.permutation(8)[:4]:
                if time.monotonic() >= deadline:
                    break
                z = b.copy()
                if sym & 1:
                    z[:,[0,1]] = z[:,[1,0]]
                    z[:,2] *= -1
                for axis in range(2):
                    if sym & (2 << axis):
                        z[:,axis] *= -1
                        z[:,2] *= -1
                h = _exchange(a,z,tree,side,rng.uniform(.028,.094),rng)
                if h is None:
                    continue
                candidate, novelty = h
                candidate = _relax(candidate,side)
                peak, stress = _stress(candidate)
                if peak > .024:
                    continue
                if any(_same(candidate,index,.075) for index in seen):
                    continue
                rank = (peak + .16*np.sqrt(stress.sum()) + .010/max(1.,math.sqrt(novelty)))
                candidates.append((rank,candidate))
                seen.append(_index(candidate))
            if len(candidates) >= 3*max_seeds:
                break
        if len(candidates) >= 3*max_seeds or time.monotonic() >= deadline:
            break
    return [q for _,q in sorted(candidates,key=lambda item:item[0])[:max_seeds]]
