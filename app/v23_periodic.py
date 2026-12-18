"""Periodic donor stitching for Squares v23.

An integer change of side aligns the orthogonal bulk of two adjacent shells.
Translate copies, assemble their corner patches, then solve the last join as
a bottleneck bipartite matching problem.  This lets each seam take the
smallest SAT tolerance that still gives the requested count.  A second pass
can trade patches between *different* shells when either one fell short.
Inputs use unit squares with (x, y, radians) in any frame. The returned
centered arrays are seeds for relaxation, never certificates.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_bipartite_matching
from scipy.spatial import cKDTree


def periodic_donor_ids(n, Ls, limit=16):
    """Near-integer changes in side, ordered by predicted count and residual."""
    if n not in Ls or limit <= 0:
        return []
    L = float(Ls[n])
    options = []
    for m, raw in Ls.items():
        if m == n or m < 4:
            continue
        side = float(raw)
        d = round(L - side)
        delta = side + d - L
        if abs(d) > 7 or not -0.030 <= delta <= 0.042:
            continue
        if not d:
            if m in (n + 1, n - 1, n + 2):
                options.append((0.009 + 0.004 * abs(m - n), m))
            continue
        # Approximate count by conserving the area deficit per side.
        err = m + d * (side + m / side + d) - n
        if abs(err) > 5.25:
            continue
        cost = abs(delta - 0.002) + 0.003 * abs(d) + 0.002 * abs(err)
        options.append((cost, m))
    return [m for _, m in sorted(options)[:limit]]


def _radius(q):
    a = q[:, 2]
    return 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))


def _center(q):
    q = q.copy()
    h = _radius(q)[:, None]
    lo = (q[:, :2] - h).min(0)
    hi = (q[:, :2] + h).max(0)
    q[:, :2] -= 0.5 * (lo + hi)
    return q, float(max(hi - lo))


def _canonical(raw):
    """Reflect the most orthogonal corner to the top right."""
    q, L = _center(raw)
    q[:, 2] = (q[:, 2] + math.pi / 4) % (math.pi / 2) - math.pi / 4
    w = np.where(np.abs(q[:, 2]) < 0.04, 1, -4)
    _, fx, fy = max(
        (int(w[(q[:, 0] * x > -0.05 * L) & (q[:, 1] * y > -0.05 * L)].sum()), x, y)
        for x in (1, -1) for y in (1, -1)
    )
    q *= [fx, fy, fx * fy]
    q[:, :2] += L / 2
    return q, L


def _sat(a, b, i, j):
    dx, dy = (a[i, :2] - b[j, :2]).T
    t, r = a[i, 2], b[j, 2]
    c, s, u, v = np.cos(t), np.sin(t), np.cos(r), np.sin(r)
    ext = 0.5 * (1.0 + np.abs(c * u + s * v) + np.abs(c * v - s * u))
    sep = np.maximum.reduce((np.abs(dx*c + dy*s), np.abs(dy*c - dx*s),
                             np.abs(dx*u + dy*v), np.abs(dy*u - dx*v)))
    return ext - sep


def _independent(a, b, cap, target=None, *, require_both=False):
    """Maximum compatible union at cap. For a final join, minimize cap first.

    At tolerance t the attainable count is |A| + |B| - |maximum matching|
    on the cross-conflict graph. This is monotone in t. Search only observed
    violations. Provisional inputs may already have small internal conflicts.
    """
    na, nb = len(a), len(b)
    if not na or not nb:
        return a[:0] if require_both else (a if na else b)
    edges = cKDTree(a[:, :2]).sparse_distance_matrix(
        cKDTree(b[:, :2]), 1.415, output_type='coo_matrix')
    i, j = edges.row, edges.col
    ov = _sat(a, b, i, j)

    def solve(t):
        mask = ov > t
        rows, cols = i[mask], j[mask]
        g = csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(na, nb))
        matched = maximum_bipartite_matching(g, perm_type='column')
        return na + nb - int(np.count_nonzero(matched >= 0)), matched, rows, cols

    result = solve(cap)
    if target is not None and result[0] >= target:
        levels = np.unique(np.r_[0., ov[(ov > 0) & (ov <= cap)]])
        lo, hi = -1, len(levels) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            attempt = solve(levels[mid])
            if attempt[0] >= target:
                hi = mid
                result = attempt
            else:
                lo = mid

    _, match, rows, cols = result
    # Alternating paths: unmatched left vertices are roots. The reachable
    # left vertices and unreachable right vertices form a maximum stable set.
    roots = np.flatnonzero(match < 0)
    if not len(roots):
        return b[:0] if require_both else b
    paired = np.flatnonzero(match >= 0)
    source = na + nb
    u = np.r_[rows, na + match[paired], np.full(len(roots), source)]
    v = np.r_[na + cols, paired, roots]
    adj = csr_matrix((np.ones(len(u), np.int8), (u, v)), shape=(source + 1, source + 1))
    reachable = np.zeros(source + 1, bool)
    reachable[breadth_first_order(adj, source, directed=True, return_predecessors=False)] = True
    keep_b = ~reachable[na:source]
    if require_both and not keep_b.any():
        return b[:0]
    return np.vstack((a[reachable[:na]], b[keep_b]))


def _stitch(q, side, d, n, tol, variant, rng, deadline=math.inf):
    """Join faces across a variable cut, then restore the fourth corner."""
    L = side + d
    h = _radius(q)[:, None]
    def piece(x, y, clip=False):
        a = q + [x, y, 0.]
        inside = ((a[:, :2] >= h - .012) & (a[:, :2] <= L - h + .012)).all(axis=1)
        if clip:
            # In contraction, use a generous overlap at the movable seam.
            inside &= (a[:, 0] - cx) * (1 if x else -1) >= -0.55
            inside &= (a[:, 1] - cy) * (1 if y else -1) >= -0.55
        return a[inside]

    cx, cy = L * (rng.uniform(.32, .68, 2) if variant else np.array([.5, .5]))
    clipped = d < 0 and variant != 1
    pieces = [piece(0, d, clipped), piece(d, 0, clipped)]
    if d >= 2:
        for i in range(1, int(round(d))):
            pieces.append(piece(i, i))
    pieces.extend((piece(d, d, clipped), piece(0, 0, clipped)))
    if variant:
        rng.shuffle(pieces)
    out = pieces[0]
    for i, b in enumerate(pieces[1:], 1):
        if time.monotonic() >= deadline:
            return q[:0]
        out = _independent(out, b, tol, n if i == len(pieces) - 1 else None)
    return out


def _finish(q, n, L, rng):
    """Trim surplus at the most stressed contacts. Rank by actual SAT and box."""
    if not n <= len(q) <= n + 4:
        return None
    while True:
        a, side = _center(q)
        i, j = cKDTree(a[:, :2]).query_pairs(1.415, output_type='ndarray').T
        ov = np.maximum(_sat(a, a, i, j), 0.0)
        if len(q) == n:
            peak = float(ov.max(initial=0.))
            if peak > .032 or side > L + .045:
                return None
            return side - L + .32 * peak + .06 * np.linalg.norm(ov), a
        stress = np.bincount(np.r_[i, j], weights=np.tile(ov**2, 2), minlength=len(q))
        # Prefer removing a loaded wall tile when no contact penetrates.
        wall = np.maximum(0., np.abs(a[:, :2]).max(1) + _radius(a) - L / 2)
        drop = np.argmax(stress + wall**2 + 1e-11 * rng.random(len(q)))
        q = np.delete(q, drop, axis=0)


def _index(q):
    return cKDTree(q[:, :2]), q[:, 2], np.sort(np.linalg.norm(q[:, :2], axis=1))


def _same(q, index, threshold=.045, *, angle_threshold=.045):
    tree, angles, radii = index
    xy = q[:, :2]
    if np.max(np.abs(np.sort(np.linalg.norm(xy, axis=1)) - radii)) > threshold:
        return False
    step = max(1, len(q) // 40)
    for p, sign in ((xy, 1), (xy[:, ::-1], -1)):
        for flip in ([1., 1.], [-1., 1.], [1., -1.], [-1., -1.]):
            if tree.query(p[::step] * flip)[0].max() > threshold:
                continue
            d, idx = tree.query(p * flip)
            if d.max() <= threshold:
                delta = sign * flip[0] * flip[1] * q[:, 2] - angles[idx]
                if np.abs((delta + math.pi / 4) % (math.pi / 2) - math.pi / 4).max() <= angle_threshold:
                    return True
    return False


def generate_periodic(n_target, L_inc, donors, *, seconds=0.5, max_seeds=4, seed=2026,
                      previous=(), explore=False):
    """Build direct and recombined periodic seeds. Donor 0 is the incumbent.

    The time limit is soft at the granularity of a single merge. The
    incumbent is used only for D4 novelty checks. Nothing is written to disk.
    """
    n, L = int(n_target), float(L_inc)
    if n <= 0 or not math.isfinite(L) or L <= 0 or seconds <= 0 or max_seeds <= 0:
        return []
    deadline = time.monotonic() + seconds
    rng = np.random.default_rng(seed)
    sources, near, seen, bank, scored = [], [], [], [], []
    for idx, raw in enumerate(donors):
        q = np.asarray(raw, dtype=float)
        if q.ndim != 2 or q.shape[1] != 3 or len(q) < 1 or not np.isfinite(q).all():
            continue
        if idx == 0:
            if len(q) == n:
                seen.append(_index(_center(q)[0]))
            continue
        q, side = _canonical(q)
        d = round(L - side)
        if abs(d) > 7 or abs(side + d - L) > .045:
            continue
        if d:
            sources.append((q, side, d))
        elif 1 <= abs(len(q) - n) <= 2:
            near.append(q)

    def consider(q):
        result = _finish(q, n, L, rng)
        if result is not None:
            scored.append(result)

    # Revisits spend their budget on a new seam order and noninteger shifts.
    # Keep one deterministic pass to exploit the new donor list.
    for variant in ((2, 1, 0) if explore else (0, 1, 2)):
        if variant:
            rng.shuffle(sources)
        for q, side, d in sources:
            if time.monotonic() >= deadline:
                break
            tol = (.022 if d > 0 else .024) if not variant else rng.uniform(.013, .031)
            shift = d if variant != 2 else d + np.clip(L - side - d, -.014, .014)
            out = _stitch(q, side, shift, n, tol, variant, rng, deadline)
            if n - 4 <= len(out) <= n + 4:
                consider(out)
                bank.append((len(q), _center(out)[0]))
        if time.monotonic() >= deadline:
            break
        # Pair different shells in a common center frame. Including surplus
        # neighbours allows replacing a missing patch of the periodic parent.
        partners = bank + [(len(q), _center(q)[0]) for q in near]
        if len(partners) > 1:
            for m, a in bank[:10]:
                if time.monotonic() >= deadline:
                    break
                k, b = partners[int(rng.integers(len(partners)))]
                if k == m:
                    continue
                b = b.copy()
                if rng.random() < .5:
                    b[:, [0, 1]] = b[:, [1, 0]]
                    b[:, 2] *= -1
                consider(_independent(b, a, .025, n, require_both=True))
    result = []
    previous_idx = [_index(q) for q in previous]
    ranked = sorted(scored, key=lambda item: item[0])
    # Reserve one third of a revisit for lower-ranked, geometrically distinct
    # candidates. Preserve the best few and retain fallback seeds if exhausted.
    if explore:
        head = max(1, 2 * max_seeds // 3)
        tail = ranked[head:]
        rng.shuffle(tail)
        ranked = ranked[:head] + tail
    fallback = []
    for _, q in ranked:
        if any(_same(q, tree) for tree in seen):
            continue
        seen.append(_index(q))
        if any(_same(q, tree) for tree in previous_idx):
            fallback.append(q)
            continue
        result.append(q)
        if len(result) >= max_seeds:
            break
    if not result and fallback:
        result = fallback[:2]
    return result
