"""Bounded, geometry-verified duplicate filter for diff_topo LP admissions.

No distance bin, radius hash, or pose number rejects a trial by itself.
All entries are ephemeral; the incumbent book and elite archive stay untouched.
"""
from collections import OrderedDict, deque
import math
import numpy as np
from scipy.spatial import cKDTree

POSITION_EPS = .0005
ANGLE_EPS = .0005

def _pose(q, n):
    x = np.asarray(q, dtype=np.float64)
    if x.shape != (n, 3) or n < 1 or n > 1000 or not np.isfinite(x).all():
        return None
    # Subtract center of mass: translation-invariant and D4-equivariant,
    # including valid poses with a displaced physical rattle pocket.
    x = x.copy()
    x[:, :2] -= x[:, :2].mean(0)
    x[:, 2] = (x[:, 2] + math.pi/4) % (math.pi/2) - math.pi/4
    if not np.isfinite(x).all():
        return None
    return x

def _matching(a, b):
    """Direct and reverse bijections under the very same D4 transform."""
    if a is None or b is None or a.shape != b.shape:
        return False
    tree = cKDTree(b[:, :2])
    ids = np.arange(len(a))
    for swap in (False, True):
        uv = a[:, 1::-1] if swap else a[:, :2]
        for sx in (1, -1):
            for sy in (1, -1):
                xy = uv * (sx, sy)
                dist, j = tree.query(xy, distance_upper_bound=POSITION_EPS)
                if not np.isfinite(dist).all() or np.unique(j).size != len(a):
                    continue
                # Square angles have period pi/2. Reflections invert chirality,
                # while 90-degree rotations add no orientation modulo that period.
                determinant = sx * sy * (-1 if swap else 1)
                da = (a[:, 2] * determinant - b[j, 2] + math.pi/4) % (math.pi/2) - math.pi/4
                if np.abs(da).max() >= ANGLE_EPS:
                    continue
                reverse, k = cKDTree(xy).query(b[:, :2], distance_upper_bound=POSITION_EPS)
                if np.isfinite(reverse).all() and np.array_equal(k[j], ids):
                    return True
    return False

def same_geometry(a, b):
    """Compare square poses up to translation, D4, and square permutation."""
    return _matching(_pose(a, len(a)), _pose(b, len(b)))

class D4Cooldown:
    """Negative cache, bounded both by group and globally; call under state_lock."""
    def __init__(self, ttl=1024, max_groups=32, per_group=6):
        self.ttl = int(ttl)
        self.max_groups = int(max_groups)
        self.per_group = int(per_group)
        if min(self.ttl, self.max_groups, self.per_group) < 1:
            raise ValueError('Invalid D4 cache limits')
        self.rows = OrderedDict()
        self.rejected = 0

    def admit(self, ep, n, q, delta, inf, ref=None):
        if not (math.isfinite(delta) and math.isfinite(inf)) or (ref is not None and not math.isfinite(ref)):
            return False
        x = _pose(q, n)
        if x is None:
            return False
        if delta > 0:  # strict positive dL always bypasses the novelty cooldown
            return True
        for last, old_ref, old_delta, old_inf, old in reversed(self.rows.get(n, ())):
            if ep - last >= self.ttl:
                break
            if ep < last or ref != old_ref or delta > old_delta or inf < old_inf:
                continue
            if _matching(x, old):
                self.rejected += 1
                return False
        return True

    def remember(self, ep, n, q, delta, inf, ref=None):
        if (delta > 0 or not math.isfinite(delta) or not math.isfinite(inf)
                or (ref is not None and not math.isfinite(ref))):
            return
        x = _pose(q, n)
        if x is None:
            return
        x.flags.writeable = False
        items = self.rows.setdefault(n, deque(maxlen=self.per_group))
        items.append((ep, ref, delta, inf, x))
        self.rows.move_to_end(n)
        if len(self.rows) > self.max_groups:
            self.rows.popitem(last=False)

