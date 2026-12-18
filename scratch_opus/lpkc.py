"""LPKC: Lattice-Pair König macro compiler (v22 Phase 2, route A). Pure CPU, never reads the incumbent.

Families (box [0, L]^2, angles in radians, poses (x, y, a) of unit squares):
  S2  orthogonal lattice anchored at the top-right corner
      + vertical sheared slab on the left wall (rows of p_v squares at the closure angle theta_v,
        p cos(th) + sin(th) = L - a_v, rows translated by (0, 1/cos th), row phase phi_v)
      + horizontal sheared slab on the bottom wall (transpose of a vertical slab: p_h, a_h, phi_h),
      corner region owned by one slab (the other slab's squares that conflict there are dropped).
      p_h = 0 gives the single-slab family S1.
  T   orthogonal lattice anchored at one box corner + rotated square lattice (angle th, origin offset)
      covering the box -- the island / inclusion family.
In both, the 'slab' side and the orthogonal side are internally conflict-free, so the conflict graph is
bipartite and the maximum independent set (= most squares) is exact by König's theorem.
Conflict = exact SAT penetration depth > tol (tol > 0 admits near-feasible skeletons for relaxation).
"""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

EPS = 1e-9


def closure_theta(p: int, W: float, th_min=math.radians(8.0), th_max=math.radians(42.0)):
    """Angle at which a row of p unit squares spans exactly W (larger root of p cos + sin = W)."""
    R = math.hypot(p, 1.0)
    if W > R or p <= 0:
        return None
    th = math.atan2(1.0, p) + math.acos(W / R)
    return th if th_min <= th <= th_max else None


def vslab(L: float, p: int, th: float, phi: float) -> np.ndarray:
    """Left-wall slab: rows of p squares at signed angle th; each row's leftmost square touches x=0."""
    c, s = math.cos(th), math.sin(th)
    h = 0.5 * (abs(c) + abs(s))
    pitch = 1.0 / c
    k = np.arange(p)
    xs = h + k * c
    out = []
    r_lo = int(math.floor((-p * abs(s) - 2.0 - phi) / pitch))
    r_hi = int(math.ceil((L + p * abs(s) + 2.0 - phi) / pitch))
    for r in range(r_lo, r_hi + 1):
        ys = phi + r * pitch + k * s
        ok = (ys >= h - EPS) & (ys <= L - h + EPS) & (xs <= L - h + EPS)
        if ok.any():
            out.append(np.column_stack([xs[ok], ys[ok], np.full(int(ok.sum()), th)]))
    return np.vstack(out) if out else np.zeros((0, 3))


def transpose(P: np.ndarray) -> np.ndarray:
    """Reflection across y = x: (x, y, a) -> (y, x, pi/2 - a) == (y, x, -a) mod pi/2."""
    return np.column_stack([P[:, 1], P[:, 0], -P[:, 2]]) if len(P) else P


def orth_lattice(L: float, corner: str = 'tr') -> np.ndarray:
    m = int(math.floor(L + EPS))
    idx = np.arange(m) + 0.5
    xs = (L - idx) if corner[1] == 'r' else idx
    ys = (L - idx) if corner[0] == 't' else idx
    X, Y = np.meshgrid(xs, ys)
    P = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    keep = (P[:, 0] >= 0.5 - EPS) & (P[:, 0] <= L - 0.5 + EPS) & (P[:, 1] >= 0.5 - EPS) & (P[:, 1] <= L - 0.5 + EPS)
    return P[keep]


def rot_lattice(L: float, th: float, ox: float, oy: float) -> np.ndarray:
    c, s = math.cos(th), math.sin(th)
    h = 0.5 * (abs(c) + abs(s))
    R = int(math.ceil(L * 1.5)) + 2
    i, j = np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1))
    i, j = i.ravel(), j.ravel()
    cx = L / 2 + ox + i * c - j * s
    cy = L / 2 + oy + i * s + j * c
    ok = (cx >= h - EPS) & (cx <= L - h + EPS) & (cy >= h - EPS) & (cy <= L - h + EPS)
    return np.column_stack([cx[ok], cy[ok], np.full(int(ok.sum()), th)])


def pair_depths(A: np.ndarray, B: np.ndarray):
    """All centre pairs within sqrt(2) with their exact SAT penetration depth (negative = gap)."""
    if len(A) == 0 or len(B) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    nb_lists = cKDTree(B[:, :2]).query_ball_point(A[:, :2], r=1.4143)
    cnt = np.fromiter((len(x) for x in nb_lists), dtype=np.int64, count=len(A))
    if cnt.sum() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    ia = np.repeat(np.arange(len(A)), cnt)
    ib = np.fromiter((j for x in nb_lists for j in x), dtype=np.int64, count=int(cnt.sum()))
    dx = A[ia, 0] - B[ib, 0]
    dy = A[ia, 1] - B[ib, 1]
    ci, si = np.cos(A[ia, 2]), np.sin(A[ia, 2])
    cj, sj = np.cos(B[ib, 2]), np.sin(B[ib, 2])
    rad = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(si * cj - ci * sj))
    sep = np.maximum(np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
                     np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)))
    return ia, ib, rad - sep


def conflict_edges(A: np.ndarray, B: np.ndarray, tol: float):
    """Pairs (ia, ib) whose exact SAT penetration depth exceeds tol."""
    ia, ib, ov = pair_depths(A, B)
    keep = ov > max(tol, 1e-9)
    return ia[keep], ib[keep], ov[keep]


def konig_mis(nA: int, nB: int, ia: np.ndarray, ib: np.ndarray):
    """Exact maximum independent set of a bipartite conflict graph (König construction)."""
    if len(ia) == 0:
        return np.ones(nA, bool), np.ones(nB, bool)
    G = csr_matrix((np.ones(len(ia), np.int8), (ia, ib)), shape=(nA, nB))
    G.sum_duplicates()
    match_A = maximum_bipartite_matching(G, perm_type='column')  # A row -> matched B col or -1
    match_B = np.full(nB, -1, np.int64)
    ok = match_A >= 0
    match_B[match_A[ok]] = np.nonzero(ok)[0]
    indptr, indices = G.indptr, G.indices
    zA = np.zeros(nA, bool)
    zB = np.zeros(nB, bool)
    stack = list(np.nonzero(match_A < 0)[0])
    for a in stack:
        zA[a] = True
    while stack:
        a = stack.pop()
        for b in indices[indptr[a]:indptr[a + 1]]:
            if not zB[b]:
                zB[b] = True
                a2 = match_B[b]
                if a2 >= 0 and not zA[a2]:
                    zA[a2] = True
                    stack.append(a2)
    return zA, ~zB  # MIS = (A in Z) U (B not in Z)


def _merge_owner(V: np.ndarray, H: np.ndarray, owner: str, tol: float) -> np.ndarray:
    if len(V) == 0:
        return H
    if len(H) == 0:
        return V
    ia, ib, _ = conflict_edges(V, H, tol)
    if owner == 'v':
        keepH = np.ones(len(H), bool)
        keepH[np.unique(ib)] = False
        return np.vstack([V, H[keepH]])
    keepV = np.ones(len(V), bool)
    keepV[np.unique(ia)] = False
    return np.vstack([V[keepV], H])


def build_S2(L: float, cfg: dict, tol: float):
    """cfg: p_v, a_v, s_v(+-1), phi_v (fraction of pitch), p_h, a_h, s_h, phi_h, owner ('v'|'h')."""
    parts = []
    th_v = th_h = None
    if cfg['p_v'] > 0:
        th_v = closure_theta(cfg['p_v'], L - cfg['a_v'])
        if th_v is None:
            return None
        th_v *= cfg['s_v']
        V = vslab(L, cfg['p_v'], th_v, cfg['phi_v'] / math.cos(th_v))
    else:
        V = np.zeros((0, 3))
    if cfg['p_h'] > 0:
        th_h = closure_theta(cfg['p_h'], L - cfg['a_h'])
        if th_h is None:
            return None
        th_h *= cfg['s_h']
        H = transpose(vslab(L, cfg['p_h'], th_h, cfg['phi_h'] / math.cos(th_h)))
    else:
        H = np.zeros((0, 3))
    A = _merge_owner(V, H, cfg.get('owner', 'v'), tol)
    B = orth_lattice(L, 'tr')
    ia, ib, _ = conflict_edges(A, B, tol)
    mA, mB = konig_mis(len(A), len(B), ia, ib)
    return np.vstack([A[mA], B[mB]])


def build_T(L: float, cfg: dict, tol: float):
    """cfg: th (signed), ox, oy, corner ('tr'|'tl'|'br'|'bl')."""
    A = rot_lattice(L, cfg['th'], cfg['ox'], cfg['oy'])
    B = orth_lattice(L, cfg['corner'])
    ia, ib, _ = conflict_edges(A, B, tol)
    mA, mB = konig_mis(len(A), len(B), ia, ib)
    return np.vstack([A[mA], B[mB]])


BUILDERS = {'S2': build_S2, 'T': build_T}


def trim_to_n(P: np.ndarray, n: int, tol: float) -> np.ndarray:
    """Drop the most contested squares (largest summed near-contact depth) until exactly n remain."""
    if len(P) <= n:
        return P
    P = P.copy()
    while len(P) > n:
        ia, ib, ov = pair_depths(P, P)
        same = ia != ib
        stress = np.zeros(len(P))
        np.add.at(stress, ia[same], np.maximum(ov[same] + 0.02, 0.0))
        k = min(len(P) - n, max(1, (len(P) - n) // 2))
        drop = np.argsort(-stress)[:k]
        keep = np.ones(len(P), bool)
        keep[drop] = False
        P = P[keep]
    return P


def min_L(family: str, cfg: dict, n: int, L_inc: float, tol: float,
          offsets_mm=(-6, -4, -2, -1, 0, 1, 2, 4, 7, 11, 16), refine=3):
    """Smallest L (on a grid + bisection) with capacity >= n. Returns (L*, count) or (None, best_count)."""
    build = BUILDERS[family]
    prev_fail = None
    best_cnt = 0
    for off in offsets_mm:
        L = L_inc + off * 1e-3
        P = build(L, cfg, tol)
        cnt = 0 if P is None else len(P)
        best_cnt = max(best_cnt, cnt)
        if cnt >= n:
            lo, hi = (prev_fail, L) if prev_fail is not None else (None, L)
            if lo is not None:
                for _ in range(refine):
                    mid = 0.5 * (lo + hi)
                    Pm = build(mid, cfg, tol)
                    if Pm is not None and len(Pm) >= n:
                        hi = mid
                        cnt = len(Pm)
                    else:
                        lo = mid
            return hi, cnt
        prev_fail = L
    return None, best_cnt


def s2_configs(L_inc: float, p_range=range(4, 13), phases=(0.0, 1 / 3, 2 / 3), with_single=True):
    k = int(math.floor(L_inc))
    out = []
    pv_list = list(p_range)
    for p_v in pv_list:
        for a_v in range(k - p_v - 1, k - p_v + 2):
            if a_v < 1 or closure_theta(p_v, L_inc - a_v) is None:
                continue
            ph_opts = ([(0, 0)] if with_single else []) + [
                (p_h, a_h) for p_h in pv_list for a_h in range(k - p_h - 1, k - p_h + 2)
                if a_h >= 1 and closure_theta(p_h, L_inc - a_h) is not None and p_h <= p_v]
            for p_h, a_h in ph_opts:
                for s_v in (1, -1):
                    for s_h in ((1, -1) if p_h else (1,)):
                        for phi_v in phases:
                            for phi_h in (phases if p_h else (0.0,)):
                                for owner in (('v', 'h') if p_h else ('v',)):
                                    out.append(dict(p_v=p_v, a_v=a_v, s_v=s_v, phi_v=phi_v, p_h=p_h, a_h=a_h,
                                                    s_h=s_h, phi_h=phi_h, owner=owner))
    return out


def t_configs(th_deg=np.arange(14.0, 30.01, 0.75), offs=(0.0, 0.25, 0.5, 0.75), corners=('tr', 'bl')):
    out = []
    for t in th_deg:
        for sgn in (1, -1):
            for ox in offs:
                for oy in offs:
                    for cn in corners:
                        out.append(dict(th=sgn * math.radians(float(t)), ox=ox, oy=oy, corner=cn))
    return out


def scan_chunk(task):
    """Worker: (family, n, L_inc, tol, cfgs) -> [(L*, count, cfg_index)] for configs that reach n."""
    family, n, L_inc, tol, cfgs, base = task
    res = []
    for i, cfg in enumerate(cfgs):
        Ls, cnt = min_L(family, cfg, n, L_inc, tol)
        if Ls is not None:
            res.append((Ls, cnt, base + i))
    return res


def build_S3(L: float, cfg: dict, tol: float):
    """S2 + segments + corner block: V keeps squares fully above y = c_y, H keeps squares fully right of
    x = c_x, and the corner [0, c_x] x [0, c_y] holds an orthogonal block anchored at (0, 0).
    cfg = S2 keys + c_x, c_y (integers, 0 = no block / full-length slabs)."""
    c_x, c_y = int(cfg.get('c_x', 0)), int(cfg.get('c_y', 0))
    V = H = np.zeros((0, 3))
    if cfg['p_v'] > 0:
        th_v = closure_theta(cfg['p_v'], L - cfg['a_v'])
        if th_v is None:
            return None
        th_v *= cfg['s_v']
        V = vslab(L, cfg['p_v'], th_v, cfg['phi_v'] / math.cos(th_v))
        hv = 0.5 * (abs(math.cos(th_v)) + abs(math.sin(th_v)))
        V = V[V[:, 1] - hv >= c_y - EPS]
    if cfg['p_h'] > 0:
        th_h = closure_theta(cfg['p_h'], L - cfg['a_h'])
        if th_h is None:
            return None
        th_h *= cfg['s_h']
        H = transpose(vslab(L, cfg['p_h'], th_h, cfg['phi_h'] / math.cos(th_h)))
        hh = 0.5 * (abs(math.cos(th_h)) + abs(math.sin(th_h)))
        H = H[H[:, 0] - hh >= c_x - EPS]
    if c_x > 0 and c_y > 0:
        gx, gy = np.meshgrid(np.arange(c_x) + 0.5, np.arange(c_y) + 0.5)
        Cb = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    else:
        Cb = np.zeros((0, 3))
    VH = _merge_owner(V, H, cfg.get('owner', 'v'), tol)
    if len(Cb) and len(VH):
        ia, ib, _ = conflict_edges(VH, Cb, tol)
        keep = np.ones(len(VH), bool)
        keep[np.unique(ia)] = False
        VH = VH[keep]
    A = np.vstack([Cb, VH]) if len(Cb) else VH
    B = orth_lattice(L, 'tr')
    ia, ib, _ = conflict_edges(A, B, tol)
    mA, mB = konig_mis(len(A), len(B), ia, ib)
    return np.vstack([A[mA], B[mB]])


BUILDERS['S3'] = build_S3


def s3_configs(L_inc: float, p_range=range(4, 13), phases=(0.0, 1 / 3, 2 / 3), c_extra=(0, 1, 2)):
    """S3: same slab pairs as S2 (p_h >= 1), corner block sized just past each slab width."""
    out = []
    for cfg in s2_configs(L_inc, p_range=p_range, phases=phases, with_single=False):
        Wv = L_inc - cfg['a_v']
        Wh = L_inc - cfg['a_h']
        for ex in c_extra:
            for ey in c_extra:
                c = dict(cfg)
                c['c_x'] = int(math.ceil(Wv - 1e-9)) + ex
                c['c_y'] = int(math.ceil(Wh - 1e-9)) + ey
                out.append(c)
    return out
