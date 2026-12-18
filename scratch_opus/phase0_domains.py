"""Phase 0d: tilted-domain (slab/island) anatomy of every tilted group, read-only.

Domain = connected cluster of squares with |tilt| > 3 deg and similar angle. In the domain's lattice
frame (rotate by -theta), count rows (distinct v levels) and squares per row; classify slab vs island
by wall contact; report per-group macro signature to correlate with the leader gap.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scratch_codex' / 'gen_35')]
import cert_publish as cp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

OUT = ROOT / 'scratch_opus' / 'phase0'


def anatomy(q: np.ndarray):
    q = np.asarray(q, float)
    a = np.degrees(np.mod(q[:, 2], np.pi / 2))
    s = np.where(a > 45.0, a - 90.0, a)
    h = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
    xmin, xmax = (q[:, 0] - h).min(), (q[:, 0] + h).max()
    ymin, ymax = (q[:, 1] - h).min(), (q[:, 1] + h).max()
    tilt = np.abs(s) > 3.0
    idx = np.nonzero(tilt)[0]
    doms = []
    if idx.size:
        tree = cKDTree(q[idx, :2])
        pairs = tree.query_pairs(1.75, output_type='ndarray')
        if len(pairs):
            keep = np.abs(s[idx[pairs[:, 0]]] - s[idx[pairs[:, 1]]]) < 2.5
            pairs = pairs[keep]
        m = len(idx)
        if len(pairs):
            A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m))
            ncomp, lab = connected_components(A, directed=False)
        else:
            ncomp, lab = m, np.arange(m)
        for c in range(ncomp):
            mem = idx[lab == c]
            if mem.size < 6:
                continue
            th = math.radians(float(np.median(s[mem])))
            u = q[mem, 0] * math.cos(th) + q[mem, 1] * math.sin(th)
            v = -q[mem, 0] * math.sin(th) + q[mem, 1] * math.cos(th)
            # lattice levels: cluster by rounding relative to min
            vl = np.round(v - v.min()).astype(int)
            ul = np.round(u - u.min()).astype(int)
            rows_v = np.bincount(vl)
            rows_u = np.bincount(ul)
            bx0, bx1 = (q[mem, 0] - h[mem]).min(), (q[mem, 0] + h[mem]).max()
            by0, by1 = (q[mem, 1] - h[mem]).min(), (q[mem, 1] + h[mem]).max()
            walls = ''.join(w for w, hit in (('L', bx0 - xmin < 0.3), ('R', xmax - bx1 < 0.3),
                                              ('B', by0 - ymin < 0.3), ('T', ymax - by1 < 0.3)) if hit)
            w_, h_ = bx1 - bx0, by1 - by0
            # thickness across the short bbox axis: per-row counts along the lattice axis nearer the short axis
            if h_ >= w_:   # vertical slab: rows ~ constant v (near-horizontal lines) hold thickness
                per = rows_v[rows_v > 0]
            else:
                per = rows_u[rows_u > 0]
            doms.append(dict(size=int(mem.size), ang=round(math.degrees(th), 2), walls=walls or '-',
                             bbox=(round(w_, 2), round(h_, 2)), lines=int(per.size),
                             per_line_mode=int(np.bincount(per).argmax()), per_line_max=int(per.max())))
    doms.sort(key=lambda d: -d['size'])
    near_orth = int(((np.abs(s) > 1e-4) & (np.abs(s) <= 3.0)).sum())
    return doms, near_orth


def main():
    cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    rows = []
    for n in range(200, 1001):
        L, R = bm.Ls[n], bm.ref[n]
        if abs(L - round(L)) < 1e-9:
            continue
        doms, near = anatomy(bm.gs[n])
        k = math.isqrt(n)
        rows.append(dict(n=n, k=k, j=n - k * k, f=L - math.floor(L), gap_mm=1000 * (L - R), doms=doms, near_orth=near))
    (OUT / 'domains.json').write_text(json.dumps(rows), encoding='utf8')
    # signature summary
    def sig(r):
        big = [d for d in r['doms'] if d['size'] >= 0.04 * r['n']]
        return f"{len(big)}dom:" + ','.join(f"{d['walls']}{d['per_line_mode']}" for d in big[:4])
    cls = defaultdict(list)
    for r in rows:
        cls[sig(r)].append(r)
    print('signature -> groups, mean gap mm, share lagging >1mm')
    for sgn, rr in sorted(cls.items(), key=lambda x: -len(x[1]))[:30]:
        g = [r['gap_mm'] for r in rr]
        print(f"  {sgn:32s} groups={len(rr):3d} mean_gap={np.mean(g):+.3f}mm  lag>1mm={np.mean([x > 1 for x in g]):.2f}  n_ex={[r['n'] for r in rr][:8]}")
    print('\nTop-gap groups anatomy:')
    for r in sorted(rows, key=lambda r: -r['gap_mm'])[:25]:
        print(f"  n={r['n']} f={r['f']:.4f} gap={r['gap_mm']:.3f}mm near_orth={r['near_orth']} doms=" +
              '; '.join(f"{d['size']}@{d['ang']}deg {d['walls']} {d['lines']}x{d['per_line_mode']}" for d in r['doms'][:4]))


if __name__ == '__main__':
    main()
