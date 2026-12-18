"""End-cap X-ray: where is the empty space, and which squares carry the LP-dual load (decide L)?

Writes a full-size render with voids in black and squares coloured by LP-dual load, and lists void
clusters (connected uncovered regions) with their area, centroid and the squares bordering them.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'scratch_codex' / 'gen_35', ROOT / '.public-merge-inputs', ROOT / 'scratch_opus'):
    sys.path.insert(0, str(p))
import cert_publish as cp  # noqa: E402
import numpy as np  # noqa: E402
from render import _png  # noqa: E402


def raster(q, L, px):
    """Boolean covered-mask of the packing in [0,L]^2 at px x px resolution, plus owner index map."""
    S = px / L
    cov = np.full((px, px), -1, np.int32)
    for i, (x, y, a) in enumerate(q):
        c, s = math.cos(a), math.sin(a)
        cs = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
        xs = [u * S for u, _ in cs]
        ys = [v * S for _, v in cs]
        x0, x1 = int(max(0, math.floor(min(xs)))), int(min(px, math.ceil(max(xs))))
        y0, y1 = int(max(0, math.floor(min(ys)))), int(min(px, math.ceil(max(ys))))
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        inside = np.ones_like(gx, bool)
        for k in range(4):
            ax, ay = xs[k], ys[k]
            bx, by = xs[(k + 1) % 4], ys[(k + 1) % 4]
            inside &= (bx - ax) * (gy - ay) - (by - ay) * (gx - ax) >= 0
        sub = cov[y0:y1, x0:x1]
        sub[inside] = i
    return cov


def main():
    n = int(sys.argv[1])
    px = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    q = np.asarray(bm.gs[n], float).copy()
    h = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
    q[:, 0] -= (q[:, 0] - h).min()
    q[:, 1] -= (q[:, 1] - h).min()
    L = max((q[:, 0] + h).max(), (q[:, 1] + h).max())
    cov = raster(q, L, px)
    void = cov < 0
    from scipy.ndimage import label
    lab, nl = label(void)
    pa = (L / px) ** 2
    areas = np.bincount(lab.ravel())[1:] * pa
    total_void = void.sum() * pa
    # LP dual load
    from gpu_engine import compute_lp_dual_load
    try:
        load = np.asarray(compute_lp_dual_load(q), float)
    except Exception as e:  # noqa: BLE001
        print('dual load failed', e)
        load = np.zeros(n)
    print(f'n={n} L={L:.6f} void_area={total_void:.3f} (L^2-n={L*L-n:.3f}) clusters={nl}')
    order = np.argsort(-areas)
    clusters = []
    for ci in order[:25]:
        ys, xs = np.nonzero(lab == ci + 1)
        cx, cy = xs.mean() * L / px, ys.mean() * L / px
        # bordering squares: owners of pixels adjacent to the cluster
        yy = np.clip(np.concatenate([ys - 2, ys + 2, ys, ys]), 0, px - 1)
        xx = np.clip(np.concatenate([xs, xs, xs - 2, xs + 2]), 0, px - 1)
        own = np.unique(cov[yy, xx])
        own = own[own >= 0]
        clusters.append(dict(area=float(areas[ci]), cx=float(cx), cy=float(cy), border=own.tolist(),
                             border_load=float(load[own].sum()) if len(own) else 0.0))
    for c in clusters[:15]:
        print(f"  void area={c['area']:.4f} at ({c['cx']:.2f},{c['cy']:.2f}) border={len(c['border'])} load={c['border_load']:.4f}")
    # big-picture: void by band from walls
    xs_c = (np.arange(px) + 0.5) * L / px
    dist_wall = np.minimum.outer(np.minimum(xs_c, L - xs_c), np.minimum(xs_c, L - xs_c))
    for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 100)):
        m = (dist_wall >= lo) & (dist_wall < hi)
        print(f'  void within wall-distance [{lo},{hi}): {(void & m).sum()*pa:.3f}')
    # image: voids black, squares by load (grey->red)
    img = np.zeros((px, px, 3), np.uint8)
    lnorm = load / max(1e-12, np.percentile(load[load > 0], 95) if (load > 0).any() else 1)
    col = np.stack([200 + 55 * np.clip(lnorm, 0, 1), 200 - 170 * np.clip(lnorm, 0, 1), 200 - 170 * np.clip(lnorm, 0, 1)], 1).astype(np.uint8)
    m = cov >= 0
    img[m] = col[cov[m]]
    img = img[::-1]
    out = ROOT / 'scratch_opus' / 'phase0' / 'img' / f'xray_n{n}.png'
    _png(img[::2, ::2], out)
    (ROOT / 'scratch_opus' / 'phase0' / f'xray_n{n}.json').write_text(json.dumps(dict(n=n, L=L, void=total_void, clusters=clusters, load=load.tolist())))
    print('wrote', out)


if __name__ == '__main__':
    main()
