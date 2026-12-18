"""Tiny dependency-free renderer: packing (x, y, angle[rad]) -> PNG (numpy raster + zlib)."""
from __future__ import annotations
import struct, zlib, math, sys
from pathlib import Path
_R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_R / '.cert-runtime'), str(_R / '.optimization-deps')]
import numpy as np


def _png(img: np.ndarray, path: Path):
    h, w, _ = img.shape
    raw = b''.join(b'\x00' + img[r].astype(np.uint8).tobytes() for r in range(h))
    def chunk(t, d):
        c = struct.pack('>I', len(d)) + t + d
        return c + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    data = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) \
        + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')
    path.write_bytes(data)


def color_for(angle: float):
    a = math.degrees(angle % (math.pi / 2))
    s = a - 90 if a > 45 else a
    if abs(s) < 1e-4:
        return (200, 200, 200)
    if abs(abs(s) - 45) < 1e-4:
        return (60, 170, 60)
    t = min(1.0, abs(s) / 30.0)
    if s > 0:
        return (int(255), int(200 - 150 * t), int(120 - 100 * t))
    return (int(120 - 100 * t), int(170 - 100 * t), 255)


def render(P: np.ndarray, L: float, path: Path, px: int = 1100, shrink: float = 0.93, title_marks=()):
    pad = 10
    P = np.asarray(P, float).copy()
    c, s_ = np.cos(P[:, 2]), np.sin(P[:, 2])
    ext = 0.5 * (np.abs(c) + np.abs(s_))
    P[:, 0] -= (P[:, 0] - ext).min()
    P[:, 1] -= (P[:, 1] - ext).min()
    L = max((P[:, 0] + ext).max(), (P[:, 1] + ext).max())
    S = (px - 2 * pad) / L
    img = np.full((px, px, 3), 255, np.uint8)
    # box
    img[pad:px - pad, pad] = 0; img[pad:px - pad, px - pad - 1] = 0
    img[pad, pad:px - pad] = 0; img[px - pad - 1, pad:px - pad] = 0
    for x, y, a in P:
        c, s = math.cos(a), math.sin(a)
        h = 0.5 * shrink
        cs = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in ((-h, -h), (h, -h), (h, h), (-h, h))]
        xs = [pad + u * S for u, _ in cs]
        ys = [px - pad - v * S for _, v in cs]
        x0, x1 = int(max(0, min(xs))), int(min(px - 1, max(xs) + 1))
        y0, y1 = int(max(0, min(ys))), int(min(px - 1, max(ys) + 1))
        if x1 <= x0 or y1 <= y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        inside = np.ones_like(gx, bool)
        for i in range(4):
            ax, ay = xs[i], ys[i]
            bx, by = xs[(i + 1) % 4], ys[(i + 1) % 4]
            cross = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
            inside &= cross <= 0
        if not inside.any():
            inside = np.zeros_like(gx, bool)
            for i in range(4):
                ax, ay = xs[i], ys[i]
                bx, by = xs[(i + 1) % 4], ys[(i + 1) % 4]
            # orientation flipped (y axis inverted) -> test other sign
            inside = np.ones_like(gx, bool)
            for i in range(4):
                ax, ay = xs[i], ys[i]
                bx, by = xs[(i + 1) % 4], ys[(i + 1) % 4]
                cross = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
                inside &= cross >= 0
        img[y0:y1, x0:x1][inside] = color_for(a)
    _png(img, path)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT / 'scratch_codex' / 'gen_35')]
    import cert_publish as cp
    cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    out = ROOT / 'scratch_opus' / 'phase0' / 'img'
    out.mkdir(parents=True, exist_ok=True)
    for n in [int(a) for a in sys.argv[1:]]:
        render(bm.gs[n], bm.Ls[n], out / f'n{n}.png')
        print('wrote', out / f'n{n}.png', bm.Ls[n])
