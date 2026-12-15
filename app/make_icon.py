"""Generate a crisp multi-resolution modern app icon (squares_app.ico) for Squares Offline Solver.
Pure stdlib + numpy PNG-in-ICO encoder (100% offline, zero external imaging libs required).
"""
import math
import struct
import zlib
from pathlib import Path
import numpy as np


def encode_png(rgba: np.ndarray) -> bytes:
    h, w, _ = rgba.shape
    raw = b''.join(b'\x00' + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', crc)

    ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
    return (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', ihdr)
        + chunk(b'IDAT', zlib.compress(raw, 9))
        + chunk(b'IEND', b'')
    )


def render_icon(size: int) -> np.ndarray:
    # Supersample 2x for crisp anti-aliased edges
    ss = size * 2
    yy, xx = np.mgrid[0:ss, 0:ss].astype(np.float64)
    u = (xx + 0.5) / ss  # 0..1
    v = (yy + 0.5) / ss  # 0..1
    img = np.zeros((ss, ss, 4), dtype=np.float64)

    # 1. Rounded square app background with subtle slate-navy gradient
    pad = 0.055
    rad = 0.20
    dx = np.maximum(np.abs(u - 0.5) - (0.5 - pad - rad), 0.0)
    dy = np.maximum(np.abs(v - 0.5) - (0.5 - pad - rad), 0.0)
    dist_bg = np.hypot(dx, dy) - rad
    aa = 1.2 / ss
    alpha_bg = np.clip(0.5 - dist_bg / aa, 0.0, 1.0)

    # Diagonal gradient: #0B132B -> #1C2541 with cyan glow top-left
    g = np.clip(0.55 * u + 0.65 * v, 0.0, 1.0)
    glow = np.exp(-((u - 0.25) ** 2 + (v - 0.22) ** 2) / 0.22)
    r_bg = (14 + 18 * g + 16 * glow) / 255.0
    g_bg = (22 + 28 * g + 55 * glow) / 255.0
    b_bg = (42 + 44 * g + 85 * glow) / 255.0

    # Crisp subtle cyan-indigo rim border
    border = np.clip(1.0 - np.abs(dist_bg + 0.012) / (0.014 + aa), 0.0, 1.0) * alpha_bg
    img[..., 0] = r_bg * (1.0 - 0.55 * border) + (56 / 255.0) * (0.55 * border)
    img[..., 1] = g_bg * (1.0 - 0.55 * border) + (189 / 255.0) * (0.55 * border)
    img[..., 2] = b_bg * (1.0 - 0.55 * border) + (248 / 255.0) * (0.55 * border)
    img[..., 3] = alpha_bg

    def blend_square(cx, cy, side, angle_deg, color_rgb, corner_r=0.018, stroke_rgb=None):
        th = math.radians(angle_deg)
        c, s = math.cos(th), math.sin(th)
        rx = (u - cx) * c + (v - cy) * s
        ry = -(u - cx) * s + (v - cy) * c
        hs = side * 0.5
        sdx = np.maximum(np.abs(rx) - (hs - corner_r), 0.0)
        sdy = np.maximum(np.abs(ry) - (hs - corner_r), 0.0)
        d = np.hypot(sdx, sdy) - corner_r
        a = np.clip(0.5 - d / aa, 0.0, 1.0)
        # Subtle top-left bevel highlight
        shade = 1.0 + 0.14 * (-rx - ry) / max(side, 1e-6)
        cr = np.clip(color_rgb[0] * shade, 0.0, 1.0)
        cg = np.clip(color_rgb[1] * shade, 0.0, 1.0)
        cb = np.clip(color_rgb[2] * shade, 0.0, 1.0)
        if stroke_rgb is not None:
            st = np.clip(1.0 - np.abs(d + 0.008) / (0.010 + aa), 0.0, 1.0)
            cr = cr * (1.0 - st) + stroke_rgb[0] * st
            cg = cg * (1.0 - st) + stroke_rgb[1] * st
            cb = cb * (1.0 - st) + stroke_rgb[2] * st
        for ch, val in enumerate((cr, cg, cb)):
            img[..., ch] = img[..., ch] * (1.0 - a) + val * a
        img[..., 3] = np.maximum(img[..., 3], a)

    # 2. Inner packing container frame
    bx = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5)) - 0.34
    frame = np.clip(1.0 - np.abs(bx) / (0.010 + aa), 0.0, 1.0) * alpha_bg
    img[..., 0] = img[..., 0] * (1.0 - 0.65 * frame) + (148 / 255.0) * (0.65 * frame)
    img[..., 1] = img[..., 1] * (1.0 - 0.65 * frame) + (163 / 255.0) * (0.65 * frame)
    img[..., 2] = img[..., 2] * (1.0 - 0.65 * frame) + (184 / 255.0) * (0.65 * frame)

    # 3. Iconic Square-Packing Motif: orthogonal anchor squares + 26.565-deg tilted crystal trio!
    cyan = (56 / 255.0, 189 / 255.0, 248 / 255.0)
    teal = (45 / 255.0, 212 / 255.0, 191 / 255.0)
    blue = (59 / 255.0, 130 / 255.0, 246 / 255.0)
    gold = (250 / 255.0, 204 / 255.0, 21 / 255.0)
    emerald = (52 / 255.0, 211 / 255.0, 153 / 255.0)
    rim = (224 / 255.0, 242 / 255.0, 254 / 255.0)

    # Orthogonal outer anchors (bottom-left L-shell)
    blend_square(0.285, 0.715, 0.215, 0.0, blue, 0.020, rim)
    blend_square(0.515, 0.715, 0.215, 0.0, cyan, 0.020, rim)
    blend_square(0.285, 0.485, 0.215, 0.0, teal, 0.020, rim)

    # Tilted 26.565-deg rational-angle crystal squares (signature packing motif!)
    blend_square(0.575, 0.460, 0.210, 26.565, gold, 0.022, (1.0, 0.98, 0.85))
    blend_square(0.375, 0.275, 0.205, 26.565, emerald, 0.022, rim)
    blend_square(0.715, 0.285, 0.195, -18.435, cyan, 0.020, rim)
    blend_square(0.725, 0.695, 0.190, 26.565, emerald, 0.020, rim)

    # Downsample 2x2 box filter
    down = img.reshape(size, 2, size, 2, 4).mean(axis=(1, 3))
    return np.clip(np.round(down * 255.0), 0, 255).astype(np.uint8)


def write_ico(path: Path, sizes=(256, 64, 48, 32, 16)):
    pngs = [(s, encode_png(render_icon(s))) for s in sizes]
    header = struct.pack('<HHH', 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries = []
    for s, data in pngs:
        dim = 0 if s >= 256 else s
        entries.append(struct.pack('<BBBBHHII', dim, dim, 0, 0, 1, 32, len(data), offset))
        offset += len(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b''.join(entries) + b''.join(d for _, d in pngs))


if __name__ == '__main__':
    out = Path(r'd:\Square\Squares\app\squares_app.ico')
    write_ico(out)
    print(f'Icon generated: {out} ({out.stat().st_size} bytes)')
