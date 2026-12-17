"""Visual 2D ASCII crystal & angle-profile inspector for key champions and targets."""
from __future__ import annotations
import math, os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from pathlib import Path
ROOT = Path(r'C:\Users\yefan\.gemini\antigravity\scratch\Squares')
for _p in (ROOT / '.public-merge-inputs', ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from family_bricks import rect_bbox

CSV_PATH = ROOT / 'optimized-22.061697458093459.csv'


def mod90(ang: np.ndarray) -> np.ndarray:
    return ((ang + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def render_ascii(q: np.ndarray, L: float, G: int = 32) -> list[str]:
    grid = [['.' for _ in range(G)] for _ in range(G)]
    a = np.degrees(mod90(q[:, 2]))
    dx = L / G
    for k in range(len(q)):
        ix = min(G - 1, max(0, int(q[k, 0] / dx)))
        iy = min(G - 1, max(0, int(q[k, 1] / dx)))
        ak = a[k]
        if abs(ak) < 2.0:
            ch = 'O'
        elif abs(abs(ak) - 45.0) < 2.5:
            ch = 'X'
        elif ak > 0:
            ch = '+'
        else:
            ch = '-'
        grid[G - 1 - iy][ix] = ch
    return [''.join(row) for row in grid]


def main():
    df = pd.read_csv(CSV_PATH)
    groups = [
        # Super-champions
        234, 491, 499, 332, 157, 273, 842, 442,
        # Stuck monsters + classical traps
        106, 151, 177, 266, 105, 175, 401, 530, 602, 636, 853, 303, 341, 804
    ]
    for n in groups:
        sub = df[df.n == n]
        arr = sub[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, W, H = rect_bbox(arr)
        L = max(float(W), float(H))
        a = np.degrees(mod90(q[:, 2]))
        til = q[np.abs(a) >= 2.0]
        at = a[np.abs(a) >= 2.0]
        print(f'\n=== n={n} L={L:.6f} (f={L-math.floor(L):.4f}) W={L*L-n:.2f} | til={len(til)}/{n} ===')
        if len(til) > 0:
            # Check angle gradient along x and y (does angle vary continuously?!)
            for sign_lbl, m in [('+til', at > 0), ('-til', at < 0)]:
                if m.sum() >= 10:
                    xs, ys, angs = til[m, 0], til[m, 1], at[m]
                    # Linear fit ang ~ c0 + gx*x + gy*y
                    A = np.column_stack([np.ones(len(xs)), xs, ys])
                    coef, *_ = np.linalg.lstsq(A, angs, rcond=None)
                    pred = A @ coef
                    r2 = 1.0 - np.var(angs - pred) / (np.var(angs) + 1e-12)
                    print(f'  {sign_lbl}({m.sum():3d}): mean={angs.mean():+5.2f} std={angs.std():4.2f} '
                          f'min={angs.min():+5.1f} max={angs.max():+5.1f} | grad=({coef[1]:+.3f}/x, {coef[2]:+.3f}/y) R2={r2:.2f}')
        G = min(30, max(16, int(round(L * 1.1))))
        for line in render_ascii(q, L, G=G):
            print('  ' + line)


if __name__ == '__main__':
    main()
