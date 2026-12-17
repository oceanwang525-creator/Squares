"""Analyze exact L-Band Arm & Orthogonal Sea geometry of REF_OK packings and Top laggers."""
from __future__ import annotations
import math, os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / 'scratch_codex' / 'gen_35'),
    str(ROOT / '.public-merge-inputs'),
    str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]
import numpy as np
from cert_publish import CertifiedBookManager


def d4_canonical_tr_sea(q: np.ndarray, L: float) -> tuple[np.ndarray, int, int, int, int]:
    """Rotate/reflect q by D4 so that:
      - Largest orthogonal corner sea sits in Top-Right [L-Rx, L] x [L-Ry, L]
      - +theta arm sits on Left (TL), -theta arm sits on Bottom (BR) (if dual-sign)
    Returns (q_canon, Rx, Ry, n_pos, n_neg).
    """
    th0 = ((q[:, 2] + math.pi / 4) % (math.pi / 2)) - math.pi / 4
    c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
    ex = 0.5 * (np.abs(c) + np.abs(s))
    x0 = q[:, 0] - (q[:, 0] - ex).min()
    y0 = q[:, 1] - (q[:, 1] - ex).min()
    orth0 = np.abs(th0) <= 0.04

    best_key = (-1, -1, -1)
    best_out = None
    for swap in (0, 1):
        for sx in (1, -1):
            for sy in (1, -1):
                x = y0.copy() if swap else x0.copy()
                y = x0.copy() if swap else y0.copy()
                th = -th0.copy() if swap else th0.copy()
                if sx == -1:
                    x = L - x
                    th = -th
                if sy == -1:
                    y = L - y
                    th = -th
                # Find tilted bounding extents from TR corner (L, L)
                tilted = ~orth0
                if not tilted.any():
                    continue
                # Find largest pure-orth rectangle touching (L, L):
                # For each candidate Rx in 1..int(L), max Ry such that no tilted square has x > L-Rx-0.55 and y > L-Ry-0.55
                tx, ty = x[tilted], y[tilted]
                best_area = 0
                best_rx, best_ry = 0, 0
                m = int(math.floor(L))
                for rx in range(4, m):
                    xm = L - rx - 0.15
                    in_x = ty[tx > xm]
                    if len(in_x) == 0:
                        ry = m
                    else:
                        ry = int(math.floor(L - float(in_x.max()) - 0.35))
                    if ry >= 4 and rx * ry > best_area:
                        best_area = rx * ry
                        best_rx, best_ry = rx, ry
                # Prefer +th in TL (x < L - best_rx) and -th in BR (y < L - best_ry)
                tl_pos = int(np.sum((th > 0.04) & (x < L - best_rx + 0.8)))
                br_neg = int(np.sum((th < -0.04) & (y < L - best_ry + 0.8)))
                key = (best_area, tl_pos + br_neg, best_rx >= best_ry)
                if key > best_key:
                    best_key = key
                    qc = np.column_stack([x, y, th])
                    best_out = (qc, best_rx, best_ry, int((th > 0.04).sum()), int((th < -0.04).sum()))
    return best_out


def ascii_map(q: np.ndarray, L: float, title: str):
    m = int(math.floor(L))
    grid = [['.' for _ in range(m + 1)] for _ in range(m + 1)]
    for x, y, th in q:
        ix = min(m, max(0, int(x)))
        iy = min(m, max(0, int(y)))
        ch = 'O' if abs(th) <= 0.04 else ('+' if th > 0 else '-')
        if grid[iy][ix] == '.' or ch != 'O':
            grid[iy][ix] = ch
    print(f'=== {title} ===')
    for iy in range(m, -1, -1):
        row = ''.join(grid[iy])
        if row.strip('.'):
            print(f'{iy:2d}| {row}')


def main():
    mgr = CertifiedBookManager()
    groups = [803, 804, 805, 498, 499, 500, 600, 602, 603, 852, 853, 854, 460, 461, 636, 637, 340, 341, 342]
    for n in groups:
        L = mgr.Ls[n]
        ref = mgr.ref.get(n, 0.0)
        m = int(math.isqrt(n))
        S = n - m * m
        qc, rx, ry, np_, nn_ = d4_canonical_tr_sea(mgr.gs[n], L)
        pos = qc[:, 2] > 0.04
        neg = qc[:, 2] < -0.04
        orth = (~pos) & (~neg)
        # Count squares inside TR sea [L-rx, L] x [L-ry, L]
        in_tr = orth & (qc[:, 0] > L - rx - 0.1) & (qc[:, 1] > L - ry - 0.1)
        # Count remaining orth in BL / TL / BR
        rem_orth = orth & (~in_tr)
        # Tilt angle medians
        th_p = math.degrees(np.median(qc[pos, 2])) if pos.any() else 0.0
        th_n = math.degrees(np.median(qc[neg, 2])) if neg.any() else 0.0
        # Bounding boxes of +th and -th
        px = f'[{qc[pos,0].min():.1f},{qc[pos,0].max():.1f}]x[{qc[pos,1].min():.1f},{qc[pos,1].max():.1f}]' if pos.any() else '-'
        nx = f'[{qc[neg,0].min():.1f},{qc[neg,0].max():.1f}]x[{qc[neg,1].min():.1f},{qc[neg,1].max():.1f}]' if neg.any() else '-'
        # Surplus in non-TR region:
        non_tr = n - rx * ry
        non_tr_orth_base = m * m - rx * ry
        print(f'n={n:4d} (m={m:2d} S={S:2d} f={L-m:.5f} dref={L-ref:+.5f}) '
              f'TR={rx:2d}x{ry:2d}({in_tr.sum():3d}) remO={rem_orth.sum():3d} | '
              f'+({np_:3d},{th_p:+5.1f}d) {px} | -({nn_:3d},{th_n:+5.1f}d) {nx}')

    print()
    for n in [803, 805, 498, 499, 500]:
        L = mgr.Ls[n]
        qc, rx, ry, np_, nn_ = d4_canonical_tr_sea(mgr.gs[n], L)
        ascii_map(qc, L, f'n={n} L={L:.5f} TR={rx}x{ry} +={np_} -={nn_}')


if __name__ == '__main__':
    main()
