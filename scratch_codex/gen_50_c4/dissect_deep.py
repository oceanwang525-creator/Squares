"""Deep coordinate-level dissection of C4 arms (157,209,240,273,308) and Oblique (234,491)."""
from __future__ import annotations
import math, os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT), str(ROOT / '.optimization-deps'), str(ROOT / '.cert-runtime'),
    str(ROOT / '.public-merge-inputs'), str(ROOT / 'scratch_codex' / 'gen_35'),
]
import numpy as np
import pandas as pd
from family_bricks import half_extent


def wrap_ang(a):
    return ((a + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def center(arr):
    q = arr.copy()
    q[:, 2] = wrap_ang(q[:, 2])
    h = half_extent(q[:, 2])
    xmin, xmax = float((q[:, 0] - h).min()), float((q[:, 0] + h).max())
    ymin, ymax = float((q[:, 1] - h).min()), float((q[:, 1] + h).max())
    q[:, 0] -= 0.5 * (xmin + xmax)
    q[:, 1] -= 0.5 * (ymin + ymax)
    return q, max(xmax - xmin, ymax - ymin)


df = pd.read_csv(ROOT / 'optimized-22.061697458093459.csv')
by_n = {int(n): g[['x', 'y', 'angle']].to_numpy(dtype=np.float64) for n, g in df.groupby('n')}

print('=== C4 TOP-ARM & CORE LAYER-BY-LAYER (v >= 0, |u| <= 4.5) ===')
for n in [157, 209, 240, 273, 308]:
    q, L = center(by_n[n])
    qt = q[np.abs(q[:, 2]) >= math.radians(4.0)]
    qo = q[np.abs(q[:, 2]) < math.radians(4.0)]
    th = float(np.median(qt[:, 2]))
    ct, st = math.cos(th), math.sin(th)
    u = qt[:, 0] * ct + qt[:, 1] * st
    v = -qt[:, 0] * st + qt[:, 1] * ct
    print(f'\n--- n={n}  L={L:.6f}  med_th={math.degrees(th):+.3f}deg  tan(|th|)={abs(math.tan(th)):.4f}  sec(th)={1/ct:.4f} ---')
    # Group all tilted squares in top half (y >= -0.6) by v rounded to 0.5-clusters
    # Specifically cluster v by gap > 0.35
    order_v = np.argsort(v)
    layers = []
    for idx in order_v:
        if not layers or v[idx] - np.mean([v[i] for i in layers[-1]]) > 0.45:
            layers.append([idx])
        else:
            layers[-1].append(idx)
    print(f'  All v-layers ({len(layers)} total):')
    for li, idxs in enumerate(layers):
        # sort by u
        idxs = sorted(idxs, key=lambda i: u[i])
        vs = v[idxs]
        us = u[idxs]
        xs = qt[idxs, 0]
        ys = qt[idxs, 1]
        ds = np.degrees(qt[idxs, 2])
        # check consecutive du gaps
        dus = np.diff(us) if len(us) > 1 else np.array([])
        u_str = ', '.join(f'{val:+.3f}' for val in us)
        x_str = f'x=[{xs.min():+.2f},{xs.max():+.2f}]'
        y_str = f'y=[{ys.min():+.2f},{ys.max():+.2f}]'
        # Only print layers with v >= -0.6 (center + top arm!)
        if vs.mean() >= -0.6:
            print(f'    v={vs.mean():+6.3f} (span={vs.max()-vs.min():.3f}, cnt={len(idxs):2d}, th=[{ds.min():+.2f},{ds.max():+.2f}]): '
                  f'{x_str} {y_str}  u=[{u_str}]')

    # Also print Q1 orth (x > 0, y > 0) wall-locked block extents
    L2 = 0.5 * L
    q1o = qo[(qo[:, 0] > 0.0) & (qo[:, 1] > 0.0)]
    ix = np.round((L2 - 0.5) - q1o[:, 0]).astype(int)
    iy = np.round((L2 - 0.5) - q1o[:, 1]).astype(int)
    # Count max solid square / rectangle and rim
    print(f'  Q1 orth (x>0,y>0): cnt={len(q1o)}, max_ix={ix.max()}, max_iy={iy.max()}, '
          f'top_arm_gap_x_range=[{-(L2 - (ix.max()+1)):+.2f}..{+(L2 - (ix.max()+1)):+.2f}]')
    # Actually find orth x-min for each row iy
    rows = {}
    for xk, yk, xr in zip(ix, iy, q1o[:, 0]):
        rows.setdefault(int(yk), []).append((int(xk), float(xr)))
    # Check x-gap between Q2 orth (x < 0) and Q1 orth (x > 0) at each y-level!
    print('  Channel width between Q2 and Q1 orth at each row iy from top wall (+L/2):')
    for yk in sorted(rows.keys()):
        y_center = (L2 - 0.5) - yk
        # In Q1: minimum x - 0.5 of orth squares at this yk
        x_right_wall = min(r[1] for r in rows[yk]) - 0.5
        # In Q2 (by C4, Q2 top rows correspond to Q1 right-wall columns!):
        q2_row = qo[(qo[:, 0] < 0) & (np.abs(qo[:, 1] - y_center) < 0.3)]
        x_left_wall = (q2_row[:, 0].max() + 0.5) if len(q2_row) else -L2
        print(f'    iy={yk:2d} (y={y_center:+5.2f}): x_left={x_left_wall:+6.3f}, x_right={x_right_wall:+6.3f}, gap_W={x_right_wall - x_left_wall:.4f}')

print('\n=== n=234 DETAILED STRUCTURE ===')
q, L = center(by_n[234])
L2 = 0.5 * L
qt = q[np.abs(q[:, 2]) >= math.radians(4.0)]
qo = q[np.abs(q[:, 2]) < math.radians(4.0)]
print(f'n=234 L={L:.6f} (L/2={L2:.6f}) orth={len(qo)} tilt={len(qt)}')
# Print orth occupancy map in TR coords and BL coords
ix_tr = np.round((L2 - 0.5) - qo[:, 0]).astype(int)
iy_tr = np.round((L2 - 0.5) - qo[:, 1]).astype(int)
tr_m = (np.abs(((L2 - 0.5) - qo[:, 0]) - ix_tr) < 0.05) & (np.abs(((L2 - 0.5) - qo[:, 1]) - iy_tr) < 0.05)
print(f'TR-locked orth ({int(tr_m.sum())}):')
tr_rows = {}
for xk, yk in zip(ix_tr[tr_m], iy_tr[tr_m]):
    tr_rows.setdefault(int(yk), []).append(int(xk))
for yk in sorted(tr_rows):
    xs = sorted(tr_rows[yk])
    print(f'  iy_tr={yk:2d}: cnt={len(xs):2d} ix_tr=[{xs[0]}..{xs[-1]}] (missing={sorted(set(range(xs[0], xs[-1]+1))-set(xs))})')

bl_m = ~tr_m
ix_bl = np.round(qo[bl_m, 0] - (-L2 + 0.5)).astype(int)
iy_bl = np.round(qo[bl_m, 1] - (-L2 + 0.5)).astype(int)
print(f'Other orth ({int(bl_m.sum())}):')
for x, y, a in sorted(qo[bl_m], key=lambda r: (round(r[1], 1), r[0])):
    print(f'  x={x:+7.3f} (dx_bl={x+L2-0.5:+6.3f}), y={y:+7.3f} (dy_bl={y+L2-0.5:+6.3f}), ang={math.degrees(a):+.2f}')

# Print n=234 tilted columns/rows!
th = float(np.median(qt[:, 2]))
ct, st = math.cos(th), math.sin(th)
u = qt[:, 0] * ct + qt[:, 1] * st
v = -qt[:, 0] * st + qt[:, 1] * ct
print(f'n=234 tilted (med_th={math.degrees(th):+.3f}deg):')
# Vertical arm: x < -2.0, y > -1.0 -> cluster by v!
vert = qt[(qt[:, 0] < -1.0) & (qt[:, 1] > -1.0)]
print(f'  Left-vertical arm (x<-1, y>-1): {len(vert)} sq, x in [{vert[:,0].min():+.3f}, {vert[:,0].max():+.3f}] (span+2h={vert[:,0].max()-vert[:,0].min()+abs(ct)+abs(st):.4f})')
vv = -vert[:, 0] * st + vert[:, 1] * ct
uv = vert[:, 0] * ct + vert[:, 1] * st
for v0 in sorted(set(np.round(vv, 1))):
    m = np.abs(vv - v0) < 0.25
    if m.sum():
        xs = np.sort(vert[m, 0])
        ys = vert[m, 1][np.argsort(vert[m, 0])]
        print(f'    v~{vv[m].mean():+6.3f} (cnt={int(m.sum())}): x=[{xs[0]:+.3f}..{xs[-1]:+.3f}], y=[{ys[0]:+.3f}..{ys[-1]:+.3f}], u_min={uv[m].min():+.3f}')

# Bottom-horizontal arm: y < -1.0, x > -2.0 -> cluster by u!
horz = qt[(qt[:, 1] < -1.0) & (qt[:, 0] > -2.5)]
print(f'  Bottom-horizontal arm (y<-1, x>-2.5): {len(horz)} sq, y in [{horz[:,1].min():+.3f}, {horz[:,1].max():+.3f}] (span+2h={horz[:,1].max()-horz[:,1].min()+abs(ct)+abs(st):.4f})')
uh = horz[:, 0] * ct + horz[:, 1] * st
vh = -horz[:, 0] * st + horz[:, 1] * ct
for u0 in sorted(set(np.round(uh, 1))):
    m = np.abs(uh - u0) < 0.25
    if m.sum():
        ys = np.sort(horz[m, 1])
        xs = horz[m, 0][np.argsort(horz[m, 1])]
        print(f'    u~{uh[m].mean():+6.3f} (cnt={int(m.sum())}): y=[{ys[0]:+.3f}..{ys[-1]:+.3f}], x=[{xs[0]:+.3f}..{xs[-1]:+.3f}], v_min={vh[m].min():+.3f}')

print('\n=== n=491 DETAILED DIAGONAL RIBBON STRUCTURE ===')
q, L = center(by_n[491])
L2 = 0.5 * L
qt = q[np.abs(q[:, 2]) >= math.radians(4.0)]
qo = q[np.abs(q[:, 2]) < math.radians(4.0)]
th = float(np.median(qt[:, 2]))
ct, st = math.cos(th), math.sin(th)
u = qt[:, 0] * ct + qt[:, 1] * st
v = -qt[:, 0] * st + qt[:, 1] * ct
print(f'n=491 L={L:.6f} med_th={math.degrees(th):+.3f}deg orth={len(qo)} tilt={len(qt)}')
# Cluster tilted squares by u (each is a v-chain!)
ord_u = np.argsort(u)
ulayers = []
for idx in ord_u:
    if not ulayers or u[idx] - np.mean([u[i] for i in ulayers[-1]]) > 0.45:
        ulayers.append([idx])
    else:
        ulayers[-1].append(idx)
print(f'  u-columns ({len(ulayers)} total):')
prev_vmin = None
for idxs in ulayers:
    idxs = sorted(idxs, key=lambda i: v[i])
    us = u[idxs]; vs = v[idxs]; ds = np.degrees(qt[idxs, 2])
    dv_shift = (vs[0] - prev_vmin) if prev_vmin is not None else 0.0
    prev_vmin = vs[0]
    print(f'    u={us.mean():+6.2f} cnt={len(idxs)} v=[{vs[0]:+6.3f}..{vs[-1]:+6.3f}] dv_step={dv_shift:+.3f} '
          f'th=[{ds.min():+.2f},{ds.max():+.2f}] xy0=({qt[idxs[0],0]:+6.2f},{qt[idxs[0],1]:+6.2f})')
