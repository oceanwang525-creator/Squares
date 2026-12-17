"""Forensic geometric dissection of C4 and Oblique world-record packings."""
from __future__ import annotations
import json, math, os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
sys.path[:0] = [
    str(ROOT), str(ROOT / '.optimization-deps'), str(ROOT / '.cert-runtime'),
    str(DATA), str(ROOT / 'scratch_codex' / 'gen_35'),
]

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from family_bricks import half_extent, sat_max_overlap


def wrap_ang(a: np.ndarray) -> np.ndarray:
    return ((a + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def center_packing(arr: np.ndarray):
    q = arr.copy()
    q[:, 2] = wrap_ang(q[:, 2])
    h = half_extent(q[:, 2])
    xmin, xmax = float((q[:, 0] - h).min()), float((q[:, 0] + h).max())
    ymin, ymax = float((q[:, 1] - h).min()), float((q[:, 1] + h).max())
    L = max(xmax - xmin, ymax - ymin)
    q[:, 0] -= 0.5 * (xmin + xmax)
    q[:, 1] -= 0.5 * (ymin + ymax)
    return q, L, (xmax - xmin, ymax - ymin)


def sym_error(q: np.ndarray, k_fold: int) -> float:
    ang = 2.0 * math.pi / k_fold
    c, s = math.cos(ang), math.sin(ang)
    xr = q[:, 0] * c - q[:, 1] * s
    yr = q[:, 0] * s + q[:, 1] * c
    ar = wrap_ang(q[:, 2] + ang)
    tree = cKDTree(q[:, :2])
    d, idx = tree.query(np.column_stack([xr, yr]), k=1)
    da = np.abs(wrap_ang(ar - q[idx, 2]))
    return float(max(d.max(), da.max()))


def dissect_one(n: int, arr: np.ndarray, L_ref: float, is_c4_group: bool):
    q, L, (W, H) = center_packing(arr)
    ov = float(sat_max_overlap(q))
    c4_err = sym_error(q, 4)
    c2_err = sym_error(q, 2)
    a = q[:, 2]
    orth_m = np.abs(a) < math.radians(4.0)
    til_m = ~orth_m
    qo = q[orth_m]
    qt = q[til_m]

    print('=' * 92)
    print(f'n={n}  L={L:.6f} (W={W:.6f}, H={H:.6f}, ref={L_ref:.6f}, dL={L-L_ref:+.6f})  '
          f'ov={ov:.2e}  C4_err={c4_err:.4f}  C2_err={c2_err:.4f}')
    print(f'  Counts: total={n}, orth={len(qo)}, tilt={len(qt)} (n%4={n%4}, orth%4={len(qo)%4}, tilt%4={len(qt)%4})')
    if len(qo):
        print(f'  Orth angle deg: med={math.degrees(np.median(qo[:,2])):+.3f}, max|a|={math.degrees(np.max(np.abs(qo[:,2]))):.3f}')
    if len(qt):
        degs = np.degrees(qt[:, 2])
        med_th = float(np.median(qt[:, 2]))
        print(f'  Tilt angle deg: med={math.degrees(med_th):+.3f}, mean={degs.mean():+.3f}, '
              f'std={degs.std():.3f}, min={degs.min():+.3f}, max={degs.max():+.3f}')
        # Check bimodality of tilted angles
        pos_t = degs[degs > 0]
        neg_t = degs[degs < 0]
        print(f'    tilt sign split: pos={len(pos_t)} (med={np.median(pos_t) if len(pos_t) else 0:+.2f}), '
              f'neg={len(neg_t)} (med={np.median(neg_t) if len(neg_t) else 0:+.2f})')

    # --- Analyze Orth Geometry ---
    L2 = 0.5 * L
    if len(qo):
        if is_c4_group and c4_err < 0.05:
            # Show Q1 corner staircase (x >= 0, y >= 0), measured inward from (+L/2, +L/2)
            # In C4 fundamental domain: take all orth with x > 0 and y >= 0, or better check wall distances
            dx_tr = (L2 - 0.5) - qo[:, 0]
            dy_tr = (L2 - 0.5) - qo[:, 1]
            q1 = qo[(qo[:, 0] > -0.1) & (qo[:, 1] > -0.1)]
            # Better: strictly Q1 fundamental domain x > 0, y >= 0
            q1f = qo[(qo[:, 0] > 0.01) & (qo[:, 1] >= -0.01)]
            # Wait: let's inspect distances from top-right corner (+L/2, +L/2)
            ix = np.round((L2 - 0.5) - q1f[:, 0]).astype(int)
            iy = np.round((L2 - 0.5) - q1f[:, 1]).astype(int)
            err_x = np.abs(((L2 - 0.5) - q1f[:, 0]) - ix)
            err_y = np.abs(((L2 - 0.5) - q1f[:, 1]) - iy)
            print(f'  Q1 Orth ({len(q1f)} sq): max grid dev from TR=(+L/2,+L/2): dx={err_x.max():.4f}, dy={err_y.max():.4f}')
            # Row profile by iy (distance from top wall)
            rows = {}
            for xk, yk, xr, yr in zip(ix, iy, q1f[:, 0], q1f[:, 1]):
                rows.setdefault(int(yk), []).append((int(xk), round(float((L2 - 0.5) - xr) - xk, 3), round(float((L2 - 0.5) - yr) - yk, 3)))
            print('  Q1 Orth staircase (iy=rows from top wall -> ix cols from right wall [with residual if >0.02]):')
            for yk in sorted(rows.keys()):
                xs_list = sorted(rows[yk])
                xs_only = [v[0] for v in xs_list]
                devs = [(v[0], v[1], v[2]) for v in xs_list if abs(v[1]) > 0.02 or abs(v[2]) > 0.02]
                dev_str = f'  devs={devs[:5]}' if devs else ''
                print(f'    iy={yk:2d}: cnt={len(xs_only):2d}  ix={xs_only}{dev_str}')
        else:
            # Show orth blocks by corner/wall anchoring
            # Check residuals relative to BL=(-L/2,-L/2) and TR=(+L/2,+L/2)
            ex_bl = np.abs(((qo[:, 0] - (-L2 + 0.5)) + 0.5) % 1.0 - 0.5)
            ey_bl = np.abs(((qo[:, 1] - (-L2 + 0.5)) + 0.5) % 1.0 - 0.5)
            ex_tr = np.abs((((L2 - 0.5) - qo[:, 0]) + 0.5) % 1.0 - 0.5)
            ey_tr = np.abs((((L2 - 0.5) - qo[:, 1]) + 0.5) % 1.0 - 0.5)
            bl_lock = int(np.sum((ex_bl < 0.04) & (ey_bl < 0.04)))
            tr_lock = int(np.sum((ex_tr < 0.04) & (ey_tr < 0.04)))
            tl_lock = int(np.sum((ex_bl < 0.04) & (ey_tr < 0.04)))
            br_lock = int(np.sum((ex_tr < 0.04) & (ey_bl < 0.04)))
            print(f'  Orth corner grid locks (<0.04): BL={bl_lock}, TR={tr_lock}, TL={tl_lock}, BR={br_lock}')

    # --- Analyze Tilted Geometry ---
    if len(qt) >= 4:
        th = float(np.median(qt[:, 2]))
        ct, st = math.cos(th), math.sin(th)
        # Rotate tilted centers into (u, v) frame where u = x*ct + y*st, v = -x*st + y*ct
        u = qt[:, 0] * ct + qt[:, 1] * st
        v = -qt[:, 0] * st + qt[:, 1] * ct
        # Pairwise local displacement vectors in (u, v) frame for neighbors within dist 1.45
        tree = cKDTree(np.column_stack([u, v]))
        pairs = tree.query_pairs(1.42, output_type='ndarray')
        if len(pairs):
            du = u[pairs[:, 1]] - u[pairs[:, 0]]
            dv = v[pairs[:, 1]] - v[pairs[:, 0]]
            # Canonicalize sign: du > 0 or (du==0 and dv > 0)
            flip = (du < -0.05) | ((np.abs(du) <= 0.05) & (dv < 0))
            du[flip] = -du[flip]
            dv[flip] = -dv[flip]
            # Bin (du, dv) to 0.04 resolution to find top neighbor vectors
            keys = np.column_stack([np.round(du * 25) / 25, np.round(dv * 25) / 25])
            uniq, cnts = np.unique(keys, axis=0, return_counts=True)
            order = np.argsort(-cnts)
            top_vecs = [(float(uniq[k, 0]), float(uniq[k, 1]), int(cnts[k])) for k in order[:10]]
            print(f'  Tilt local (du,dv) neighbor vectors (in median-th={math.degrees(th):+.2f} deg frame):')
            for dux, dvx, c_v in top_vecs:
                # Also compute exact mean of pairs in that bin
                m_bin = (np.abs(du - dux) < 0.04) & (np.abs(dv - dvx) < 0.04)
                print(f'    ({du[m_bin].mean():+.4f}, {dv[m_bin].mean():+.4f})  count={c_v:3d}  |d|={math.hypot(du[m_bin].mean(), dv[m_bin].mean()):.4f}')

        # Also check global (dx, dy) neighbor vectors in box frame!
        tree_xy = cKDTree(qt[:, :2])
        pxy = tree_xy.query_pairs(1.42, output_type='ndarray')
        if len(pxy):
            dx = qt[pxy[:, 1], 0] - qt[pxy[:, 0], 0]
            dy = qt[pxy[:, 1], 1] - qt[pxy[:, 0], 1]
            flip = (dx < -0.05) | ((np.abs(dx) <= 0.05) & (dy < 0))
            dx[flip] = -dx[flip]
            dy[flip] = -dy[flip]
            keys_xy = np.column_stack([np.round(dx * 25) / 25, np.round(dy * 25) / 25])
            uxy, cxy = np.unique(keys_xy, axis=0, return_counts=True)
            oxy = np.argsort(-cxy)
            print('  Tilt global (dx,dy) top neighbor vectors:')
            for k in oxy[:6]:
                m_bin = (np.abs(dx - uxy[k, 0]) < 0.04) & (np.abs(dy - uxy[k, 1]) < 0.04)
                print(f'    ({dx[m_bin].mean():+.4f}, {dy[m_bin].mean():+.4f})  count={int(cxy[k]):3d}')

        # --- Deep Slip-Line & Sector Dissection for Tilted Core! ---
        # Check for exact unit-contact edges (|du|~1, |dv|<0.06) vs (|dv|~1, |du|<0.06)
        # AND check connected components of rigid-lattice contacts (|du|~1, |dv|<0.08 or |dv|~1, |du|<0.08)!
        n_t = len(qt)
        adj_u = [[] for _ in range(n_t)]  # face-to-face along u
        adj_v = [[] for _ in range(n_t)]  # face-to-face along v
        adj_rigid = [[] for _ in range(n_t)]
        adj_slip = []
        for i, j in pairs:
            du0 = u[j] - u[i]
            dv0 = v[j] - v[i]
            if abs(abs(du0) - 1.0) < 0.06 and abs(dv0) < 0.08:
                adj_u[i].append(j); adj_u[j].append(i)
                adj_rigid[i].append(j); adj_rigid[j].append(i)
            elif abs(abs(dv0) - 1.0) < 0.06 and abs(du0) < 0.08:
                adj_v[i].append(j); adj_v[j].append(i)
                adj_rigid[i].append(j); adj_rigid[j].append(i)
            elif (abs(abs(dv0) - 1.0) < 0.06 and 0.12 <= abs(du0) <= 0.88) or (abs(abs(du0) - 1.0) < 0.06 and 0.12 <= abs(dv0) <= 0.88):
                adj_slip.append((i, j, du0, dv0))
        # Connected components of rigid Z^2 sub-crystals!
        vis = [-1] * n_t
        comps = []
        for s_i in range(n_t):
            if vis[s_i] != -1:
                continue
            cid = len(comps)
            stack = [s_i]
            vis[s_i] = cid
            comp = []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj_rigid[cur]:
                    if vis[nb] == -1:
                        vis[nb] = cid
                        stack.append(nb)
            comps.append(comp)
        comps_sorted = sorted(comps, key=len, reverse=True)
        print(f'  Rigid Z^2 tilted sub-crystal components ({len(comps_sorted)} total): sizes={[len(c) for c in comps_sorted[:12]]}')
        for ci, comp in enumerate(comps_sorted[:8]):
            pts_c = qt[comp]
            uu_c = u[comp]
            vv_c = v[comp]
            th_c = np.degrees(pts_c[:, 2])
            # Check u-mod-1 and v-mod-1 phase of this component
            um = float(np.median(uu_c - np.round(uu_c)))
            vm = float(np.median(vv_c - np.round(vv_c)))
            print(f'    comp#{ci}: sz={len(comp):3d}  mean(x,y)=({pts_c[:,0].mean():+5.2f},{pts_c[:,1].mean():+5.2f})  '
                  f'u=[{uu_c.min():+5.2f},{uu_c.max():+5.2f}] v=[{vv_c.min():+5.2f},{vv_c.max():+5.2f}]  '
                  f'phase(u,v)=({um:+.3f},{vm:+.3f})  th={th_c.mean():+.2f}±{th_c.std():.2f}deg')

        # Also check u-chains (chains connected along u only) and v-chains!
        def get_chains(adj):
            v2 = [-1] * n_t
            chs = []
            for si in range(n_t):
                if v2[si] != -1: continue
                st2 = [si]; v2[si] = len(chs); ch = []
                while st2:
                    c2 = st2.pop(); ch.append(c2)
                    for nb in adj[c2]:
                        if v2[nb] == -1:
                            v2[nb] = len(chs); st2.append(nb)
                chs.append(ch)
            return chs
        uch = get_chains(adj_u)
        vch = get_chains(adj_v)
        print(f'  Face-contact chains: u-chains={len(uch)} (max={max(len(c) for c in uch)}, lens={sorted([len(c) for c in uch], reverse=True)[:12]})')
        print(f'                       v-chains={len(vch)} (max={max(len(c) for c in vch)}, lens={sorted([len(c) for c in vch], reverse=True)[:12]})')

        # Check angle vs radius & polar angle for C4!
        if is_c4_group:
            r = np.hypot(qt[:, 0], qt[:, 1])
            for r0, r1 in [(0, 2.5), (2.5, 5.0), (5.0, 7.5), (7.5, 11.0)]:
                mr = (r >= r0) & (r < r1)
                if np.any(mr):
                    print(f'    Tilt r in [{r0:3.1f},{r1:4.1f}): cnt={int(mr.sum()):3d}  '
                          f'th={np.degrees(qt[mr,2]).mean():+.2f}±{np.degrees(qt[mr,2]).std():.2f}deg')

    # --- Compact ASCII spatial map (grid resolution ~0.65 sq) ---
    # Label: '.' empty, 'O' orth, '0'-'9'/'a'-'z' tilted rigid component id!
    W_grid = int(round(L * 1.4))
    H_grid = W_grid
    canvas = [[' ' for _ in range(W_grid)] for _ in range(H_grid)]
    def to_cell(x, y):
        gx = int(round((x + L2) / L * (W_grid - 1)))
        gy = int(round((L2 - y) / L * (H_grid - 1)))
        return max(0, min(W_grid - 1, gx)), max(0, min(H_grid - 1, gy))

    for x, y, _ in qo:
        gx, gy = to_cell(x, y)
        canvas[gy][gx] = 'O'
    if len(qt) >= 4:
        # Map sorted comp rank -> char
        cid_to_rank = {}
        for rk, comp in enumerate(comps_sorted):
            for idx in comp:
                cid_to_rank[idx] = rk
        chars = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
        for idx, (x, y, _) in enumerate(qt):
            gx, gy = to_cell(x, y)
            rk = cid_to_rank[idx]
            canvas[gy][gx] = chars[rk] if rk < len(chars) else '*'
    print(f'  ASCII Map (O=orth, 0,1,2...=tilted rigid Z^2 components ranked by size):')
    for row in canvas:
        line = ''.join(row).rstrip()
        if line:
            print('   |' + line)


def main():
    csv_path = ROOT / 'optimized-22.061697458093459.csv'
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()}
    df = pd.read_csv(csv_path)
    by_n = {}
    for n, g in df.groupby('n'):
        by_n[int(n)] = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)

    print('########## PART 1: C4 WORLD-RECORD CRYSTALS ##########')
    for n in [157, 209, 240, 273, 308]:
        dissect_one(n, by_n[n], ref.get(n, 0.0), is_c4_group=True)

    print('\n########## PART 2: OBLIQUE / ZERO-DRIFT / RIBBON CRYSTALS ##########')
    for n in [127, 132, 234, 261, 367, 491]:
        dissect_one(n, by_n[n], ref.get(n, 0.0), is_c4_group=False)

    print('\n########## PART 3: TARGET AUDIT ##########')
    # 1) Integer ceilings
    ceil_targets = [133, 242, 274, 309, 345, 383, 384, 425, 466, 468, 513, 560, 605, 609, 660, 708, 713, 768, 819, 825, 884, 938, 945, 1000]
    print('\n--- Integer Ceiling Targets ---')
    for n in ceil_targets:
        q, L, _ = center_packing(by_n[n])
        r = ref.get(n, L)
        m = math.isqrt(n - 1) + 1
        print(f'  n={n:4d} (n%4={n%4}, m={m:2d}, m^2-n={m*m-n:2d})  L_cur={L:.6f}  ref={r:.6f}  dL={L-r:+.6f}')

    # 2) m^2+1 targets
    print('\n--- m^2+1 Targets ---')
    for n in [401, 530, 677, 785, 901]:
        q, L, _ = center_packing(by_n[n])
        r = ref.get(n, L)
        m = math.isqrt(n - 1)
        print(f'  n={n:4d} ({m}^2+1, n%4={n%4})  L_cur={L:.6f}  ref={r:.6f}  L-m={L-m:.6f}')

    # 3) Identify Gobel 45-deg locks across 1..1000
    gobel_45 = []
    clones_8229 = []
    gold_50_350 = []
    for n in range(10, 1001):
        q, L, _ = center_packing(by_n[n])
        r = ref.get(n, L)
        a = np.abs(q[:, 2])
        n_d45 = int(np.sum(np.abs(a - math.pi / 4.0) < math.radians(3.0)))
        n_til = int(np.sum(a >= math.radians(4.0)))
        frac = L - math.floor(L)
        if n_til >= 4 and n_d45 >= 0.75 * n_til and n <= 400:
            gobel_45.append((n, L, r, frac, n_d45, n_til))
        if abs(frac - 0.8229) < 0.008:
            clones_8229.append((n, L, r, frac))
        if 50 <= n <= 350 and L - r <= 0.0005 and frac > 0.001:
            gold_50_350.append((n, L, r, L - r, frac, n_til, n_d45))

    print(f'\n--- Gobel 45-deg locks (n<=400): {len(gobel_45)} found ---')
    print('  ns:', [x[0] for x in gobel_45])
    for x in gobel_45[:30]:
        print(f'    n={x[0]:3d} L={x[1]:.6f} ref={x[2]:.6f} frac={x[3]:.4f} d45={x[4]}/{x[5]}')

    print(f'\n--- 0.8229 clones: {len(clones_8229)} found ---')
    for x in clones_8229:
        print(f'    n={x[0]:3d} L={x[1]:.6f} ref={x[2]:.6f} frac={x[3]:.4f}')

    print(f'\n--- n=50..350 At/Below-Ref (dL<=0.0005, non-square): {len(gold_50_350)} found ---')
    # Check also n=50..350 with L > ref (laggers)
    laggers_50_350 = []
    for n in range(50, 351):
        q, L, _ = center_packing(by_n[n])
        r = ref.get(n, L)
        if L - r > 0.0005:
            laggers_50_350.append((L - r, n, L, r))
    laggers_50_350.sort(reverse=True)
    print(f'  Laggers in 50..350 (dL>0.0005): {len(laggers_50_350)}, top 15: '
          + ', '.join(f'{x[1]}({x[0]:+.4f})' for x in laggers_50_350[:15]))


if __name__ == '__main__':
    main()
