"""X-ray spatial geometry of Top-20 laggers, their ref-matching neighbors, m^2+1 slabs, and DP brick holes."""
from __future__ import annotations
import json, math, os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
sys.path[:0] = [str(Path(__file__).resolve().parent), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
import pandas as pd
from family_bricks import BrickCatalog, rect_bbox, half_extent
from fault_dp_engine import FaultDPEngine

def load_best():
    from audit_board import best_book
    p, score, meta = best_book()
    df = pd.read_csv(p)
    gs, Ls = {}, {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, w, h = rect_bbox(arr)
        q[:, 2] = (q[:, 2] + math.pi / 4) % (math.pi / 2) - math.pi / 4
        gs[int(n)] = q
        Ls[int(n)] = max(w, h)
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()}
    return gs, Ls, ref

def inspect_tilted_bbox(q, L):
    a = q[:, 2]
    h = half_extent(a)
    tilt = np.abs(a) >= 0.035
    if not np.any(tilt):
        return 'NO_TILT'
    t = q[tilt]
    ht = h[tilt]
    x0, x1 = (t[:, 0] - ht).min(), (t[:, 0] + ht).max()
    y0, y1 = (t[:, 1] - ht).min(), (t[:, 1] + ht).max()
    pt = t[t[:, 2] > 0]
    nt = t[t[:, 2] < 0]
    s = f'tilt={len(t)} (+{len(pt)}/-{len(nt)}) box=[{x0:.3f},{x1:.3f}]x[{y0:.3f},{y1:.3f}] wh=({x1-x0:.4f},{y1-y0:.4f})'
    # Check outer orthogonal layers
    orth = q[~tilt]
    if len(orth):
        ox0, ox1 = (orth[:, 0] - 0.5).min(), (orth[:, 0] + 0.5).max()
        oy0, oy1 = (orth[:, 1] - 0.5).min(), (orth[:, 1] + 0.5).max()
        s += f' | orth={len(orth)} box=[{ox0:.2f},{ox1:.2f}]x[{oy0:.2f},{oy1:.2f}]'
    # Also check + and - separate bboxes if both substantial
    if len(pt) >= 10 and len(nt) >= 10:
        hp = half_extent(pt[:, 2]); hn = half_extent(nt[:, 2])
        s += f'\n      +t: [{(pt[:,0]-hp).min():.2f},{(pt[:,0]+hp).max():.2f}]x[{(pt[:,1]-hp).min():.2f},{(pt[:,1]+hp).max():.2f}]'
        s += f' | -t: [{(nt[:,0]-hn).min():.2f},{(nt[:,0]+hn).max():.2f}]x[{(nt[:,1]-hn).min():.2f},{(nt[:,1]+hn).max():.2f}]'
    return s

def main():
    gs, Ls, ref = load_best()

    print('=== 1. m^2+1 SLAB ANATOMY (m=20..31) ===')
    for m in range(20, 32):
        n = m * m + 1
        L = Ls[n]
        r = ref[n]
        print(f'n={n:4d} ({m}^2+1) L={L:.6f} ref={r:.6f} dL={L-r:+.6f}')
        print('  ', inspect_tilted_bbox(gs[n], L))

    print('\n=== 2. TOP 15 LAGGERS vs NEIGHBORS ===')
    top15 = [804, 499, 303, 401, 341, 602, 853, 636, 530, 449, 585, 461, 582, 643, 859]
    for n in top15:
        print(f'\n--- TARGET n={n} (L={Ls[n]:.6f}, ref={ref[n]:.6f}, dL={Ls[n]-ref[n]:+.6f}) ---')
        for k in (n - 2, n - 1, n, n + 1, n + 2):
            if k not in gs:
                continue
            tag = '<<TARGET' if k == n else ('  REF_OK' if Ls[k] - ref.get(k, Ls[k]) < 0.0005 else '  LAG   ')
            print(f'  {tag} n={k:4d} L={Ls[k]:.6f} dL_ref={Ls[k]-ref.get(k,Ls[k]):+.5f} {inspect_tilted_bbox(gs[k], Ls[k])}')

    print('\n=== 3. FAULT-DP VALUE MAP (HIGHEST-LEVERAGE MISSING BRICKS) ===')
    bc = BrickCatalog()
    bc.load()
    dp = FaultDPEngine(bc, K_max=2)
    if hasattr(dp, 'compute_dp_value_map'):
        vmap = dp.compute_dp_value_map(Ls, ref, top_k=30)
        for i, row in enumerate(vmap[:25], 1):
            print(f'  #{i:2d}: {row}')
    else:
        print('  (checking FaultDPEngine methods:', [m for m in dir(dp) if not m.startswith('_')], ')')

    # Also check how close current DP K=0,1,2 gets on top 25 laggers!
    print('\n=== 4. CURRENT FAULT-DP COVERAGE ON TOP-25 LAGGERS ===')
    top25 = [804, 499, 303, 401, 341, 602, 853, 636, 530, 449, 585, 461, 582, 643, 859,
             997, 989, 981, 637, 653, 789, 748, 640, 924, 375]
    for n in top25:
        L = Ls[n]
        r = ref[n]
        m_box = int(math.floor(L))
        f_inc = L - m_box
        f_ref = r - int(math.floor(r))
        S_need = n - m_box * m_box  # surplus over m_box^2!
        # Check DP at f_cap = f_inc - 0.0005 and f_cap = f_ref + 0.0005
        dpt, _, _ = dp.solve_table(m_box, f_inc - 0.0005)
        g0 = int(dpt[0, m_box, m_box, 1, 1])
        g1 = int(dpt[1, m_box, m_box, 1, 1])
        g2 = int(dpt[2, m_box, m_box, 1, 1])
        dpt_r, _, _ = dp.solve_table(m_box, max(0.001, f_ref + 0.0005))
        gr0 = int(dpt_r[0, m_box, m_box, 1, 1])
        gr2 = int(dpt_r[2, m_box, m_box, 1, 1])
        print(f'  n={n:4d} m_box={m_box} S_need={S_need:2d} f_inc={f_inc:.4f} f_ref={f_ref:.4f} | '
              f'DP@(f_inc-.5mm): K0={g0:2d} K1={g1:2d} K2={g2:2d} (gap={S_need-g2:+d}) | '
              f'DP@(f_ref+.5mm): K0={gr0:2d} K2={gr2:2d} (gap={S_need-gr2:+d})')

if __name__ == '__main__':
    main()
