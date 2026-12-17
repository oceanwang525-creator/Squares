"""Scan ALL 258 lagging groups for Fault-DP K=0..2 coverage, exact overlap pen0, and harvestable missing bricks."""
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
from family_bricks import BrickCatalog, rect_bbox, sat_max_overlap, sat_total_penalty
from fault_dp_engine import FaultDPEngine
from audit_board import best_book

def main():
    p, score, meta = best_book()
    df = pd.read_csv(p)
    gs, Ls = {}, {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, w, h = rect_bbox(arr)
        gs[int(n)] = q
        Ls[int(n)] = max(w, h)
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()}

    bc = BrickCatalog()
    bc.load()
    # First check if current best book has new bricks not yet in catalog!
    before_shapes = len(bc.by_shape)
    before_bricks = sum(len(v) for v in bc.by_shape.values())
    print(f'Catalog loaded: {before_shapes} shapes, {before_bricks} bricks')

    dp = FaultDPEngine(bc, K_max=2)
    hits_k0, hits_k1, hits_k2 = [], [], []
    for n in range(20, 1001):
        m_sq = math.isqrt(n - 1) + 1
        if n == m_sq * m_sq or n not in ref:
            continue
        L = Ls[n]
        r = ref[n]
        gap = (L - r) / math.sqrt(n)
        if gap <= 1e-5:
            continue
        m_box = int(math.floor(L))
        f_inc = L - m_box
        S_need = n - m_box * m_box
        if S_need <= 0:
            continue
        f_try = f_inc - 0.0005
        if f_try <= 0.01:
            continue
        dpt, par, A_ref = dp.solve_table(m_box, f_try)
        g0, g1, g2 = int(dpt[0, m_box, m_box, 1, 1]), int(dpt[1, m_box, m_box, 1, 1]), int(dpt[2, m_box, m_box, 1, 1])
        if g0 >= S_need:
            hits_k0.append((gap, n, m_box, S_need, f_inc, r - int(math.floor(r)), g0))
        elif g1 >= S_need:
            hits_k1.append((gap, n, m_box, S_need, f_inc, r - int(math.floor(r)), g1))
        elif g2 >= S_need:
            hits_k2.append((gap, n, m_box, S_need, f_inc, r - int(math.floor(r)), g2))

    hits_k0.sort(reverse=True)
    hits_k1.sort(reverse=True)
    hits_k2.sort(reverse=True)
    print(f'\nDP COVERAGE AT f_inc - 0.5mm:')
    print(f'  K=0 (ZERO-OVERLAP?): {len(hits_k0)} groups, total_gap={sum(x[0] for x in hits_k0):.6f}')
    for x in hits_k0[:20]:
        print(f'    K0 n={x[1]:4d} m={x[2]} S={x[3]:2d} f_inc={x[4]:.4f} f_ref={x[5]:.4f} gap={x[0]:.6f}')
    print(f'  K=1 (1-KISS):        {len(hits_k1)} groups, total_gap={sum(x[0] for x in hits_k1):.6f}')
    for x in hits_k1[:25]:
        print(f'    K1 n={x[1]:4d} m={x[2]} S={x[3]:2d} f_inc={x[4]:.4f} f_ref={x[5]:.4f} gap={x[0]:.6f}')
    print(f'  K=2 (2-KISS):        {len(hits_k2)} groups, total_gap={sum(x[0] for x in hits_k2):.6f}')
    for x in hits_k2[:25]:
        print(f'    K2 n={x[1]:4d} m={x[2]} S={x[3]:2d} f_inc={x[4]:.4f} f_ref={x[5]:.4f} gap={x[0]:.6f}')

    # Inspect actual reconstructed seeds for top 8 K0/K1/K2 hits!
    print('\n--- INSPECTING ACTUAL DP SEEDS FOR TOP HITS ---')
    sample_ns = [x[1] for x in (hits_k0[:4] + hits_k1[:6] + hits_k2[:4])]
    for n in sample_ns:
        cands = dp.generate_dp_seeds(n, Ls[n], max_seeds=6)
        print(f'  n={n:4d} L={Ls[n]:.6f} ref={ref[n]:.6f} -> {len(cands)} DP seeds:')
        for idx, c in enumerate(cands[:4]):
            # check tuple layout
            if isinstance(c, tuple):
                L0, arr, mask, pen0, tag = c[:5]
                ov = sat_max_overlap(arr)
                q_c, w_c, h_c = rect_bbox(arr)
                print(f'    [{idx}] tag={tag} N={len(arr)} L0={L0:.6f} bbox={max(w_c,h_c):.6f} max_ov={ov:.5f} pen0={pen0:.5f} mask_free={int(mask.sum())}')

if __name__ == '__main__':
    main()
