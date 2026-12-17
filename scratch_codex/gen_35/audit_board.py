"""Gen 35 Phase-0 comprehensive gap & structural audit."""
from __future__ import annotations
import json, math, os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
from decimal import Decimal as D

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
sys.path[:0] = [str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
import pandas as pd
from long_ipm import extent
from family_bricks import BrickCatalog

def best_book():
    best_p, best_s, best_m = None, D('Infinity'), None
    for jf in ROOT.glob('optimized-*.json'):
        p = jf.with_suffix('.csv')
        if not p.is_file():
            continue
        m = json.loads(jf.read_text(encoding='utf8'))
        if m.get('valid') != [1000, 1000]:
            continue
        s = max(D(v) for v in m['scores'])
        if s < best_s:
            best_s, best_p, best_m = s, p, m
    return best_p, best_s, best_m

def main():
    p, score, meta = best_book()
    print(f'CURRENT_BEST: {p.name}')
    print(f'SCORES: raw={meta["scores"][0]} pandas={meta["scores"][1]} worse={score}')
    need = float(score - D('22.05'))
    print(f'NEED_FOR_22.05: {need:.9f}')

    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()}
    df = pd.read_csv(p)
    gs, Ls = {}, {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        gs[int(n)] = arr
        Ls[int(n)] = float(extent(arr))

    laggers = []
    tot_gap = 0.0
    zero_gap = 0
    beat_ref = 0
    for n in range(1, 1001):
        m = math.isqrt(n - 1) + 1
        if n == m * m or n not in ref:
            continue
        dL = Ls[n] - ref[n]
        gap = dL / math.sqrt(n)
        if dL < -1e-6:
            beat_ref += 1
        if dL < 1e-4:
            zero_gap += 1
        if gap > 1e-6:
            tot_gap += gap
            a = ((gs[n][:, 2] + math.pi / 4) % (math.pi / 2)) - math.pi / 4
            o = int(np.sum(np.abs(a) < 0.035))
            pt = int(np.sum(a >= 0.035))
            nt = int(np.sum(a <= -0.035))
            d45 = int(np.sum(np.abs(np.abs(a) - math.pi / 4) < 0.035))
            am = math.degrees(float(np.median(np.abs(a[np.abs(a) >= 0.035])))) if (pt + nt) > 0 else 0.0
            laggers.append((gap, n, m, m * m - n, Ls[n], ref[n], dL, o, pt, nt, d45, am))
    laggers.sort(reverse=True)
    print(f'LAG_GROUPS={len(laggers)} | BEAT_REF={beat_ref} | NEAR_OR_BEAT_REF(dL<1e-4)={zero_gap} | TOTAL_REM_GAP={tot_gap:.6f}')
    print(f'TOP_20_GAP={sum(x[0] for x in laggers[:20]):.6f} ({100*sum(x[0] for x in laggers[:20])/need:.1f}% of need)')
    print(f'TOP_60_GAP={sum(x[0] for x in laggers[:60]):.6f} ({100*sum(x[0] for x in laggers[:60])/need:.1f}% of need)')
    print(f'TOP_120_GAP={sum(x[0] for x in laggers[:120]):.6f} ({100*sum(x[0] for x in laggers[:120])/need:.1f}% of need)')
    print('\n--- TOP 45 LAGGERS ---')
    cum = 0.0
    for rank, (gap, n, m, S, L, r, dL, o, pt, nt, d45, am) in enumerate(laggers[:45], 1):
        cum += gap
        L_prev = Ls[n - 1]
        L_next = Ls[n + 1] if n < 1000 else L
        print(f'#{rank:2d} n={n:4d} m={m:2d} S={S:2d} L={L:9.6f} ref={r:9.6f} dL={dL:+.6f} gap={gap:.6f} '
              f'cum={cum:.5f}({100*cum/need:4.1f}%) topo=({o:3d},{pt:3d},{nt:3d}) th={am:4.1f} '
              f'd-={L-L_prev:.4f} d+={L_next-L:.4f}')

    print('\n--- m^2+1 FAMILY (m=15..31) ---')
    for m in range(15, 32):
        n = m * m + 1
        a = ((gs[n][:, 2] + math.pi / 4) % (math.pi / 2)) - math.pi / 4
        o = int(np.sum(np.abs(a) < 0.035))
        pt = int(np.sum(a >= 0.035))
        nt = int(np.sum(a <= -0.035))
        am = math.degrees(float(np.median(np.abs(a[np.abs(a) >= 0.035])))) if (pt + nt) > 0 else 0.0
        r = ref.get(n, Ls[n])
        print(f'n={n:4d} ({m:2d}^2+1) L={Ls[n]:9.6f} ref={r:9.6f} dL={Ls[n]-r:+.6f} L-m={Ls[n]-m:.6f} '
              f'topo=({o:3d},{pt:3d},{nt:3d}) th={am:5.2f}')

    bc = BrickCatalog()
    ok = bc.load()
    print(f'\nBRICK_CATALOG: loaded={ok} shapes={len(bc.by_shape)} bricks={sum(len(v) for v in bc.by_shape.values())}')
    ea = list((ROOT / '.elite_archive').glob('*.npz'))
    print(f'ELITE_ARCHIVE: {len(ea)} group files')

    # Save top-120 laggers json for downstream campaigns
    out = ROOT / 'scratch_codex' / 'gen_35' / 'laggers_top120.json'
    out.write_text(json.dumps([
        dict(rank=i+1, n=x[1], m=x[2], S=x[3], L=x[4], ref=x[5], dL=x[6], gap=x[0],
             topo=[x[7], x[8], x[9]], d45=x[10], theta_deg=x[11])
        for i, x in enumerate(laggers[:120])
    ], indent=2), encoding='utf8')
    print('Wrote', out.name)

if __name__ == '__main__':
    main()
