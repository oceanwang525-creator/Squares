"""Phase 0c: waste law W(k, t) = L^2 - n for tilted groups; find outliers vs the cross-shell trend.

If the best families obey W ~ k * w(t), groups far above the robust trend are stuck in a weaker
family (opportunity), groups far below are 'family breakthroughs' worth transplanting.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scratch_codex' / 'gen_35')]
import cert_publish as cp  # noqa: E402
import numpy as np  # noqa: E402

OUT = ROOT / 'scratch_opus' / 'phase0'


def main():
    cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    rec = []
    for n in range(100, 1001):
        k = math.isqrt(n)
        j = n - k * k
        if j == 0:
            continue
        L, R = bm.Ls[n], bm.ref[n]
        best = min(L, R)
        if abs(best - round(best)) < 1e-9:
            continue  # integer for both -> not a tilted group
        t = j / (2 * k + 1)
        rec.append(dict(n=n, k=k, j=j, t=t, L=L, R=R, W=L * L - n, WR=R * R - n, wk=(L * L - n) / k,
                        wkR=(R * R - n) / k))
    # robust trend: for each record, median of wk among records with |t - t0| < 0.04 and |k-k0| <= 4 (excluding itself)
    T = np.array([r['t'] for r in rec]); K = np.array([r['k'] for r in rec])
    WK = np.array([min(r['wk'], r['wkR']) for r in rec])
    for i, r in enumerate(rec):
        m = (np.abs(T - r['t']) < 0.05) & (np.abs(K - r['k']) <= 5)
        m[i] = False
        if m.sum() >= 4:
            base = float(np.quantile(WK[m], 0.25))
        else:
            base = float('nan')
        r['trend_wk'] = base
        exW = r['W'] - base * r['k']  # excess waste vs lower-quartile neighbourhood
        r['excess_W'] = exW
        r['excess_dL'] = exW / (2 * r['L'])
        r['excess_gain'] = r['excess_dL'] / math.sqrt(r['n'])
        exR = r['WR'] - base * r['k']
        r['excess_gain_R'] = exR / (2 * r['R']) / math.sqrt(r['n'])
    # table: W/k by t-bin and k-bin
    print('W/k (ours) by t-bin (rows) and k-bin (cols):')
    kb = [(10, 13), (14, 17), (18, 21), (22, 25), (26, 28), (29, 31)]
    print('t\\k   ' + ' '.join(f'{a:>2}-{b:<2}  ' for a, b in kb))
    for tb in np.arange(0, 0.7, 0.05):
        cells = []
        for a, b in kb:
            v = [r['wk'] for r in rec if tb <= r['t'] < tb + 0.05 and a <= r['k'] <= b]
            cells.append(f'{np.median(v):6.3f}({len(v):2d})' if v else '     -    ')
        print(f'{tb:.2f}  ' + ' '.join(cells))
    good = [r for r in rec if not math.isnan(r['trend_wk'])]
    good.sort(key=lambda r: -r['excess_gain'])
    print('\nTop excess-waste outliers (ours above neighbourhood lower-quartile law):')
    for r in good[:40]:
        print(f"  n={r['n']:4d} k={r['k']} j={r['j']:2d} t={r['t']:.2f} L={r['L']:.6f} R={r['R']:.6f} W/k={r['wk']:.3f} trend={r['trend_wk']:.3f} "
              f"excess_dL={1000*r['excess_dL']:.2f}mm gain~{r['excess_gain']:.6f} leader_excess_gain={r['excess_gain_R']:.6f}")
    tot = sum(max(0, r['excess_gain']) for r in good)
    totR = sum(max(0, r['excess_gain_R']) for r in good)
    print(f'\nsum positive excess (ours) = {tot:.6f}; (leader) = {totR:.6f}; groups={len(good)}')
    best = sorted(good, key=lambda r: r['excess_gain'])[:20]
    print('\nFamily breakthroughs (ours far BELOW neighbourhood law):')
    for r in best:
        print(f"  n={r['n']:4d} k={r['k']} j={r['j']:2d} t={r['t']:.2f} W/k={r['wk']:.3f} trend={r['trend_wk']:.3f} excess_dL={1000*r['excess_dL']:+.2f}mm")
    (OUT / 'waste_law.json').write_text(json.dumps(rec), encoding='utf8')


if __name__ == '__main__':
    main()
