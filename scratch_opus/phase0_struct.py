"""Phase 0b: structural signatures of lead / tie / lag groups (n >= 200, non-integer L), read-only.

For each tilted group: grains (tilt clusters), |tilt|, orth fraction, waste L^2-n, f, gap vs leader.
Also: integer cliffs vs leader, per-shell waste of ours vs leader, j = n - k^2 position effects.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scratch_codex' / 'gen_35')]
import cert_publish as cp  # noqa: E402
import numpy as np  # noqa: E402
from phase0_audit import tilt_profile  # noqa: E402

OUT = ROOT / 'scratch_opus' / 'phase0'


def main():
    cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    rows = []
    for n in range(200, 1001):
        L, R = bm.Ls[n], bm.ref[n]
        if abs(L - round(L)) < 1e-9 and abs(R - round(R)) < 1e-9:
            continue
        k = int(math.isqrt(n))
        o, d45, oth, grains = tilt_profile(bm.gs[n])
        a = np.degrees(np.mod(bm.gs[n][:, 2], np.pi / 2))
        s = np.where(a > 45.0, a - 90.0, a)
        tilted = (np.abs(s) > 1e-4) & (np.abs(np.abs(s) - 45.0) > 1e-4)
        mag = float(np.median(np.abs(s[tilted]))) if tilted.any() else 0.0
        big = [g for g in grains if g[1] >= 0.05 * n]
        signs = {int(np.sign(g[0])) for g in big if abs(g[0]) > 0.05}
        gap = (L - R) / math.sqrt(n)
        rows.append(dict(n=n, k=k, j=n - k * k, L=L, R=R, f=L - math.floor(L + 1e-12), gap=gap,
                         cls='lag' if gap > 1e-12 else ('lead' if gap < -1e-12 else 'tie'),
                         orth_frac=o / n, d45=d45, n_grains=len(big), dual_sign=len(signs) >= 2,
                         tilt_med_deg=mag, waste=L * L - n, ref_waste=R * R - n))
    by = defaultdict(list)
    for r in rows:
        by[r['cls']].append(r)
    print(f"tilted groups n>=200: {len(rows)}  lag={len(by['lag'])} tie={len(by['tie'])} lead={len(by['lead'])}")
    for c in ('lag', 'tie', 'lead'):
        rr = by[c]
        if not rr:
            continue
        print(f"[{c}] mean orth_frac={np.mean([r['orth_frac'] for r in rr]):.3f} grains={np.mean([r['n_grains'] for r in rr]):.2f} "
              f"dual_sign={np.mean([r['dual_sign'] for r in rr]):.2f} tilt_med={np.median([r['tilt_med_deg'] for r in rr]):.2f}deg "
              f"f_med={np.median([r['f'] for r in rr]):.3f} d45>0={np.mean([r['d45']>0 for r in rr]):.2f}")
    # gap by f-bucket and by j/k position
    print('\nlag by f bucket (n>=350):')
    for lo in np.arange(0.5, 1.0, 0.05):
        rr = [r for r in rows if r['n'] >= 350 and lo <= r['f'] < lo + 0.05]
        if rr:
            g = [max(0, r['gap']) for r in rr]
            print(f"  f in [{lo:.2f},{lo+0.05:.2f}): groups={len(rr):3d} lag_sum={sum(g):.6f} mean_lag_mm={1000*np.mean([max(0,r['L']-r['R']) for r in rr]):.3f} "
                  f"lead_sum={sum(min(0,r['gap']) for r in rr):.6f}")
    print('\nlag by relative position t=j/(2k+1) (n>=350):')
    for lo in np.arange(0, 1.0, 0.1):
        rr = [r for r in rows if r['n'] >= 350 and lo <= r['j'] / (2 * r['k'] + 1) < lo + 0.1]
        if rr:
            print(f"  t in [{lo:.1f},{lo+0.1:.1f}): groups={len(rr):3d} lag_sum={sum(max(0,r['gap']) for r in rr):.6f} "
                  f"mean_dL_mm={1000*np.mean([r['L']-r['R'] for r in rr]):+.3f} tie={sum(r['cls']=='tie' for r in rr)}")
    print('\nwaste ours vs leader per shell (tilted only):')
    for k in range(14, 32):
        rr = [r for r in rows if r['k'] == k]
        if rr:
            print(f"  k={k:2d} groups={len(rr):2d} waste_ours={np.mean([r['waste'] for r in rr]):6.2f} waste_ref={np.mean([r['ref_waste'] for r in rr]):6.2f} "
                  f"lag_sum={sum(max(0,r['gap']) for r in rr):.6f} lead_sum={sum(min(0,r['gap']) for r in rr):.6f} ties={sum(r['cls']=='tie' for r in rr)}")
    # integer cliff detail
    print('\ncliffs where leader is non-integer and we are integer, or vice versa:')
    for n in range(2, 1001):
        L, R = bm.Ls[n], bm.ref[n]
        li, ri = abs(L - round(L)) < 1e-9, abs(R - round(R)) < 1e-9
        if li != ri:
            print(f"  n={n} ours={L:.9f} leader={R:.9f} gap={(L-R)/math.sqrt(n):+.6f}")
    # largest leads (what works)
    print('\nlargest leads (n>=200):')
    for r in sorted(rows, key=lambda r: r['gap'])[:25]:
        print(f"  n={r['n']} f={r['f']:.4f} dL={1000*(r['L']-r['R']):+.3f}mm gap={r['gap']:+.6f} orth={r['orth_frac']:.2f} grains={r['n_grains']} dual={r['dual_sign']} tilt={r['tilt_med_deg']:.2f}")
    (OUT / 'struct_rows.json').write_text(json.dumps(rows), encoding='utf8')


if __name__ == '__main__':
    main()
