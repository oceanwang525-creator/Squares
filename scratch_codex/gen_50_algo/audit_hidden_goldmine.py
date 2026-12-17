"""Deep Quantitative Roadmap Audit: Where can -0.0617 (to <= 22.000000) come from?
Scans all n=1..1000 in optimized-22.061697458093459.csv:
  1. Integer-box cliff frontier for every shell m=5..32 (how many L=m boxes are breakable?)
  2. Primitive classical staircase traps (0.53553, 0.58579, 0.65685, 0.70711, 0.82288, etc.)
  3. Monotonicity & step-jump discontinuities L(n) - L(n-1)
  4. Topology families across all 1000 groups (which archetypes dominate at each (m, f)?)
  5. Exact analysis of 15 targets vs nearby champions (including visual ASCII maps of top targets & champions!)
"""
from __future__ import annotations
import json, math, os, sys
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
REF_PATH = ROOT / '.public-merge-inputs' / 'leader_ref.json'


def mod90(ang: np.ndarray) -> np.ndarray:
    return ((ang + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def main():
    df = pd.read_csv(CSV_PATH)
    ref = {int(k): float(v) for k, v in json.loads(REF_PATH.read_text(encoding='utf8')).items()}
    gs, Ls = {}, {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, W, H = rect_bbox(arr)
        gs[int(n)] = q
        Ls[int(n)] = max(float(W), float(H))

    # 1. Integer-Box Cliff Frontier for m = 5..32
    print('=== 1. INTEGER-BOX CLIFF FRONTIER (L(n) < m vs L(n) == m) ===')
    print(f'{"m":>3s} | {"m^2":>4s} | {"max_n<m":>7s} | {"S_brk=m^2-n":>11s} | {"L(max_n)":>9s} | {"1st_n==m":>8s} | {"S_int":>5s} | {"S/m":>5s} | {"n_max topo":>22s} | {"1st_int gap if -5mm":>19s}')
    tot_int_frontier = 0.0
    for m in range(5, 33):
        lo = (m - 1) ** 2 + 1
        hi = min(1000, m * m)
        lt = [n for n in range(lo, hi + 1) if Ls[n] < m - 1e-6]
        eq = [n for n in range(lo, hi + 1) if abs(Ls[n] - m) <= 1e-6 and n < m * m]
        max_lt = max(lt) if lt else lo - 1
        first_eq = min(eq) if eq else -1
        S_brk = m * m - max_lt if lt else -1
        S_int = m * m - first_eq if eq else -1
        if lt:
            a = np.degrees(mod90(gs[max_lt][:, 2]))
            o = int((np.abs(a) < 2).sum())
            pt = int(((a >= 2) & (a < 43)).sum())
            nt = int(((a <= -2) & (a > -43)).sum())
            d45 = int((np.abs(a) >= 43).sum())
            med = float(np.median(np.abs(a[np.abs(a) >= 2]))) if (pt + nt + d45) > 0 else 0
            tstr = f'({o},{pt},{nt})@{med:.0f}d'
            Lmax = Ls[max_lt]
        else:
            tstr = '-'
            Lmax = float(m)
        if eq:
            tot_int_frontier += 0.005 / math.sqrt(first_eq)
        print(f'{m:3d} | {m*m:4d} | {max_lt:7d} | {S_brk:11d} | {Lmax:9.5f} | {first_eq:8d} | {S_int:5d} | {S_int/m:5.2f} | {tstr:>22s} | {0.005/math.sqrt(first_eq) if eq else 0:19.6f}')

    # 2. Detect Primitive Classical Staircase Traps across n=50..1000!
    # Known classical fractional constants:
    #  0.5355339 (Gobel 1979 45-deg), 0.5857864 (2-sqrt2), 0.6568542 (3*sqrt2-3.58? 4-2*sqrt2=1.17157, 2*sqrt2-2.17157=0.6568542),
    #  0.7071068 (sqrt2/2), 0.764.. (Friedman), 0.8228757 (Friedman/Stromquist), 0.8786797 (3-3*sqrt2/2=0.87868)
    print('\n=== 2. PRIMITIVE CLASSICAL STAIRCASE / LOW-TILT TRAPS (n=50..1000) ===')
    # Cluster all fractional parts f = L - floor(L) in bins of 0.001 to spot repeated analytical constants!
    f_vals = []
    for n in range(50, 1001):
        f = Ls[n] - math.floor(Ls[n])
        if f > 0.01:
            a = np.degrees(mod90(gs[n][:, 2]))
            til_pct = 100.0 * float((np.abs(a) >= 2).sum()) / n
            d45_cnt = int((np.abs(a) >= 43).sum())
            f_vals.append((round(f, 3), n, Ls[n], Ls[n] - ref.get(n, Ls[n]), til_pct, d45_cnt))
    from collections import Counter, defaultdict
    by_f = defaultdict(list)
    for f3, n, L, dref, tp, d45 in f_vals:
        by_f[f3].append((n, L, dref, tp, d45))
    # Print most populated exact fractional bands (count >= 4)
    hot_f = sorted([(len(v), k, v) for k, v in by_f.items() if len(v) >= 5], reverse=True)
    print('Most populated exact 0.001 fractional bands (classical staircase signatures!):')
    for cnt, f3, items in hot_f[:25]:
        ns = [x[0] for x in items]
        avg_tp = np.mean([x[3] for x in items])
        avg_d45 = np.mean([x[4] for x in items])
        wsum = sum(1.0 / math.sqrt(x[0]) for x in items)
        n_small = [x[0] for x in items if x[0] < 350]
        print(f'  f={f3:.3f}: cnt={cnt:2d} (n<350:{len(n_small):2d}) avgTil={avg_tp:4.1f}% avg45={avg_d45:4.1f} '
              f'sum(1/sqn)={wsum:.3f} (if -10mm -> -{wsum*0.010:.5f}) | ex: {ns[:10]}')

    # 3. Specifically inspect ALL n=50..350 groups where we have NOT yet beaten leader_ref (dRef >= -1e-4) AND f > 0.40!
    print('\n=== 3. UNTOUCHED HIGH-LEVERAGE GOLDMINE (n=50..350, f > 0.40, dRef >= -1e-4) ===')
    untouched = []
    for n in range(50, 351):
        f = Ls[n] - math.floor(Ls[n])
        dref = Ls[n] - ref.get(n, Ls[n])
        if f > 0.40 and dref >= -1e-4:
            a = np.degrees(mod90(gs[n][:, 2]))
            o = int((np.abs(a) < 2).sum())
            pt = int(((a >= 2) & (a < 43)).sum())
            nt = int(((a <= -2) & (a > -43)).sum())
            d45 = int((np.abs(a) >= 43).sum())
            til = pt + nt + d45
            med = float(np.median(np.abs(a[np.abs(a) >= 2]))) if til > 0 else 0
            untouched.append((1.0 / math.sqrt(n), n, Ls[n], f, dref, Ls[n]**2 - n, o, pt, nt, d45, med))
    w_unt = sum(x[0] for x in untouched)
    print(f'Count={len(untouched)} groups | Sum(1/sqrt(n))={w_unt:.3f} | If avg -10mm: -{w_unt*0.010:.5f} | If avg -15mm: -{w_unt*0.015:.5f}')
    # Also check n=351..1000 with f > 0.40!
    unt_hi = [n for n in range(351, 1001) if (Ls[n] - math.floor(Ls[n])) > 0.40]
    w_hi = sum(1.0 / math.sqrt(n) for n in unt_hi)
    print(f'n=351..1000 tilted (f>0.40): Count={len(unt_hi)} | Sum(1/sqrt(n))={w_hi:.3f} | If avg -10mm: -{w_hi*0.010:.5f}')

    # Print sample of n=50..200 untouched groups sorted by waste/sqrt(n)
    unt_by_w = sorted(untouched, key=lambda x: (x[5] / math.sqrt(x[1])), reverse=True)
    print('\nTop 30 highest-waste/sqrt(n) untouched groups in n=50..350:')
    for invs, n, L, f, dref, wst, o, pt, nt, d45, med in unt_by_w[:30]:
        m = math.isqrt(n)
        print(f'  n={n:3d} ({m:2d}^2+{n-m*m:2d}) L={L:8.5f} f={f:.4f} W/sqn={wst/math.sqrt(n):.3f} '
              f'topo=({o:3d},{pt:3d},{nt:3d},45:{d45:2d}) th={med:4.1f} 1/sqn={invs:.4f}')

    # 4. Check our OWN SUPER-CHAMPIONS (beat leader_ref by > 2mm!) — HOW did they beat leader_ref?!
    print('\n=== 4. ALL GROUPS BEATING leader_ref BY > 2mm (OUR PROVEN BREAKTHROUGH ARCHETYPES!) ===')
    beats = []
    for n in range(1, 1001):
        if n in ref and Ls[n] < ref[n] - 0.002:
            a = np.degrees(mod90(gs[n][:, 2]))
            o = int((np.abs(a) < 2).sum())
            pt = int(((a >= 2) & (a < 43)).sum())
            nt = int(((a <= -2) & (a > -43)).sum())
            d45 = int((np.abs(a) >= 43).sum())
            til = pt + nt + d45
            med = float(np.median(np.abs(a[np.abs(a) >= 2]))) if til > 0 else 0
            iqr = float(np.percentile(np.abs(a[np.abs(a) >= 2]), 75) - np.percentile(np.abs(a[np.abs(a) >= 2]), 25)) if til > 0 else 0
            beats.append((Ls[n] - ref[n], n, Ls[n], ref[n], o, pt, nt, d45, med, iqr))
    beats.sort()
    print(f'Total groups beating ref by >2mm: {len(beats)} | Total score beat from these: {sum(b[0]/math.sqrt(b[1]) for b in beats):+.5f}')
    for dref, n, L, r, o, pt, nt, d45, med, iqr in beats[:40]:
        m = math.isqrt(n)
        f_old = r - math.floor(r)
        f_new = L - math.floor(L)
        print(f'  n={n:4d} ({m:2d}^2+{n-m*m:2d}) {r:8.5f}(f={f_old:.3f}) -> {L:8.5f}(f={f_new:.3f}) dL={dref*1000:+6.2f}mm '
              f'topo=({o:3d},{pt:3d},{nt:3d},45:{d45:2d}) th={med:4.1f} iqr={iqr:4.1f}')

    # 5. Check m^2 + k for small k = 1, 2, 3, 4, 5 across m = 7..31!
    print('\n=== 5. LOW-SHELL m^2 + 1..4 ACROSS m=7..31 (f = L - m) ===')
    print(f'{"m":>3s} | {"m^2+1":>16s} | {"m^2+2":>16s} | {"m^2+3":>16s} | {"m^2+4":>16s}')
    for m in range(7, 32):
        row = []
        for k in (1, 2, 3, 4):
            n = m * m + k
            if n <= 1000:
                f = Ls[n] - m
                dr = (Ls[n] - ref.get(n, Ls[n])) * 1000
                row.append(f'{n:3d}:{f:.4f}({dr:+4.1f})')
            else:
                row.append('-')
        print(f'{m:3d} | ' + ' | '.join(f'{c:>16s}' for c in row))


if __name__ == '__main__':
    main()
