"""Phase 0 forensic audit of the current best book (read-only).

Loads the best dual-certified book through the official cache (no judge re-runs, no writes),
then reports: score decomposition, shell/f heat-map, integer cliffs vs leader_ref, monotone
deletion violations, local "dent" anomalies, top leader gaps with grain/tilt pathology.
Outputs scratch_opus/phase0/audit.json + audit.md.
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scratch_codex' / 'gen_35')]
import cert_publish as cp  # noqa: E402  (sets sys.path for numpy/pandas/mpmath)
import numpy as np  # noqa: E402

OUT = ROOT / 'scratch_opus' / 'phase0'
OUT.mkdir(parents=True, exist_ok=True)


def tilt_profile(P: np.ndarray):
    """Angles are RADIANS (official metric uses math.cos(angle)). Reduce mod pi/2 into (-45, 45] deg;
    orth / 45 / other tilt; cluster tilts into grains (0.75 deg gap)."""
    a = np.degrees(np.mod(P[:, 2], np.pi / 2))          # [0, 90)
    s = np.where(a > 45.0, a - 90.0, a)                  # (-45, 45]
    orth = np.abs(s) < 1e-4
    d45 = np.abs(np.abs(s) - 45.0) < 1e-4
    other = ~(orth | d45)
    tilts = np.sort(s[other])
    grains = []
    if tilts.size:
        start = tilts[0]
        cnt = 1
        for t in tilts[1:]:
            if t - start > 0.75:
                grains.append((round(float(start), 2), cnt))
                start, cnt = t, 1
            else:
                cnt += 1
        grains.append((round(float(start), 2), cnt))
    grains.sort(key=lambda g: -g[1])
    return int(orth.sum()), int(d45.sum()), int(other.sum()), grains[:6]


def main():
    t0 = time.time()
    cp.CertifiedBookManager._append_cache = lambda self, d: None  # strictly read-only
    bm = cp.CertifiedBookManager()
    Ls = np.array([bm.Ls[n] for n in range(1, 1001)])
    ref = np.array([bm.ref[n] for n in range(1, 1001)])
    N = np.arange(1, 1001)
    sq = np.sqrt(N)
    contrib = Ls / sq - 1.0
    ref_contrib = ref / sq - 1.0
    total = float(contrib.sum())
    print(f'book={bm.path.name} worse={bm.worse_score} recomputed_total={total:.12f} (load {time.time()-t0:.1f}s)')
    is_int = np.abs(Ls - np.round(Ls)) < 1e-9
    res = {'book': bm.path.name, 'worse_score': str(bm.worse_score), 'total': total,
           'leader_total': float(ref_contrib.sum())}

    # ---- 1. decomposition by n-range and by shell
    ranges = [(1, 49), (50, 99), (100, 199), (200, 349), (350, 499), (500, 749), (750, 1000)]
    dec = []
    for a, b in ranges:
        s = slice(a - 1, b)
        g = (Ls[s] - ref[s]) / sq[s]
        dec.append(dict(range=f'{a}-{b}', count=b - a + 1, score=float(contrib[s].sum()),
                        integer_groups=int(is_int[s].sum()),
                        int_score=float(contrib[s][is_int[s]].sum()),
                        tilt_score=float(contrib[s][~is_int[s]].sum()),
                        lag_pos=float(g[g > 0].sum()), lead_neg=float(g[g < 0].sum()),
                        n_lag=int((g > 1e-12).sum()), n_lead=int((g < -1e-12).sum())))
    res['ranges'] = dec

    shells = []
    for k in range(1, 32):
        lo, hi = k * k, min((k + 1) ** 2 - 1, 1000)
        if lo > 1000:
            break
        idx = np.arange(lo, hi + 1) - 1
        ints = idx[is_int[idx]]
        nonint = idx[~is_int[idx]]
        # cliff: first n in (k^2, (k+1)^2) with L == k+1
        cl = [int(i + 1) for i in idx if i + 1 > lo and abs(Ls[i] - (k + 1)) < 1e-9]
        cliff = min(cl) if cl else None
        rcl = [int(i + 1) for i in idx if i + 1 > lo and abs(ref[i] - (k + 1)) < 1e-9]
        rcliff = min(rcl) if rcl else None
        shells.append(dict(k=k, n_lo=lo, n_hi=hi, score=float(contrib[idx].sum()),
                           int_score=float(contrib[ints].sum()) if ints.size else 0.0,
                           tilt_score=float(contrib[nonint].sum()) if nonint.size else 0.0,
                           cliff_n=cliff, leader_cliff_n=rcliff,
                           n_tilted=int(nonint.size - (1 if (lo - 1) in nonint else 0)),
                           lag=float(((Ls[idx] - ref[idx]) / sq[idx]).clip(min=0).sum())))
    res['shells'] = shells

    # ---- 2. f = L - floor(L) histogram for non-integer groups (weighted by contribution)
    f = Ls - np.floor(Ls + 1e-12)
    bins = np.linspace(0, 1, 21)
    fh = []
    for i in range(20):
        msk = (~is_int) & (f >= bins[i]) & (f < bins[i + 1])
        fh.append(dict(f_lo=round(float(bins[i]), 2), count=int(msk.sum()), score=float(contrib[msk].sum())))
    res['f_hist'] = fh
    classics = {'0.5355(Gobel?)': 0.53553390593, '0.5858(2-sqrt2)': 0.58578643763, '0.6569': 0.65685424949,
                '0.7071(1/sqrt2)': 0.70710678119, '0.8229': 0.82287565553, '0.8787': 0.87867965644}
    trap = {}
    for name, c in classics.items():
        hits = [int(n) for n in N if (not is_int[n - 1]) and abs(f[n - 1] - c) < 2e-6]
        trap[name] = hits
    res['classic_traps'] = trap

    # ---- 3. deletion monotonicity: L(n) <= min_{j>n} L(j)
    suffix_min = np.minimum.accumulate(Ls[::-1])[::-1]
    viol = []
    for i in range(999):
        m = suffix_min[i + 1]
        if Ls[i] > m + 1e-12:
            viol.append(dict(n=i + 1, L=float(Ls[i]), better_from=int(i + 2 + np.argmin(Ls[i + 1:])),
                             dL=float(Ls[i] - m), gain=float((Ls[i] - m) / sq[i])))
    res['monotone_violations'] = viol

    # ---- 4. local dents: compare L(n) to linear interpolation of non-integer neighbours in shell
    dents = []
    for k in range(2, 32):
        lo, hi = k * k + 1, min((k + 1) ** 2 - 1, 1000)
        ns = [n for n in range(lo, hi + 1) if not is_int[n - 1]]
        for j in range(1, len(ns) - 1):
            a, n, b = ns[j - 1], ns[j], ns[j + 1]
            if b - a > 4:
                continue
            interp = Ls[a - 1] + (Ls[b - 1] - Ls[a - 1]) * (n - a) / (b - a)
            d = Ls[n - 1] - interp
            if d > 0:
                dents.append(dict(n=n, k=k, dent=float(d), dent_score=float(d / sq[n - 1])))
    dents.sort(key=lambda x: -x['dent_score'])
    res['dents_top'] = dents[:60]
    res['dents_total'] = float(sum(d['dent_score'] for d in dents))

    # ---- 5. leader gap table
    gap = (Ls - ref) / sq
    order = np.argsort(-gap)
    top = []
    for i in order[:60]:
        n = int(i + 1)
        if gap[i] <= 0:
            break
        o, d45, oth, grains = tilt_profile(bm.gs[n])
        top.append(dict(n=n, L=float(Ls[i]), ref=float(ref[i]), dL_mm=float((Ls[i] - ref[i]) * 1000),
                        gap=float(gap[i]), f=float(f[i]), orth=o, d45=d45, tilt=oth, grains=grains))
    res['leader_gap_top'] = top
    res['leader_gap_pos_total'] = float(gap[gap > 0].sum())
    res['leader_gap_neg_total'] = float(gap[gap < 0].sum())
    res['n_lag'] = int((gap > 1e-12).sum())
    res['n_lead'] = int((gap < -1e-12).sum())
    res['n_tie'] = int((np.abs(gap) <= 1e-12).sum())

    # ---- 6. Shell-level "waste" model W(n) = L^2 - n for tilted groups, per shell stats
    W = Ls ** 2 - N
    res['waste_by_shell'] = [dict(k=s['k'], tilted_waste_mean=float(np.mean(W[[n - 1 for n in range(s['n_lo'] + 1, s['n_hi'] + 1) if not is_int[n - 1]]])) if s['n_tilted'] else None)
                             for s in shells]

    # ---- 7. potential: what if every lagging group matched leader + every cliff moved to leader cliff
    res['potential_match_leader'] = float(gap[gap > 0].sum())

    (OUT / 'audit.json').write_text(json.dumps(res, indent=1), encoding='utf8')

    # ---- markdown digest
    L = []
    L.append(f"# Phase 0 audit — {bm.path.name}\n")
    L.append(f"- worse-mode score `{bm.worse_score}`; recomputed sum `{total:.9f}`; leader_ref total `{res['leader_total']:.9f}`")
    L.append(f"- vs leader: lag groups {res['n_lag']} (sum {res['leader_gap_pos_total']:.6f}), lead groups {res['n_lead']} (sum {res['leader_gap_neg_total']:.6f}), ties {res['n_tie']}")
    L.append(f"- monotone deletion violations: {len(viol)}; dent total {res['dents_total']:.6f}\n")
    L.append('## By n-range\n\n| range | score | int groups | int score | tilt score | lag+ | lead- | #lag | #lead |\n|---|---|---|---|---|---|---|---|---|')
    for d in dec:
        L.append(f"| {d['range']} | {d['score']:.5f} | {d['integer_groups']} | {d['int_score']:.5f} | {d['tilt_score']:.5f} | {d['lag_pos']:.6f} | {d['lead_neg']:.6f} | {d['n_lag']} | {d['n_lead']} |")
    L.append('\n## Shells (k^2 .. (k+1)^2-1)\n\n| k | score | int score | tilt score | cliff n (ours) | cliff n (leader) | lag |\n|---|---|---|---|---|---|---|')
    for s in shells:
        L.append(f"| {s['k']} | {s['score']:.5f} | {s['int_score']:.5f} | {s['tilt_score']:.5f} | {s['cliff_n']} | {s['leader_cliff_n']} | {s['lag']:.6f} |")
    L.append('\n## f histogram (non-integer groups)\n\n| f | count | score |\n|---|---|---|')
    for h in fh:
        L.append(f"| {h['f_lo']:.2f} | {h['count']} | {h['score']:.5f} |")
    L.append('\n## Classic-constant traps (|f-c|<2e-6)\n')
    for k2, v in trap.items():
        L.append(f"- {k2}: {len(v)} groups {v[:40]}")
    L.append('\n## Top leader gaps\n\n| n | L | ref | dL mm | gap | f | orth | 45 | tilt | grains |\n|---|---|---|---|---|---|---|---|---|---|')
    for t in top[:50]:
        L.append(f"| {t['n']} | {t['L']:.6f} | {t['ref']:.6f} | {t['dL_mm']:.3f} | {t['gap']:.6f} | {t['f']:.4f} | {t['orth']} | {t['d45']} | {t['tilt']} | {t['grains'][:3]} |")
    L.append('\n## Top dents\n')
    for d in dents[:30]:
        L.append(f"- n={d['n']} k={d['k']} dent={d['dent']*1000:.3f} mm score={d['dent_score']:.6f}")
    (OUT / 'audit.md').write_text('\n'.join(L) + '\n', encoding='utf8')
    print('\n'.join(L[:60]))
    print(f'done in {time.time()-t0:.1f}s -> {OUT}')


if __name__ == '__main__':
    main()
