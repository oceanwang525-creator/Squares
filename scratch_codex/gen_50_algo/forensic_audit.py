"""Gen 50 Forensic Bottleneck Audit — Full 1..1000 Score & Structural X-Ray.
Strict CPU-only, single-threaded BLAS/HiGHS, zero GPU imports, read-only on repo files.
"""
from __future__ import annotations
import json, math, os, sys, time, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from pathlib import Path
ROOT = Path(r'C:\Users\yefan\.gemini\antigravity\scratch\Squares')
for _p in (
    ROOT / 'scratch_codex' / 'gen_47',
    ROOT / 'scratch_codex' / 'gen_35',
    ROOT / 'scratch_codex' / 'gen_12' / 'sqp',
    ROOT / '.public-merge-inputs',
    ROOT,
    ROOT / '.cert-runtime',
    ROOT / '.optimization-deps',
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import rect_bbox, half_extent, sat_max_overlap
from corner_soc import _box, _eval_g_J_H, _select_active_constraints

CSV_PATH = ROOT / 'optimized-22.061697458093459.csv'
REF_PATH = ROOT / '.public-merge-inputs' / 'leader_ref.json'


def mod90(ang: np.ndarray) -> np.ndarray:
    """Fold angle into [-pi/4, pi/4)."""
    return ((ang + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0


def analyze_group(n: int, arr: np.ndarray, do_kkt: bool = True) -> dict:
    q, W, H = rect_bbox(arr)
    L = max(float(W), float(H))
    a = mod90(q[:, 2])
    adeg = np.degrees(a)
    orth_m = np.abs(adeg) < 2.0
    d45_m = np.abs(np.abs(adeg) - 45.0) < 2.0
    pt_m = (adeg >= 2.0) & (~d45_m)
    nt_m = (adeg <= -2.0) & (~d45_m)

    til_abs = np.abs(adeg[~orth_m])
    if len(til_abs) > 0:
        p10, p50, p90 = np.percentile(til_abs, [10, 50, 90])
        iqr = float(np.percentile(til_abs, 75) - np.percentile(til_abs, 25))
        # Dominant angle clusters (2-deg bins on signed angle)
        hist, edges = np.histogram(adeg[~orth_m], bins=np.linspace(-45, 45, 46))
        top_bins = np.argsort(hist)[::-1][:3]
        dom_angles = [
            (round(float(0.5 * (edges[b] + edges[b + 1])), 1), int(hist[b]))
            for b in top_bins if hist[b] >= 3
        ]
    else:
        p10 = p50 = p90 = iqr = 0.0
        dom_angles = []

    # Spatial void map: rasterize on 80x80 grid to find largest empty pockets & wall vs interior void
    G = 80
    dx = L / G
    xs = (np.arange(G) + 0.5) * dx
    ys = (np.arange(G) + 0.5) * dx
    GX, GY = np.meshgrid(xs, ys, indexing='ij')
    occ = np.zeros((G, G), dtype=bool)
    # Bounding box check then exact square membership
    c = np.cos(q[:, 2])
    s = np.sin(q[:, 2])
    r = half_extent(q[:, 2])
    for k in range(n):
        xk, yk, rk, ck, sk = q[k, 0], q[k, 1], r[k], c[k], s[k]
        ix0 = max(0, int((xk - rk) / dx))
        ix1 = min(G, int((xk + rk) / dx) + 1)
        iy0 = max(0, int((yk - rk) / dx))
        iy1 = min(G, int((yk + rk) / dx) + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        ux = GX[ix0:ix1, iy0:iy1] - xk
        uy = GY[ix0:ix1, iy0:iy1] - yk
        in_sq = (np.abs(ux * ck + uy * sk) <= 0.5) & (np.abs(-ux * sk + uy * ck) <= 0.5)
        occ[ix0:ix1, iy0:iy1] |= in_sq

    void = ~occ
    cell_area = dx * dx
    # Partition void into: 4 walls (within 1.5 of border), 4 corners (within 2.5x2.5), interior
    border = (GX < 1.5) | (GX > L - 1.5) | (GY < 1.5) | (GY > L - 1.5)
    corner = ((GX < 2.5) | (GX > L - 2.5)) & ((GY < 2.5) | (GY > L - 2.5))
    void_border = float(void[border & (~corner)].sum() * cell_area)
    void_corner = float(void[corner].sum() * cell_area)
    void_interior = float(void[~border].sum() * cell_area)

    # Quadrant tilted distribution
    q_til = [
        int(((q[:, 0] < L / 2) & (q[:, 1] < L / 2) & (~orth_m)).sum()),
        int(((q[:, 0] >= L / 2) & (q[:, 1] < L / 2) & (~orth_m)).sum()),
        int(((q[:, 0] < L / 2) & (q[:, 1] >= L / 2) & (~orth_m)).sum()),
        int(((q[:, 0] >= L / 2) & (q[:, 1] >= L / 2) & (~orth_m)).sum()),
    ]

    # KKT stress chain via linearized LP duals (fast!)
    kkt_info = {}
    if do_kkt:
        try:
            q0, L0 = _box(q)
            z = np.r_[q0.ravel(), 0., 0., L0]
            contacts = _select_active_constraints(q0, 0., 0., L0, gap_cut=2e-4)
            g, J, _ = _eval_g_J_H(z, n, contacts, 0., 0., False)
            mask = g < 2e-4
            Jm = J.tocsr()[mask]
            gm = g[mask]
            cost = np.zeros(len(z))
            cost[-1] = 1.0
            rad = 1e-4
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
                sol = linprog(
                    cost, -Jm, gm / rad, bounds=(-1., 1.),
                    method='highs-ipm',
                    options={'threads': 1, 'time_limit': 0.8, 'run_crossover': 'off'},
                )
            if sol.success and sol.ineqlin is not None and sol.ineqlin.marginals is not None:
                lam = np.maximum(0.0, -sol.ineqlin.marginals)
                # Map constraint load back to squares (wall constraints vs pair constraints)
                # Inspect Jm nonzeros per square variable (3*i, 3*i+1, 3*i+2)
                sq_load = np.zeros(n, dtype=np.float64)
                active_rows = np.flatnonzero(lam > 1e-4)
                J_abs = abs(Jm[active_rows])
                # weight each variable by sum of |J_ij| * lam_i
                var_load = np.asarray(lam[active_rows] @ J_abs).ravel()
                for i in range(n):
                    sq_load[i] = var_load[3 * i] + var_load[3 * i + 1] + var_load[3 * i + 2]
                # Wall X vs Wall Y load from last 3 vars (x0, y0, L)
                tot_load = float(sq_load.sum()) + 1e-12
                orth_load_frac = float(sq_load[orth_m].sum() / tot_load)
                til_load_frac = float(sq_load[~orth_m].sum() / tot_load)
                n_stressed = int((sq_load > 0.05 * sq_load.max()).sum()) if sq_load.max() > 0 else 0
                # Check if X or Y is the tighter axis
                kkt_info = dict(
                    n_active=int(len(active_rows)),
                    n_stressed_sq=n_stressed,
                    stressed_frac=round(n_stressed / n, 3),
                    orth_load_frac=round(orth_load_frac, 3),
                    til_load_frac=round(til_load_frac, 3),
                    WxH_diff=round(float(W - H), 6),
                    lp_gain=round(float(-sol.fun * rad), 8),
                )
        except Exception as e:
            kkt_info = dict(err=str(e)[:80])

    return dict(
        n=n, L=L, W=float(W), H=float(H),
        waste=L * L - n,
        waste_per_sq=(L * L - n) / n,
        score_term=L / math.sqrt(n) - 1.0,
        frac=L - math.floor(L),
        orth=int(orth_m.sum()), pt=int(pt_m.sum()), nt=int(nt_m.sum()), d45=int(d45_m.sum()),
        til_frac=round(float((~orth_m).sum()) / n, 3),
        ang_p10=round(float(p10), 1), ang_p50=round(float(p50), 1), ang_p90=round(float(p90), 1),
        ang_iqr=round(float(iqr), 2),
        dom_angles=dom_angles,
        q_til=q_til,
        void_border=round(void_border, 2),
        void_corner=round(void_corner, 2),
        void_interior=round(void_interior, 2),
        kkt=kkt_info,
    )


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(CSV_PATH)
    ref = {int(k): float(v) for k, v in json.loads(REF_PATH.read_text(encoding='utf8')).items()}

    gs, Ls = {}, {}
    for n, g in df.groupby('n'):
        arr = g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)
        q, W, H = rect_bbox(arr)
        gs[int(n)] = q
        Ls[int(n)] = max(float(W), float(H))

    # 1. Global Score & Envelope Decomposition
    tot_score = sum(Ls[n] / math.sqrt(n) - 1.0 for n in range(1, 1001))
    ref_score = sum(ref.get(n, Ls[n]) / math.sqrt(n) - 1.0 for n in range(1, 1001))
    pos_gap = sum(max(0.0, (Ls[n] - ref[n]) / math.sqrt(n)) for n in range(1, 1001) if n in ref)
    neg_gap = sum(min(0.0, (Ls[n] - ref[n]) / math.sqrt(n)) for n in range(1, 1001) if n in ref)

    print(f'=== 1. GLOBAL SCORE DECOMPOSITION (n=1..1000) ===')
    print(f'Current Score:        {tot_score:.9f}')
    print(f'leader_ref Score:     {ref_score:.9f}  (diff vs current = {tot_score - ref_score:+.6f})')
    print(f'Sum positive lag>ref: {pos_gap:+.6f}')
    print(f'Sum beating ref<0:    {neg_gap:+.6f}')
    print(f'Target <= 22.000000:  NEED DROP = {tot_score - 22.0:.6f}  (beyond catching ref: {tot_score - 22.0 - pos_gap:.6f}!)')

    # Breakdown by n buckets
    buckets = [(1, 19), (20, 49), (50, 99), (100, 199), (200, 349), (350, 549), (550, 749), (750, 1000)]
    print('\n--- SCORE & WASTE BY n-REGIME ---')
    print(f'{"Range":>10s} | {"Count":>5s} | {"Mov":>4s} | {"ScoreSum":>9s} | {"Lag>Ref":>9s} | {"BeatRef":>9s} | {"AvgWaste":>8s} | {"AvgFrac":>7s} | {"Sum(1/sqn)":>10s} | {"If -5mm":>8s}')
    for lo, hi in buckets:
        ns = list(range(lo, hi + 1))
        mov = [n for n in ns if math.isqrt(n) ** 2 != n]
        sc = sum(Ls[n] / math.sqrt(n) - 1.0 for n in ns)
        lg = sum(max(0.0, (Ls[n] - ref.get(n, Ls[n])) / math.sqrt(n)) for n in ns)
        bt = sum(min(0.0, (Ls[n] - ref.get(n, Ls[n])) / math.sqrt(n)) for n in ns)
        aw = np.mean([Ls[n] ** 2 - n for n in mov]) if mov else 0.0
        af = np.mean([Ls[n] - math.floor(Ls[n]) for n in mov]) if mov else 0.0
        wsum = sum(1.0 / math.sqrt(n) for n in mov)
        print(f'{lo:4d}..{hi:<4d} | {len(ns):5d} | {len(mov):4d} | {sc:9.5f} | {lg:+9.5f} | {bt:+9.5f} | {aw:8.2f} | {af:7.3f} | {wsum:10.3f} | {wsum*0.005:8.5f}')

    # Breakdown by fractional box size f = L - floor(L) AND by shell offset k = n - floor(sqrt(n))^2!
    print('\n--- SCORE & LAG BY FRACTIONAL BOX WIDTH f = L - floor(L) (n >= 50, non-square) ---')
    fbins = [(0.0, 0.20), (0.20, 0.40), (0.40, 0.54), (0.54, 0.65), (0.65, 0.78), (0.78, 0.90), (0.90, 1.00)]
    print(f'{"f-bin":>12s} | {"Cnt":>4s} | {"ScoreSum":>9s} | {"Lag>Ref":>9s} | {"BeatRef":>9s} | {"AvgWaste":>8s} | {"AvgTil%":>7s} | {"Sum(1/sqn)":>10s}')
    for flo, fhi in fbins:
        grp = []
        for n in range(50, 1001):
            if math.isqrt(n) ** 2 == n:
                continue
            f = Ls[n] - math.floor(Ls[n])
            if flo <= f < fhi:
                grp.append(n)
        sc = sum(Ls[n] / math.sqrt(n) - 1.0 for n in grp)
        lg = sum(max(0.0, (Ls[n] - ref.get(n, Ls[n])) / math.sqrt(n)) for n in grp)
        bt = sum(min(0.0, (Ls[n] - ref.get(n, Ls[n])) / math.sqrt(n)) for n in grp)
        aw = np.mean([Ls[n] ** 2 - n for n in grp]) if grp else 0.0
        tilp = []
        for n in grp:
            a = np.degrees(mod90(gs[n][:, 2]))
            tilp.append(100.0 * float((np.abs(a) >= 2.0).sum()) / n)
        wsum = sum(1.0 / math.sqrt(n) for n in grp)
        print(f'[{flo:.2f}, {fhi:.2f}) | {len(grp):4d} | {sc:9.5f} | {lg:+9.5f} | {bt:+9.5f} | {aw:8.2f} | {np.mean(tilp) if tilp else 0:6.1f}% | {wsum:10.3f}')

    # Shell position analysis: how close is n to m^2 (m = floor(sqrt(n))) vs (m+1)^2?
    # Parameterize u = (n - m^2) / (2m + 1) in (0, 1)
    print('\n--- SCORE & WASTE BY SHELL PHASE u = (n - m^2)/(2m+1) (n >= 50) ---')
    ubins = [(0.0, 0.12), (0.12, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 0.70), (0.70, 0.85), (0.85, 1.01)]
    print(f'{"u-bin":>12s} | {"Cnt":>4s} | {"ScoreSum":>9s} | {"Lag>Ref":>9s} | {"AvgWaste":>8s} | {"Waste/sqrt(n)":>13s} | {"AvgL-sqn":>9s}')
    for ulo, uhi in ubins:
        grp = []
        for n in range(50, 1001):
            m = math.isqrt(n)
            if m * m == n:
                continue
            u = (n - m * m) / (2 * m + 1)
            if ulo <= u < uhi:
                grp.append(n)
        sc = sum(Ls[n] / math.sqrt(n) - 1.0 for n in grp)
        lg = sum(max(0.0, (Ls[n] - ref.get(n, Ls[n])) / math.sqrt(n)) for n in grp)
        aw = np.mean([Ls[n] ** 2 - n for n in grp]) if grp else 0.0
        wsn = np.mean([(Ls[n] ** 2 - n) / math.sqrt(n) for n in grp]) if grp else 0.0
        als = np.mean([Ls[n] - math.sqrt(n) for n in grp]) if grp else 0.0
        print(f'[{ulo:.2f}, {uhi:.2f}) | {len(grp):4d} | {sc:9.5f} | {lg:+9.5f} | {aw:8.2f} | {wsn:13.4f} | {als:9.4f}')

    # Identify TOP 35 HIGHEST-WASTE ANOMALIES (largest (L - sqrt(n)) / sqrt(n), NOT just vs ref!)
    # AND largest step-jumps L(n) - L(n-1) AND largest normalized waste (L^2 - n) / n^0.325 (Chung-Graham exponent!)
    print('\n--- TOP 30 HIGHEST-COST GROUPS BY SCORE TERM (L(n)/sqrt(n) - 1) FOR n >= 50 ---')
    costs = []
    for n in range(50, 1001):
        m = math.isqrt(n)
        if m * m == n:
            continue
        term = Ls[n] / math.sqrt(n) - 1.0
        dref = Ls[n] - ref.get(n, Ls[n])
        # Expected Erdős-Graham / empirical envelope: compare to local median of nearby u-phase
        costs.append((term, n, Ls[n], ref.get(n, Ls[n]), dref, Ls[n] - math.sqrt(n), Ls[n]**2 - n, Ls[n] - Ls[n-1], Ls[min(1000, n+1)] - Ls[n]))
    costs.sort(reverse=True)
    for term, n, L, r, dref, lms, wst, dm, dp in costs[:30]:
        m = math.isqrt(n)
        k = n - m * m
        S = (m + 1) ** 2 - n
        print(f'n={n:4d} ({m:2d}^2+{k:2d} / {m+1:2d}^2-{S:2d}) L={L:8.5f} ref={r:8.5f} dRef={dref:+.5f} '
              f'term={term:.5f} L-sqn={lms:.4f} waste={wst:5.2f} d-={dm:.4f} d+={dp:.4f}')

    # Check how many groups have HUGE waste relative to same-u-phase champions!
    # Fit empirical lower envelope of (L(n) - sqrt(n)) / n^0.125 vs u = (n - m^2)/(2m+1)
    # Wait: Chung-Graham W(n) ~ n^0.625 => L - sqrt(n) ~ W/(2 sqrt(n)) ~ n^0.125!
    # Let's check actual scaling of our BEST 10% groups vs MEDIAN vs WORST 10%!
    print('\n--- EMPIRICAL EXCESS ABOVE BEST-IN-CLASS ENVELOPE (W(n) = L^2 - n vs n^alpha) ---')
    # Bin u in 10 bins; in each bin, find the best-performing n>=100 values of y = (L^2 - n) / (n ** 0.30)
    # Better: compare actual waste W(n) against the smooth curve of our OWN super-champions!
    us_all, ns_all, ws_all = [], [], []
    for n in range(50, 1001):
        m = math.isqrt(n)
        if m * m == n:
            continue
        u = (n - m * m) / (2 * m + 1)
        us_all.append(u); ns_all.append(n); ws_all.append(Ls[n] ** 2 - n)
    us_all = np.array(us_all); ns_all = np.array(ns_all); ws_all = np.array(ws_all)
    # Check correlation of waste with n^alpha across fixed u slices
    for u_mid in (0.10, 0.30, 0.50, 0.70, 0.90):
        sl = np.abs(us_all - u_mid) < 0.05
        if sl.sum() > 10:
            coef = np.polyfit(np.log(ns_all[sl]), np.log(np.maximum(1e-3, ws_all[sl])), 1)
            best_i = np.argmin(ws_all[sl] / (ns_all[sl] ** coef[0]))
            worst_i = np.argmax(ws_all[sl] / (ns_all[sl] ** coef[0]))
            print(f'  u~{u_mid:.2f}: W(n) ~ {math.exp(coef[1]):.3f} * n^{coef[0]:.3f} | '
                  f'best n={ns_all[sl][best_i]} (W={ws_all[sl][best_i]:.2f}) vs '
                  f'worst n={ns_all[sl][worst_i]} (W={ws_all[sl][worst_i]:.2f})')

    # Estimate theoretical score gain if every group matched the 10th-percentile waste curve at its u-phase!
    potential_10p = 0.0
    potential_5p = 0.0
    pot_by_regime = {}
    anomalies = []
    for i, n in enumerate(ns_all):
        u = us_all[i]
        # nearby u within +-0.04 and similar scale (within 2x in n)
        sl = (np.abs(us_all - u) < 0.04) & (ns_all >= 0.4 * n) & (ns_all <= 2.5 * n)
        if sl.sum() < 8:
            continue
        # normalize waste by n^0.38 (empirical average scaling)
        norm_w = ws_all[sl] / (ns_all[sl] ** 0.38)
        w10 = float(np.percentile(norm_w, 10)) * (n ** 0.38)
        w05 = float(np.percentile(norm_w, 5)) * (n ** 0.38)
        L10 = math.sqrt(n + w10)
        L05 = math.sqrt(n + w05)
        g10 = max(0.0, (Ls[n] - L10) / math.sqrt(n))
        g05 = max(0.0, (Ls[n] - L05) / math.sqrt(n))
        potential_10p += g10
        potential_5p += g05
        if g05 > 0.00015:
            anomalies.append((g05, n, Ls[n], L05, Ls[n] - L05, Ls[n] - ref.get(n, Ls[n]), u))
    print(f'\nIf every n>=50 matched OUR OWN 10th-pct waste curve: drop = -{potential_10p:.5f} (score -> {tot_score - potential_10p:.5f})')
    print(f'If every n>=50 matched OUR OWN  5th-pct waste curve: drop = -{potential_5p:.5f} (score -> {tot_score - potential_5p:.5f})')
    anomalies.sort(reverse=True)
    print('Top 20 structural anomalies vs our OWN 5th-pct waste curve:')
    for g05, n, L, L05, dL05, dref, u in anomalies[:20]:
        print(f'  n={n:4d} u={u:.2f} L={L:8.5f} L_5p={L05:8.5f} excess={dL05:+.5f} (vsRef={dref:+.5f}) score_pot=-{g05:.5f}')

    # 2. Deep Forensic X-Ray on Requested Targets + Super-Champions
    targets = [804, 602, 853, 636, 530, 401, 341, 303, 105, 106, 151, 177, 266, 147, 175]
    champs = [499, 491, 234, 378, 748, 999, 127, 132, 157, 209, 273, 261, 332]

    print('\n=== 2. DEEP X-RAY OF 15 TARGETS ===')
    target_stats = []
    for n in targets:
        st = analyze_group(n, gs[n], do_kkt=True)
        st['ref'] = ref.get(n, st['L'])
        st['dRef'] = st['L'] - st['ref']
        target_stats.append(st)
        k = st['kkt']
        kstr = f"act={k.get('n_active','-')} str={k.get('n_stressed_sq','-')}({k.get('stressed_frac','-')}) oLd={k.get('orth_load_frac','-')} tLd={k.get('til_load_frac','-')} W-H={k.get('WxH_diff','-')}"
        print(f"n={n:4d} L={st['L']:8.5f} dRef={st['dRef']:+.5f} f={st['frac']:.3f} W={st['waste']:5.2f} "
              f"topo=({st['orth']:3d},{st['pt']:3d},{st['nt']:3d},45:{st['d45']:2d}) "
              f"ang=[{st['ang_p10']:4.1f}/{st['ang_p50']:4.1f}/{st['ang_p90']:4.1f}] IQR={st['ang_iqr']:4.1f} "
              f"void(B/C/I)=({st['void_border']:4.1f}/{st['void_corner']:4.1f}/{st['void_interior']:4.1f}) | {kstr}")
        print(f"       dom_angles={st['dom_angles']} q_til={st['q_til']}")

    print('\n=== 3. DEEP X-RAY OF 13 SUPER-CHAMPIONS ===')
    champ_stats = []
    for n in champs:
        st = analyze_group(n, gs[n], do_kkt=True)
        st['ref'] = ref.get(n, st['L'])
        st['dRef'] = st['L'] - st['ref']
        champ_stats.append(st)
        k = st['kkt']
        kstr = f"act={k.get('n_active','-')} str={k.get('n_stressed_sq','-')}({k.get('stressed_frac','-')}) oLd={k.get('orth_load_frac','-')} tLd={k.get('til_load_frac','-')} W-H={k.get('WxH_diff','-')}"
        print(f"n={n:4d} L={st['L']:8.5f} dRef={st['dRef']:+.5f} f={st['frac']:.3f} W={st['waste']:5.2f} "
              f"topo=({st['orth']:3d},{st['pt']:3d},{st['nt']:3d},45:{st['d45']:2d}) "
              f"ang=[{st['ang_p10']:4.1f}/{st['ang_p50']:4.1f}/{st['ang_p90']:4.1f}] IQR={st['ang_iqr']:4.1f} "
              f"void(B/C/I)=({st['void_border']:4.1f}/{st['void_corner']:4.1f}/{st['void_interior']:4.1f}) | {kstr}")
        print(f"       dom_angles={st['dom_angles']} q_til={st['q_til']}")

    # Save structured JSON report
    out_path = ROOT / 'scratch_codex' / 'gen_50_algo' / 'forensic_audit_report.json'
    out_path.write_text(json.dumps({
        'tot_score': tot_score,
        'ref_score': ref_score,
        'pos_gap': pos_gap,
        'neg_gap': neg_gap,
        'potential_10p': potential_10p,
        'potential_5p': potential_5p,
        'targets': target_stats,
        'champs': champ_stats,
    }, indent=2), encoding='utf8')
    print(f'\nAudit complete in {time.perf_counter() - t0:.2f}s -> {out_path}')


if __name__ == '__main__':
    main()
