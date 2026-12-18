"""Route B1 (corrected P3): periodic cross-shell crystals pushed DIRECTLY into crush -> ALM -> exact polish.

The earlier P3 A/B fed periodic-bank donors into the König 'xsh' bucket (5 of ~36 hybrids, each spliced
with the incumbent p0), which diluted the signal. Here p0 is never a seed (only ALM's pinned reference row):
  - grown / shrunk crystals (dual 4-piece band growth, single-band growth, ACH1 grow, IEXC shrink) from
    every leader-level donor, kept if within +window of L(target) (count fixed by stress pruning), and
  - König MIS merges of two such crystals from different source groups (phase-locked into one box).
Report per target: n / #crystals / #hybrids / ALM best (mm) / d4 / exact gain / time / verdict.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'scratch_opus', ROOT / 'app', ROOT / 'scratch_codex' / 'gen_49', ROOT / 'scratch_codex' / 'gen_47',
           ROOT / 'scratch_codex' / 'gen_35', ROOT / 'scratch_codex' / 'gen_12' / 'sqp', ROOT / '.public-merge-inputs',
           ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
from proto_dps import _worker_init, _polish_job  # noqa: E402
from proto_lpkc import alm_eval, crush_batch  # noqa: E402

STOP = ROOT / 'STOP.txt'
OUT = ROOT / 'scratch_opus' / 'b1_runs'


def wide_bank(gs, Ls, ref, targets, window):
    from periodic_grow import (_canon_tr, _find_band_period, _grow_dual_4piece, _grow_single_band,
                               _grow_ach1, _shrink_iexc)
    tset = set(targets)
    bank = defaultdict(list)
    donors = [m for m in range(100, 1001) if m in gs and (Ls[m] - ref.get(m, Ls[m])) <= 0.0018]

    def put(arr, L_new, src, op):
        ng = len(arr)
        for tgt in range(ng - 2, ng + 3):
            if tgt in tset and L_new < Ls[tgt] + window:
                bank[tgt].append((L_new - Ls[tgt], src, op, arr))

    for m in donors:
        q, Lm = _canon_tr(gs[m])
        a = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        pos_t, neg_t = q[a > 0.04], q[a < -0.04]
        dual = len(pos_t) >= 16 and len(neg_t) >= 16
        try:
            if dual:
                lb, bb = (pos_t, neg_t) if float(pos_t[:, 0].mean()) < float(neg_t[:, 0].mean()) else (neg_t, pos_t)
                p_lb, p_bb = _find_band_period(lb, True), _find_band_period(bb, False)
                if p_lb is not None and p_bb is not None:
                    for mult in (-2, -1, 1, 2):
                        r = _grow_dual_4piece(q, Lm, p_lb[0], p_lb[1], p_bb[0], p_bb[1], mult=mult, tol=0.018)
                        if r is not None:
                            put(r[0], r[1], m, f'dual4x{mult}')
                for dk in (-2, -1, 1, 2):
                    r = _grow_ach1(q, Lm, dk, tol=0.022) if dk > 0 else _shrink_iexc(q, Lm, -dk, tol=0.024)
                    if r is not None:
                        put(r[0], r[1], m, f'{"ach1" if dk > 0 else "iexc"}{dk:+d}')
            elif max(len(pos_t), len(neg_t)) >= 16:
                tb = pos_t if len(pos_t) >= len(neg_t) else neg_t
                is_v = float(np.ptp(tb[:, 1])) >= float(np.ptp(tb[:, 0]))
                p_s = _find_band_period(tb, is_v)
                if p_s is not None:
                    for mult in (-2, -1, 1, 2):
                        r = _grow_single_band(q, Lm, p_s[0], p_s[1], is_v, mult=mult, tol=0.018)
                        if r is not None:
                            put(r[0], r[1], m, f'band{mult:+d}')
        except Exception:
            continue
    return bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='*', type=int)
    ap.add_argument('--window', type=float, default=0.030)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--polish_top', type=int, default=6)
    ap.add_argument('--budget', type=float, default=18.0)
    ap.add_argument('--publish', action='store_true')
    args = ap.parse_args()
    import cert_publish as cp
    if not args.publish:
        cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    targets = args.targets or [303, 401, 530, 602, 635, 740, 795, 853, 913, 975]
    t0 = time.time()
    bank = wide_bank(bm.gs, bm.Ls, bm.ref, targets, args.window)
    print(f'wide periodic bank (+{1000*args.window:.0f}mm) built in {time.time()-t0:.1f}s: ' +
          ', '.join(f'{n}:{len(bank.get(n, []))}' for n in targets), flush=True)
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    from hyper_konig_ecmc_alm_5090 import _build_hyper_engine
    from scipy.spatial import cKDTree
    from family_bricks import sat_max_overlap, half_extent
    from gpu_engine import konig_scc_sample, _pose_in_box, _phase_lock_pose, _orth_phase, POSE_SPECS
    from hyper_desktop_engine import _drop_excess_smart
    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(777)
    rng = np.random.default_rng(777)

    def exact_L(q):
        h = half_extent(q[:, 2])
        return max(float((q[:, 0] + h).max() - (q[:, 0] - h).min()), float((q[:, 1] + h).max() - (q[:, 1] - h).min()))

    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    try:
        for n in targets:
            if STOP.exists():
                break
            t1 = time.time()
            L_inc, L_ref = bm.Ls[n], bm.ref[n]
            items = sorted(bank.get(n, []), key=lambda t: t[0])
            if not items:
                print(f'n={n}: no periodic crystal within +{1000*args.window:.0f}mm -> STOP-LOSS', flush=True)
                log.append(dict(n=n, verdict='no crystals'))
                continue
            seen = D4BasinSet(thresh=0.05)
            direct, crystals = [], []
            for dL, src, op, arr in items:
                q = arr if len(arr) == n else (_drop_excess_smart(arr, n, exact_L(arr)) if len(arr) > n else None)
                crystals.append((dL, src, op, arr))
                if q is not None and len(q) == n:
                    qn = normalize_pose(q)
                    if seen.is_novel(qn):
                        seen.add(qn)
                        direct.append(qn)
            hybrids = []
            for i in range(min(len(crystals), 8)):
                for j in range(i + 1, min(len(crystals), 8)):
                    A, B = crystals[i][3], crystals[j][3]
                    if crystals[i][1] == crystals[j][1] or len(A) + len(B) < n:
                        continue
                    L_try = L_inc + max(crystals[i][0], crystals[j][0]) + 0.001
                    a = _pose_in_box(A, L_try, 0, 1, 1, 0.0, 0.0, wall_tol=0.03)
                    pax, pay = _orth_phase(a)
                    ta = cKDTree(a[:, :2])
                    for sp in POSE_SPECS[:4]:
                        b = _phase_lock_pose(B, L_try, pax, pay, *sp, wall_tol=0.03)
                        if len(a) + len(b) < n:
                            continue
                        for comb, sov, _ in konig_scc_sample(a, b, n, tol=0.014, n_samples=2, rng=rng, tree_a=ta,
                                                             ca=np.cos(a[:, 2]), sa=np.sin(a[:, 2])):
                            qh = normalize_pose(comb)
                            if len(qh) == n and seen.is_novel(qh):
                                seen.add(qh)
                                hybrids.append(qh)
                    if len(hybrids) >= 48:
                        break
                if len(hybrids) >= 48:
                    break
            seeds = direct + hybrids
            if not seeds:
                print(f'n={n}: {len(crystals)} crystals but no count-n seed -> STOP-LOSS', flush=True)
                log.append(dict(n=n, crystals=len(crystals), verdict='no seeds'))
                continue
            p_inc = normalize_pose(np.asarray(bm.gs[n], float))
            tree_inc = cKDTree(p_inc[:, :2])
            inc_alm, d_res = alm_eval(eng, p_inc, L_inc, seeds, normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
            crushed = crush_batch(eng, (seeds * (1 + 96 // len(seeds)))[:96], n, L_inc, rng)
            _, c_res = alm_eval(eng, p_inc, L_inc, crushed[:64], normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
            allc = sorted(d_res + c_res, key=lambda d: d['inf'])
            macro = [d for d in allc if d['d4'] > 0.10]
            pick = (macro or allc)[:args.polish_top]
            outs = [f.result() for f in [pool.submit(_polish_job, (n, d['q'], L_inc, L_ref, args.budget, 'b1')) for d in pick]]
            ex = min(outs, key=lambda o: o[1]) if outs else (n, 1e9, None, '')
            gain = 1000 * (L_inc - ex[1]) if ex[1] < 1e8 else float('nan')
            b = macro[0] if macro else (allc[0] if allc else None)
            alm_mm = 1000 * (b['inf'] - L_inc) if b else float('nan')
            d4 = b['d4'] if b else float('nan')
            verdict = 'CONTINUE' if (b and d4 > 0.10 and alm_mm <= 0.5) or gain >= 0.5 else 'STOP-LOSS'
            print(f'n={n} crystals={len(crystals)} (best raw {1000*items[0][0]:+.1f}mm {items[0][2]} from {items[0][1]}) '
                  f'direct={len(direct)} hybrids={len(hybrids)} | ALM best(d4>0.1)={alm_mm:+.2f}mm d4={d4:.3f} | '
                  f'exact gain={gain:+.4f}mm | {time.time()-t1:.0f}s | {verdict}', flush=True)
            log.append(dict(n=n, crystals=len(crystals), raw_best_mm=1000 * items[0][0], direct=len(direct),
                            hybrids=len(hybrids), alm_mm=alm_mm, d4=d4, gain_mm=gain, verdict=verdict))
            if gain >= 1e-6 and ex[2] is not None:
                np.save(OUT / f'win_n{n}_{int(time.time())}.npy', ex[2])
                if args.publish and gain >= 0.5:
                    rep = bm.try_certify_and_publish([(n, ex[2], 'v22_b1_periodic')], gen_tag='v22b1')
                    print('    CERT:', None if rep is None else str(rep)[:240], flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        (OUT / f'b1_{int(time.time())}.json').write_text(json.dumps(log, indent=1, default=str))
        try:
            eng.alm.close()
        except Exception:
            pass


if __name__ == '__main__':
    main()
