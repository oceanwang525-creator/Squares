"""Prototype P3: XDK periodic cross-shell donor revival -- paired A/B inside the real v21 König path.

Finding: the periodic cross-shell donor bank (periodic_grow.build_periodic_donor_bank: dual 4-piece band
growth, single-band growth, ACH1 grow / IEXC shrink) that produced the historical mm-level wins is only
wired into the legacy run.py v18 path; the v21 desktop engine passes only same-position +-1/2-shell donors.

Paired A/B per (target, round): identical engine RNG seed, identical hybrid RNG seed, identical elites,
identical op ('konig_crush' / 'memetic_konig_bhpt'), identical gate and exact CPU polish budget.
  A: cross_donors = v21 build_cross_donors(n)
  B: cross_donors = periodic bank donors for n (rebuilt on the CURRENT book) + A's donors
Metrics: best exact polished L per arm, ALM best dL, number of gate submissions; strict wins are
dual-certified only with --publish.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN47 = ROOT / 'scratch_codex' / 'gen_47'
GEN49 = ROOT / 'scratch_codex' / 'gen_49'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
DATA = ROOT / '.public-merge-inputs'
for _p in (GEN49, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402

STOP = ROOT / 'STOP.txt'
OUT = ROOT / 'scratch_opus' / 'xdk_ab'
sys.path.insert(0, str(ROOT / 'scratch_opus'))
from proto_dps import _worker_init, _polish_job  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='*', type=int)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--top', type=int, default=16, help='number of bank targets (by leader gap) when none given')
    ap.add_argument('--publish', action='store_true')
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--budget', type=float, default=18.0)
    args = ap.parse_args()

    import cert_publish as cp
    if not args.publish:
        cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    from self_learner import build_l_shell_lift
    from periodic_grow import build_periodic_donor_bank

    t0 = time.time()
    bank = build_periodic_donor_bank(bm.gs, bm.Ls, bm.ref, max_per_group=4)
    t_bank = time.time() - t0
    gaps = {n: bm.Ls[n] - bm.ref[n] for n in range(1, 1001)}
    cov = sorted(bank)
    print(f'periodic bank rebuilt on {bm.path.name}: {len(cov)} target groups covered in {t_bank:.1f}s; '
          f'covered with leader gap>1mm: {sum(1 for n in cov if gaps[n] > 1e-3)}', flush=True)

    from hyper_konig_ecmc_alm_5090 import _build_hyper_engine
    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(1234)

    ELITE_DIR = ROOT / '.elite_archive'

    def load_el(n):
        fp = ELITE_DIR / f'n_{n}.npz'
        if not fp.exists():
            return []
        try:
            z = np.load(fp)
            items = [(float(g), normalize_pose(q)) for q, g in zip(z['arrs'], z['gaps']) if len(q) == n]
            items.sort(key=lambda x: x[0])
            return items[:14]
        except Exception:
            return []

    def v21_cross(nv):
        out = []
        Ln = bm.Ls[nv]
        k_sh = int(math.floor(Ln))
        S_sh = nv - k_sh * k_sh
        if k_sh - 1 >= 7:
            for dS in (0, -1, 1):
                mc = (k_sh - 1) ** 2 + S_sh + dS
                if mc in bm.gs and (bm.Ls[mc] + 1.0) < Ln + 0.020:
                    lifted = build_l_shell_lift(bm.gs[mc], bm.Ls[mc])
                    if lifted is not None and len(lifted) == nv:
                        out.append(normalize_pose(lifted))
        if k_sh + 1 <= 31:
            for dS in (0, 1, -1, 2, -2):
                mc = (k_sh + 1) ** 2 + S_sh + dS
                if mc in bm.gs and (bm.Ls[mc] - 1.0) < Ln + 0.015:
                    out.append(bm.gs[mc].copy())
        return out[:6]

    if args.targets:
        targets = args.targets
    else:
        targets = sorted([n for n in cov if gaps[n] > 1e-3], key=lambda n: -gaps[n] / math.sqrt(n))[:args.top]
    print('targets:', targets, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    rows = []
    try:
        for n in targets:
            for rd in range(args.rounds):
                if STOP.exists():
                    raise KeyboardInterrupt
                op = 'konig_crush' if rd % 2 == 0 else 'memetic_konig_bhpt'
                own = load_el(n)
                nbr = []
                for m in (n - 1, n + 1, n - 2, n + 2):
                    nbr += [e[1] for e in load_el(m)[:2]]
                crossA = v21_cross(n)
                bank_d = [normalize_pose(q) for q in bank.get(n, [])]
                arms = {'A': crossA, 'B': bank_d + crossA}
                res = {}
                for arm, cross in arms.items():
                    seed = 1000 * n + 17 * rd + 5
                    eng.rng = np.random.default_rng(seed)
                    gs_snap = {m: bm.gs[m].copy() for m in range(n - 3, n + 4) if m in bm.gs}
                    t1 = time.time()
                    hyb = eng.prepare_konig_hybrids(n, gs_snap, {n: bm.Ls[n]}, own, nbr, cross, np.random.default_rng(seed + 1))
                    best_dL, inc_inf, best_inf, best_dist, top_cands, new_el, dt = eng.run_episode(
                        n, op, {}, bm.gs, bm.Ls, own, STOP, nbr_elites=nbr, cross_donors=cross, pre_hybrids=hyb)
                    t_gpu = time.time() - t1
                    p0 = bm.gs[n]
                    inc_topo = topo_sig(p0)
                    ref_base = max(bm.Ls[n], inc_inf)
                    futs = []
                    for dL_i, qi, inf_i, _, _ in top_cands[:3]:
                        diff_t = _is_diff_topo(topo_sig(qi), inc_topo)
                        gate = 0.0014 if diff_t else 0.00065
                        if inf_i < ref_base + gate:
                            futs.append(pool.submit(_polish_job, (n, qi, bm.Ls[n], bm.ref[n], args.budget, f'{arm}:{op}')))
                    outs = [f.result() for f in futs]
                    bestL = min([o[1] for o in outs], default=1e9)
                    bestq = min(outs, key=lambda o: o[1])[2] if outs else None
                    res[arm] = dict(hyb=len(hyb) if hyb else 0, alm_dL_mm=1000 * best_dL, gate=len(futs),
                                    exact_gain_mm=1000 * (bm.Ls[n] - bestL) if bestL < 1e8 else None,
                                    d4=best_dist, secs=time.time() - t1, gpu=t_gpu, n_cross=len(cross))
                    if bestL < bm.Ls[n] - 1e-9 and bestq is not None:
                        np.save(OUT / f'win_{arm}_n{n}_{int(time.time())}.npy', bestq)
                        if args.publish:
                            rep = bm.try_certify_and_publish([(n, bestq, f'v22_xdk_{arm}:{op}')], gen_tag='v22xdk')
                            res[arm]['cert'] = None if rep is None else str(rep.get('path', rep))[:120]
                rows.append(dict(n=n, rd=rd, op=op, gap_mm=1000 * gaps[n], **{f'{k}_{a}': v for a in res for k, v in res[a].items()}))
                ra, rb = res['A'], res['B']
                print(f"n={n} rd={rd} {op:18s} gap={1000*gaps[n]:.2f}mm | A: hyb={ra['hyb']} alm={ra['alm_dL_mm']:+.3f} gate={ra['gate']} "
                      f"exact={ra['exact_gain_mm'] if ra['exact_gain_mm'] is None else round(ra['exact_gain_mm'],4)} | "
                      f"B(+{len(bank.get(n, []))} xdk): hyb={rb['hyb']} alm={rb['alm_dL_mm']:+.3f} gate={rb['gate']} "
                      f"exact={rb['exact_gain_mm'] if rb['exact_gain_mm'] is None else round(rb['exact_gain_mm'],4)} "
                      f"{'CERT '+str(rb.get('cert')) if 'cert' in rb else ''}", flush=True)
    except KeyboardInterrupt:
        print('stopped', flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        (OUT / f'ab_{int(time.time())}.json').write_text(json.dumps(rows, indent=1, default=float))
        try:
            eng.alm.close()
        except Exception:
            pass


if __name__ == '__main__':
    main()
