"""Prototype P2: Domain Phase/Translation Scan (DPS) -- collective tilted-domain moves.

Hypothesis: the sawtooth interlock phase between a tilted domain (slab / island) and the orthogonal
matrix is a frozen macro degree of freedom. Local polish and single-square SA cannot change it.
Move: rigidly translate a whole domain along its long axis (0.03..1 lattice pitch, both signs),
optionally with a small rigid rotation, then let the FP32->FP64 ALM-LBFGS absorb the end-cap
conflicts; the best variants go to the exact CPU polish (fast_exact_polish), and any strict gain is
dual-certified through CertifiedBookManager (only with --publish).

Usage: proto_dps.py [--publish] [--budget SEC_PER_GROUP] n1 n2 ...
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
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
DATA = ROOT / '.public-merge-inputs'
for _p in (GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402

STOP = ROOT / 'STOP.txt'
OUTDIR = ROOT / 'scratch_opus' / 'dps_runs'


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for _p in (GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def _polish_job(task):
    n, q, L_inc, L_ref, budget, tag = task
    if STOP.exists():
        return n, 1e9, None, tag
    try:
        from fast_exact_polish import fast_polish_candidate
        bL, bq = fast_polish_candidate(q, L_inc, L_ref, budget=budget)
        return n, float(bL), bq, tag
    except Exception as e:  # noqa: BLE001
        return n, 1e9, None, f'{tag}|ERR {e}'


def domains(q: np.ndarray, min_frac=0.04):
    """Tilted domains: members, median angle, bbox, long axis ('x' or 'y')."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    a = np.degrees(np.mod(q[:, 2], np.pi / 2))
    s = np.where(a > 45.0, a - 90.0, a)
    idx = np.nonzero(np.abs(s) > 3.0)[0]
    out = []
    if idx.size < 6:
        return out
    tree = cKDTree(q[idx, :2])
    pairs = tree.query_pairs(1.75, output_type='ndarray')
    if len(pairs):
        pairs = pairs[np.abs(s[idx[pairs[:, 0]]] - s[idx[pairs[:, 1]]]) < 2.5]
    m = idx.size
    if len(pairs):
        A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m))
        _, lab = connected_components(A, directed=False)
    else:
        lab = np.arange(m)
    for c in np.unique(lab):
        mem = idx[lab == c]
        if mem.size < max(6, min_frac * len(q)):
            continue
        w = np.ptp(q[mem, 0]) + 1
        h = np.ptp(q[mem, 1]) + 1
        th = math.radians(float(np.median(s[mem])))
        out.append(dict(mem=mem, th=th, axis='y' if h >= w else 'x', cx=float(q[mem, 0].mean()), cy=float(q[mem, 1].mean())))
    out.sort(key=lambda d: -len(d['mem']))
    return out


def make_variants(q0: np.ndarray, doms, rng, max_var=338):
    shifts = [0.03, 0.08, 0.15, 0.25, 0.4, 0.6, 0.8, 1.0]
    rots = [0.0, 0.003, -0.003, 0.008, -0.008]
    var = []
    for di, d in enumerate(doms[:3]):
        mem = d['mem']
        pitch = 1.0 / max(0.5, math.cos(d['th']))
        for sgn in (1, -1):
            for sh in shifts:
                for rt in rots:
                    v = q0.copy()
                    delta = sgn * sh * pitch
                    if d['axis'] == 'y':
                        v[mem, 1] += delta
                    else:
                        v[mem, 0] += delta
                    if rt:
                        c, s = math.cos(rt), math.sin(rt)
                        dx = v[mem, 0] - d['cx']
                        dy = v[mem, 1] - d['cy']
                        v[mem, 0] = d['cx'] + c * dx - s * dy
                        v[mem, 1] = d['cy'] + s * dx + c * dy
                        v[mem, 2] += rt
                    var.append((f'd{di}{"+" if sgn>0 else "-"}{sh:g}r{rt:g}', v))
    # two-domain counter-shifts (phase of both slabs)
    if len(doms) >= 2:
        d0, d1 = doms[0], doms[1]
        for _ in range(60):
            v = q0.copy()
            for d in (d0, d1):
                pitch = 1.0 / max(0.5, math.cos(d['th']))
                delta = rng.choice([-1, 1]) * rng.choice(shifts) * pitch
                ax = 1 if d['axis'] == 'y' else 0
                v[d['mem'], ax] += delta
            var.append(('pair', v))
    rng.shuffle(var)
    return var[:max_var]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='*', type=int)
    ap.add_argument('--publish', action='store_true')
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--polish_top', type=int, default=8)
    ap.add_argument('--budget', type=float, default=18.0)
    ap.add_argument('--seed', type=int, default=11)
    args = ap.parse_args()
    import cert_publish as cp
    if not args.publish:
        cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine, default_top_f64
    from family_bricks import sat_max_overlap
    alm = GPUAlmLbfgsEngine()
    topk = default_top_f64(170)
    rng = np.random.default_rng(args.seed)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    targets = args.targets or [853, 997, 989, 602, 636, 401, 303, 530, 341, 637]
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    summary = {}
    try:
        for n in targets:
            if STOP.exists():
                break
            q0 = np.asarray(bm.gs[n], float)
            L_inc, L_ref = bm.Ls[n], bm.ref[n]
            t0 = time.time()
            doms = domains(q0)
            var = make_variants(q0, doms, rng)
            res = []
            inc_alm = None
            for s in range(0, len(var), 169):
                chunk = var[s:s + 169]
                batch = [q0.copy()] + [v for _, v in chunk]
                P, Lo, Vo = alm.polish_two_stage(batch, top_f64=topk, pin=(0,))
                if inc_alm is None:
                    inc_alm = float(Lo[0])
                for i, (tag, _) in enumerate(chunk):
                    res.append((float(Lo[1 + i] + 60.0 * max(0.0, Vo[1 + i])), float(Lo[1 + i]), float(Vo[1 + i]), tag, P[1 + i]))
            t_gpu = time.time() - t0
            res.sort(key=lambda r: r[0])
            d_mm = np.array([1000 * (r[0] - inc_alm) for r in res])
            # exact polish of the best distinct variants
            picks, seen = [], []
            for r in res:
                if len(picks) >= args.polish_top:
                    break
                if any(abs(r[0] - p[0]) < 2e-7 for p in seen):
                    continue
                seen.append(r)
                picks.append(r)
            futs = [pool.submit(_polish_job, (n, r[4], L_inc, L_ref, args.budget, r[3])) for r in picks]
            out = [f.result() for f in futs]
            t_tot = time.time() - t0
            best = min(out, key=lambda o: o[1])
            gain_mm = 1000 * (L_inc - best[1])
            print(f'n={n} L_inc={L_inc:.9f} ref={L_ref:.6f} doms={[ (len(d["mem"]), round(math.degrees(d["th"]),1), d["axis"]) for d in doms[:3]]} '
                  f'variants={len(res)} gpu={t_gpu:.1f}s inc_alm={1000*(inc_alm-L_inc):+.3f}mm '
                  f'alm_best={d_mm.min():+.3f}mm p10={np.percentile(d_mm,10):+.3f}mm within1mm={(d_mm<1).sum()} | '
                  f'exact best={best[1]:.9f} ({gain_mm:+.4f}mm vs inc, tag={best[3]}) total={t_tot:.1f}s', flush=True)
            exact = sorted([(o[1], o[3]) for o in out])[:4]
            print('     exact top:', [(round(1000 * (L_inc - e[0]), 4), e[1]) for e in exact], flush=True)
            summary[n] = dict(L_inc=L_inc, inc_alm_mm=1000 * (inc_alm - L_inc), alm_best_mm=float(d_mm.min()),
                              within1=int((d_mm < 1).sum()), n_var=len(res), exact_gain_mm=gain_mm, tag=best[3], secs=t_tot)
            if gain_mm > 1e-6 and best[2] is not None:
                np.save(OUTDIR / f'win_n{n}_{int(time.time())}.npy', best[2])
                if args.publish:
                    rep = bm.try_certify_and_publish([(n, best[2], f'v22_dps:{best[3]}')], gen_tag='v22dps')
                    print('     CERT:', None if rep is None else {k: rep[k] for k in list(rep)[:6]}, flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        alm.close()
        (OUTDIR / f'summary_{int(time.time())}.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
