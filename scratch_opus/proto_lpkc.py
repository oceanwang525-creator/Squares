"""LPKC benchmark driver (v22 Phase 2, route A): compile -> relax -> exact polish, never seeded from p0.

Per target n:
  1. compile: every S2 (and, for island targets, T) configuration; capacity bisection gives the smallest
     L (below the next integer side) at which the rigid skeleton holds n squares, for tol 0 and 0.02;
  2. take the best distinct skeletons (D4-deduplicated) and relax them on the GPU twice:
       (a) direct FP32->FP64 ALM-LBFGS L-minimisation,
       (b) 10 rounds of anisotropic FP32 crush (deformable-cell schedule) -> ALM;
     the incumbent is only the pinned reference row of the ALM batch, never a seed;
  3. exact CPU polish of the best macro-different (d4 > 0.10) candidates;
  4. one line per target: n / rigid L* / ALM best (mm vs incumbent) / d4 / exact gain / time / verdict.
Strict gains are dual-certified only with --publish.
"""
from __future__ import annotations
import argparse, ctypes, json, math, os, sys, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'scratch_opus', ROOT / 'scratch_codex' / 'gen_49', ROOT / 'scratch_codex' / 'gen_47',
           ROOT / 'scratch_codex' / 'gen_35', ROOT / 'scratch_codex' / 'gen_12' / 'sqp', ROOT / '.public-merge-inputs',
           ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
import lpkc  # noqa: E402
from proto_dps import _worker_init, _polish_job  # noqa: E402

STOP = ROOT / 'STOP.txt'
OUT = ROOT / 'scratch_opus' / 'lpkc_runs'
ISLAND = {401, 530, 442, 485, 577, 626, 677, 730, 785, 842, 901, 962}


def compile_target(pool, n, L_inc, families, tols=(0.0, 0.02), chunk=60):
    k_ceil = math.floor(L_inc) + 1
    top_mm = 1000 * (k_ceil - L_inc) - 1e-3
    offs = tuple(o for o in (-6, -4, -2, -1, 0, 1, 2, 4, 7, 11, 16, 22, 30, 40, 52, 66, 82, 100) if o < top_mm)
    jobs, cfg_store = [], {}
    for fam in families:
        cfgs = lpkc.s2_configs(L_inc) if fam == 'S2' else lpkc.t_configs()
        cfg_store[fam] = cfgs
        for tol in tols:
            for s in range(0, len(cfgs), chunk):
                jobs.append((fam, tol, pool.submit(_scan, (fam, n, L_inc, tol, cfgs[s:s + chunk], s, offs))))
    res = []
    for fam, tol, f in jobs:
        for Ls, cnt, idx in f.result():
            res.append((Ls, cnt, fam, tol, idx))
    res.sort(key=lambda r: r[0])
    return res, cfg_store


def _scan(task):
    fam, n, L_inc, tol, cfgs, base, offs = task
    out = []
    for i, cfg in enumerate(cfgs):
        Ls, cnt = lpkc.min_L(fam, cfg, n, L_inc, tol, offsets_mm=offs, refine=4)
        if Ls is not None:
            out.append((Ls, cnt, base + i))
    return out


def crush_batch(eng, seeds, n, L_inc, rng):
    """Deformable-cell anisotropic FP32 crush (10 rounds) on arbitrary seeds; returns champions by energy."""
    from gpu_engine import upload, download, launch
    from gpu_runtime import drv, check
    import ctypes as c
    B = len(seeds)
    threads = min(1024, max(32, ((n + 31) // 32) * 32))
    cur = np.zeros((B, n, 4), np.float32)
    for b, q in enumerate(seeds):
        cur[b, :, :3] = q.astype(np.float32)
    l_end = (L_inc - np.linspace(0.0005, 0.0110, B)).astype(np.float32)
    err = np.zeros((B, n), np.float32)
    eng.guard.check()
    d_pts = upload(cur); d_lx = upload(l_end); d_ly = upload(l_end); d_le = upload(l_end); d_err = upload(err)
    try:
        champ = cur.copy()
        best = np.full(B, 1e9, np.float32)
        for r in range(10):
            sgn = 1.0 if r % 2 == 0 else -1.0
            amp = float(0.045 * (1.0 - 0.08 * r))
            sh = rng.uniform(0.012, amp, B) * sgn
            lx = (L_inc - 0.004 - sh).astype(np.float32)
            ly = (L_inc - 0.004 + 0.92 * sh).astype(np.float32)
            check(drv.cuMemcpyHtoD_v2(d_lx, c.c_void_p(lx.ctypes.data), c.c_size_t(lx.nbytes)))
            check(drv.cuMemcpyHtoD_v2(d_ly, c.c_void_p(ly.ctypes.data), c.c_size_t(ly.nbytes)))
            launch(eng.k_f32_crush, B, threads, d_pts, d_lx, d_ly, d_le, d_err,
                   c.c_int(n), c.c_int(320), c.c_int(0), c.c_int(1400), c.c_float(0.00016), c.c_float(1.5e-7))
            download(d_pts, cur); download(d_err, err)
            en = err.sum(1)
            win = en < best
            champ[win] = cur[win]
            best[win] = en[win]
    finally:
        for buf in (d_pts, d_lx, d_ly, d_le, d_err):
            check(drv.cuMemFree_v2(buf))
    order = np.argsort(best)
    return [champ[int(i), :, :3].astype(np.float64) for i in order]


def alm_eval(eng, p_inc, L_inc, cands, normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap):
    """ALM-relax candidates (incumbent pinned as reference row 0). Returns rows sorted by inflated L."""
    batch = [p_inc.copy()] + [normalize_pose(q) for q in cands[:169]]
    P, Lo, Vo = eng.alm.polish_two_stage(batch, top_f64=eng.alm_top_f64, pin=(0,))
    rows = getattr(eng.alm, 'last_f64_rows', None)
    rows = [int(r) for r in (rows if rows is not None else range(len(batch))) if int(r) != 0]
    inc_alm = float(Lo[0])
    out = []
    for r in rows:
        q = P[r]
        if not np.isfinite(q).all():
            continue
        ov = float(sat_max_overlap(q))
        inf = exact_L(q) / max(0.5, 1.0 - max(0.0, ov))
        out.append((inf, float(Lo[r]), float(Vo[r]), q))
    out.sort(key=lambda t: t[0])
    res = []
    for inf, La, Va, q in out[:24]:
        d4 = D4BasinSet.dist_to_tree(normalize_pose(q), tree_inc)
        res.append(dict(inf=inf, alm=La, viol=Va, d4=d4, q=q))
    return inc_alm, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='*', type=int)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--top', type=int, default=48)
    ap.add_argument('--polish_top', type=int, default=6)
    ap.add_argument('--budget', type=float, default=18.0)
    ap.add_argument('--publish', action='store_true')
    args = ap.parse_args()
    import cert_publish as cp
    if not args.publish:
        cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    targets = args.targets or [303, 401, 530, 602, 635, 740, 795, 853, 913, 975]
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    from hyper_konig_ecmc_alm_5090 import _build_hyper_engine
    from scipy.spatial import cKDTree
    from family_bricks import sat_max_overlap, half_extent
    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(4242)
    rng = np.random.default_rng(4242)

    def exact_L(q):
        h = half_extent(q[:, 2])
        return max(float((q[:, 0] + h).max() - (q[:, 0] - h).min()), float((q[:, 1] + h).max() - (q[:, 1] - h).min()))

    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    try:
        for n in targets:
            if STOP.exists():
                break
            t0 = time.time()
            L_inc, L_ref = bm.Ls[n], bm.ref[n]
            fams = ['S2'] + (['T'] if n in ISLAND else [])
            res, cfg_store = compile_target(pool, n, L_inc, fams)
            t_comp = time.time() - t0
            if not res:
                print(f'n={n}: no rigid skeleton reaches n below the next integer side ({time.time()-t0:.0f}s) -> STOP-LOSS', flush=True)
                log.append(dict(n=n, verdict='no skeleton'))
                continue
            best_rigid = {tol: min((r[0] for r in res if r[3] == tol), default=None) for tol in (0.0, 0.02)}
            # distinct skeletons at their L*
            p_inc = normalize_pose(np.asarray(bm.gs[n], float))
            tree_inc = cKDTree(p_inc[:, :2])
            seen = D4BasinSet(thresh=0.05)
            skel, meta = [], []
            for Ls, cnt, fam, tol, idx in res:
                if len(skel) >= args.top:
                    break
                P = lpkc.BUILDERS[fam](Ls, cfg_store[fam][idx], tol)
                if P is None or len(P) < n:
                    continue
                P = normalize_pose(lpkc.trim_to_n(P, n, tol))
                if not seen.is_novel(P):
                    continue
                seen.add(P)
                skel.append(P)
                meta.append((fam, tol, 1000 * (Ls - L_inc), cfg_store[fam][idx]))
            t1 = time.time()
            inc_alm, direct = alm_eval(eng, p_inc, L_inc, skel, normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
            crushed = crush_batch(eng, (skel * (1 + 96 // max(1, len(skel))))[:96], n, L_inc, rng)
            _, viacrush = alm_eval(eng, p_inc, L_inc, crushed[:64], normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
            t_gpu = time.time() - t1
            allc = sorted(direct + viacrush, key=lambda d: d['inf'])
            macro = [d for d in allc if d['d4'] > 0.10]
            pool_c = (macro or allc)[:args.polish_top]
            futs = [pool.submit(_polish_job, (n, d['q'], L_inc, L_ref, args.budget, 'lpkc')) for d in pool_c]
            outs = [f.result() for f in futs]
            ex = min(outs, key=lambda o: o[1]) if outs else (n, 1e9, None, '')
            gain = 1000 * (L_inc - ex[1]) if ex[1] < 1e8 else float('nan')
            b = macro[0] if macro else (allc[0] if allc else None)
            alm_mm = 1000 * (b['inf'] - L_inc) if b else float('nan')
            d4 = b['d4'] if b else float('nan')
            verdict = 'CONTINUE' if (b and b['d4'] > 0.10 and alm_mm <= 0.5) or gain >= 0.5 else 'STOP-LOSS'
            line = (f"n={n} rigid L*-L_inc: tol0={best_rigid[0.0] and round(1000*(best_rigid[0.0]-L_inc),1)}mm "
                    f"tol.02={best_rigid[0.02] and round(1000*(best_rigid[0.02]-L_inc),1)}mm skel={len(skel)} | "
                    f"ALM best(d4>0.1)={alm_mm:+.2f}mm d4={d4:.3f} | exact gain={gain:+.4f}mm | "
                    f"compile {t_comp:.0f}s gpu {t_gpu:.0f}s total {time.time()-t0:.0f}s | {verdict}")
            print(line, flush=True)
            log.append(dict(n=n, rigid0=None if best_rigid[0.0] is None else 1000 * (best_rigid[0.0] - L_inc),
                            rigid2=None if best_rigid[0.02] is None else 1000 * (best_rigid[0.02] - L_inc),
                            alm_mm=alm_mm, d4=d4, gain_mm=gain, verdict=verdict, inc_alm_mm=1000 * (inc_alm - L_inc),
                            top_meta=[(m[0], m[1], round(m[2], 2), {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in m[3].items()}) for m in meta[:5]]))
            if gain >= 1e-6 and ex[2] is not None:
                np.save(OUT / f'win_n{n}_{int(time.time())}.npy', ex[2])
                if args.publish and gain >= 0.5:
                    rep = bm.try_certify_and_publish([(n, ex[2], 'v22_lpkc')], gen_tag='v22lpkc')
                    print('    CERT:', None if rep is None else str(rep)[:240], flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        (OUT / f'bench_{int(time.time())}.json').write_text(json.dumps(log, indent=1, default=str))
        try:
            eng.alm.close()
        except Exception:
            pass


if __name__ == '__main__':
    main()
