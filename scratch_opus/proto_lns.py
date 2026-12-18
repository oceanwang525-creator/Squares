"""Prototype P4: Large-Neighbourhood Destroy & Repair (LNS) on end-cap / corner / seam windows.

Each SA chain gets its own window W_b = the m squares nearest a centre c_b (slab ends, domain bbox
corners, box corners, domain-orth seam points, random). The window is destroyed (full re-randomisation,
large or medium noise, angle re-draw from the local domain angles / 0 / random) and regrown by the
existing warp-SA kernel with seam_bias = 1 (only window squares move, everything else frozen) in a box
of side L_inc + slack. The repaired packings are then globally compressed by the FP32->FP64 ALM-LBFGS
(incumbent pinned), and the best distinct candidates go to the exact CPU polish; strict gains are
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
sys.path.insert(0, str(ROOT / 'scratch_opus'))
import numpy as np  # noqa: E402
from proto_dps import _worker_init, _polish_job, domains  # noqa: E402

STOP = ROOT / 'STOP.txt'
OUT = ROOT / 'scratch_opus' / 'lns_runs'


def window_centres(q, doms, rng, k_rand=6):
    h = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
    x0, x1 = (q[:, 0] - h).min(), (q[:, 0] + h).max()
    y0, y1 = (q[:, 1] - h).min(), (q[:, 1] + h).max()
    cs = []
    for d in doms[:3]:
        P = q[d['mem'], :2]
        ax = 1 if d['axis'] == 'y' else 0
        lo, hi = P[np.argmin(P[:, ax])], P[np.argmax(P[:, ax])]
        cs += [('end', lo), ('end', hi)]
        bx0, bx1, by0, by1 = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
        cs += [('dcorner', np.array(v)) for v in ((bx0, by0), (bx0, by1), (bx1, by0), (bx1, by1))]
        # seam point: domain square farthest from its own centroid along the short axis (orth contact)
        sa = 1 - ax
        cs.append(('seam', P[np.argmax(np.abs(P[:, sa] - P[:, sa].mean()))]))
    for v in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):
        cs.append(('bcorner', np.array(v) + np.sign(np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - np.array(v)) * 2.0))
    for _ in range(k_rand):
        cs.append(('rand', np.array([rng.uniform(x0 + 1, x1 - 1), rng.uniform(y0 + 1, y1 - 1)])))
    return cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='*', type=int)
    ap.add_argument('--m', type=int, nargs='+', default=[28, 44])
    ap.add_argument('--steps', type=int, default=400000)
    ap.add_argument('--slack', type=float, default=0.0008)
    ap.add_argument('--rounds', type=int, default=1)
    ap.add_argument('--publish', action='store_true')
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--polish_top', type=int, default=6)
    ap.add_argument('--budget', type=float, default=18.0)
    ap.add_argument('--seed', type=int, default=3)
    args = ap.parse_args()

    import cert_publish as cp
    if not args.publish:
        cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    from hyper_konig_ecmc_alm_5090 import _build_hyper_engine
    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(99)
    from gpu_engine import upload, download, _launch_smem
    from gpu_runtime import drv, check
    rng = np.random.default_rng(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    targets = args.targets or [449, 585, 795, 635, 303, 853]
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    log = []
    try:
        for n in targets:
            for rd in range(args.rounds):
                for m in args.m:
                    if STOP.exists():
                        raise KeyboardInterrupt
                    t0 = time.time()
                    p0 = normalize_pose(np.asarray(bm.gs[n], float))
                    L_inc, L_ref = bm.Ls[n], bm.ref[n]
                    doms = domains(p0)
                    dang = [d['th'] for d in doms[:3]] or [math.atan(0.5)]
                    cents = window_centres(p0, doms, rng)
                    B = 256
                    mm = min(m, n - 4)
                    pos = np.zeros((B, n, 4), np.float32)
                    meta = []
                    for b in range(B):
                        kind, c = cents[b % len(cents)]
                        c = c + rng.normal(0, 0.35, 2)
                        d2 = np.sum((p0[:, :2] - c) ** 2, axis=1)
                        order = np.argsort(d2)
                        win = order[:mm]
                        perm = np.concatenate([win, order[mm:]])
                        q = p0[perm].copy()
                        mode = b % 3
                        rad = math.sqrt(float(d2[win].max())) + 0.2
                        if mode == 0:   # full re-randomisation inside the window disc
                            r_ = rad * np.sqrt(rng.uniform(0, 1, mm)) * 0.92
                            ph = rng.uniform(0, 2 * np.pi, mm)
                            q[:mm, 0] = c[0] + r_ * np.cos(ph)
                            q[:mm, 1] = c[1] + r_ * np.sin(ph)
                            choices = np.array([0.0] + dang + [-a for a in dang])
                            q[:mm, 2] = rng.choice(choices, mm) + rng.normal(0, 0.05, mm)
                        elif mode == 1:  # large noise
                            q[:mm, :2] += rng.normal(0, 0.45, (mm, 2))
                            q[:mm, 2] += rng.normal(0, 0.35, mm)
                        else:            # medium noise + random sign flip of tilt
                            q[:mm, :2] += rng.normal(0, 0.18, (mm, 2))
                            flip = rng.uniform(0, 1, mm) < 0.3
                            q[:mm, 2] = np.where(flip, -q[:mm, 2], q[:mm, 2]) + rng.normal(0, 0.06, mm)
                        pos[b, :, :3] = q
                        meta.append((kind, mode))
                    Lbox = L_inc + args.slack
                    l_s = np.full(B, Lbox, np.float32)
                    l_e = np.full(B, Lbox, np.float32)
                    t_s = (10.0 ** rng.uniform(-2.6, -1.4, B)).astype(np.float32)
                    t_e = np.full(B, 1e-9, np.float32)
                    da = np.array([dang[b % len(dang)] for b in range(B)], np.float32)
                    sb = np.ones(B, np.float32)
                    seam = np.arange(mm, dtype=np.int32)
                    seeds = rng.integers(1, 2**31 - 1, size=B, dtype=np.uint32)
                    angs = np.zeros((B, n), np.float32)
                    oe = np.zeros(B, np.float32)
                    smem = 16 * n + 96 + 24 + 24 + 256 * 10 * 2 + 20 + 12 + 256 + 2 * n + 16 + 64
                    eng.guard.check()
                    bufs = [upload(x) for x in (pos, l_s, l_e, t_s, t_e, da, sb, seam, seeds, angs, oe)]
                    try:
                        _launch_smem(eng.k_sa_warp, B, 32, smem, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
                                     bufs[6], bufs[7], __import__('ctypes').c_int(mm), bufs[8], bufs[9], bufs[10],
                                     __import__('ctypes').c_int(n), __import__('ctypes').c_int(args.steps))
                        download(bufs[0], pos)
                        download(bufs[10], oe)
                    finally:
                        for bf in bufs:
                            check(drv.cuMemFree_v2(bf))
                    t_sa = time.time() - t0
                    order = np.argsort(oe)
                    cands = [pos[int(i), :, :3].astype(np.float64) for i in order[:169]]
                    batch = [p0.copy()] + cands
                    P, Lo, Vo = eng.alm.polish_two_stage(batch, top_f64=eng.alm_top_f64, pin=(0,))
                    inc_alm = float(Lo[0])
                    proxy = Lo[1:] + 60.0 * np.maximum(0.0, Vo[1:])
                    d_mm = 1000 * (proxy - inc_alm)
                    # pick distinct by proxy for exact polish
                    picks = []
                    for i in np.argsort(proxy):
                        if len(picks) >= args.polish_top:
                            break
                        if any(abs(proxy[i] - proxy[j]) < 3e-7 for j in picks):
                            continue
                        picks.append(int(i))
                    futs = [pool.submit(_polish_job, (n, P[1 + i], L_inc, L_ref, args.budget, f'lns_m{mm}_{meta[order[i]][0]}_{meta[order[i]][1]}')) for i in picks]
                    outs = [f.result() for f in futs]
                    best = min(outs, key=lambda o: o[1])
                    gain_mm = 1000 * (L_inc - best[1])
                    e0 = float(np.sort(oe)[0]); e10 = float(np.sort(oe)[25])
                    nz = int((oe < 1e-6).sum())
                    print(f'n={n} m={mm} rd={rd} SA {t_sa:.1f}s E[min,p10]={e0:.2e},{e10:.2e} zeroE={nz}/256 | ALM inc={1000*(inc_alm-L_inc):+.3f}mm '
                          f'best={d_mm.min():+.3f}mm p10={np.percentile(d_mm,10):+.3f} <1mm={(d_mm<1).sum()} | exact best gain={gain_mm:+.4f}mm ({best[3]}) '
                          f'tot={time.time()-t0:.1f}s', flush=True)
                    log.append(dict(n=n, m=mm, rd=rd, alm_best=float(d_mm.min()), lt1=int((d_mm < 1).sum()), gain_mm=gain_mm, tag=best[3]))
                    if gain_mm > 1e-6 and best[2] is not None:
                        np.save(OUT / f'win_n{n}_m{mm}_{int(time.time())}.npy', best[2])
                        if args.publish:
                            rep = bm.try_certify_and_publish([(n, best[2], f'v22_lns:{best[3]}')], gen_tag='v22lns')
                            print('    CERT:', None if rep is None else str(rep)[:200], flush=True)
    except KeyboardInterrupt:
        print('stopped', flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        (OUT / f'log_{int(time.time())}.json').write_text(json.dumps(log, indent=1))
        try:
            eng.alm.close()
        except Exception:
            pass


if __name__ == '__main__':
    main()
