"""End-cap deep search, load-directed (v22 R&D).

Two arms, both driven by the LP-dual load (which contacts decide L):
  bind  : windows centred on load-bearing squares next to voids (binding slab end-caps / seams);
          deep window SA (frozen exterior) at L_inc + slack ladder -> global ALM -> exact polish.
  slack : start from the (n-1) packing, insert one square into a zero-load void cluster, let only
          zero-load squares near it rearrange (load-bearing skeleton frozen) at L(n-1) + slack ladder.
          A zero-energy repair is an n-packing at ~L(n-1), typically 10-20 mm below L(n).
Strict gains are dual-certified only with --publish.
"""
from __future__ import annotations
import argparse, ctypes, json, math, os, sys, time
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
from proto_dps import _worker_init, _polish_job  # noqa: E402

STOP = ROOT / 'STOP.txt'
OUT = ROOT / 'scratch_opus' / 'deep_runs'


def center_box(q):
    q = np.asarray(q, float).copy()
    h = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
    x0, x1 = (q[:, 0] - h).min(), (q[:, 0] + h).max()
    y0, y1 = (q[:, 1] - h).min(), (q[:, 1] + h).max()
    q[:, 0] -= 0.5 * (x0 + x1)
    q[:, 1] -= 0.5 * (y0 + y1)
    return q, max(x1 - x0, y1 - y0)


def void_clusters(q, L, px=900):
    """Uncovered connected regions of the centred packing (box [-L/2, L/2]^2): area, centroid, border."""
    from scipy.ndimage import label
    S = px / L
    cov = np.full((px, px), -1, np.int32)
    for i, (x, y, a) in enumerate(q):
        c, s = math.cos(a), math.sin(a)
        cs = [(x + c * dx - s * dy + L / 2, y + s * dx + c * dy + L / 2) for dx, dy in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
        xs = [u * S for u, _ in cs]
        ys = [v * S for _, v in cs]
        x0, x1 = int(max(0, math.floor(min(xs)))), int(min(px, math.ceil(max(xs))))
        y0, y1 = int(max(0, math.floor(min(ys)))), int(min(px, math.ceil(max(ys))))
        if x1 <= x0 or y1 <= y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        inside = np.ones_like(gx, bool)
        for k in range(4):
            ax, ay = xs[k], ys[k]
            bx, by = xs[(k + 1) % 4], ys[(k + 1) % 4]
            inside &= (bx - ax) * (gy - ay) - (by - ay) * (gx - ax) >= 0
        sub = cov[y0:y1, x0:x1]
        sub[inside] = i
    lab, nl = label(cov < 0)
    pa = (L / px) ** 2
    out = []
    if nl == 0:
        return out
    areas = np.bincount(lab.ravel())[1:] * pa
    for ci in np.argsort(-areas)[:40]:
        if areas[ci] < 0.05:
            break
        ys, xs = np.nonzero(lab == ci + 1)
        yy = np.clip(np.concatenate([ys - 2, ys + 2, ys, ys]), 0, px - 1)
        xx = np.clip(np.concatenate([xs, xs, xs - 2, xs + 2]), 0, px - 1)
        own = np.unique(cov[yy, xx])
        own = own[own >= 0]
        out.append(dict(area=float(areas[ci]), c=np.array([xs.mean() / S - L / 2, ys.mean() / S - L / 2]), border=own))
    return out


def lp_load(q):
    import warnings
    from gpu_engine import compute_lp_dual_load
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return np.asarray(compute_lp_dual_load(q), float)
        except Exception:
            return np.zeros(len(q))


def run_window_sa(eng, base_list, win_list, Lbox, steps, rng, t_lo=-2.6, t_hi=-1.4):
    """base_list[b]: (n,3) start pose with its window squares already moved to the first m slots;
    all chains share m = len(win). Returns (pos[B,n,3] float64, energy[B])."""
    from gpu_engine import upload, download, _launch_smem
    from gpu_runtime import drv, check
    B = len(base_list)
    n = base_list[0].shape[0]
    m = win_list
    pos = np.zeros((B, n, 4), np.float32)
    for b, q in enumerate(base_list):
        pos[b, :, :3] = q
    l_s = np.full(B, Lbox, np.float32)
    l_e = np.full(B, Lbox, np.float32)
    t_s = (10.0 ** rng.uniform(t_lo, t_hi, B)).astype(np.float32)
    t_e = np.full(B, 1e-9, np.float32)
    da = np.full(B, math.atan(0.5), np.float32)
    sb = np.ones(B, np.float32)
    seam = np.arange(m, dtype=np.int32)
    seeds = rng.integers(1, 2**31 - 1, size=B, dtype=np.uint32)
    angs = np.zeros((B, n), np.float32)
    oe = np.zeros(B, np.float32)
    smem = 16 * n + 96 + 24 + 24 + 256 * 10 * 2 + 20 + 12 + 256 + 2 * n + 16 + 64
    eng.guard.check()
    bufs = [upload(x) for x in (pos, l_s, l_e, t_s, t_e, da, sb, seam, seeds, angs, oe)]
    try:
        _launch_smem(eng.k_sa_warp, B, 32, smem, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
                     bufs[6], bufs[7], ctypes.c_int(m), bufs[8], bufs[9], bufs[10], ctypes.c_int(n), ctypes.c_int(steps))
        download(bufs[0], pos)
        download(bufs[10], oe)
    finally:
        for bf in bufs:
            check(drv.cuMemFree_v2(bf))
    return pos[:, :, :3].astype(np.float64), oe


def survey(bm, targets):
    rows = []
    for n in targets:
        qn1, Ln1 = center_box(bm.gs[n - 1])
        ld = lp_load(qn1)
        thr = 1e-6
        cl = void_clusters(qn1, Ln1)
        slack = [c for c in cl if len(c['border']) and ld[c['border']].max() <= thr]
        rows.append((n, bm.Ls[n] - bm.Ls[n - 1], sum(c['area'] for c in cl), sum(c['area'] for c in slack),
                     max([c['area'] for c in slack], default=0.0), int((ld <= thr).sum())))
        print(f"n={n} L(n)-L(n-1)={1000*(bm.Ls[n]-bm.Ls[n-1]):6.2f}mm  void(n-1)={rows[-1][2]:6.2f}  zero-load void={rows[-1][3]:5.2f} "
              f"(largest cluster {rows[-1][4]:.2f})  zero-load squares={rows[-1][5]}/{n-1}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['survey', 'bind', 'slack'])
    ap.add_argument('targets', nargs='*', type=int)
    ap.add_argument('--m', type=int, nargs='+', default=[24, 40])
    ap.add_argument('--steps', type=int, default=3000000)
    ap.add_argument('--slacks', type=float, nargs='+', default=[0.0003, 0.0015, 0.004])
    ap.add_argument('--launches', type=int, default=2)
    ap.add_argument('--publish', action='store_true')
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--polish_top', type=int, default=6)
    ap.add_argument('--budget', type=float, default=18.0)
    ap.add_argument('--seed', type=int, default=5)
    args = ap.parse_args()

    import cert_publish as cp
    if not args.publish:
        cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    targets = args.targets or [635, 795, 740, 975, 913, 449, 585, 853, 602, 303]
    if args.mode == 'survey':
        survey(bm, targets)
        return

    from hyper_konig_ecmc_alm_5090 import _build_hyper_engine
    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(77)
    rng = np.random.default_rng(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    log = []
    try:
        for n in targets:
            L_inc, L_ref = bm.Ls[n], bm.ref[n]
            if args.mode == 'bind':
                q0, L0 = center_box(bm.gs[n])
                base_L = L_inc
            else:
                q0, L0 = center_box(bm.gs[n - 1])
                base_L = bm.Ls[n - 1]
            ld = lp_load(q0)
            cl = void_clusters(q0, L0)
            thr = 1e-6
            if args.mode == 'bind':
                # sites: voids bordered by load-bearing squares, weighted by border load
                sites = sorted([c for c in cl if len(c['border']) and ld[c['border']].max() > thr],
                               key=lambda c: -(ld[c['border']].sum() * (0.2 + c['area'])))[:10]
                mobile_ok = np.ones(len(q0), bool)
            else:
                sites = [c for c in cl if len(c['border']) and ld[c['border']].max() <= thr][:10]
                mobile_ok = ld <= thr
            if not sites:
                print(f'n={n} {args.mode}: no sites', flush=True)
                continue
            for m in args.m:
                for slack in args.slacks:
                    if STOP.exists():
                        raise KeyboardInterrupt
                    t0 = time.time()
                    Lbox = base_L + slack
                    starts, metas = [], []
                    B = 256
                    for b in range(B):
                        site = sites[b % len(sites)]
                        c = site['c'] + rng.normal(0, 0.15, 2)
                        if args.mode == 'slack':
                            # new square at the void centroid, angle of its bordering squares
                            ang = float(np.median(q0[site['border'], 2])) if len(site['border']) else 0.0
                            qa = np.vstack([q0, [c[0], c[1], ang + rng.normal(0, 0.05)]])
                            mob = np.append(mobile_ok, True)
                        else:
                            qa = q0.copy()
                            mob = mobile_ok
                        d2 = np.sum((qa[:, :2] - c) ** 2, axis=1)
                        cand = np.nonzero(mob)[0]
                        order = cand[np.argsort(d2[cand])]
                        win = order[:m]
                        if args.mode == 'slack':
                            new_idx = len(qa) - 1
                            if new_idx not in win:
                                win = np.concatenate([[new_idx], win[:m - 1]])
                        mm = len(win)
                        rest = np.setdiff1d(np.arange(len(qa)), win, assume_unique=False)
                        q = qa[np.concatenate([win, rest])].copy()
                        kind = b % 4
                        if kind == 1:
                            q[:mm, :2] += rng.normal(0, 0.12, (mm, 2)); q[:mm, 2] += rng.normal(0, 0.05, mm)
                        elif kind == 2:
                            q[:mm, :2] += rng.normal(0, 0.3, (mm, 2)); q[:mm, 2] += rng.normal(0, 0.2, mm)
                        elif kind == 3:
                            flip = rng.uniform(0, 1, mm) < 0.25
                            q[:mm, 2] = np.where(flip, -q[:mm, 2], q[:mm, 2]); q[:mm, :2] += rng.normal(0, 0.08, (mm, 2))
                        starts.append(q)
                        metas.append((kind, b % len(sites)))
                    mms = {len(s) for s in starts}
                    if len({s.shape[0] for s in starts}) != 1:
                        continue
                    m_eff = min(m, len(starts[0]))
                    best_pos, best_e = None, None
                    allpos, alle = [], []
                    for la in range(args.launches):
                        P, E = run_window_sa(eng, starts, m_eff, Lbox, args.steps, rng,
                                             t_lo=-3.2 if la % 2 == 0 else -2.4, t_hi=-2.0 if la % 2 == 0 else -1.2)
                        allpos.append(P); alle.append(E)
                    P = np.concatenate(allpos); E = np.concatenate(alle)
                    t_sa = time.time() - t0
                    zero = int((E < 1e-7).sum())
                    order = np.argsort(E)[:169]
                    cands = [P[int(i)] for i in order]
                    ref_pose = q0 if args.mode == 'bind' else None
                    batch = ([normalize_pose(np.asarray(bm.gs[n], float))] + cands)
                    PP, Lo, Vo = eng.alm.polish_two_stage(batch, top_f64=eng.alm_top_f64, pin=(0,))
                    inc_alm = float(Lo[0])
                    proxy = Lo[1:] + 60.0 * np.maximum(0.0, Vo[1:])
                    d_mm = 1000 * (proxy - inc_alm)
                    picks = []
                    for i in np.argsort(proxy):
                        if len(picks) >= args.polish_top:
                            break
                        if any(abs(proxy[i] - proxy[j]) < 3e-7 for j in picks):
                            continue
                        picks.append(int(i))
                    futs = [pool.submit(_polish_job, (n, PP[1 + i], L_inc, L_ref, args.budget, f'{args.mode}_m{m_eff}_s{slack}')) for i in picks]
                    outs = [f.result() for f in futs]
                    best = min(outs, key=lambda o: o[1])
                    gain_mm = 1000 * (L_inc - best[1])
                    print(f'n={n} {args.mode} m={m_eff} slack={1000*slack:.1f}mm box={Lbox:.6f} sites={len(sites)} SA {t_sa:.1f}s '
                          f'zeroE={zero}/{len(E)} Emin={E.min():.1e} | ALM inc={1000*(inc_alm-L_inc):+.3f} best={d_mm.min():+.3f}mm '
                          f'<1mm={(d_mm<1).sum()} | exact gain={gain_mm:+.4f}mm tot={time.time()-t0:.1f}s', flush=True)
                    log.append(dict(n=n, mode=args.mode, m=m_eff, slack=slack, zero=zero, alm_best=float(d_mm.min()), gain_mm=gain_mm))
                    if gain_mm > 1e-6 and best[2] is not None:
                        np.save(OUT / f'win_{args.mode}_n{n}_{int(time.time())}.npy', best[2])
                        if args.publish:
                            rep = bm.try_certify_and_publish([(n, best[2], f'v22_endcap_{args.mode}')], gen_tag='v22endcap')
                            print('    CERT:', None if rep is None else str(rep)[:240], flush=True)
    except KeyboardInterrupt:
        print('stopped', flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        (OUT / f'log_{args.mode}_{int(time.time())}.json').write_text(json.dumps(log, indent=1))
        try:
            eng.alm.close()
        except Exception:
            pass


if __name__ == '__main__':
    main()
