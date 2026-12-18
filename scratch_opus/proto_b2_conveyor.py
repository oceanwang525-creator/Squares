"""Route B2 (corrected P2 + P4/P5b): domain conveyor with front crop and tail König backfill, all squares free.

P2 pushed a tilted domain rigidly and let ALM sort out the collision (no crop, no refill); P4/P5b froze
everything outside a window inside the L_inc box. Here:
  1. shift a tilted domain along its long axis by s * row-pitch (s in +-0.5..2);
  2. crop: drop the shifted squares that now overlap a non-domain square (> tol) or stick out of the box;
  3. backfill the vacated tail with a König maximum independent set of candidate sites -- the domain's own
     lattice extended backwards (1..3 pitches) plus orthogonal grid sites -- that clear every kept square,
     until the count is n again;
  4. relax with every square free: anisotropic crush -> FP32->FP64 ALM, then exact polish.
The incumbent is only ALM's pinned reference row. Report n / #variants / ALM best / d4 / exact gain / verdict.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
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
from proto_dps import _worker_init, _polish_job, domains  # noqa: E402
from proto_lpkc import alm_eval, crush_batch  # noqa: E402

STOP = ROOT / 'STOP.txt'
OUT = ROOT / 'scratch_opus' / 'b2_runs'


def half_ext(a):
    return 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))


def conveyor_variant(q0, L, dom, s, tol_crop=0.002, tol_fill=0.002):
    """q0 centred in [-L/2, L/2]^2. Returns an n-square variant or None."""
    n = len(q0)
    mem = dom['mem']
    th = dom['th']
    ax = 1 if dom['axis'] == 'y' else 0
    pitch = 1.0 / max(0.5, math.cos(th))
    q = q0.copy()
    q[mem, ax] += s * pitch
    others = np.setdiff1d(np.arange(n), mem)
    # crop: shifted domain squares colliding with non-domain squares or protruding from the box
    ia, ib, _ = lpkc.conflict_edges(q[mem], q[others], tol_crop)
    h = half_ext(q[mem, 2])
    out_box = (np.abs(q[mem, 0]) + h > L / 2 + tol_crop) | (np.abs(q[mem, 1]) + h > L / 2 + tol_crop)
    drop = np.zeros(len(mem), bool)
    drop[np.unique(ia)] = True
    drop |= out_box
    kept = np.concatenate([q[others], q[mem[~drop]]])
    need = n - len(kept)
    if need <= 0:
        return kept[:n] if need == 0 else None
    # backfill candidates: domain lattice extended backwards + orthogonal sites
    back = -np.sign(s)
    cand = []
    base = q[mem]
    for kk in (1, 2, 3):
        c = base.copy()
        c[:, ax] += back * kk * pitch
        cand.append(c)
    m = int(math.floor(L))
    g = (np.arange(m) + 0.5) - L / 2
    for anchor in (0.0, L - m):
        gx, gy = np.meshgrid(g + anchor, g + anchor)
        cand.append(np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]))
    C = np.vstack(cand)
    hc = half_ext(C[:, 2])
    inside = (np.abs(C[:, 0]) + hc <= L / 2 + tol_fill) & (np.abs(C[:, 1]) + hc <= L / 2 + tol_fill)
    C = C[inside]
    if len(C) == 0:
        return None
    ia, ib, _ = lpkc.conflict_edges(C, kept, tol_fill)
    ok = np.ones(len(C), bool)
    ok[np.unique(ia)] = False
    C = C[ok]
    if len(C) < need:
        return None
    # dedupe near-identical sites, then split lattice vs orth sides for an exact König MIS
    _, uidx = np.unique(np.round(C, 4), axis=0, return_index=True)
    C = C[np.sort(uidx)]
    is_orth = np.abs(np.mod(C[:, 2] + np.pi / 4, np.pi / 2) - np.pi / 4) < 1e-6
    A, Bc = C[~is_orth], C[is_orth]
    # remove internal conflicts on each side greedily (sites from different back-shifts may overlap)
    def greedy(S):
        if len(S) == 0:
            return S
        ia2, ib2, _ = lpkc.conflict_edges(S, S, tol_fill)
        bad = ia2 < ib2
        keep = np.ones(len(S), bool)
        for i, j in zip(ia2[bad], ib2[bad]):
            if keep[i] and keep[j]:
                keep[j] = False
        return S[keep]
    A, Bc = greedy(A), greedy(Bc)
    ia, ib, _ = lpkc.conflict_edges(A, Bc, tol_fill)
    mA, mB = lpkc.konig_mis(len(A), len(Bc), ia, ib)
    F = np.vstack([A[mA], Bc[mB]])
    if len(F) < need:
        return None
    # prefer sites closest to the vacated tail (the domain's original span on the back side)
    tail = np.mean(q0[mem, ax]) - np.sign(s) * 0.5 * np.ptp(q0[mem, ax])
    F = F[np.argsort(np.abs(F[:, ax] - tail))][:need]
    return np.vstack([kept, F])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='*', type=int)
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
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    from hyper_konig_ecmc_alm_5090 import _build_hyper_engine
    from scipy.spatial import cKDTree
    from family_bricks import sat_max_overlap, half_extent
    from deep_endcap import center_box
    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(31337)
    rng = np.random.default_rng(31337)

    def exact_L(q):
        hh = half_extent(q[:, 2])
        return max(float((q[:, 0] + hh).max() - (q[:, 0] - hh).min()), float((q[:, 1] + hh).max() - (q[:, 1] - hh).min()))

    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    try:
        for n in targets:
            if STOP.exists():
                break
            t1 = time.time()
            L_inc, L_ref = bm.Ls[n], bm.ref[n]
            q0, L0 = center_box(bm.gs[n])
            doms = domains(q0)[:3]
            seeds, tags = [], []
            for di, d in enumerate(doms):
                for s in (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0):
                    for tc in (0.05, 0.10):
                        v = conveyor_variant(q0, L0, d, s, tol_crop=tc, tol_fill=tc)
                        if v is not None and len(v) == n:
                            seeds.append(normalize_pose(v))
                            tags.append(f'd{di}s{s:+g}t{tc}')
            if not seeds:
                print(f'n={n}: no valid conveyor variant -> STOP-LOSS', flush=True)
                log.append(dict(n=n, verdict='no variants'))
                continue
            p_inc = normalize_pose(np.asarray(bm.gs[n], float))
            tree_inc = cKDTree(p_inc[:, :2])
            inc_alm, d_res = alm_eval(eng, p_inc, L_inc, seeds, normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
            crushed = crush_batch(eng, (seeds * (1 + 96 // len(seeds)))[:96], n, L_inc, rng)
            _, c_res = alm_eval(eng, p_inc, L_inc, crushed[:64], normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
            allc = sorted(d_res + c_res, key=lambda dd: dd['inf'])
            macro = [dd for dd in allc if dd['d4'] > 0.10]
            pick = (macro or allc)[:args.polish_top]
            outs = [f.result() for f in [pool.submit(_polish_job, (n, dd['q'], L_inc, L_ref, args.budget, 'b2')) for dd in pick]]
            ex = min(outs, key=lambda o: o[1]) if outs else (n, 1e9, None, '')
            gain = 1000 * (L_inc - ex[1]) if ex[1] < 1e8 else float('nan')
            b = macro[0] if macro else (allc[0] if allc else None)
            alm_mm = 1000 * (b['inf'] - L_inc) if b else float('nan')
            d4 = b['d4'] if b else float('nan')
            verdict = 'CONTINUE' if (b and d4 > 0.10 and alm_mm <= 0.5) or gain >= 0.5 else 'STOP-LOSS'
            print(f'n={n} doms={[(len(d["mem"]), round(math.degrees(d["th"]), 1), d["axis"]) for d in doms]} variants={len(seeds)} | '
                  f'ALM best(d4>0.1)={alm_mm:+.2f}mm d4={d4:.3f} (any-d4 best {1000*(allc[0]["inf"]-L_inc):+.2f}mm) | '
                  f'exact gain={gain:+.4f}mm | {time.time()-t1:.0f}s | {verdict}', flush=True)
            log.append(dict(n=n, variants=len(seeds), alm_mm=alm_mm, d4=d4, any_best_mm=1000 * (allc[0]['inf'] - L_inc),
                            gain_mm=gain, verdict=verdict))
            if gain >= 1e-6 and ex[2] is not None:
                np.save(OUT / f'win_n{n}_{int(time.time())}.npy', ex[2])
                if args.publish and gain >= 0.5:
                    rep = bm.try_certify_and_publish([(n, ex[2], 'v22_b2_conveyor')], gen_tag='v22b2')
                    print('    CERT:', None if rep is None else str(rep)[:240], flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        (OUT / f'b2_{int(time.time())}.json').write_text(json.dumps(log, indent=1, default=str))
        try:
            eng.alm.close()
        except Exception:
            pass


if __name__ == '__main__':
    main()
