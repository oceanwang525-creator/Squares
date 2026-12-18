"""B2 follow-up for CONTINUE groups: two-step conveyor chains from the relaxed equal-L variants.

Level 1: conveyor variants of the incumbent (shifts +-1..4 pitches, tol 0.03..0.12) -> ALM (direct + crush);
level 2: the best 8 relaxed level-1 states (any d4) get a second conveyor round -> ALM -> exact polish.
Saves the best exact candidate per level; reports n / level / ALM best / d4 / exact gain.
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
from proto_dps import _worker_init, _polish_job, domains  # noqa: E402
from proto_lpkc import alm_eval, crush_batch  # noqa: E402
from proto_b2_conveyor import conveyor_variant  # noqa: E402

OUT = ROOT / 'scratch_opus' / 'b2_runs'


def variants_of(q0, L0, n, normalize_pose):
    out = []
    for d in domains(q0)[:3]:
        for s in (-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0):
            for tc in (0.03, 0.05, 0.08, 0.12):
                v = conveyor_variant(q0, L0, d, s, tol_crop=tc, tol_fill=tc)
                if v is not None and len(v) == n:
                    out.append(normalize_pose(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='*', type=int, default=[635])
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    import cert_publish as cp
    cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    from hyper_konig_ecmc_alm_5090 import _build_hyper_engine
    from scipy.spatial import cKDTree
    from family_bricks import sat_max_overlap, half_extent
    from deep_endcap import center_box
    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(8080)
    rng = np.random.default_rng(8080)

    def exact_L(q):
        hh = half_extent(q[:, 2])
        return max(float((q[:, 0] + hh).max() - (q[:, 0] - hh).min()), float((q[:, 1] + hh).max() - (q[:, 1] - hh).min()))

    OUT.mkdir(parents=True, exist_ok=True)
    try:
        for n in args.targets:
            L_inc, L_ref = bm.Ls[n], bm.ref[n]
            p_inc = normalize_pose(np.asarray(bm.gs[n], float))
            tree_inc = cKDTree(p_inc[:, :2])
            t0 = time.time()
            q0, L0 = center_box(bm.gs[n])
            lvl1 = variants_of(q0, L0, n, normalize_pose)
            _, r1 = alm_eval(eng, p_inc, L_inc, lvl1, normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
            cr = crush_batch(eng, (lvl1 * (1 + 96 // max(1, len(lvl1))))[:96], n, L_inc, rng) if lvl1 else []
            _, r1c = alm_eval(eng, p_inc, L_inc, cr[:64], normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap) if cr else (0, [])
            r1 = sorted(r1 + r1c, key=lambda d: d['inf'])
            print(f'n={n} L1: variants={len(lvl1)} ALM best={1000*(r1[0]["inf"]-L_inc):+.3f}mm d4={r1[0]["d4"]:.3f} '
                  f'(states within +1mm: {sum(1 for d in r1 if d["inf"]-L_inc < 1e-3)})', flush=True)
            bases = [d['q'] for d in r1[:8]]
            lvl2 = []
            for b in bases:
                qb, Lb = center_box(b)
                lvl2 += variants_of(qb, Lb, n, normalize_pose)
            seen = D4BasinSet(thresh=0.04)
            uniq = []
            for v in lvl2:
                if seen.is_novel(v):
                    seen.add(v)
                    uniq.append(v)
            r2 = []
            for s in range(0, len(uniq), 160):
                _, rr = alm_eval(eng, p_inc, L_inc, uniq[s:s + 160], normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
                r2 += rr
            if uniq:
                cr2 = crush_batch(eng, uniq[:96], n, L_inc, rng)
                _, rr = alm_eval(eng, p_inc, L_inc, cr2[:64], normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
                r2 += rr
            r2.sort(key=lambda d: d['inf'])
            allc = sorted(r1[:12] + r2[:24], key=lambda d: d['inf'])
            pick = [d for d in allc if d['d4'] > 0.10][:8] or allc[:8]
            outs = [f.result() for f in [pool.submit(_polish_job, (n, d['q'], L_inc, L_ref, 24.0, 'b2chain')) for d in pick]]
            best = min(outs, key=lambda o: o[1])
            gain = 1000 * (L_inc - best[1]) if best[1] < 1e8 else float('nan')
            print(f'n={n} L2: variants={len(uniq)} ALM best={1000*(r2[0]["inf"]-L_inc) if r2 else float("nan"):+.3f}mm '
                  f'd4={r2[0]["d4"] if r2 else float("nan"):.3f} | exact best gain={gain:+.4f}mm over {len(pick)} polishes '
                  f'| {time.time()-t0:.0f}s | {"CONTINUE" if gain >= 0.5 else "STOP-LOSS"}', flush=True)
            if best[2] is not None:
                np.save(OUT / f'chain_best_n{n}_{int(time.time())}.npy', best[2])
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        try:
            eng.alm.close()
        except Exception:
            pass


if __name__ == '__main__':
    main()
