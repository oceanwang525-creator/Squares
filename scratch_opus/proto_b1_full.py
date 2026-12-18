"""Route B1 at full scale: periodic crystals (no p0 seed) for every main-mine group, with near-miss chaining.

Targets: n >= 300, non-square, L_n - L_ref > 0.5 mm on the CURRENT book (largest score gap first).
Per target:
  seeds  = count-n periodic crystals (+30 mm window; excess pruned) + König merges crystal x crystal and
           crystal x neighbour incumbent (gs[n+-1], gs[n+-2]); the target's own incumbent is never a seed;
  relax  = FP32->FP64 ALM direct + anisotropic crush -> ALM (incumbent = pinned reference row only);
  polish = exact CPU polish of the best macro-different (d4 > 0.10) candidates.
Near miss (exact >= -2 mm, or ALM <= +1 mm with d4 > 0.10) -> chain stage around the polished stone:
  conveyor variants (front crop + tail König backfill) and the engine's sa_epitaxial_crush /
  elite_bhpt_crush / deformable_asc episodes seeded from the stone, then exact polish vs the incumbent.
Exact gains >= --publish_mm are dual-certified and published (with --publish); every strict gain is saved.
The book is hot-synced every 8 targets (the live solver keeps publishing).
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'scratch_opus', ROOT / 'app', ROOT / 'scratch_codex' / 'gen_49', ROOT / 'scratch_codex' / 'gen_47',
           ROOT / 'scratch_codex' / 'gen_35', ROOT / 'scratch_codex' / 'gen_12' / 'sqp', ROOT / '.public-merge-inputs',
           ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
from proto_dps import _worker_init, _polish_job, domains  # noqa: E402
from proto_lpkc import alm_eval, crush_batch  # noqa: E402
from proto_b1_periodic import wide_bank  # noqa: E402
from proto_b2_conveyor import conveyor_variant  # noqa: E402

STOP = ROOT / 'STOP.txt'
OUT = ROOT / 'scratch_opus' / 'b1_full'


def main_mine(bm):
    out = []
    for n in range(300, 1001):
        if n == math.isqrt(n) ** 2 or n not in bm.Ls:
            continue
        g = bm.Ls[n] - bm.ref.get(n, bm.Ls[n])
        if 1000 * g > 0.5:
            out.append((g / math.sqrt(n), n))
    return [n for _, n in sorted(out, reverse=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='*', type=int)
    ap.add_argument('--window', type=float, default=0.030)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--polish_top', type=int, default=6)
    ap.add_argument('--budget', type=float, default=18.0)
    ap.add_argument('--publish', action='store_true')
    ap.add_argument('--publish_mm', type=float, default=0.5)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    import cert_publish as cp
    if not args.publish:
        cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    from hyper_desktop_engine import _hot_sync_book, _drop_excess_smart
    targets = args.targets or main_mine(bm)
    if args.limit:
        targets = targets[:args.limit]
    t_all = time.time()
    bank = wide_bank(bm.gs, bm.Ls, bm.ref, targets, args.window)
    covered = sum(1 for n in targets if bank.get(n))
    print(f'B1-full: {len(targets)} main-mine targets on {bm.path.name}; periodic bank (+{1000*args.window:.0f}mm) '
          f'covers {covered} in {time.time()-t_all:.1f}s', flush=True)

    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    from hyper_konig_ecmc_alm_5090 import _build_hyper_engine
    from scipy.spatial import cKDTree
    from family_bricks import sat_max_overlap, half_extent
    from gpu_engine import konig_scc_sample, _pose_in_box, _phase_lock_pose, _orth_phase, POSE_SPECS
    from deep_endcap import center_box
    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(20261218)
    rng = np.random.default_rng(20261218)

    def exact_L(q):
        hh = half_extent(q[:, 2])
        return max(float((q[:, 0] + hh).max() - (q[:, 0] - hh).min()), float((q[:, 1] + hh).max() - (q[:, 1] - hh).min()))

    def merge(A, B, n, L_try, seen, out, cap):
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
                    out.append(qh)
                    if len(out) >= cap:
                        return

    def polish(n, cands, L_inc, L_ref, tag):
        outs = [f.result() for f in [pool.submit(_polish_job, (n, d['q'], L_inc, L_ref, args.budget, tag)) for d in cands]]
        ok = [o for o in outs if o[2] is not None and o[1] < 1e8]
        return min(ok, key=lambda o: o[1]) if ok else None

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'stones').mkdir(exist_ok=True)
    log = []
    wins = []
    try:
        for ti, n in enumerate(targets):
            if STOP.exists():
                print('STOP.txt seen -> stopping', flush=True)
                break
            if ti and ti % 8 == 0 and _hot_sync_book(bm):
                print(f'  [HOT-SYNC] now on {bm.path.name}', flush=True)
            t1 = time.time()
            L_inc, L_ref = bm.Ls[n], bm.ref[n]
            items = sorted(bank.get(n, []), key=lambda t: t[0])
            seen = D4BasinSet(thresh=0.05)
            seen.add(normalize_pose(np.asarray(bm.gs[n], float)))  # never re-propose the incumbent itself
            direct, hybrids = [], []
            for dL, src, op, arr in items:
                q = arr if len(arr) == n else (_drop_excess_smart(arr, n, exact_L(arr)) if len(arr) > n else None)
                if q is not None and len(q) == n:
                    qn = normalize_pose(q)
                    if seen.is_novel(qn):
                        seen.add(qn)
                        direct.append(qn)
            crys = items[:8]
            for i in range(len(crys)):
                for j in range(i + 1, len(crys)):
                    if crys[i][1] != crys[j][1] and len(crys[i][3]) + len(crys[j][3]) >= n and len(hybrids) < 40:
                        merge(crys[i][3], crys[j][3], n, L_inc + max(crys[i][0], crys[j][0]) + 0.001, seen, hybrids, 40)
            for dL, src, op, arr in crys[:4]:
                for m in (n + 1, n - 1, n + 2):
                    if m in bm.gs and len(hybrids) < 56:
                        merge(arr, bm.gs[m], n, L_inc + max(dL, 0.0) + 0.001, seen, hybrids, 56)
            seeds = direct + hybrids
            if not seeds:
                print(f'n={n:4d} gap={1000*(L_inc-L_ref):.2f}mm crystals={len(items)} seeds=0 | STOP-LOSS ({time.time()-t1:.0f}s)', flush=True)
                log.append(dict(n=n, crystals=len(items), seeds=0, verdict='no seeds'))
                continue
            p_inc = normalize_pose(np.asarray(bm.gs[n], float))
            tree_inc = cKDTree(p_inc[:, :2])
            _, d_res = alm_eval(eng, p_inc, L_inc, seeds, normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
            crushed = crush_batch(eng, (seeds * (1 + 96 // len(seeds)))[:96], n, L_inc, rng)
            _, c_res = alm_eval(eng, p_inc, L_inc, crushed[:64], normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
            allc = sorted(d_res + c_res, key=lambda d: d['inf'])
            macro = [d for d in allc if d['d4'] > 0.10]
            b = macro[0] if macro else (allc[0] if allc else None)
            alm_mm = 1000 * (b['inf'] - L_inc) if b else float('nan')
            d4 = b['d4'] if b else float('nan')
            ex = polish(n, (macro or allc)[:args.polish_top], L_inc, L_ref, 'b1full')
            gain = 1000 * (L_inc - ex[1]) if ex else float('nan')
            chain_gain = float('nan')
            near = (ex is not None and gain >= -2.0) or (b is not None and alm_mm <= 1.0 and d4 > 0.10)
            if near and ex is not None:
                stone, L_st = ex[2], ex[1]
                np.save(OUT / 'stones' / f'n{n}_stone_{1000*(L_st-L_inc):+.3f}mm.npy', stone)
                cands = []
                qc, Lc = center_box(stone)
                for dd in domains(qc)[:3]:
                    for s in (-2.0, -1.0, 1.0, 2.0):
                        for tc in (0.05, 0.10):
                            v = conveyor_variant(qc, Lc, dd, s, tol_crop=tc, tol_fill=tc)
                            if v is not None and len(v) == n:
                                cands.append(normalize_pose(v))
                gs_s = {m: bm.gs[m] for m in (n - 2, n - 1, n + 1, n + 2) if m in bm.gs}
                gs_s[n] = stone
                Ls_s = {m: bm.Ls[m] for m in gs_s}
                Ls_s[n] = L_st
                params = {'delta': 1.0, 'scale': 1.0, 'rad': 1.0, 'breathe': 0.038}
                for op in ('sa_epitaxial_crush', 'elite_bhpt_crush'):
                    try:
                        r = eng.run_episode(n, op, params, gs_s, Ls_s, [], STOP)
                        cands += [qi for _, qi, _, _, _ in r[4][:4]]
                    except Exception as exc:
                        print(f'   chain {op} failed: {exc}', flush=True)
                try:
                    r = eng.run_deformable_asc_episode(n, normalize_pose(stone), L_st, [], STOP)
                    cands += [qi for _, qi, _, _, _ in r[4][:4]]
                except Exception as exc:
                    print(f'   chain deformable failed: {exc}', flush=True)
                if cands:
                    _, ch = alm_eval(eng, p_inc, L_inc, cands, normalize_pose, D4BasinSet, tree_inc, exact_L, sat_max_overlap)
                    exc_ = polish(n, ch[:args.polish_top], L_inc, L_ref, 'b1chain')
                    if exc_ is not None:
                        chain_gain = 1000 * (L_inc - exc_[1])
                        if exc_[1] < ex[1]:
                            ex = exc_
                            gain = 1000 * (L_inc - ex[1])
            verdict = 'WIN' if gain >= args.publish_mm else ('near' if near else 'STOP-LOSS')
            print(f'n={n:4d} gap={1000*(L_inc-L_ref):.2f}mm crystals={len(items)} seeds={len(direct)}+{len(hybrids)} | '
                  f'ALM best(d4>0.1)={alm_mm:+.2f}mm d4={d4:.3f} | exact={gain:+.4f}mm'
                  f'{"" if math.isnan(chain_gain) else f" chain={chain_gain:+.4f}mm"} | {time.time()-t1:.0f}s | {verdict}', flush=True)
            log.append(dict(n=n, gap_mm=1000 * (L_inc - L_ref), crystals=len(items), seeds=len(seeds), alm_mm=alm_mm,
                            d4=d4, gain_mm=gain, chain_mm=chain_gain, verdict=verdict))
            if ex is not None and gain > 1e-6:
                np.save(OUT / f'gain_n{n}_{gain:.4f}mm_{int(time.time())}.npy', ex[2])
                wins.append((n, gain))
                if args.publish and gain >= args.publish_mm:
                    rep = bm.try_certify_and_publish([(n, ex[2], 'v22_b1full')], gen_tag='v22b1full')
                    print('    CERT:', None if rep is None else {k: str(v)[:90] for k, v in rep.items() if k in ('book', 'wins', 'total_gain', 'new_tr')}, flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        (OUT / f'b1_full_{int(time.time())}.json').write_text(json.dumps(log, indent=1, default=str))
        n_done = len(log)
        near = [r for r in log if r.get('verdict') in ('near', 'WIN')]
        print(f'=== B1-full done: {n_done} targets in {time.time()-t_all:.0f}s | near-miss={len(near)} | strict gains={wins} ===', flush=True)
        try:
            eng.alm.close()
        except Exception:
            pass


if __name__ == '__main__':
    main()
