"""Gen 50 Immediate Harvest: Dual-certify VERIFIED_WIN n=631 (-3.25mm!) & batch-crush all 362 Gen 50 seeds on RTX 5090."""
from __future__ import annotations
import collections, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN47 = ROOT / 'scratch_codex' / 'gen_47'
GEN49 = ROOT / 'scratch_codex' / 'gen_49'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
for _p in (HERE, GEN49, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

STOP_FILE = ROOT / 'STOP_CODEX.txt'
ELITE_DIR = ROOT / '.elite_archive'
LOG_JSONL = HERE / 'gen50_seed_crush_events.jsonl'


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for _p in (HERE, GEN49, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def _cpu_polish_job(task):
    n, q_in, L_inc, L_ref, tag, budget = task
    if STOP_FILE.exists():
        return (n, 1e9, None, tag)
    try:
        from fast_exact_polish import fast_polish_candidate
        bL, bq = fast_polish_candidate(q_in, L_inc, L_ref, budget=budget)
        return (n, float(bL), bq, tag)
    except Exception:
        return (n, 1e9, None, tag)


def _load_npz_arrs(fp: Path) -> List[np.ndarray]:
    out = []
    try:
        z = np.load(fp, allow_pickle=True)
        for k in ('Q', 'arrs', 'arr', 'q', 'pos', 'pose', 'seeds'):
            if k in z:
                v = np.asarray(z[k], dtype=np.float64)
                if v.ndim == 2 and v.shape[1] == 3:
                    out.append(v)
                elif v.ndim == 3 and v.shape[2] == 3:
                    for i in range(len(v)):
                        out.append(v[i])
                return out
        for k in z.files:
            v = np.asarray(z[k])
            if v.ndim == 2 and v.shape[1] == 3:
                out.append(v.astype(np.float64)); return out
            if v.ndim == 3 and v.shape[2] == 3:
                for i in range(len(v)):
                    out.append(v[i].astype(np.float64))
                return out
    except Exception:
        pass
    return out


def main():
    from scipy.optimize import linprog, OptimizeWarning
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

    from cert_publish import CertifiedBookManager
    from family_bricks import sat_max_overlap, half_extent
    from fast_exact_polish import run_sparse_soc_fast

    def exact_L(q: np.ndarray) -> float:
        h = half_extent(q[:, 2])
        return max(
            float((q[:, 0] + h).max() - (q[:, 0] - h).min()),
            float((q[:, 1] + h).max() - (q[:, 1] - h).min()),
        )

    bm = CertifiedBookManager()
    print(f'=== GEN 50 SEED HARVEST START | book={bm.path.name} score={float(bm.worse_score):.12f} ===', flush=True)

    # 1) IMMEDIATE PRIORITY: Polish & Dual-Certify VERIFIED_WIN_s545_n631_L25.605465.npz (-3.25mm!!)!
    win_631 = ROOT / 'scratch_codex' / 'gen_50_algo' / 'seeds' / 'VERIFIED_WIN_s545_n631_L25.605465.npz'
    if win_631.exists():
        arrs = _load_npz_arrs(win_631)
        if arrs and len(arrs[0]) == 631:
            q631 = arrs[0]
            print(f'  Polishing VERIFIED_WIN n=631 (raw L={exact_L(q631):.9f}, ov={sat_max_overlap(q631):.3e}, cur={bm.Ls[631]:.9f})...', flush=True)
            qp = run_sparse_soc_fast(q631, steps=44, budget=18.0, initial_radius=0.0005, max_rad=0.0018, finish=True)
            if qp is not None and exact_L(qp) < exact_L(q631) and sat_max_overlap(qp) < 0.0:
                q631 = qp
                print(f'  After SOC polish: n=631 L={exact_L(q631):.9f} ov={sat_max_overlap(q631):.3e}', flush=True)
            old_sc = float(bm.worse_score)
            rep = bm.try_certify_and_publish([(631, q631, 'g50_s545_clone')], gen_tag='gen50_s545', cascade_lshell=True, polish_cascade=True)
            if rep is not None:
                print(f'*** [INSTANT WORLD-RECORD WIN!] {old_sc:.12f} -> {float(bm.worse_score):.12f} (dg={old_sc-float(bm.worse_score):+.9f}) wins={rep["wins"]} ***', flush=True)
                with LOG_JSONL.open('a', encoding='utf8') as f:
                    f.write(json.dumps({'ts': time.time(), 'old': old_sc, 'new': float(bm.worse_score), 'wins': rep['wins'], 'book': bm.path.name}) + '\n')

    # 2) Gather ALL unbiased Gen 50 seeds from gen_50_algo/seeds + gen_50_c4/seeds (skip legacy p3_* softmin!)
    by_n: Dict[int, List[Tuple[int, str, np.ndarray]]] = collections.defaultdict(list)
    seed_dirs = [
        (ROOT / 'scratch_codex' / 'gen_50_algo' / 'seeds', 'algo'),
        (ROOT / 'scratch_codex' / 'gen_50_c4' / 'seeds', 'c4'),
    ]
    for sdir, src in seed_dirs:
        if not sdir.exists():
            continue
        for fp in sorted(sdir.glob('*.npz')):
            if fp.name.startswith('p3_') or fp.name.startswith('VERIFIED_WIN_'):
                continue
            prio = 0 if fp.name.startswith(('s545_', 'clone_', 'deepdt_')) else (1 if fp.name.startswith(('c4_', 'c4asym_', 'dtbh_', 'eqnlp_', 'exc_')) else 2)
            for q in _load_npz_arrs(fp):
                if q.ndim == 2 and q.shape[1] == 3 and 1 <= len(q) <= 1000 and np.isfinite(q).all():
                    by_n[len(q)].append((prio, fp.stem[:20], q))

    print(f'Loaded {sum(len(v) for v in by_n.values())} unbiased Gen 50 seeds across {len(by_n)} unique groups.', flush=True)

    # Spawn 12 pure-CPU polish workers BEFORE CUDA init!
    pool = ProcessPoolExecutor(max_workers=12, initializer=_worker_init)
    _ = [f.result() for f in [pool.submit(os.getpid) for _ in range(12)]]

    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine
    from gpu_ecmc_5090 import GPUEcmcEngine
    from gpu_engine import normalize_pose, D4BasinSet

    alm = GPUAlmLbfgsEngine()
    ecmc = GPUEcmcEngine()
    rng = np.random.default_rng(2026121750)

    def bank_elite(n_b: int, gap_v: float, q_b: np.ndarray):
        ELITE_DIR.mkdir(exist_ok=True)
        ef = ELITE_DIR / f'n_{n_b}.npz'
        arrs, gaps = [], []
        if ef.exists():
            try:
                d = np.load(ef)
                arrs = list(d['arrs']); gaps = list(d['gaps'])
            except Exception:
                pass
        bset = D4BasinSet(thresh=0.045)
        for a in arrs:
            bset.add(normalize_pose(a))
        qn = normalize_pose(q_b)
        if bset.is_novel(qn):
            arrs.append(qn); gaps.append(float(gap_v))
            idx = np.argsort(gaps)[:16]
            np.savez_compressed(ef, arrs=np.asarray([arrs[i] for i in idx], np.float64), gaps=np.asarray([gaps[i] for i in idx], np.float64))

    pending = []
    total_wins = 0

    def drain(force=False):
        nonlocal pending, total_wins
        wins = []; still = []
        for fut, nf, tgf in pending:
            if force or fut.done():
                try:
                    nr, bL, bq, tg = fut.result()
                    if bq is not None and bL < float(bm.Ls[nr]) - 1e-8:
                        wins.append((nr, bq, tg))
                except Exception:
                    pass
            else:
                still.append((fut, nf, tgf))
        pending = still
        if wins:
            old_sc = float(bm.worse_score)
            rep = bm.try_certify_and_publish(wins, gen_tag='gen50_seed', cascade_lshell=True, polish_cascade=True)
            if rep is not None:
                total_wins += len(rep['wins'])
                new_sc = float(bm.worse_score)
                with LOG_JSONL.open('a', encoding='utf8') as f:
                    f.write(json.dumps({'ts': time.time(), 'old': old_sc, 'new': new_sc, 'wins': rep['wins'], 'book': bm.path.name}) + '\n')
                print(f'*** [GEN50 SEED WIN!] {old_sc:.12f} -> {new_sc:.12f} (dg={old_sc-new_sc:+.9f}) wins={rep["wins"]} ***', flush=True)

    # Order groups: highest-priority localized-seam & deepdt groups first!
    ordered_ns = sorted(by_n.keys(), key=lambda nn: (min(x[0] for x in by_n[nn]), nn))
    try:
        for idx_g, n in enumerate(ordered_ns, 1):
            if STOP_FILE.exists():
                break
            drain(False)
            items = sorted(by_n[n], key=lambda x: x[0])
            L_cur = float(bm.Ls[n])
            L_ref = float(bm.ref.get(n, L_cur))
            # Build B=170 batch: raw seeds + micro-jittered replicas + slight compression/expansion copies!
            raw_qs = [x[2] for x in items[:85]]
            batch = []
            for q in raw_qs:
                batch.append(q.copy())
            k_rep = 0
            while len(batch) < 170:
                base = raw_qs[k_rep % len(raw_qs)].copy()
                amp = 0.0015 if (k_rep // len(raw_qs)) % 2 == 0 else 0.006
                base[:, :2] += rng.uniform(-amp, amp, (n, 2))
                base[:, 2] += rng.uniform(-2.0 * amp, 2.0 * amp, n)
                batch.append(base)
                k_rep += 1

            t0 = time.monotonic()
            p1, L1, v1 = alm.polish_two_stage(batch, top_f64=170)
            pr1 = L1 + 60.0 * np.maximum(0.0, v1)
            # Also give top 10 survivors a fast 180-cycle ECMC dislocation slip -> 2nd FP64 ALM!
            ec_in = [p1[int(i)] for i in np.argsort(pr1)[:10] if np.isfinite(p1[int(i)]).all()]
            p_ec, _ = ecmc.run_ecmc(ec_in, B=170, L_tgt=L_cur - 0.015, n_cycles=180, chains_per_cyc=12, chain_len=3.0, rng=rng)
            p2, L2, v2 = alm.polish_two_stage([p_ec[i] for i in range(170)], top_f64=170)

            scored = []
            for P_s, L_s, V_s, tg in ((p1, L1, v1, 'g50_alm'), (p2, L2, v2, 'g50_ecmc')):
                pr = L_s + 60.0 * np.maximum(0.0, V_s)
                for j in np.argsort(pr)[:20]:
                    qj = P_s[int(j)]
                    if not np.isfinite(qj).all():
                        continue
                    ov = float(sat_max_overlap(qj))
                    L_inf = exact_L(qj) / max(0.5, 1.0 - max(0.0, ov))
                    scored.append((L_inf, ov, normalize_pose(qj), tg))
            scored.sort(key=lambda x: x[0])

            best_L = scored[0][0] if scored else 999.0
            bset = D4BasinSet(thresh=0.025)
            n_sub = 0; n_bank = 0
            for L_inf, ov, qn, tg in scored:
                if bset.is_novel(qn):
                    bset.add(qn)
                    if L_inf < L_cur + 0.020 and n_bank < 3:
                        bank_elite(n, L_inf - L_cur, qn)
                        n_bank += 1
                    if L_inf < L_cur + 0.0025 and n_sub < 4:
                        fut = pool.submit(_cpu_polish_job, (n, qn, L_cur, L_ref, tg, 18.0))
                        pending.append((fut, n, tg))
                        n_sub += 1
            print(
                f'[{idx_g:2d}/{len(ordered_ns)}] n={n:4d} seeds={len(raw_qs):2d} L_cur={L_cur:.6f} -> best_L={best_L:.6f} '
                f'(dL={L_cur-best_L:+.6f}) sub={n_sub} bank={n_bank} dt={time.monotonic()-t0:.2f}s | sc={float(bm.worse_score):.9f}',
                flush=True,
            )
    finally:
        drain(True)
        pool.shutdown(wait=True)
        print(f'=== GEN 50 SEED HARVEST DONE | wins={total_wins} final={float(bm.worse_score):.12f} ===', flush=True)


if __name__ == '__main__':
    main()
