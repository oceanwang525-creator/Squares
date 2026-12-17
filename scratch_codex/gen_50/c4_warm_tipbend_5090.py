"""Gen 50A: Warm-Seeded C4 Tip-Bend / Diagonal Shear-Wave & Zero-Drift Ribbon RTX 5090 Relaxer.

Directly attacks Subagent A's 102 verified crystal seeds (18 brand-new C4 crystals in n=341..1000
where our book previously had 0/692, incl. 6 untouched integer ceilings 345/605/656/708/709/1000
and 12 frontiers within +5.3..+16.6mm of L_cur, plus 29 Gobel 45-deg / 0.8229 ribbon breakers!).

Why this unlocks the final 5..16mm that local CPU SQP/SOC could not reach:
  1. Preserves the compiled C4 / Ribbon crystal topology via GENTLE-TO-MEDIUM warm annealing
     (T = 0.0004..0.015, L0 = L_cur + 0.035..0.14 -> L1 = L_cur - 0.018) inside our 1-warp
     `gpu_c4_c2_crystallizer_5090.cu` kernel (4x fewer DOF under exact C4!), allowing the 4 arm
     tips to bend 3-8 deg, diagonal shear waves to slip, and 1-2 corner ortho squares to slide!
  2. Immediately feeds top 170 relaxed states into kink-free 4-corner FP64 `GPUAlmLbfgsEngine`
     (which ALSO releases C4/C2 symmetry for bonus asymmetric drop!) -> optional ECMC dislocation
     slip round -> async 12-CPU `fast_exact_polish` -> atomic 1000x2 dual cert + L-shell cascade!
  3. Banks every novel feasible C4/Ribbon stepping stone into `.elite_archive/n_{n}.npz`!
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN47 = ROOT / 'scratch_codex' / 'gen_47'
GEN48 = ROOT / 'scratch_codex' / 'gen_48'
GEN49 = ROOT / 'scratch_codex' / 'gen_49'
GEN50_C4 = ROOT / 'scratch_codex' / 'gen_50_c4'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
for _p in (HERE, GEN49, GEN48, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

STOP_FILE = ROOT / 'STOP_CODEX.txt'
ELITE_DIR = ROOT / '.elite_archive'
MANIFEST_PATH = GEN50_C4 / 'seeds_manifest.json'
LOG_JSONL = HERE / 'gen50a_c4_tipbend_events.jsonl'


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for _p in (HERE, GEN49, GEN48, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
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


def _extract_c4_orbits(Q: np.ndarray) -> Optional[np.ndarray]:
    """Reorder a C4-symmetric packing Q (n, 3) into exact orbit layout expected by gpu_c4_c2_crystallizer_5090.cu:
       [rep_0..rep_{K-1}, rot90(rep_0..K-1), rot180(..), rot270(..), optional center (0,0)].
    Returns None if Q is not closely C4-symmetric.
    """
    n = len(Q)
    if n % 4 not in (0, 1):
        return None
    K = n // 4
    has_cen = n - 4 * K
    used = np.zeros(n, dtype=bool)
    cen_idx = -1
    if has_cen:
        r2 = Q[:, 0] ** 2 + Q[:, 1] ** 2
        cen_idx = int(np.argmin(r2))
        if r2[cen_idx] > 0.04:
            return None
        used[cen_idx] = True

    reps = []
    for i in range(n):
        if used[i]:
            continue
        x, y, a = float(Q[i, 0]), float(Q[i, 1]), float(Q[i, 2])
        imgs = [(x, y), (-y, x), (-x, -y), (y, -x)]
        orbit_ids = [i]
        used[i] = True
        ok = True
        for tx, ty in imgs[1:]:
            best_j = -1; best_d2 = 0.08
            for j in range(n):
                if used[j]:
                    continue
                d2 = (Q[j, 0] - tx) ** 2 + (Q[j, 1] - ty) ** 2
                if d2 < best_d2:
                    best_d2 = d2; best_j = j
            if best_j < 0:
                ok = False; break
            used[best_j] = True
            orbit_ids.append(best_j)
        if not ok:
            return None
        reps.append((x, y, a))

    if len(reps) != K:
        return None
    out = np.zeros((n, 3), dtype=np.float32)
    for k, (x, y, a) in enumerate(reps):
        out[k] = (x, y, a)
        out[K + k] = (-y, x, a)
        out[2 * K + k] = (-x, -y, a)
        out[3 * K + k] = (y, -x, a)
    if has_cen:
        out[4 * K] = (0.0, 0.0, float(Q[cen_idx, 2]))
    return out


def _build_warm_batch(
    seeds_Q: List[np.ndarray],
    sym_fold: int,
    B: int,
    L_cur: float,
    th_hint: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build B warm-seeded tip-bend / shear-wave annealing chains around compiled crystal seeds!"""
    n = len(seeds_Q[0])
    K = n // sym_fold
    pos = np.zeros((B, n, 3), dtype=np.float32)
    L0 = np.zeros(B, dtype=np.float32)
    L1 = np.zeros(B, dtype=np.float32)
    Tm = np.zeros(B, dtype=np.float32)
    Te = np.full(B, 2e-8, dtype=np.float32)
    th = np.zeros(B, dtype=np.float32)
    nw = np.zeros(B, dtype=np.float32)
    nm = np.zeros(B, dtype=np.int32)

    for b in range(B):
        Q = seeds_Q[b % len(seeds_Q)].copy()
        reg = b % 10
        if reg < 4:
            # Regime 0 (40%): Ultra-gentle pure-physical tip-bend & shear-wave slip (preserves crystal 100%!)
            L0[b] = float(L_cur + 0.025 + 0.035 * ((b // 10) % 4) / 3.0)
            L1[b] = float(L_cur - 0.004 - 0.014 * ((b % 4) / 3.0))
            Tm[b] = float(10.0 ** (-3.6 + 0.9 * ((b % 4) / 3.0)))  # 2.5e-4 .. 2.0e-3
            nm[b] = 0
            nw[b] = 0.0
            jxy, ja = 0.008, 0.015
        elif reg < 8:
            # Regime 1 (40%): Medium seam-remelt + gentle spatial crystal field (allows 1-2 corner ortho slides!)
            L0[b] = float(L_cur + 0.055 + 0.055 * ((b // 10) % 4) / 3.0)
            L1[b] = float(L_cur - 0.006 - 0.016 * ((b % 4) / 3.0))
            Tm[b] = float(10.0 ** (-2.8 + 0.9 * ((b % 4) / 3.0)))  # 1.6e-3 .. 1.2e-2
            nm[b] = 3 if sym_fold == 4 else (5 if sym_fold == 2 else 6)
            nw[b] = float(0.004 + 0.006 * ((b % 3) / 2.0))
            jxy, ja = 0.025, 0.045
        else:
            # Regime 2 (20%): Deep warm crystal remodel (explores neighboring shear-wave & tip-bend basins!)
            L0[b] = float(L_cur + 0.11 + 0.08 * ((b // 10) % 3) / 2.0)
            L1[b] = float(L_cur - 0.008 - 0.018 * ((b % 2)))
            Tm[b] = float(10.0 ** (-2.1 + 0.5 * ((b % 2))))  # 8e-3 .. 2.5e-2
            nm[b] = 3 if sym_fold == 4 else 1
            nw[b] = 0.008
            jxy, ja = 0.06, 0.10

        th[b] = float(th_hint + rng.uniform(-0.04, 0.04))
        # Apply symmetry-consistent initial jitter ONLY to representatives (kernel expands orbits!)
        if sym_fold == 4:
            pos[b] = Q
            pos[b, :K, :2] += rng.normal(0.0, jxy, (K, 2)).astype(np.float32)
            pos[b, :K, 2] += rng.normal(0.0, ja, K).astype(np.float32)
            # Also explicitly try slight outer-tip bend (+-4 deg) on outer tilted reps!
            if b % 2 == 1:
                r_dist = np.hypot(pos[b, :K, 0], pos[b, :K, 1])
                outer_t = (np.abs(pos[b, :K, 2]) > 0.05) & (r_dist > 0.30 * L_cur)
                pos[b, :K, 2][outer_t] += np.float32(rng.uniform(-0.10, 0.10))
        else:
            pos[b] = Q.astype(np.float32)
            pos[b, :, :2] += rng.normal(0.0, jxy, (n, 2)).astype(np.float32)
            pos[b, :, 2] += rng.normal(0.0, ja, n).astype(np.float32)
    return pos, L0, L1, Tm, Te, th, nw, nm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--moves', type=int, default=2_600_000)
    ap.add_argument('--only-c4', action='store_true')
    ap.add_argument('--targets', type=int, nargs='*', default=None)
    args = ap.parse_args()

    from scipy.optimize import linprog, OptimizeWarning
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

    from cert_publish import CertifiedBookManager
    from family_bricks import sat_max_overlap, half_extent

    def exact_L(q: np.ndarray) -> float:
        h = half_extent(q[:, 2])
        return max(
            float((q[:, 0] + h).max() - (q[:, 0] - h).min()),
            float((q[:, 1] + h).max() - (q[:, 1] - h).min()),
        )

    bm = CertifiedBookManager()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf8'))
    # Group all 102 seed files by n
    seeds_by_n: Dict[int, List[dict]] = {}
    for entry in manifest.get('all_files', manifest.get('best_per_n', [])):
        seeds_by_n.setdefault(int(entry['n']), []).append(entry)
    for entry in manifest.get('best_per_n', []):
        nn = int(entry['n'])
        if nn not in seeds_by_n:
            seeds_by_n[nn] = [entry]

    # Priority order: 18 C4 crystals in n=341..1000 FIRST (closest gap first!), then Gobel/0.8229 ribbons!
    c4_priority = [556, 380, 421, 876, 464, 509, 937, 656, 345, 605, 341, 344, 705, 817, 604, 708, 709, 1000]
    ribbon_priority = [294, 200, 170, 124, 66, 233, 53, 86, 106, 151, 177, 205, 266, 300, 68, 84, 103, 105, 204, 125, 174, 201, 51, 67, 104]
    if args.targets:
        order_n = [n for n in args.targets if n in seeds_by_n]
    elif args.only_c4:
        order_n = [n for n in c4_priority if n in seeds_by_n]
    else:
        seen = set()
        order_n = []
        for n in c4_priority + ribbon_priority + sorted(seeds_by_n):
            if n in seeds_by_n and n not in seen:
                seen.add(n); order_n.append(n)

    # Spawn pure-CPU workers BEFORE initializing CUDA!
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    _ = [f.result() for f in [pool.submit(os.getpid) for _ in range(args.workers)]]

    from c4_c2_world_record_5090 import GPUCrystallizerEngine
    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine
    from gpu_ecmc_5090 import GPUEcmcEngine
    from gpu_engine import normalize_pose, D4BasinSet

    crys = GPUCrystallizerEngine()
    alm = GPUAlmLbfgsEngine()
    ecmc = GPUEcmcEngine()
    rng = np.random.default_rng(2026121750)

    print(f'=== GEN 50A WARM-SEEDED C4 TIP-BEND & RIBBON RELAXER | targets={len(order_n)} B={args.B} moves={args.moves/1e6:.1f}M book={bm.path.name} ===', flush=True)

    pending = []
    total_wins = 0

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
            rep = bm.try_certify_and_publish(wins, gen_tag='gen50a_c4', cascade_lshell=True, polish_cascade=True)
            if rep is not None:
                total_wins += len(rep['wins'])
                new_sc = float(bm.worse_score)
                with LOG_JSONL.open('a', encoding='utf8') as f:
                    f.write(json.dumps({'ts': time.time(), 'old': old_sc, 'new': new_sc, 'wins': rep['wins'], 'book': bm.path.name}) + '\n')
                print(f'*** [GEN50A BREAKTHROUGH!] {old_sc:.12f} -> {new_sc:.12f} (dg={old_sc-new_sc:+.9f}) wins={rep["wins"]} ***', flush=True)

    try:
        for idx_t, n in enumerate(order_n, 1):
            if STOP_FILE.exists():
                break
            drain(False)
            L_cur = float(bm.Ls[n])
            L_ref = float(bm.ref.get(n, L_cur))
            entries = seeds_by_n[n]
            raw_Qs = []
            c4_Qs = []
            th_vals = []
            for e in entries:
                fp = Path(e['path'])
                if not fp.exists():
                    continue
                z = np.load(fp, allow_pickle=True)
                Q = np.asarray(z['Q'], dtype=np.float64)
                if Q.shape != (n, 3) or not np.isfinite(Q).all():
                    continue
                raw_Qs.append(Q)
                a_mod = ((Q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
                tl = a_mod[np.abs(a_mod) > 0.05]
                if len(tl):
                    th_vals.append(float(np.median(tl)))
                if e.get('mode') == 'c4':
                    orb = _extract_c4_orbits(Q)
                    if orb is not None:
                        c4_Qs.append(orb)
            if not raw_Qs:
                continue
            th_hint = float(np.median(th_vals)) if th_vals else -math.atan(1.0 / 3.0)
            t0 = time.monotonic()

            # Stage 1: Warm-seeded GPU annealing (exact C4 sym_fold=4 if C4 crystal, else free sym_fold=1!)
            sf = 4 if c4_Qs else 1
            seed_bank = c4_Qs if sf == 4 else raw_Qs
            pos_in, L0, L1, Tm, Te, th_a, nw_a, nm_a = _build_warm_batch(seed_bank, sf, args.B, L_cur, th_hint, rng)
            p_crys, E_crys = crys.run_crystallize(pos_in, sf, L0, L1, Tm, Te, th_a, nw_a, nm_a, args.moves, rng)

            # Stage 2: Top 170 lowest-energy -> FP64 Kink-Free 4-Corner ALM-LBFGS (SYMMETRY RELEASED!)
            top_idx = np.argsort(E_crys)[:170]
            p_alm, L_alm, v_alm = alm.polish_two_stage([p_crys[int(i)] for i in top_idx], top_f64=170)

            # Stage 3: Take top 12 ALM survivors -> Rejection-Free ECMC dislocation slip -> 2nd FP64 ALM-LBFGS!
            proxy = L_alm + 60.0 * np.maximum(0.0, v_alm)
            ec_seeds = [p_alm[int(i)] for i in np.argsort(proxy)[:12] if np.isfinite(p_alm[int(i)]).all()]
            p_ec, _ = ecmc.run_ecmc(ec_seeds, B=170, L_tgt=L_cur - 0.015, n_cycles=260, chains_per_cyc=12, chain_len=3.0, rng=rng)
            p_alm2, L_alm2, v_alm2 = alm.polish_two_stage([p_ec[i] for i in range(170)], top_f64=170)

            # Combine Stage 2 + Stage 3 best candidates
            cand_all = []
            for P_set, L_set, V_set, tag_s in ((p_alm, L_alm, v_alm, f'g50_sf{sf}'), (p_alm2, L_alm2, v_alm2, f'g50_ec{sf}')):
                pr = L_set + 60.0 * np.maximum(0.0, V_set)
                for j in np.argsort(pr)[:24]:
                    qj = P_set[int(j)]
                    if not np.isfinite(qj).all():
                        continue
                    ov = float(sat_max_overlap(qj))
                    L_inf = exact_L(qj) / max(0.5, 1.0 - max(0.0, ov))
                    cand_all.append((L_inf, ov, normalize_pose(qj), tag_s))
            cand_all.sort(key=lambda x: x[0])

            best_L = cand_all[0][0] if cand_all else 999.0
            best_ov = cand_all[0][1] if cand_all else 999.0
            bset = D4BasinSet(thresh=0.030)
            n_sub = 0; n_bank = 0
            for L_inf, ov, qn, tg in cand_all:
                if bset.is_novel(qn):
                    bset.add(qn)
                    if L_inf < L_cur + 0.025 and n_bank < 3:
                        bank_elite(n, L_inf - L_cur, qn)
                        n_bank += 1
                    if L_inf < L_cur + 0.0025 and n_sub < 4:
                        fut = pool.submit(_cpu_polish_job, (n, qn, L_cur, L_ref, tg, 20.0))
                        pending.append((fut, n, tg))
                        n_sub += 1
            print(
                f'[{idx_t:2d}/{len(order_n)}] n={n:4d} sf={sf} L_cur={L_cur:.6f} -> best_L={best_L:.6f} '
                f'(dL={L_cur-best_L:+.6f}, ov={best_ov:.2e}) sub={n_sub} bank={n_bank} dt={time.monotonic()-t0:.2f}s | sc={float(bm.worse_score):.9f}',
                flush=True,
            )
    finally:
        drain(True)
        pool.shutdown(wait=True)
        print(f'=== GEN 50A DONE | wins={total_wins} final={float(bm.worse_score):.12f} ===', flush=True)


if __name__ == '__main__':
    main()
