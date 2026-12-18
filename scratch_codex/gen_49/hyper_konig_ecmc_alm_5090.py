"""Gen 49: Hyper-König + Epitaxial + ECMC + Deformable-ASC + FP64-ALM-LBFGS Cascade Engine (RTX 5090).

IMPORTANT: All CUDA/GPU imports are strictly lazy inside main() / _build_hyper_engine() so Windows
`spawn` ProcessPoolExecutor CPU workers NEVER initialize a CUDA context (saving ~5.7 GB VRAM!).
"""
from __future__ import annotations
import argparse, collections, ctypes as c, json, math, os, sys, time, warnings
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
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
for _p in (HERE, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

STOP_FILE = ROOT / 'STOP_CODEX.txt'
ELITE_DIR = ROOT / '.elite_archive'
HANDOFF_DIR = ROOT / 'scratch_codex' / 'handoff_from_cpu_session'
LOG_JSONL = HERE / 'hyper_gen49_events.jsonl'
TARGET_SCORE = 22.000000000000

# Wave 10A: Top Behind-Ref Monsters (now ALL n=513..1000 unlocked!) + High-Leverage Non-Göbel Low-n Goldmines!
WAVE10A_TARGETS = [
    804, 602, 853, 636, 530, 585, 461, 449, 401, 341,
    303, 582, 643, 685, 553, 370, 371, 373, 448, 342,
    748, 861, 499, 232, 327, 199, 989, 758, 866, 876,
    105, 103, 147, 175, 264, 258, 106, 151, 177, 266,
    903, 910, 924, 975, 981, 984, 793, 805, 697, 378,
]


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for _p in (HERE, GEN47, GEN35, GEN12_SQP, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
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


def _build_hyper_engine(seed: int):
    """Lazily imports CUDA modules ONLY in the main GPU process!"""
    from scipy.spatial import cKDTree
    from family_bricks import sat_max_overlap, half_extent
    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine, default_top_f64, sm_count
    from gpu_ecmc_5090 import GPUEcmcEngine
    from gpu_engine import (
        GPUEngine, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo,
        konig_scc_sample, _pose_in_box, _phase_lock_pose, _orth_phase,
        upload, download, launch,
    )
    from gpu_runtime import drv, check

    def exact_L(q: np.ndarray) -> float:
        h = half_extent(q[:, 2])
        return max(
            float((q[:, 0] + h).max() - (q[:, 0] - h).min()),
            float((q[:, 1] + h).max() - (q[:, 1] - h).min()),
        )

    class HyperGPUEngine(GPUEngine):
        """Upgrades GPUEngine with 0.15s FP64 ALM-LBFGS screening + ECMC + Deformable-ASC."""

        def __init__(self, seed_v: int = 20261217):
            super().__init__(DATA / 'packing_gpu_fire.cu')
            self.rng = np.random.default_rng(seed_v)
            self.alm = GPUAlmLbfgsEngine()
            self.alm_top_f64 = default_top_f64(170)
            # If the SM count was not readable yet (no current context), retry it in the first screens
            # instead of keeping the full-batch fallback for the whole session.
            self._alm_top_final = sm_count() > 0
            self.ecmc = GPUEcmcEngine()

        def _varL_screen(self, p_incumbent, L_n, cand_list, steps=3200):
            """Drop-in replacement: 0.15s B=170 Kink-Free 4-Corner FP64 ALM-LBFGS on 100% of RTX 5090 SMs!"""
            n = len(p_incumbent)
            clean = []
            for q in cand_list:
                arr = np.asarray(q, dtype=np.float64)
                if arr.ndim == 2 and arr.shape[0] == n and arr.shape[1] >= 3 and np.isfinite(arr[:, :3]).all():
                    clean.append(arr[:, :3].copy())
            if not clean:
                return -1.0, L_n, L_n + 1.0, 0.0, [], []

            batch: List[np.ndarray] = [p_incumbent.copy()]
            for q in clean[:115]:
                batch.append(q)
            idx_rep = 0
            while len(batch) < 170:
                base = clean[idx_rep % len(clean)]
                amp_xy = 2.5e-4 if (idx_rep // len(clean)) % 2 == 0 else 8.0e-4
                amp_th = 1.2e-3 if (idx_rep // len(clean)) % 2 == 0 else 4.0e-3
                qj = base.copy()
                qj[:, :2] += self.rng.uniform(-amp_xy, amp_xy, (n, 2))
                qj[:, 2] += self.rng.uniform(-amp_th, amp_th, n)
                batch.append(qj)
                idx_rep += 1

            # FP64 stage on the FP32-ranked top wave only (incumbent always pinned): A/B on 36 real
            # batches showed the same downstream ranking as full-batch FP64 within its own run-to-run
            # noise, at 0.38-0.43x screen time on a 66-SM card (no change on a 170-SM RTX 5090).
            if not self._alm_top_final:
                self.alm_top_f64 = default_top_f64(170)
                self._alm_top_final = sm_count() > 0
            poses_out, L_out, v_out = self.alm.polish_two_stage(batch, top_f64=self.alm_top_f64, pin=(0,))

            q0 = poses_out[0]
            if np.isfinite(q0).all():
                ov0 = max(0.0, float(sat_max_overlap(q0)))
                inc_inf = exact_L(q0) / max(0.5, 1.0 - ov0)
            else:
                inc_inf = L_n

            # Rank and exact-SAT-check only rows that actually went through FP64: on cards with fewer
            # SMs than the 170-row screen, unpolished FP32 rows would otherwise compete in the same ranking.
            f64_rows = getattr(self.alm, 'last_f64_rows', None)
            if f64_rows is None:
                rows = np.arange(1, len(batch), dtype=np.int64)
            else:
                rows = np.asarray([int(r) for r in f64_rows if int(r) != 0], dtype=np.int64)
            proxy = L_out[rows] + 60.0 * np.maximum(0.0, v_out[rows])
            order = rows[np.argsort(proxy)[:min(32, len(proxy))]]
            scored = []
            for oi in order:
                qi = poses_out[int(oi)]
                if not np.isfinite(qi).all():
                    continue
                ov_i = float(sat_max_overlap(qi))
                inf_i = exact_L(qi) / max(0.5, 1.0 - max(0.0, ov_i))
                scored.append((inf_i, -ov_i, qi))
            scored.sort(key=lambda x: x[0])

            if not scored:
                return -1.0, inc_inf, L_n + 1.0, 0.0, [], []

            tree_inc = cKDTree(p_incumbent[:, :2])
            inc_topo = topo_sig(p_incumbent)
            elite_set = D4BasinSet(thresh=0.050)
            top_set = D4BasinSet(thresh=0.024)
            top_cands = []
            has_diff_top = False
            best_diff_cand = None
            tight_elites = []
            topo_elites = []
            seen_topo_cells = set()

            for rank_i, (inf_i, gap_i, qi_raw) in enumerate(scored):
                qi = normalize_pose(qi_raw)
                dL_i = L_n - inf_i
                gap_vs_L = float(inf_i - L_n)
                s_i = topo_sig(qi)
                diff_t = _is_diff_topo(s_i, inc_topo)

                if rank_i < 32 and len(top_cands) < 6:
                    if top_set.is_novel(qi):
                        top_set.add(qi)
                        d_inc = D4BasinSet.dist_to_tree(qi, tree_inc)
                        top_cands.append((dL_i, qi, inf_i, d_inc, gap_i))
                        if diff_t:
                            has_diff_top = True
                elif diff_t and best_diff_cand is None and gap_vs_L < 0.0015:
                    d_inc = D4BasinSet.dist_to_tree(qi, tree_inc)
                    best_diff_cand = (dL_i, qi, inf_i, d_inc, gap_i)

                if len(tight_elites) < 3 and gap_vs_L < 0.0040:
                    d_inc = D4BasinSet.dist_to_tree(qi, tree_inc)
                    if d_inc > 0.048 and elite_set.is_novel(qi):
                        elite_set.add(qi)
                        tight_elites.append((gap_vs_L, qi))
                elif diff_t and len(topo_elites) < 3 and gap_vs_L < 0.035:
                    tcell = (s_i[2] >= 12, s_i[0] // 10, s_i[2] // 10)
                    if tcell not in seen_topo_cells and elite_set.is_novel(qi):
                        seen_topo_cells.add(tcell)
                        elite_set.add(qi)
                        topo_elites.append((gap_vs_L, qi))

            if (not has_diff_top) and best_diff_cand is not None:
                if len(top_cands) >= 6:
                    top_cands[-1] = best_diff_cand
                else:
                    top_cands.append(best_diff_cand)

            tight_elites.sort(key=lambda x: x[0])
            topo_elites.sort(key=lambda x: x[0])
            new_elites = tight_elites[:3] + topo_elites[:3]
            best_dL = top_cands[0][0] if top_cands else (L_n - scored[0][0])
            best_inf = top_cands[0][2] if top_cands else scored[0][0]
            best_dist = top_cands[0][3] if top_cands else D4BasinSet.dist_to_tree(normalize_pose(scored[0][2]), tree_inc)
            return best_dL, inc_inf, best_inf, best_dist, top_cands, new_elites

        def run_ecmc_konig_episode(self, n, p0, L_n, elites, cross_donors, stop_path):
            """Rejection-Free Event-Chain MC -> Dinic König Splice -> FP64 ALM-LBFGS!"""
            t0 = time.monotonic()
            self.guard.check()
            seeds = [p0]
            for _, eq in (elites or [])[:8]:
                if len(eq) == n:
                    seeds.append(normalize_pose(eq))
            for cd in (cross_donors or [])[:4]:
                if len(cd) == n:
                    seeds.append(normalize_pose(cd))

            n_cyc = 420 if n <= 400 else 280
            pos_ec, L_ec = self.ecmc.run_ecmc(
                seeds, B=680, L_tgt=L_n - 0.015,
                n_cycles=n_cyc, chains_per_cyc=16, chain_len=3.4, rng=self.rng,
            )
            order = np.argsort(L_ec)
            top_ec = [normalize_pose(pos_ec[int(i)]) for i in order[:64]]

            hybrids = []
            hset = D4BasinSet(thresh=0.030)
            hset.add(p0)
            L_try = L_n + 0.0020
            parents = [p0] + top_ec[:7]
            for i in range(len(parents)):
                qa = _pose_in_box(parents[i], L_try, 0, 1, 1, 0.0, 0.0, wall_tol=0.030)
                px_i, py_i = _orth_phase(qa)
                ta = cKDTree(qa[:, :2]); ca_i = np.cos(qa[:, 2]); sa_i = np.sin(qa[:, 2])
                for j in range(i + 1, len(parents)):
                    qb = _phase_lock_pose(parents[j], L_try, px_i, py_i, 0, 1, 1, 0.0, 0.0, wall_tol=0.030)
                    if len(qa) + len(qb) >= n:
                        for comb, _, _ in konig_scc_sample(qa, qb, n, tol=0.015, n_samples=2, rng=self.rng, tree_a=ta, ca=ca_i, sa=sa_i):
                            qh = normalize_pose(comb)
                            if hset.is_novel(qh):
                                hset.add(qh)
                                hybrids.append(qh)
                                if len(hybrids) >= 24:
                                    break
                    if len(hybrids) >= 24:
                        break
                if len(hybrids) >= 24:
                    break

            picked = hybrids + top_ec[:96]
            best_dL, inc_inf, best_inf, best_dist, top_cands, new_elites = self._varL_screen(p0, L_n, picked)
            return best_dL, inc_inf, best_inf, best_dist, top_cands, new_elites, time.monotonic() - t0

        def run_deformable_asc_episode(self, n, p0, L_n, elites, stop_path, macro=None):
            """Torquato-Jiao Deformable-Cell Anisotropic (Lx, Ly) Shear Cycling (B=340, low PCIe sync) -> FP64 ALM-LBFGS!"""
            t0 = time.monotonic()
            self.guard.check()
            B = 170 if macro else 340
            threads = min(1024, max(32, ((n + 31) // 32) * 32))
            seeds = [p0]
            for _, eq in (elites or [])[:12]:
                if len(eq) == n:
                    seeds.append(normalize_pose(eq))

            if macro:
                seeds = [normalize_pose(q) for q in macro]
            cur = np.zeros((B, n, 4), np.float32)
            for bi in range(B):
                q = seeds[bi % len(seeds)].copy()
                if macro:
                    # Vary the pressure trajectory across copies without erasing the seam.
                    cur[bi, :, :3] = q
                    continue
                mode = bi % 4
                if mode == 0:
                    eps = float(self.rng.uniform(-0.025, 0.025))
                    sh = float(self.rng.uniform(-0.035, 0.035))
                    q[:, 0] = q[:, 0] * (1.0 + eps) + sh * q[:, 1]
                    q[:, 1] = q[:, 1] * (1.0 - 0.9 * eps)
                elif mode == 1:
                    dth = float(self.rng.uniform(-0.045, 0.045))
                    c0, s0 = math.cos(dth), math.sin(dth)
                    nx = c0 * q[:, 0] - s0 * q[:, 1]
                    ny = s0 * q[:, 0] + c0 * q[:, 1]
                    q[:, 0], q[:, 1], q[:, 2] = nx, ny, q[:, 2] + dth
                elif mode == 2:
                    ctr = q[int(self.rng.integers(n)), :2]
                    dr = q[:, :2] - ctr
                    r2 = np.sum(dr ** 2, axis=1)
                    rad = float(self.rng.uniform(4.0, 22.0))
                    w = np.exp(-r2 / rad)
                    spin = float(self.rng.uniform(-0.35, 0.35))
                    q[:, 0] += (-spin * dr[:, 1]) * w
                    q[:, 1] += (spin * dr[:, 0]) * w
                    q[:, 2] += spin * w
                else:
                    axis = int(self.rng.integers(2))
                    cut = float(self.rng.uniform(-0.38 * L_n, 0.38 * L_n))
                    slip = float(self.rng.uniform(-0.45, 0.45))
                    mask = q[:, axis] > cut
                    q[mask, 1 - axis] += slip
                cur[bi, :, :3] = q.astype(np.float32)

            deltas = np.linspace(0.0005, 0.0110, B, dtype=np.float32)
            l_end = (L_n - deltas).astype(np.float32)
            err = np.zeros((B, n), np.float32)
            d_pts = upload(cur); d_lx = upload(l_end); d_ly = upload(l_end); d_le = upload(l_end); d_err = upload(err)
            try:
                champ = cur.copy(); best = np.full(B, 1e9, np.float32)
                for r in range(8):
                    if r == 4:
                        self.guard.check()
                        if stop_path.exists():
                            break
                    sgn = 1.0 if (r % 2 == 0) else -1.0
                    amp = float(0.045 * (1.0 - 0.10 * r))
                    sh = self.rng.uniform(0.012, amp, B) * sgn
                    lx = (L_n - 0.004 - sh).astype(np.float32)
                    ly = (L_n - 0.004 + 0.92 * sh).astype(np.float32)
                    check(drv.cuMemcpyHtoD_v2(d_lx, c.c_void_p(lx.ctypes.data), c.c_size_t(lx.nbytes)))
                    check(drv.cuMemcpyHtoD_v2(d_ly, c.c_void_p(ly.ctypes.data), c.c_size_t(ly.nbytes)))
                    launch(self.k_f32_crush, B, threads, d_pts, d_lx, d_ly, d_le, d_err,
                           c.c_int(n), c.c_int(380), c.c_int(0), c.c_int(2200), c.c_float(0.00016), c.c_float(1.5e-7))
                    # Only download full poses on even/final passes to slash PCIe stalls!
                    if (r & 1) == 1 or r == 7:
                        download(d_err, err)
                        en = err.sum(1)
                        win = en < best
                        if win.any():
                            download(d_pts, cur)
                            champ[win] = cur[win]; best[win] = en[win]
            finally:
                for buf in (d_pts, d_lx, d_ly, d_le, d_err):
                    check(drv.cuMemFree_v2(buf))

            if macro:
                # Keep a representative of each family as well as the global leaders.
                family = [i + len(seeds) * int(np.argmin(best[i::len(seeds)])) for i in range(len(seeds))]
                order = list(dict.fromkeys(family + np.argsort(best)[:64].tolist()))
            else:
                order = np.argsort(best)[:120]
            picked = [champ[int(i), :, :3].astype(np.float64) for i in order]
            if macro:
                picked = seeds + picked
            best_dL, inc_inf, best_inf, best_dist, top_cands, new_elites = self._varL_screen(p0, L_n, picked)
            return best_dL, inc_inf, best_inf, best_dist, top_cands, new_elites, time.monotonic() - t0

    return HyperGPUEngine(seed), D4BasinSet, normalize_pose, topo_sig, _is_diff_topo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--seed', type=int, default=20261217)
    ap.add_argument('--max-hours', type=float, default=10.0)
    args = ap.parse_args()

    from scipy.optimize import linprog, OptimizeWarning
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

    from cert_publish import CertifiedBookManager
    from self_learner import build_l_shell_lift

    t_start = time.monotonic()
    bm = CertifiedBookManager()

    # Spawn pure-CPU workers BEFORE initializing CUDA in the parent process!
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    # Warm up all worker processes now while parent still holds zero CUDA state
    _warm_futs = [pool.submit(os.getpid) for _ in range(args.workers)]
    _ = [f.result() for f in _warm_futs]

    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(args.seed)

    class EliteBank:
        def __init__(self):
            self.elites: Dict[int, List[Tuple[float, np.ndarray]]] = collections.defaultdict(list)
            self._load_all()

        def _load_all(self):
            cnt = 0
            if ELITE_DIR.exists():
                for fp in sorted(ELITE_DIR.glob('n_*.npz')):
                    try:
                        n = int(fp.stem.split('_')[1])
                        d = np.load(fp)
                        arrs, gaps = d['arrs'], d['gaps']
                        for q, g in zip(arrs, gaps):
                            if q.shape == (n, 3) and np.isfinite(q).all():
                                self.elites[n].append((float(g), normalize_pose(q)))
                                cnt += 1
                    except Exception:
                        continue
            try:
                from topo_niche import TopoNicheArchive
                tn = TopoNicheArchive()
                if tn.count > 0:
                    for n, items in tn.by_n.items():
                        bset = D4BasinSet(thresh=0.045)
                        for _, eq in self.elites[n]:
                            bset.add(eq)
                        for st in items:
                            qn = normalize_pose(st['arr'])
                            if len(qn) == n and bset.is_novel(qn):
                                bset.add(qn)
                                self.elites[n].append((float(st.get('deficit', 0.002)), qn))
                                cnt += 1
            except Exception:
                pass
            for n in list(self.elites):
                self.elites[n].sort(key=lambda x: x[0])
                self.elites[n] = self.elites[n][:14]
            print(f'[EliteBank] Loaded {cnt} curated elites across {len(self.elites)} groups.', flush=True)

        def add_elites(self, n: int, new_items: List[Tuple[float, np.ndarray]]):
            if not new_items:
                return
            cur = self.elites[n]
            bset = D4BasinSet(thresh=0.045)
            for _, eq in cur:
                bset.add(eq)
            changed = False
            for gap, q in new_items:
                if len(q) != n or not np.isfinite(q).all():
                    continue
                qn = normalize_pose(q)
                if bset.is_novel(qn):
                    bset.add(qn)
                    cur.append((float(gap), qn))
                    changed = True
            if changed:
                cur.sort(key=lambda x: x[0])
                self.elites[n] = cur[:14]
                try:
                    ELITE_DIR.mkdir(exist_ok=True)
                    arrs = np.asarray([x[1] for x in self.elites[n]], dtype=np.float64)
                    gaps = np.asarray([x[0] for x in self.elites[n]], dtype=np.float64)
                    np.savez_compressed(ELITE_DIR / f'n_{n}.npz', arrs=arrs, gaps=gaps)
                except Exception:
                    pass

    def build_cross_donors(n: int) -> List[np.ndarray]:
        donors = []
        L_n = float(bm.Ls[n])
        m = int(math.floor(L_n))
        n_down = n - (2 * (m - 1) + 1)
        if n_down in bm.gs and m >= 6:
            try:
                q_lift = build_l_shell_lift(bm.gs[n_down], float(bm.Ls[n_down]))
                if q_lift is not None and len(q_lift) == n:
                    donors.append(normalize_pose(q_lift))
            except Exception:
                pass
        for dm in (-2, -1, 1, 2):
            mk = m + dm
            if mk < 5:
                continue
            nd = n + (mk * mk - m * m)
            if 40 <= nd <= 1000 and nd in bm.gs and nd != n:
                donors.append(normalize_pose(bm.gs[nd]))
        return donors[:8]

    def build_all_movable_targets() -> List[int]:
        scored = []
        for n in range(50, 1001):
            L_n = float(bm.Ls[n])
            m = int(math.isqrt(n))
            frac = L_n - math.floor(L_n)
            is_int_frontier = (frac < 1e-6) and (n <= m * m - 2 or n in (133, 242, 274, 345, 383, 466, 605, 708, 819, 938, 1000))
            if frac < 1e-6 and not is_int_frontier:
                continue
            ref_n = float(bm.ref.get(n, L_n))
            over_ref = max(0.0, L_n - ref_n)
            waste = max(0.0, L_n - math.sqrt(n) - 0.14)
            prio = (3.5 * over_ref + 1.0 * waste + (0.008 if is_int_frontier else 0.0)) / math.sqrt(n)
            scored.append((prio, n))
        scored.sort(reverse=True)
        return [n for _, n in scored]

    ebank = EliteBank()
    # Load freshly refreshed .brick_catalog (13,877 Pareto bricks incl. n=499 -9.94mm!) for family_brick_melt!
    brick_cat = None
    brick_by_g = None
    try:
        from family_bricks import BrickCatalog
        bdir = ROOT / '.brick_catalog'
        if bdir.exists():
            brick_cat = BrickCatalog()
            brick_cat.load()
            brick_by_g = brick_cat.oriented_pareto_by_g(include_secondary=True)
            print(f'[BrickCatalog] Loaded {sum(len(v) for v in brick_cat.by_shape.values())} bricks across {len(brick_cat.by_shape)} shapes.', flush=True)
    except Exception as e:
        print(f'[BrickCatalog] Skip: {e}', flush=True)

    print(
        f'=== GEN 49 HYPER-ENGINE START | book={bm.path.name} score={float(bm.worse_score):.12f} '
        f'| target={TARGET_SCORE:.6f} | gap={float(bm.worse_score)-TARGET_SCORE:+.6f} | cpu_workers={args.workers} ===',
        flush=True,
    )

    cascade_stack: List[Tuple[int, int, int]] = []
    # Run 4 multi-op passes over Wave 10A before sweeping all 557+ Wave 10B movable groups!
    wave_a_queue = collections.deque(WAVE10A_TARGETS * 4)
    wave_b_list = build_all_movable_targets()
    wave_b_idx = 0

    ops_cycle = (
        'konig_crush', 'sa_epitaxial_crush', 'memetic_konig_bhpt',
        'ecmc_konig_alm', 'family_brick_melt', 'deformable_asc_alm', 'elite_bhpt_crush',
    )
    n_op_idx: Dict[int, int] = collections.defaultdict(int)
    in_cascade: Dict[int, int] = {}

    pending = []
    max_pending = max(20, args.workers * 2)
    ep_count = 0
    total_wins = 0
    total_gain = 0.0
    processed_handoffs = set()

    def drain_futures(force_all: bool = False):
        nonlocal total_wins, total_gain, pending
        ready_wins = []
        still = []
        for fut, n_f, tag_f in pending:
            if force_all or fut.done():
                try:
                    n_res, bL, bq, tg = fut.result()
                    if bq is not None and bL < float(bm.Ls[n_res]) - 1e-8:
                        ready_wins.append((n_res, bq, tg))
                except Exception:
                    pass
            else:
                still.append((fut, n_f, tag_f))
        pending = still

        if ready_wins:
            old_sc = float(bm.worse_score)
            rep = bm.try_certify_and_publish(ready_wins, gen_tag='gen49_hyper', cascade_lshell=True, polish_cascade=True)
            if rep is not None:
                new_sc = float(bm.worse_score)
                dg = old_sc - new_sc
                total_wins += len(rep['wins'])
                total_gain += dg
                with LOG_JSONL.open('a', encoding='utf8') as f:
                    f.write(json.dumps({
                        'ts': time.time(), 'ep': ep_count, 'old': old_sc, 'new': new_sc,
                        'gain': dg, 'wins': rep['wins'], 'book': bm.path.name,
                    }) + '\n')
                print(
                    f'*** [GEN49 CERTIFIED!] score {old_sc:.12f} -> {new_sc:.12f} '
                    f'(dg={dg:+.9f}, cum_wins={total_wins}, cum_gain={total_gain:+.9f}) wins={rep["wins"]} ***',
                    flush=True,
                )
                for nw in rep['wins']:
                    if in_cascade.get(nw, 0) < 10:
                        in_cascade[nw] = in_cascade.get(nw, 0) + 1
                        cascade_stack.append((nw, in_cascade[nw], 0))
                    for nb in (nw + 1, nw - 1):
                        if 50 <= nb <= 1000 and nb not in in_cascade:
                            wave_a_queue.appendleft(nb)

    def check_handoff_seeds():
        if not HANDOFF_DIR.exists():
            return
        for fp in sorted(HANDOFF_DIR.glob('*.npz')):
            if fp.name in processed_handoffs:
                continue
            processed_handoffs.add(fp.name)
            try:
                d = np.load(fp)
                n_h = int(d['n'])
                seeds_h = d['arrs']
                if seeds_h.ndim == 2:
                    seeds_h = seeds_h[None, :, :]
                L_n = float(bm.Ls[n_h])
                p0 = normalize_pose(bm.gs[n_h])
                cand_list = [seeds_h[i] for i in range(len(seeds_h)) if seeds_h[i].shape == (n_h, 3)]
                if not cand_list:
                    continue
                t0 = time.monotonic()
                best_dL, _, best_inf, _, top_cands, new_el = eng._varL_screen(p0, L_n, cand_list)
                ebank.add_elites(n_h, new_el)
                print(f'  [HANDOFF-5090] {fp.name} n={n_h} cands={len(cand_list)} best_dL={best_dL:+.6f} ({time.monotonic()-t0:.2f}s)', flush=True)
                for dL_i, qi, inf_i, _, _ in top_cands[:3]:
                    if inf_i < L_n + 0.0008:
                        fut = pool.submit(_cpu_polish_job, (n_h, qi, L_n, float(bm.ref.get(n_h, L_n)), f'handoff_{fp.stem[:14]}', 16.0))
                        pending.append((fut, n_h, 'handoff'))
            except Exception as e:
                print(f'  [HANDOFF-ERR] {fp.name}: {e}', flush=True)

    try:
        while not STOP_FILE.exists():
            if float(bm.worse_score) <= TARGET_SCORE:
                print(f'*** GOAL REACHED: {float(bm.worse_score):.12f} <= {TARGET_SCORE:.12f}! ***', flush=True)
                break
            if (time.monotonic() - t_start) / 3600.0 >= args.max_hours:
                print(f'Reached max-hours={args.max_hours:.1f}h cleanly.', flush=True)
                break

            drain_futures(force_all=False)
            if ep_count % 25 == 0:
                check_handoff_seeds()

            while len(pending) >= max_pending and not STOP_FILE.exists():
                time.sleep(0.15)
                drain_futures(force_all=False)

            is_casc = False
            casc_step = 0
            if cascade_stack:
                n, casc_step, dry = cascade_stack.pop()
                is_casc = True
            elif wave_a_queue:
                n = wave_a_queue.popleft()
            else:
                if wave_b_idx >= len(wave_b_list):
                    wave_b_list = build_all_movable_targets()
                    wave_b_idx = 0
                n = wave_b_list[wave_b_idx]
                wave_b_idx += 1

            p0 = normalize_pose(bm.gs[n])
            L_n = float(bm.Ls[n])
            L_ref = float(bm.ref.get(n, L_n))
            op = ops_cycle[n_op_idx[n] % len(ops_cycle)]
            n_op_idx[n] += 1
            ep_count += 1

            own_el = ebank.elites.get(n, [])
            nbr_el = []
            for m_nb in (n - 1, n + 1, n - 2, n + 2):
                for _, eq in ebank.elites.get(m_nb, [])[:2]:
                    nbr_el.append(eq)
            cross_donors = build_cross_donors(n)
            params = {'delta': 1.0, 'scale': 1.0, 'rad': 1.0, 'breathe': 0.038}

            try:
                if op == 'ecmc_konig_alm':
                    best_dL, inc_inf, best_inf, best_dist, top_cands, new_el, dt = eng.run_ecmc_konig_episode(
                        n, p0, L_n, own_el, cross_donors, STOP_FILE,
                    )
                elif op == 'deformable_asc_alm':
                    best_dL, inc_inf, best_inf, best_dist, top_cands, new_el, dt = eng.run_deformable_asc_episode(
                        n, p0, L_n, own_el, STOP_FILE,
                    )
                elif op == 'family_brick_melt':
                    pre_fam = eng.prepare_family_candidates(n, L_n, brick_by_g, brick_cat=brick_cat) if brick_cat is not None else []
                    best_dL, inc_inf, best_inf, best_dist, top_cands, new_el, dt = eng.run_episode(
                        n, 'family_brick_melt', params, bm.gs, bm.Ls, own_el, STOP_FILE,
                        pre_family=pre_fam, brick_cat=brick_cat, brick_by_g=brick_by_g,
                    )
                else:
                    best_dL, inc_inf, best_inf, best_dist, top_cands, new_el, dt = eng.run_episode(
                        n, op, params, bm.gs, bm.Ls, own_el, STOP_FILE,
                        nbr_elites=nbr_el, cross_donors=cross_donors,
                    )
            except Exception as e:
                print(f'  [EP-ERR] ep={ep_count} n={n} op={op}: {e}', flush=True)
                continue

            ebank.add_elites(n, new_el)

            n_sub = 0
            inc_topo = topo_sig(p0)
            ref_base = max(L_n, inc_inf)
            for dL_i, qi, inf_i, d_inc, _ in top_cands[:3]:
                diff_t = _is_diff_topo(topo_sig(qi), inc_topo)
                gate = 0.0014 if diff_t else 0.00065
                if inf_i < ref_base + gate:
                    bud = 18.0 if (dL_i > 1e-6 or n >= 500) else 12.0
                    fut = pool.submit(_cpu_polish_job, (n, qi, L_n, L_ref, f'g49_{op[:6]}', bud))
                    pending.append((fut, n, op))
                    n_sub += 1

            if is_casc and casc_step < 6 and (best_dL > -0.00015 or n_sub > 0):
                cascade_stack.append((n, casc_step + 1, 0))

            if ep_count <= 20 or ep_count % 10 == 0 or best_dL > -0.00010 or n_sub > 0:
                tag_c = f'CASC#{casc_step}' if is_casc else ('W10A' if wave_a_queue else 'W10B')
                print(
                    f'[ep={ep_count:4d} {tag_c:6s}] n={n:4d} op={op:18s} L={L_n:.6f} '
                    f'(vs_ref={L_n-L_ref:+.5f}) | best_dL={best_dL:+.6f} d4={best_dist:.3f} '
                    f'sub={n_sub} pend={len(pending)} dt={dt:.2f}s | sc={float(bm.worse_score):.9f}',
                    flush=True,
                )
    finally:
        drain_futures(force_all=True)
        pool.shutdown(wait=True)
        print(
            f'=== GEN 49 HYPER-ENGINE DONE | eps={ep_count} wins={total_wins} '
            f'gain={total_gain:+.9f} final_score={float(bm.worse_score):.12f} ===',
            flush=True,
        )


if __name__ == '__main__':
    main()
