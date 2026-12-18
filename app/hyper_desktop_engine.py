"""Squares v23 Full-Power Unified Offline Desktop Hyper-Engine.

Combines ALL verified Gen 47-51 breakthroughs into one 100% offline, STOP.txt-safe desktop engine:
  1. Gen 49/51 RTX 5090 Hyper-Engine:
     - 0.15s B=170 Kink-Free 4-Corner FP64 ALM-LBFGS (`gen_47/gpu_alm_lbfgs_5090.cu`)
     - Gen 51 C4/C2/C1-Equivariant Nematic-Pinned L_p Superellipse + GPU Defect-Teleport Basin-Hopping (`gen_51/gpu_equivariant_nematic_lp_5090.cu`)
     - Rejection-Free Event-Chain MC (`gen_49/gpu_ecmc_5090.cu`)
     - Deformable-Cell Anisotropic Shear Cycling (ASC)
     - König SCC + Epitaxial + Memetic BHPT + Elite BHPT + Live Pareto Brick Factory (13,877 bricks)
     - Strict 72°C hardware thermal guard (`thermal_guard.gpu_guard`)
  2. Gen 50B 2D Dual-Axis + Half-Row Sawtooth Cloner (produced -3.25mm world-record win on n=631!)
     + Domain-Aware Oblique-Lattice Stepped Seam (`oblique_seam/seam_compiler.py`), with automatic
     post-win cross-shell propagation across dm=-10..+10!
  3. Gen 47 Fast Exact Polish (`gen_47/fast_exact_polish.py`, 20 CPU workers in full-power `both` mode):
     - Infeasible Corner-SQP + Exact-Hessian IPM + Sparse Corner-SOC (`run_crossover='off'` + 2ms SuperLU)
  4. Strict Official 1000x2 Dual Certification (`gen_35/cert_publish.py`):
     - Raw CSV + full 500,500-row pandas transport via `_official_metric.py` + recursive L-shell cascade.
"""
from __future__ import annotations

import collections
import ctypes as c
import json
import math
import random
import os
import sys
import threading
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from decimal import Decimal as D
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / '.public-merge-inputs'
SCRATCH = ROOT / 'scratch_codex'
GEN35 = SCRATCH / 'gen_35'
GEN36 = SCRATCH / 'gen_36'
GEN38 = SCRATCH / 'gen_38'
GEN47 = SCRATCH / 'gen_47'
GEN49 = SCRATCH / 'gen_49'
GEN50 = SCRATCH / 'gen_50'
GEN51 = SCRATCH / 'gen_51'
GEN52 = SCRATCH / 'gen_52'
GEN12_SQP = SCRATCH / 'gen_12' / 'sqp'
OBLIQUE = SCRATCH / 'oblique_seam'

for _p in (GEN52, GEN51, GEN50, GEN49, GEN47, GEN38, GEN36, GEN35, GEN12_SQP, OBLIQUE, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

STOP_FILES = (ROOT / 'STOP.txt', ROOT / 'STOP_CODEX.txt')
ELITE_DIR = ROOT / '.elite_archive'
HANDOFF_DIR = SCRATCH / 'handoff_from_cpu_session'
PENDING_CERT_DIR = ROOT / '.pending_cert_queue'
STATE_FILE = ROOT / '.learner_state.json'

WAVE_PRIORITY_TARGETS = [
    804, 602, 853, 636, 530, 585, 461, 449, 401, 341,
    303, 582, 643, 685, 553, 370, 371, 373, 448, 342,
    748, 861, 499, 232, 327, 199, 989, 758, 866, 876,
    133, 158, 184, 242, 274, 309, 345, 383, 466, 605, 708, 1000,
    53, 106, 151, 177, 266, 105, 103, 147, 175, 264, 258,
    201, 125, 122, 124, 68, 86, 170, 200, 294, 903, 910, 924, 975,
]


def _stop_requested() -> bool:
    return any(p.exists() for p in STOP_FILES)


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for _p in (GEN52, GEN51, GEN50, GEN49, GEN47, GEN38, GEN36, GEN35, GEN12_SQP, OBLIQUE, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
        if _p.exists() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success
    # Eagerly verify all exact-polish & Gen 52 feeder modules import cleanly at worker boot (never fail silently!)
    import infeasible_corner_sqp  # noqa: F401
    import sqp_ipm_polish  # noqa: F401
    import fast_exact_polish  # noqa: F401
    import soft_triple_konig_feeder  # noqa: F401


def _per_square_sat_stress(q: np.ndarray, L: float) -> Tuple[np.ndarray, float]:
    """Exact per-square 4-axis SAT overlap + wall protrusion stress (pure NumPy/SciPy, zero CUDA side-effects)."""
    from scipy.spatial import cKDTree
    n = len(q)
    stress = np.zeros(n, dtype=np.float64)
    r = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
    wov = (
        np.maximum(0.0, r - q[:, 0]) + np.maximum(0.0, q[:, 0] + r - L)
        + np.maximum(0.0, r - q[:, 1]) + np.maximum(0.0, q[:, 1] + r - L)
    )
    stress += 2.0 * wov
    max_ov = float(wov.max()) if n > 0 else 0.0
    pairs = cKDTree(q[:, :2]).query_pairs(1.42, output_type='ndarray')
    if len(pairs) > 0:
        ii, jj = pairs[:, 0], pairs[:, 1]
        dx = q[ii, 0] - q[jj, 0]
        dy = q[ii, 1] - q[jj, 1]
        ci, si = np.cos(q[ii, 2]), np.sin(q[ii, 2])
        cj, sj = np.cos(q[jj, 2]), np.sin(q[jj, 2])
        rad = 0.5 * (1.0 + np.abs(ci * cj + si * sj) + np.abs(si * cj - ci * sj))
        sep = np.maximum(
            np.maximum(np.abs(dx * ci + dy * si), np.abs(-dx * si + dy * ci)),
            np.maximum(np.abs(dx * cj + dy * sj), np.abs(-dx * sj + dy * cj)),
        )
        ov = np.maximum(0.0, rad - sep)
        if float(ov.max()) > max_ov:
            max_ov = float(ov.max())
        np.add.at(stress, ii, ov)
        np.add.at(stress, jj, ov)
    return stress, max_ov


def _drop_excess_smart(q: np.ndarray, n_tgt: int, L: float) -> np.ndarray:
    """Prune excess squares prioritizing highest SAT overlap + wall protrusion."""
    q = q.copy()
    while len(q) > n_tgt:
        k_drop = min(len(q) - n_tgt, max(1, (len(q) - n_tgt) // 3))
        score, _ = _per_square_sat_stress(q, L)
        if float(score.max()) < 1e-8:
            score = np.abs(q[:, 0] - 0.5 * L) + np.abs(q[:, 1] - 0.5 * L)
        drop_idx = np.argsort(score)[-k_drop:]
        keep = np.ones(len(q), dtype=bool)
        keep[drop_idx] = False
        q = q[keep]
    return q


_FEEDER_FAILURES = collections.Counter()


def _log_feeder_failure(kind: str, exc: Exception):
    """Rate-limited per-worker feeder failure logger (max 3 lines per kind per worker PID)."""
    _FEEDER_FAILURES[kind] += 1
    count = _FEEDER_FAILURES[kind]
    if count <= 3:
        suffix = ' (further failures suppressed)' if count == 3 else ''
        print(
            f'  [FEEDER-ERR] pid={os.getpid()} kind={kind} failures={count}: '
            f'{type(exc).__name__}: {exc}{suffix}',
            flush=True,
        )


def _cpu_pool_split(n_workers: int) -> Tuple[int, int]:
    """Split CPU worker budget into (n_feeder_workers, n_polish_workers) safely for any n_workers >= 1."""
    n_w = max(1, int(n_workers))
    if n_w <= 1:
        return (1, 1)
    n_feed = max(1, min(4, n_w // 4))
    n_pol = max(1, n_w - n_feed)
    return (n_feed, n_pol)


def _dual_axis_clone_job(task):
    """Pure-CPU worker (Gen 50B + Gen 52 compact_k_subset): 2D Dual-Axis + Half-Row Sawtooth König clone."""
    donor_n, donor_arr, Ls_book = task
    if _stop_requested():
        return []
    try:
        from family_bricks import rect_bbox, half_extent
        from periodic_grow import _konig_mis_merge
        from soft_triple_konig_feeder import compact_k_subset

        q, W, H = rect_bbox(donor_arr)
        Lc = max(float(W), float(H))
        hits = {}

        def _fb(arr, L):
            r = half_extent(arr[:, 2])
            m = (arr[:, 0] >= r - 0.006) & (arr[:, 0] <= L - r + 0.006) & (arr[:, 1] >= r - 0.006) & (arr[:, 1] <= L - r + 0.006)
            return arr[m]

        for dm in (-10, -8, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 8, 10):
            if _stop_requested():
                break
            Ln = Lc + float(dm)
            if Ln < 6.5 or Ln > 32.02:
                continue
            p_bl = _fb(q, Ln)
            p_tr = _fb(q + np.array([dm, dm, 0.0]), Ln)
            p_br = _fb(q + np.array([dm, 0.0, 0.0]), Ln)
            p_tl = _fb(q + np.array([0.0, dm, 0.0]), Ln)
            p_tr_h = _fb(q + np.array([dm, dm + 0.5, 0.0]), Ln)
            for mtag, qa, qb in (('BLTR', p_bl, p_tr), ('TLBR', p_tl, p_br), ('BLTRh', p_bl, p_tr_h)):
                qm = _konig_mis_merge(qa, qb, tol=0.015)
                ng = len(qm)
                if not (50 <= ng <= 1000):
                    continue
                for ne in (ng, ng - 1, ng - 2):
                    if ne not in Ls_book or Ln >= Ls_book[ne] - 0.00015:
                        continue
                    cands_ne = [qm] if ne == ng else [compact_k_subset(qm, ne), _drop_excess_smart(qm, ne, Ln)]
                    for qu in cands_ne:
                        qu_norm, Wq, Hq = rect_bbox(qu)
                        Lq = max(float(Wq), float(Hq))
                        if Lq >= Ls_book[ne] - 0.00010:
                            continue
                        st, ov = _per_square_sat_stress(qu_norm, Lq)
                        if ov > 0.026 or int((st > 1e-4).sum()) > max(16, int(0.065 * ne)):
                            continue
                        sc = (Ls_book[ne] - Lq) / math.sqrt(ne) - 0.0018 * ov
                        if ne not in hits or sc > hits[ne][0]:
                            hits[ne] = (sc, ne, qu_norm, f'dax_{donor_n}_d{dm:+d}_{mtag}')
        return [(ne, qu, tg) for _, ne, qu, tg in sorted(hits.values(), reverse=True)[:8]]
    except Exception as exc:
        _log_feeder_failure('dual_axis', exc)
        return []


def _triple_konig_job(task):
    """Pure-CPU worker (Gen 52): Soft-tolerance 3-donor joint König + dual-contact SAT snap + compact_k_subset."""
    n, L_inc, donor_arrs, seconds, seed_v = task
    if _stop_requested():
        return (n, [])
    try:
        from soft_triple_konig_feeder import generate_soft_triple_seeds
        seeds = generate_soft_triple_seeds(
            n, float(L_inc), donor_arrs, seconds=float(seconds), max_seeds=6, patch_size=12, seed=int(seed_v),
        )
        return (n, seeds)
    except Exception as exc:
        _log_feeder_failure('triple_konig', exc)
        return (n, [])


def _timed_polish(task):
    t0 = time.monotonic()
    return _cpu_polish_job(task), time.monotonic()-t0


def _cpu_polish_job(task):
    n, q_in, L_inc, L_ref, tag, budget = task
    if _stop_requested():
        return (n, 1e9, None, tag, '')
    try:
        from fast_exact_polish import fast_polish_candidate
        bL, bq = fast_polish_candidate(q_in, L_inc, L_ref, budget=budget)
        return (n, float(bL), bq, tag, '')
    except Exception as exc:
        return (n, 1e9, None, tag, f'{type(exc).__name__}: {exc}')


def _oblique_seam_job(task):
    """Pure-CPU worker: generate high-D4 <= 0.03 oblique stepped-seam seeds for target n."""
    n, target_L, donor_arrs, per_donor_s, cap = task
    if _stop_requested():
        return (n, [])
    try:
        import seam_compiler as sc
        out = []
        seen = set()
        for k, d_arr in donor_arrs:
            if _stop_requested():
                break
            seeds = sc.seam_seeds(d_arr, n, target_L, seconds=per_donor_s, keep=2, cap=cap)
            for rank, z, _ in seeds:
                if rank[2] not in seen and z.shape == (n, 3) and np.isfinite(z).all():
                    seen.add(rank[2])
                    out.append((float(rank[0]), z))
        out.sort(key=lambda x: x[0])
        return (n, [z for _, z in out[:8]])
    except Exception as exc:
        _log_feeder_failure('oblique', exc)
        return (n, [])


def _pick_shell_donors(n: int, Ls: Dict[int, float], k_max: int = 6) -> List[int]:
    m = math.isqrt(n)
    s_n = n - m * m
    def_n = (m + 1) * (m + 1) - n
    L_inc = Ls[n]
    L_lo = max(math.sqrt(n) - 0.01, L_inc - 0.028)
    L_hi = L_inc + 0.012
    scored = []
    for k, Lk in Ls.items():
        if k == n or k < 40:
            continue
        if abs(k - n) <= 2:
            scored.append((0.008 + 0.004 * abs(k - n) + abs(Lk - L_inc), k))
            continue
        mk = math.isqrt(k)
        if k == mk * mk:
            continue
        dk = mk - m
        if not (1 <= abs(dk) <= 8):
            continue
        L_est = Lk - float(dk)
        if not (L_lo <= L_est <= L_hi):
            continue
        sk = k - mk * mk
        def_k = (mk + 1) * (mk + 1) - k
        est_s = sk * (m / mk)
        if abs(dk) == 1:
            ok_shell = (abs(sk - s_n) <= 2) or (abs(def_k - def_n) <= 2)
            rem_err = min(abs(sk - s_n), abs(def_k - def_n))
        else:
            ok_shell = abs(est_s - s_n) <= max(3.5, 0.30 * abs(dk) + 1.5)
            rem_err = abs(est_s - s_n)
        if not ok_shell:
            continue
        scored.append(((L_est - L_inc) + 0.0030 * abs(dk) + 0.0022 * rem_err, k))
    scored.sort()
    return [k for _, k in scored[:k_max]]


class _OpScheduler:
    """Global round-robin operator scheduler with per-target no-repeat and persistent cursor."""
    def __init__(self, ops: List[str], start_cursor: int = 0):
        self.ops = list(ops)
        self.cursor = max(0, int(start_cursor))
        self.last_op: Dict[int, str] = {}
        self.op_visits: Dict[Tuple[int, str], int] = collections.defaultdict(int)

    def pick(self, nv: int) -> Tuple[str, int]:
        k = len(self.ops)
        op = self.ops[self.cursor % k]
        self.cursor += 1
        if k > 1 and self.last_op.get(nv) == op:
            op = self.ops[self.cursor % k]
            self.cursor += 1
        self.last_op[nv] = op
        turn = self.op_visits[(nv, op)]
        self.op_visits[(nv, op)] = turn + 1
        return op, turn


class _FeederScheduler:
    """Uncoupled 3-way feeder cursors (dual_axis, triple_konig, oblique) with 100% target coverage & zero phase lock."""
    def __init__(self, targets: List[int], dax_idx: int = 0, triple_idx: int = 0, oblique_idx: int = 0, turn: int = 0):
        self.targets = list(targets)
        self.dax_idx = max(0, int(dax_idx))
        self.triple_idx = max(0, int(triple_idx))
        self.oblique_idx = max(0, int(oblique_idx))
        self.turn = max(0, int(turn))

    def next_job(self) -> Tuple[str, int]:
        n_tgt = len(self.targets)
        slot = self.turn % 3
        if slot == 0:
            nv = self.targets[self.dax_idx % n_tgt]
            self.dax_idx += 1
            kind = 'dual_axis'
        elif slot == 1:
            nv = self.targets[self.triple_idx % n_tgt]
            self.triple_idx += 1
            kind = 'triple_konig'
        else:
            nv = self.targets[self.oblique_idx % n_tgt]
            self.oblique_idx += 1
            kind = 'oblique'
        self.turn += 1
        return kind, nv


class _LeaderGapTargetScheduler:
    """GPU target selection from the LIVE leader gap (v22).

    The old wave-B list put every n <= 385 into each pass regardless of gap, so ~30% of GPU episodes
    went to n < 200 groups that already equal the literature records. Pools are now rebuilt from the
    current book (at start, after every certified win, after every HOT-SYNC):
      main  : n >= 300 and L_n - L_ref > 0.5 mm -- the 1-8 mm mine
      side  : any other group still behind leader_ref (score gap (L_n - L_ref)/sqrt(n) > 2e-6)
      sweep : everything else (ties / leads, incl. the n < 200 literature records) -- blind-spot guard
    A 20-slot cycle gives main 18 slots and side / sweep one each (90 / 5 / 5 %); an empty pool hands
    its slot to the next. Inside main / side, stride scheduling visits each group in proportion to
    sqrt(score gap), so the largest gaps lead without starving the tail; sweep is plain round-robin.
    """
    MAIN_MIN_MM = 0.5
    MAIN_MIN_N = 300
    SIDE_MIN_GAP = 2e-6
    POOLS = ('main', 'side', 'sweep')
    CYCLE = tuple('side' if i == 9 else ('sweep' if i == 19 else 'main') for i in range(20))

    def __init__(self, Ls, ref, n_min: int = 50, seed: Optional[int] = None):
        self.n_min = int(n_min)
        # Sweep newcomers get a random phase so restarts do not always re-sweep n=50.. first.
        self.rng = random.Random(seed)
        self.slot = 0
        self.weight: Dict[str, Dict[int, float]] = {p: {} for p in self.POOLS}
        self.pass_: Dict[str, Dict[int, float]] = {p: {} for p in self.POOLS}
        self.vtime: Dict[str, float] = {p: 0.0 for p in self.POOLS}
        self.picks = collections.Counter()
        self.rebuild(Ls, ref)

    def rebuild(self, Ls, ref):
        new_w: Dict[str, Dict[int, float]] = {p: {} for p in self.POOLS}
        for nv in range(self.n_min, 1001):
            m = math.isqrt(nv)
            if nv == m * m or nv not in Ls:
                continue
            Ln = float(Ls[nv])
            Lr = float(ref.get(nv, Ln))
            score_gap = (Ln - Lr) / math.sqrt(nv)
            if nv >= self.MAIN_MIN_N and 1000.0 * (Ln - Lr) > self.MAIN_MIN_MM:
                new_w['main'][nv] = math.sqrt(score_gap)
            elif score_gap > self.SIDE_MIN_GAP:
                new_w['side'][nv] = math.sqrt(score_gap)
            else:
                new_w['sweep'][nv] = 1.0
        for p in self.POOLS:
            # Keep each surviving group's stride position; newcomers join at the pool's current time
            # (sweep newcomers spread over one round so the blind-spot sweep rotates across sessions).
            old, base = self.pass_[p], self.vtime[p]
            self.pass_[p] = {
                nv: old[nv] if nv in old else (base + self.rng.random() if p == 'sweep' else base)
                for nv in new_w[p]
            }
            self.weight[p] = new_w[p]

    def sizes(self) -> Dict[str, int]:
        return {p: len(self.weight[p]) for p in self.POOLS}

    def _pick_from(self, pool: str) -> Optional[int]:
        ps, ws = self.pass_[pool], self.weight[pool]
        if not ps:
            return None
        nv = min(ps, key=lambda k: (ps[k], -ws[k], k))
        self.vtime[pool] = ps[nv]
        ps[nv] += 1.0 / ws[nv]
        return nv

    def pick(self) -> int:
        want = self.CYCLE[self.slot % len(self.CYCLE)]
        self.slot += 1
        for pool in (want,) + tuple(p for p in self.POOLS if p != want):
            nv = self._pick_from(pool)
            if nv is not None:
                self.picks[pool] += 1
                return nv
        raise RuntimeError('No movable target groups in the current book')

    def feeder_targets(self, k: int = 66) -> List[int]:
        """Largest-gap main-pool groups, for the CPU Dual-Axis / Oblique feeders."""
        ws = self.weight['main']
        return [nv for nv, _ in sorted(ws.items(), key=lambda kv: (-kv[1], kv[0]))][:k]


HOT_SYNC_EVERY = 12


def _hot_sync_book(bm, find_best_book_fn=None) -> bool:
    """Adopt a newer certified book that another writer (cross-machine union, CPU engine, R&D
    session) has published since `bm` last loaded it. Returns True when `bm` was reloaded."""
    if find_best_book_fn is None:
        from cert_publish import find_best_book as find_best_book_fn
    try:
        cur_p = find_best_book_fn()[0]
    except Exception:
        return False
    if cur_p == bm.path:
        return False
    try:
        bm.reload()  # builds state in locals first: a failed reload leaves the old book in place
    except Exception as exc:
        print(f'  [HOT-SYNC] reload of {getattr(cur_p, "name", cur_p)} failed, keeping {bm.path.name}: {exc}', flush=True)
        return False
    return True


def _save_pending_cert_candidates(
    cands: List[Tuple[int, np.ndarray, str]],
    queue_dir: Path = PENDING_CERT_DIR,
) -> List[Path]:
    """Atomically persist improving candidates when STOP interrupts before official dual-cert."""
    if not cands:
        return []
    queue_dir.mkdir(parents=True, exist_ok=True)
    ts_ns = time.time_ns()
    saved: List[Path] = []
    for idx, (rn, bq, rtag) in enumerate(cands):
        try:
            arr = np.asarray(bq, dtype=np.float64)
            if arr.shape != (int(rn), 3) or not np.isfinite(arr).all():
                continue
            final_p = queue_dir / f'pending_{ts_ns}_{idx:03d}_n{int(rn)}.npz'
            tmp_p = queue_dir / f'.tmp_{ts_ns}_{idx:03d}_n{int(rn)}.npz'
            with tmp_p.open('wb') as f:
                np.savez_compressed(f, n=np.int64(rn), q=arr, tag=np.asarray(str(rtag)))
            os.replace(tmp_p, final_p)
            saved.append(final_p)
        except Exception as exc:
            print(f'  [STOP-SAVE-ERR] n={rn}: {exc}', flush=True)
    return saved


def _drain_pending_cert_queue(
    bm,
    target_str: str,
    queue_dir: Path = PENDING_CERT_DIR,
    gen_tag: str = 'v21_resume',
) -> int:
    """Officially dual-certify any STOP-saved candidates from previous run before resuming search."""
    if not queue_dir.exists() or _stop_requested():
        return 0
    files = sorted(queue_dir.glob('pending_*.npz'))
    if not files:
        return 0
    from family_bricks import rect_bbox
    best_by_n: Dict[int, Tuple[float, np.ndarray, str]] = {}
    loaded_files: List[Path] = []
    for fp in files:
        try:
            with np.load(fp, allow_pickle=False) as d:
                rn = int(d['n'])
                q = np.asarray(d['q'], dtype=np.float64)
                tag = str(d['tag'].item()) if 'tag' in d else 'resume'
            loaded_files.append(fp)
            if rn not in bm.Ls or q.shape != (rn, 3) or not np.isfinite(q).all():
                continue
            qn, W, H = rect_bbox(q)
            Lq = max(float(W), float(H))
            if Lq < float(bm.Ls[rn]) - 1e-11:
                if rn not in best_by_n or Lq < best_by_n[rn][0]:
                    best_by_n[rn] = (Lq, qn, tag)
        except Exception as exc:
            print(f'  [RESUME-QUEUE-SKIP] {fp.name}: {exc}', flush=True)
    if _stop_requested():
        return 0
    wins = 0
    if best_by_n:
        cands = [(rn, qn, tag) for rn, (_, qn, tag) in sorted(best_by_n.items())]
        old_sc = float(bm.worse_score)
        rep = bm.try_certify_and_publish(cands, gen_tag=gen_tag, cascade_lshell=True, polish_cascade=True)
        if rep is not None:
            wins = len(rep['wins'])
            new_sc = float(bm.worse_score)
            print(
                f'>>> WIN [v21 RESUME-CERTIFIED!] score {old_sc:.12f} -> {new_sc:.12f} '
                f'(dg={old_sc - new_sc:+.9f}) wins={rep["wins"]}',
                flush=True,
            )
            _record_milestone_if_due(bm.path, target_str)
    for fp in loaded_files:
        try:
            fp.unlink(missing_ok=True)
        except Exception:
            pass
    return wins


def _load_scheduler_state() -> Dict[str, int]:
    try:
        if STATE_FILE.exists():
            st = json.loads(STATE_FILE.read_text(encoding='utf-8'))
            return {
                'op_cursor': int(st.get('op_cursor', st.get('episodes', 0))),
                'dax_idx': int(st.get('dax_idx', 0)),
                'triple_idx': int(st.get('triple_idx', 0)),
                'oblique_idx': int(st.get('oblique_idx', 0)),
                'feeder_turn': int(st.get('feeder_turn', 0)),
            }
    except Exception:
        pass
    return {'op_cursor': 0, 'dax_idx': 0, 'triple_idx': 0, 'oblique_idx': 0, 'feeder_turn': 0}


def _update_learner_state(
    ep_delta: int,
    gain_delta: float,
    op_cursor: Optional[int] = None,
    dax_idx: Optional[int] = None,
    triple_idx: Optional[int] = None,
    oblique_idx: Optional[int] = None,
    feeder_turn: Optional[int] = None,
):
    try:
        st = json.loads(STATE_FILE.read_text(encoding='utf-8')) if STATE_FILE.exists() else {}
        st['episodes'] = int(st.get('episodes', 0)) + ep_delta
        st['total_gain'] = float(st.get('total_gain', 0.0)) + gain_delta
        st['engine'] = 'v231_adaptive_seam'
        if op_cursor is not None:
            st['op_cursor'] = int(op_cursor)
        if dax_idx is not None:
            st['dax_idx'] = int(dax_idx)
        if triple_idx is not None:
            st['triple_idx'] = int(triple_idx)
        if oblique_idx is not None:
            st['oblique_idx'] = int(oblique_idx)
        if feeder_turn is not None:
            st['feeder_turn'] = int(feeder_turn)
        tmp = STATE_FILE.with_suffix('.tmp')
        tmp.write_text(json.dumps(st), encoding='utf-8')
        os.replace(tmp, STATE_FILE)
    except Exception:
        pass


def _record_milestone_if_due(csv_path: Path, target_str: str) -> bool:
    """Delegate milestone archiving into results/history.json using exact run.py convention."""
    try:
        out_dir = ROOT / 'results'
        out_dir.mkdir(exist_ok=True)
        log = out_dir / 'history.json'
        start_name = 'optimized-22.068443400467453.csv'
        history = json.loads(log.read_text(encoding='utf-8')) if log.exists() else [start_name]
        base_p = ROOT / history[-1]

        def _sc(p: Path):
            return [D(v) for v in json.loads(p.with_suffix('.json').read_text(encoding='utf-8'))['scores']]

        cur_sc = _sc(csv_path)
        target_val = D(target_str)
        done = max(cur_sc) <= target_val
        if base_p.exists() and base_p != csv_path:
            base_sc = _sc(base_p)
            delta = min(a - b for a, b in zip(base_sc, cur_sc))
            if done or delta >= D('0.001'):
                dst = out_dir / csv_path.name
                if not dst.exists():
                    with dst.open('xb') as f:
                        f.write(csv_path.read_bytes())
                history.append(csv_path.name)
                tmp = log.with_suffix('.tmp')
                tmp.write_text(json.dumps(history), encoding='utf-8')
                os.replace(tmp, log)
                print(f'Saved milestone: {dst} (delta={delta})', flush=True)
        return done
    except Exception as exc:
        print(f'Milestone check warning: {exc}', flush=True)
        return False


def run_desktop_hyper(mode: str = 'both', target_str: Optional[str] = None, max_workers: Optional[int] = None) -> Path:
    """Unified v23.2 Full-Power RTX 5090 + Gen 51 Equivariant Lp+DTBH + Gen 50B Dual-Axis Cloner + Fast Exact Polish."""
    target_str = target_str or os.environ.get('SQUARES_TARGET', '22.00')
    target_score = float(target_str)

    from scipy.optimize import linprog, OptimizeWarning
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

    from cert_publish import CertifiedBookManager, find_best_book
    from hyper_konig_ecmc_alm_5090 import _build_hyper_engine
    from self_learner import build_l_shell_lift
    from family_bricks import BrickCatalog

    cpu_total = os.cpu_count() or 8
    if max_workers is not None:
        n_polish_workers = max(2, int(max_workers))
    elif mode == 'gpu':
        n_polish_workers = max(2, min(8, cpu_total // 4))
    else:
        # v21.2 Full-Saturation desktop allocation: 24 polish + 4 feeder = 28/32 threads (~88% CPU, smooth UI!)
        n_polish_workers = max(4, min(24, int(cpu_total * 0.75)))

    use_oblique_feeder = (mode == 'both')
    n_feeder_workers = max(2, min(4, cpu_total // 8)) if use_oblique_feeder else 0
    bm = CertifiedBookManager()
    _drain_pending_cert_queue(bm, target_str, gen_tag='v21_resume')
    if _record_milestone_if_due(bm.path, target_str):
        print(f'Already reached target <= {target_str}! Best: {bm.path.name}', flush=True)
        return bm.path

    # Spawn pure-CPU workers BEFORE initializing CUDA in parent process (saves ~5.7GB VRAM!)
    pool = ProcessPoolExecutor(max_workers=n_polish_workers, initializer=_worker_init)
    _ = [f.result() for f in [pool.submit(os.getpid) for _ in range(n_polish_workers)]]

    seam_pool = None
    if use_oblique_feeder:
        seam_pool = ProcessPoolExecutor(max_workers=n_feeder_workers, initializer=_worker_init)
        _ = [f.result() for f in [seam_pool.submit(os.getpid) for _ in range(n_feeder_workers)]]

    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(int(time.time()) & 0x7FFFFFFF)
    eq_lp_eng = None
    make_orbit_batch = None
    try:
        from gpu_equivariant_nematic_lp_5090 import GPUEquivariantNematicLpEngine
        from gen51_world_record_assault_5090 import _make_orbit_batch as _mob
        eq_lp_eng = GPUEquivariantNematicLpEngine()
        make_orbit_batch = _mob
    except Exception as exc:
        print(f'  [v21] Gen 51 Equivariant Lp engine optional skip: {exc}', flush=True)

    # Load elites & Pareto brick catalog
    elites: Dict[int, List[Tuple[float, np.ndarray]]] = collections.defaultdict(list)
    el_cnt = 0
    if ELITE_DIR.exists():
        for fp in sorted(ELITE_DIR.glob('n_*.npz')):
            try:
                nv = int(fp.stem.split('_')[1])
                d = np.load(fp)
                for q, g in zip(d['arrs'], d['gaps']):
                    if q.shape == (nv, 3) and np.isfinite(q).all():
                        elites[nv].append((float(g), normalize_pose(q)))
                        el_cnt += 1
            except Exception:
                continue
    for nv in list(elites):
        elites[nv].sort(key=lambda x: x[0])
        elites[nv] = elites[nv][:14]

    def add_elites(nv: int, items: List[Tuple[float, np.ndarray]]):
        if not items:
            return
        cur = elites[nv]
        bset = D4BasinSet(thresh=0.045)
        for _, eq in cur:
            bset.add(eq)
        changed = False
        for gap, q in items:
            if len(q) != nv or not np.isfinite(q).all():
                continue
            qn = normalize_pose(q)
            if bset.is_novel(qn):
                bset.add(qn)
                cur.append((float(gap), qn))
                changed = True
        if changed:
            cur.sort(key=lambda x: x[0])
            elites[nv] = cur[:14]
            try:
                ELITE_DIR.mkdir(exist_ok=True)
                np.savez_compressed(
                    ELITE_DIR / f'n_{nv}.npz',
                    arrs=np.asarray([x[1] for x in elites[nv]], dtype=np.float64),
                    gaps=np.asarray([x[0] for x in elites[nv]], dtype=np.float64),
                )
            except Exception:
                pass

    brick_cat = None
    brick_by_g = {}
    try:
        bc = BrickCatalog()
        if bc.load():
            brick_cat = bc
            brick_by_g = bc.oriented_pareto_by_g(include_secondary=True)
    except Exception:
        pass

    def build_cross_donors(nv: int) -> List[np.ndarray]:
        out = []
        Ln = bm.Ls[nv]
        k_sh = int(math.floor(Ln))
        S_sh = nv - k_sh * k_sh
        if k_sh - 1 >= 7:
            for dS in (0, -1, 1):
                mc = (k_sh - 1) ** 2 + S_sh + dS
                if mc in bm.gs and (bm.Ls[mc] + 1.0) < Ln + 0.020:
                    lifted = build_l_shell_lift(bm.gs[mc], bm.Ls[mc])
                    if lifted is not None and len(lifted) == nv:
                        out.append(normalize_pose(lifted))
        if k_sh + 1 <= 31:
            for dS in (0, 1, -1, 2, -2):
                mc = (k_sh + 1) ** 2 + S_sh + dS
                if mc in bm.gs and (bm.Ls[mc] - 1.0) < Ln + 0.015:
                    out.append(bm.gs[mc].copy())
        return out[:6]

    # Keep every GPU operator, spending more turns on routes with certified gains.
    ops_cycle = [
        'memetic_konig_bhpt', 'deformable_asc_alm', 'sa_epitaxial_crush',
        'equivariant_lp_dtbh', 'konig_crush', 'elite_bhpt_crush',
        'memetic_konig_bhpt', 'ecmc_konig_alm', 'deformable_asc_alm',
        'sa_epitaxial_crush', 'konig_crush', 'equivariant_lp_dtbh',
        'memetic_konig_bhpt', 'family_brick_melt', 'deformable_asc_alm',
        'elite_bhpt_crush', 'sa_epitaxial_crush',
    ]
    if eq_lp_eng is None or make_orbit_batch is None:
        ops_cycle = [op for op in ops_cycle if op != 'equivariant_lp_dtbh']

    from v23_search import shortlist
    from v231_search import AdaptivePlan, timed_generate, forge_source, polish_limit
    from ff_policy import ClosedLayouts
    closed = ClosedLayouts()
    timings = {}
    ff_source = forge_source() if seam_pool is not None else None
    targets = _LeaderGapTargetScheduler(bm.Ls, bm.ref)
    plan = AdaptivePlan(ROOT / 'app' / 'solver_live.log', source=ff_source)
    print(f'[FF] optional CPU operators available={plan.policy.forge}',flush=True)
    followup = set()
    # Seed propagation with this night's actual, dual-certified improvements.
    # Only the recent lineage of the selected book can supply donors.
    cursor = bm.meta
    starters = set()
    for _ in range(96):
        for group, gains in cursor.get('gains', {}).items():
            if min(map(float, gains)) * math.sqrt(int(group)) >= .00025:
                starters.add(int(group))
        source = Path(cursor.get('source') or '').name
        if not source.startswith('optimized-') or len(starters) >= 8:
            break
        try:
            cursor = json.loads((ROOT / source).with_suffix('.json').read_bytes())
        except (OSError, ValueError):
            break
    for donor in sorted(starters):
        if donor in bm.Ls:
            plan.win(donor, bm.Ls, targets.weight['main'])

    print(f'[V23.2] stalled periodic groups={sum(v >= 2 for v in plan.failed.values())}', flush=True)
    macro_pending = None
    sched_state = _load_scheduler_state()
    op_sched = _OpScheduler(ops_cycle, start_cursor=sched_state['op_cursor'])
    feeder_sched = _FeederScheduler(
        targets.feeder_targets() or WAVE_PRIORITY_TARGETS,
        dax_idx=sched_state['dax_idx'],
        triple_idx=sched_state['triple_idx'],
        oblique_idx=sched_state['oblique_idx'],
        turn=sched_state['feeder_turn'],
    )

    def refresh_targets():
        targets.rebuild(bm.Ls, bm.ref)
        feeder_sched.targets = targets.feeder_targets() or WAVE_PRIORITY_TARGETS

    print(f'[TARGETS] {targets.sizes()}', flush=True)
    wave_a_queue = collections.deque()
    cascade_stack: List[Tuple[int, int]] = []
    in_cascade: Dict[int, int] = {}
    pending: List[Tuple] = []
    cand_queue: List[Tuple[float, int, Tuple, str, float]] = []  # priority-sorted (score_key, seq, task, kind, estimate)
    cand_seq = 0
    seam_futs: List = []
    dax_futs: List = []
    triple_futs: List = []
    processed_handoffs = set()
    active_target = n_polish_workers + 6
    max_queued = 96
    seen_worker_errs: set = set()

    ep_count = 0
    error_streak = 0
    ep_since_save = 0
    gain_since_save = 0.0
    total_wins = 0
    total_gain = 0.0

    print(
        f'Squares v23.2 Adaptive Geometry Hyper-Engine ready | mode={mode} | target<={target_str} | '
        f'book={bm.path.name} ({float(bm.worse_score):.12f}) | elites={el_cnt} | '
        f'eqnlp={"ON(B=680)" if eq_lp_eng is not None else "OFF"} | alm=B170 pinned FP64 | ecmc=B680 | '
        f'ops={len(ops_cycle)} cursor={op_sched.cursor} | '
        f'cpu={n_polish_workers}polish+{n_feeder_workers}feeder(DualAxis+TripleKonig+Oblique) | zero-stall queue ON | 72C guard ON',
        flush=True,
    )

    def dispatch_polish():
        """Keep ALL CPU polish workers 100% saturated with highest-priority candidates without blocking GPU!"""
        while len(pending) < active_target and cand_queue and not _stop_requested():
            _, _, task, kind, estimate = cand_queue.pop(0)
            if task[2] != bm.Ls[task[0]]:
                task = (task[0], task[1], bm.Ls[task[0]], *task[3:])
            plan.stats['dispatched_' + kind] += 1
            fut = pool.submit(_timed_polish, task)
            timings[fut] = (task[1],task[2],estimate)
            pending.append((fut, task[0], kind))

    def enqueue_polish(nv: int, qi: np.ndarray, Ln: float, Lref: float, tag: str, budget: float, kind: str, inf_i: float, diff_t: bool = False):
        nonlocal cand_seq
        if kind != 'replay' and closed.duplicate(nv, Ln, inf_i, qi):
            plan.stats['skip_closed'] += 1
            return False
        cand_seq += 1
        # Lower prio runs first: larger expected score drop (Ln - inf_i)/sqrt(n) + bonus for novel topology
        prio = -((Ln - inf_i) / math.sqrt(nv) + (0.00006 / math.sqrt(nv) if diff_t else 0.0))
        if kind in ('periodic', 'seam') and diff_t:
            prio -= .00045 / math.sqrt(nv)
        task = (nv, qi, Ln, Lref, tag, budget)
        cand_queue.append((prio, cand_seq, task, kind, inf_i))
        cand_queue.sort(key=lambda x: (x[0], x[1]))
        if len(cand_queue) > max_queued:
            plan.stats['dropped_' + cand_queue[-1][3]] += 1
            if cand_queue.pop()[1] == cand_seq:
                return False
        dispatch_polish()
        return True

    def _save_state_now():
        nonlocal ep_since_save, gain_since_save
        _update_learner_state(
            ep_since_save,
            gain_since_save,
            op_cursor=op_sched.cursor,
            dax_idx=feeder_sched.dax_idx,
            triple_idx=feeder_sched.triple_idx,
            oblique_idx=feeder_sched.oblique_idx,
            feeder_turn=feeder_sched.turn,
        )
        ep_since_save = 0
        gain_since_save = 0.0

    def drain_polish(force_all: bool = False):
        nonlocal total_wins, total_gain, gain_since_save, ep_since_save
        if force_all and _stop_requested():
            cand_queue.clear()
            # Cancel unstarted futures so STOP exits fast, while keeping already-running/done wins!
            for fut, _, _ in pending:
                if not fut.done() and not fut.running():
                    fut.cancel()
        still = []
        ready = []
        for item in pending:
            fut, nv, tag = item
            if force_all or fut.done():
                ready.append(item)
            else:
                still.append(item)
        pending[:] = still
        if not ready:
            return
        cands = []
        for fut, nv, tag in ready:
            inp, base, proxy = timings.pop(fut)
            if fut.cancelled():
                continue
            try:
                res, spent = fut.result()
                plan.policy.record(tag, seconds=spent/n_polish_workers)
                rn, bL, bq, rtag = res[0], res[1], res[2], res[3]
                err_s = res[4] if len(res) > 4 else ''
                if err_s and err_s not in seen_worker_errs and len(seen_worker_errs) < 8:
                    seen_worker_errs.add(err_s)
                    print(f'  [POLISH-WORKER-ERR] n={rn} tag={rtag}: {err_s}', flush=True)
                if not err_s and bq is not None and np.isfinite(bL) and bL >= base:
                    closed.add(nv,base,proxy,inp)
                if bq is not None and tag in ('cut', 'periodic', 'seam', 'forge') and bL < bm.Ls[rn] + .002:
                    from scipy.spatial import cKDTree
                    tree = cKDTree(normalize_pose(bm.gs[rn])[:, :2])
                    dist = D4BasinSet.dist_to_tree(normalize_pose(bq), tree)
                    plan.offer(rn, bL, bq, bm.Ls[rn], dist)
                if bq is not None and bL < float(bm.Ls[rn]) - 1e-9:
                    cands.append((rn, bq, rtag))
            except Exception as exc:
                es = f'{type(exc).__name__}: {exc}'
                if es not in seen_worker_errs and len(seen_worker_errs) < 8:
                    seen_worker_errs.add(es)
                    print(f'  [POLISH-FUT-ERR] n={nv} tag={tag}: {es}', flush=True)
                continue
        if not force_all:
            dispatch_polish()
        if not cands:
            return
        if _stop_requested():
            saved_ps = _save_pending_cert_candidates(cands)
            if saved_ps:
                print(
                    f'>>> [STOP-SAFE] Saved {len(saved_ps)} winning candidate(s) to {PENDING_CERT_DIR.name}/ '
                    f'(groups={[rn for rn, _, _ in cands]}) for official dual-cert on next startup!',
                    flush=True,
                )
            return
        old_sc = float(bm.worse_score)
        rep = bm.try_certify_and_publish(cands, gen_tag='v232_hyper', cascade_lshell=True, polish_cascade=True)
        if rep is not None:
            new_sc = float(bm.worse_score)
            dg = old_sc - new_sc
            total_wins += len(rep['wins'])
            total_gain += dg
            gain_since_save += dg
            print(
                f'>>> WIN [v23 CERTIFIED!] score {old_sc:.12f} -> {new_sc:.12f} '
                f'(dg={dg:+.9f}, cum_wins={total_wins}, cum_gain={total_gain:+.9f}) wins={rep["wins"]}',
                flush=True,
            )
            refresh_targets()
            _save_state_now()
            _record_milestone_if_due(bm.path, target_str)
            for nw in rep['wins']:
                plan.policy.credit(bm.meta, rep, nw)
                # Attribute a batch to each certified group separately.
                gain = min(map(float, bm.meta.get('gains', {}).get(str(nw), [0.]))) * math.sqrt(nw)
                if gain > .00005:
                    plan.win(nw, bm.Ls, targets.weight['main'])
                    followup.add(nw)
                if in_cascade.get(nw, 0) < 10:
                    in_cascade[nw] = in_cascade.get(nw, 0) + 1
                    cascade_stack.append((nw, in_cascade[nw]))
                for nb in (nw + 1, nw - 1):
                    if 50 <= nb <= 1000 and nb not in in_cascade:
                        wave_a_queue.appendleft(nb)
                # Instant Gen 50B cross-shell propagation on significant wins (>0.25mm)!
                if seam_pool is not None and gain > 0.00025 and len(dax_futs) < 3:
                    dax_futs.append(seam_pool.submit(_dual_axis_clone_job, (nw, bm.gs[nw].copy(), dict(bm.Ls))))
                # Gen 52 exact zero-warp rectangular defect lift across k<=31 on every win!
                try:
                    from soft_triple_konig_feeder import rect_defect_lift_candidates
                    for n_lift, q_lift, L_lift, tg_lift in rect_defect_lift_candidates(bm.gs[nw], dict(bm.Ls), min_gain=1e-6, max_hits=4):
                        enqueue_polish(n_lift, q_lift, float(bm.Ls[n_lift]), float(bm.ref.get(n_lift, bm.Ls[n_lift])), tg_lift[:14], 16.0, 'rectlift', L_lift, diff_t=True)
                        print(f'  [RECT-LIFT] n={nw} -> n={n_lift} L_lift={L_lift:.6f} vs {float(bm.Ls[n_lift]):.6f}', flush=True)
                except Exception:
                    pass

    def step_geometry():
        nonlocal macro_pending
        if seam_pool is None or _stop_requested():
            return
        if macro_pending is not None:
            route, nv, fut = macro_pending
            if not fut.done():
                return
            macro_pending = None
            try:
                qs, gen_seconds = fut.result()
            except Exception as exc:
                if route != 'forge':
                    raise
                plan.policy.forge = False
                print(f'[FF] optional generators disabled: {exc}', flush=True)
                return
            plan.policy.record(route, seconds=gen_seconds/n_feeder_workers, pull=True)
            chosen = []
            admitted = 0
            if qs and not _stop_requested():
                L = float(bm.Ls[nv])
                out = eng.run_deformable_asc_episode(
                    nv, normalize_pose(bm.gs[nv]), L, [], stop_path, macro=qs)
                plan.policy.record(route, seconds=out[-1])
                add_elites(nv, out[5])
                chosen = shortlist(out[4], L, limit=len(out[4]))
                for _, qi, side, dist, _ in chosen:
                    if admitted >= 2:
                        break
                    admitted += int(enqueue_polish(nv, qi, L, float(bm.ref.get(nv, L)),
                                   'v23_' + route, 20., route, side, diff_t=dist >= .08))
                print(f'[V23-{route}] n={nv} seeds={len(qs)} dL={out[0]:+.7f} '
                      f'polish={admitted} time={out[-1]:.2f}s', flush=True)
            plan.remember(route, nv, qs, admitted)
        if not _stop_requested():
            main = targets.weight['main'] or targets.weight['side'] or targets.weight['sweep']
            route, nv, parent = plan.pick(main, bm.Ls, bm.ref)
            args = plan.prepare(route, nv, bm, elites, parent)
            fut = seam_pool.submit(timed_generate, route, nv, bm.Ls[nv], *args, time.time_ns())
            macro_pending = (route, nv, fut)

    def drain_oblique_and_handoffs():
        # 1. Screen completed oblique-seam CPU feeder seeds on RTX 5090
        if seam_futs:
            keep_f = []
            for sf in seam_futs:
                if sf.done():
                    try:
                        nv, q_list = sf.result()
                        if q_list and nv in bm.gs and not _stop_requested():
                            Ln = float(bm.Ls[nv])
                            p0 = normalize_pose(bm.gs[nv])
                            best_dL, _, _, _, top_cands, new_el = eng._varL_screen(p0, Ln, q_list)
                            add_elites(nv, new_el)
                            for _, qi, inf_i, _, _ in top_cands[:2]:
                                if inf_i < Ln + 0.0009:
                                    enqueue_polish(nv, qi, Ln, float(bm.ref.get(nv, Ln)), 'v21_oblique', 16.0, 'oblique', inf_i, diff_t=True)
                            print(f'  [OBLIQUE-5090] n={nv:4d} seeds={len(q_list)} best_dL={best_dL:+.6f}', flush=True)
                    except Exception:
                        pass
                else:
                    keep_f.append(sf)
            seam_futs[:] = keep_f

        # 1b. Screen completed Gen 50B 2D Dual-Axis Sawtooth Cloner hits on RTX 5090!
        if dax_futs:
            keep_d = []
            for df in dax_futs:
                if df.done():
                    try:
                        for ne, qu, tg in df.result():
                            if ne in bm.gs and not _stop_requested():
                                Ln = float(bm.Ls[ne])
                                p0 = normalize_pose(bm.gs[ne])
                                best_dL, _, _, _, top_cands, new_el = eng._varL_screen(p0, Ln, [qu])
                                add_elites(ne, new_el)
                                for _, qi, inf_i, _, _ in top_cands[:2]:
                                    if inf_i < Ln + 0.0012:
                                        enqueue_polish(ne, qi, Ln, float(bm.ref.get(ne, Ln)), tg[:14], 18.0, 'dualaxis', inf_i, diff_t=True)
                                print(f'  [DUALAXIS-5090] n={ne:4d} ({tg}) best_dL={best_dL:+.6f}', flush=True)
                    except Exception:
                        pass
                else:
                    keep_d.append(df)
            dax_futs[:] = keep_d

        # 1c. Screen completed Gen 52 Soft Triple-König + Dual-Contact Snap seeds on RTX 5090!
        if triple_futs:
            keep_t = []
            for tf in triple_futs:
                if tf.done():
                    try:
                        nv, q_list = tf.result()
                        if q_list and nv in bm.gs and not _stop_requested():
                            Ln = float(bm.Ls[nv])
                            p0 = normalize_pose(bm.gs[nv])
                            best_dL, _, _, _, top_cands, new_el = eng._varL_screen(p0, Ln, q_list)
                            add_elites(nv, new_el)
                            for _, qi, inf_i, _, _ in top_cands[:3]:
                                if inf_i < Ln + 0.0012:
                                    enqueue_polish(nv, qi, Ln, float(bm.ref.get(nv, Ln)), 'v21_triple', 18.0, 'triple', inf_i, diff_t=True)
                            print(f'  [TRIPLE-5090] n={nv:4d} seeds={len(q_list)} best_dL={best_dL:+.6f}', flush=True)
                    except Exception:
                        pass
                else:
                    keep_t.append(tf)
            triple_futs[:] = keep_t

        # Keep ALL background CPU feeder slots saturated using 3 independent cursors (DualAxis + TripleKonig + Oblique)!
        attempts = 0
        while seam_pool is not None and (len(seam_futs) + len(dax_futs) + len(triple_futs)) < n_feeder_workers - 1 and not _stop_requested() and attempts < 12:
            attempts += 1
            kind, nv = feeder_sched.next_job()
            if kind == 'dual_axis' and nv in bm.gs:
                dax_futs.append(seam_pool.submit(_dual_axis_clone_job, (nv, bm.gs[nv].copy(), dict(bm.Ls))))
            elif kind == 'triple_konig' and nv in bm.gs:
                d_pool = []
                # Lead with +1/+2 same-shell surplus donors (proven to hit n+1 inside shrunken box!)
                for k_plus in (nv + 1, nv + 2):
                    if k_plus in bm.gs and bm.Ls[k_plus] <= bm.Ls[nv] + 0.055:
                        d_pool.append(bm.gs[k_plus].copy())
                for k_dn in _pick_shell_donors(nv, bm.Ls, k_max=4):
                    if k_dn in bm.gs and k_dn not in (nv + 1, nv + 2):
                        d_pool.append(bm.gs[k_dn].copy())
                for _, eq in elites.get(nv, [])[:2]:
                    d_pool.append(eq.copy())
                if len(d_pool) < 3:
                    d_pool.append(bm.gs[nv].copy())
                if len(d_pool) >= 2:
                    triple_futs.append(seam_pool.submit(_triple_konig_job, (nv, float(bm.Ls[nv]), d_pool[:6], 1.6, int(time.time()) + ep_count)))
            elif nv in bm.Ls:
                donors = _pick_shell_donors(nv, bm.Ls, k_max=5)
                d_arrs = [(k, bm.gs[k].copy()) for k in donors if k in bm.gs]
                if d_arrs:
                    seam_futs.append(seam_pool.submit(_oblique_seam_job, (nv, float(bm.Ls[nv]) - 0.0005, d_arrs, 0.9, 0.03)))

        # 2. Poll external handoff dropbox (*.npz)
        if HANDOFF_DIR.exists() and not _stop_requested():
            for fp in sorted(HANDOFF_DIR.glob('*.npz')):
                if fp.name in processed_handoffs:
                    continue
                processed_handoffs.add(fp.name)
                try:
                    with np.load(fp, allow_pickle=False) as d:
                        nv = int(d['n'])
                        arrs = d['arrs']
                    if arrs.ndim == 2:
                        arrs = arrs[None, :, :]
                    cand_list = [arrs[i] for i in range(len(arrs)) if arrs[i].shape == (nv, 3)]
                    if cand_list and nv in bm.gs:
                        Ln = float(bm.Ls[nv])
                        p0 = normalize_pose(bm.gs[nv])
                        best_dL, _, _, _, top_cands, new_el = eng._varL_screen(p0, Ln, cand_list)
                        add_elites(nv, new_el)
                        for _, qi, inf_i, _, _ in top_cands[:3]:
                            if inf_i < Ln + 0.0009:
                                enqueue_polish(nv, qi, Ln, float(bm.ref.get(nv, Ln)), f'ho_{fp.stem[:10]}', 16.0, 'handoff', inf_i, diff_t=True)
                        print(f'  [HANDOFF-5090] {fp.name} n={nv} cands={len(cand_list)} best_dL={best_dL:+.6f}', flush=True)
                except Exception as exc:
                    print(f'  [HANDOFF-ERR] {fp.name}: {exc}', flush=True)

    stop_path = ROOT / 'STOP.txt'
    try:
        while not _stop_requested():
            if float(bm.worse_score) <= target_score:
                print(f'*** GOAL REACHED: {float(bm.worse_score):.12f} <= {target_score:.12f}! ***', flush=True)
                _record_milestone_if_due(bm.path, target_str)
                break

            drain_polish(force_all=False)
            dispatch_polish()
            if ep_count and ep_count % HOT_SYNC_EVERY == 0 and _hot_sync_book(bm):
                refresh_targets()
                if macro_pending:
                    macro_pending[2].cancel()
                    macro_pending = None
                plan.parents.clear()
                closed.clear()
                print(f'[HOT-SYNC] {bm.path.name}', flush=True)
            if len(cand_queue) < 30 or ep_count % 2 == 0:
                step_geometry()
            if ep_count % 9 == 0:
                drain_oblique_and_handoffs()
            if ep_count and ep_count % 50 == 0:
                print('[FF-YIELD] ' + json.dumps(plan.policy.summary()), flush=True)
                print(f'[V23-STATS] targets={dict(targets.picks)} geometry={dict(plan.stats)}', flush=True)
            if _stop_requested():
                break

            is_casc = False
            casc_step = 0
            if cascade_stack:
                nv, casc_step = cascade_stack.pop()
                is_casc = True
            elif wave_a_queue:
                nv = wave_a_queue.popleft()
            else:
                nv = targets.pick()

            p0 = normalize_pose(bm.gs[nv])
            Ln = float(bm.Ls[nv])
            Lref = float(bm.ref.get(nv, Ln))
            if nv in followup:
                followup.remove(nv)
                op = 'memetic_konig_bhpt'
                op_turn = op_sched.op_visits[nv, op]
                op_sched.op_visits[nv, op] += 1
                op_sched.last_op[nv] = op
            else:
                op, op_turn = op_sched.pick(nv)
            ep_count += 1
            ep_since_save += 1

            own_el = elites.get(nv, [])
            nbr_el = []
            for m_nb in (nv - 1, nv + 1, nv - 2, nv + 2):
                for _, eq in elites.get(m_nb, [])[:2]:
                    nbr_el.append(eq)
            cross_donors = build_cross_donors(nv)
            params = {'delta': 1.0, 'scale': 1.0, 'rad': 1.0, 'breathe': 0.038}

            try:
                if op == 'equivariant_lp_dtbh' and eq_lp_eng is not None and make_orbit_batch is not None:
                    t_eq = time.monotonic()
                    eq_turn = op_turn
                    if nv <= 400 and nv % 4 in (0, 1) and (eq_turn % 3 == 0):
                        sym = 4
                    elif nv <= 400 and (eq_turn % 3 != 2):
                        sym = 2
                    else:
                        sym = 1
                    warm_f = (sym == 1 and (Ln > Lref + 0.0001 or nv >= 300))
                    z_in, Lg_a, nm_a, t1_a, t2_a, pr_a = make_orbit_batch(nv, sym, 680, Ln, p0, eng.rng, warm_p0=warm_f)
                    hops_v = 120 if nv <= 400 else 60
                    poses_e, _, ovs_e, nb_e = eq_lp_eng.run_batch(
                        z_in, nv, sym, Lg_a, nm_a, t1_a, t2_a, pr_a,
                        n_hops=hops_v, skip_melt=(1 if warm_f else 0), rng=eng.rng,
                    )
                    rk = ovs_e + 0.0004 * nb_e + 0.08 * np.maximum(0.0, Lg_a - Ln)
                    picked_eq = [poses_e[int(j)] for j in np.argsort(rk)[:180] if np.isfinite(poses_e[int(j)]).all()]
                    best_dL, inc_inf, best_inf, best_dist, top_cands, new_el = eng._varL_screen(p0, Ln, picked_eq)
                    dt = time.monotonic() - t_eq
                elif op == 'ecmc_konig_alm':
                    best_dL, inc_inf, best_inf, best_dist, top_cands, new_el, dt = eng.run_ecmc_konig_episode(
                        nv, p0, Ln, own_el, cross_donors, stop_path,
                    )
                elif op == 'deformable_asc_alm':
                    best_dL, inc_inf, best_inf, best_dist, top_cands, new_el, dt = eng.run_deformable_asc_episode(
                        nv, p0, Ln, own_el, stop_path,
                    )
                elif op == 'family_brick_melt':
                    pre_fam = eng.prepare_family_candidates(nv, Ln, brick_by_g, brick_cat=brick_cat) if brick_cat is not None else []
                    best_dL, inc_inf, best_inf, best_dist, top_cands, new_el, dt = eng.run_episode(
                        nv, 'family_brick_melt', params, bm.gs, bm.Ls, own_el, stop_path,
                        pre_family=pre_fam, brick_cat=brick_cat, brick_by_g=brick_by_g,
                    )
                else:
                    best_dL, inc_inf, best_inf, best_dist, top_cands, new_el, dt = eng.run_episode(
                        nv, op, params, bm.gs, bm.Ls, own_el, stop_path,
                        nbr_elites=nbr_el, cross_donors=cross_donors,
                    )
            except Exception as exc:
                print(f'  [EP-ERR] ep={ep_count} n={nv} op={op}: {exc}', flush=True)
                error_streak += 1
                if error_streak >= 4:
                    raise
                continue

            error_streak = 0
            add_elites(nv, new_el)
            n_sub = 0
            inc_topo = topo_sig(p0)
            ref_base = min(Ln + .00035, max(Ln, inc_inf))
            limit = polish_limit(len(cand_queue), op, is_casc)
            for dL_i, qi, inf_i, _, _ in top_cands[:4]:
                if n_sub >= limit and dL_i <= 0:
                    continue
                diff_t = _is_diff_topo(topo_sig(qi), inc_topo)
                gate = 0.0014 if diff_t else 0.00065
                if inf_i < ref_base + gate:
                    bud = 18.0 if (dL_i > 1e-6 or nv >= 500) else 12.0
                    if enqueue_polish(nv, qi, Ln, Lref, f'v23_{op}', bud, op, inf_i, diff_t=diff_t):
                        n_sub += 1

            if is_casc and casc_step < 6 and (best_dL > -0.00015 or n_sub > 0):
                cascade_stack.append((nv, casc_step + 1))

            if ep_count <= 15 or ep_count % 10 == 0 or best_dL > -0.00010 or n_sub > 0:
                print(
                    f'ep={ep_count} n={nv:4d} op={op:20s} ({dt:.2f}s) dL={best_dL:+.6f} '
                    f'inc_dL={Ln - inc_inf:+.6f} d4={best_dist:.3f} gate={n_sub}/{len(top_cands)} '
                    f'q={len(pending)}+{len(cand_queue)} | sc={float(bm.worse_score):.9f}',
                    flush=True,
                )
            if ep_since_save >= 10:
                _save_state_now()
    finally:
        drain_polish(force_all=True)
        pool.shutdown(wait=True, cancel_futures=True)
        if seam_pool is not None:
            seam_pool.shutdown(wait=False, cancel_futures=True)
        if ep_since_save > 0 or gain_since_save > 0 or ep_count > 0:
            _save_state_now()
        print(
            f'=== SQUARES v23.2 HYPER-ENGINE STOPPED | eps={ep_count} wins={total_wins} '
            f'gain={total_gain:+.9f} best={bm.path.name} ===',
            flush=True,
        )
    return bm.path


def run_desktop_cpu(target_str: Optional[str] = None) -> Path:
    """Pure-CPU v21.3 pipelined offline engine (0% GPU usage): async Dual-Axis + Soft Triple-König + Oblique Seam feeders overlapped with parallel Fast Exact Polish."""
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    target_str = target_str or os.environ.get('SQUARES_TARGET', '22.00')
    target_score = float(target_str)

    from cert_publish import CertifiedBookManager, find_best_book
    bm = CertifiedBookManager()
    _drain_pending_cert_queue(bm, target_str, gen_tag='v21_cpu_resume')
    cpu_total = os.cpu_count() or 8
    env_workers = os.environ.get('SQUARES_WORKERS')
    if env_workers:
        n_workers = max(1, min(61, int(env_workers)))
    else:
        n_workers = max(2, min(24, int(cpu_total * 0.75)))
    n_feeder_workers, n_polish_workers = _cpu_pool_split(n_workers)
    active_polish_target = n_polish_workers + min(4, n_polish_workers)
    max_queued = max(96, 3 * n_polish_workers)

    sched_state = _load_scheduler_state()
    feeder_sched = _FeederScheduler(
        WAVE_PRIORITY_TARGETS,
        dax_idx=sched_state['dax_idx'],
        triple_idx=sched_state['triple_idx'],
        oblique_idx=sched_state['oblique_idx'],
        turn=sched_state['feeder_turn'],
    )

    print(
        f'Squares v21.3 Pure-CPU Pipelined Engine ready (0% GPU) | '
        f'cpu={n_polish_workers}polish+{n_feeder_workers}feeder(DualAxis+TripleKonig+Oblique) | '
        f'target<={target_str} | book={bm.path.name}',
        flush=True,
    )
    pool = ProcessPoolExecutor(max_workers=n_polish_workers, initializer=_worker_init)
    feeder_pool = ProcessPoolExecutor(max_workers=n_feeder_workers, initializer=_worker_init)
    feeders: Dict = {}
    pending: Dict = {}
    cand_queue = collections.deque()  # bounded FIFO of (task, kind); evicts oldest on overflow
    submitted = 0
    ep = 0
    seen_errs: set = set()

    def dispatch_polish():
        while cand_queue and len(pending) < active_polish_target and not _stop_requested():
            task, kind = cand_queue.popleft()
            pending[pool.submit(_cpu_polish_job, task)] = (task[0], kind)

    def enqueue_seeds(kind: str, nv: int, result) -> int:
        if kind == 'dual_axis':
            hits = result[:6]
            budget = 16.0
            seeds_n = len(result)
        else:
            rn, seeds = result
            tag = 'v21_cpu_triple' if kind == 'triple_konig' else 'v21_cpu_oblique'
            hits = [(rn, q, tag) for q in seeds[:6]]
            budget = 16.0 if kind == 'triple_konig' else 14.0
            seeds_n = len(seeds)
        for rn, q, tag in hits:
            if rn not in bm.Ls:
                continue
            Ln = float(bm.Ls[rn])
            task = (rn, q, Ln, float(bm.ref.get(rn, Ln)), tag[:14] if kind == 'dual_axis' else tag, budget)
            if len(cand_queue) >= max_queued:
                cand_queue.popleft()
            cand_queue.append((task, kind))
        return seeds_n

    def refill_feeders():
        nonlocal submitted
        attempts = 0
        while (len(feeders) < n_feeder_workers and len(cand_queue) < 2 * n_polish_workers
               and not _stop_requested() and attempts < 12):
            attempts += 1
            kind, nv = feeder_sched.next_job()
            if nv not in bm.gs:
                continue
            if kind == 'dual_axis':
                job = _dual_axis_clone_job
                task = (nv, bm.gs[nv].copy(), dict(bm.Ls))
            elif kind == 'triple_konig':
                d_pool = []
                for k_plus in (nv + 1, nv + 2):
                    if k_plus in bm.gs and bm.Ls[k_plus] <= bm.Ls[nv] + 0.055:
                        d_pool.append(bm.gs[k_plus].copy())
                for k_dn in _pick_shell_donors(nv, bm.Ls, k_max=4):
                    if k_dn in bm.gs and k_dn not in (nv + 1, nv + 2):
                        d_pool.append(bm.gs[k_dn].copy())
                if len(d_pool) < 3:
                    d_pool.append(bm.gs[nv].copy())
                if len(d_pool) < 2:
                    continue
                job = _triple_konig_job
                task = (nv, float(bm.Ls[nv]), d_pool[:6], 2.0, int(time.time()) + submitted + 1)
            else:
                donors = _pick_shell_donors(nv, bm.Ls, k_max=6)
                d_arrs = [(k, bm.gs[k].copy()) for k in donors if k in bm.gs]
                if not d_arrs:
                    continue
                job = _oblique_seam_job
                task = (nv, float(bm.Ls[nv]) - 0.0005, d_arrs, 1.0, 0.03)
            feeders[feeder_pool.submit(job, task)] = (kind, nv)
            submitted += 1

    def collect_polish(done_futs):
        cands = []
        for fut in done_futs:
            nv, kind = pending.pop(fut)
            if fut.cancelled():
                continue
            try:
                res = fut.result()
                rn, bL, bq, rtag = res[0], res[1], res[2], res[3]
                err_s = res[4] if len(res) > 4 else ''
                if err_s and err_s not in seen_errs and len(seen_errs) < 5:
                    seen_errs.add(err_s)
                    print(f'  [CPU-POLISH-ERR] n={rn}: {err_s}', flush=True)
                if bq is not None and rn in bm.Ls and bL < float(bm.Ls[rn]) - 1e-9:
                    cands.append((rn, bq, rtag))
            except Exception as exc:
                _log_feeder_failure('cpu_polish_future', exc)
        return cands

    def publish_candidates(cands):
        if not cands:
            return
        if _stop_requested():
            saved_ps = _save_pending_cert_candidates(cands)
            if saved_ps:
                print(f'>>> [STOP-SAFE] Saved {len(saved_ps)} CPU candidate(s) to {PENDING_CERT_DIR.name}/', flush=True)
            return
        rep = bm.try_certify_and_publish(cands, gen_tag='v21_cpu', cascade_lshell=True, polish_cascade=True)
        if rep is not None:
            print(f'>>> WIN [v21-CPU CERTIFIED!] score={float(bm.worse_score):.12f} wins={rep["wins"]}', flush=True)
            _record_milestone_if_due(bm.path, target_str)
            # Gen 52 exact zero-warp rectangular defect lift across k<=31 on every win
            try:
                from soft_triple_konig_feeder import rect_defect_lift_candidates
                for nw in rep['wins']:
                    lifts = rect_defect_lift_candidates(bm.gs[nw], bm.Ls, min_gain=1e-5)
                    for nl, ql, tl in lifts[:4]:
                        if nl in bm.Ls:
                            Ln_l = float(bm.Ls[nl])
                            task_l = (nl, ql, Ln_l, float(bm.ref.get(nl, Ln_l)), tl[:14], 16.0)
                            cand_queue.appendleft((task_l, 'rect_lift'))
            except Exception:
                pass

    try:
        while not _stop_requested() and float(bm.worse_score) > target_score:
            dispatch_polish()
            refill_feeders()
            active = set(feeders) | set(pending)
            if not active:
                time.sleep(0.05)
                continue
            done, _ = wait(active, timeout=0.05, return_when=FIRST_COMPLETED)
            for fut in done & set(feeders):
                kind, nv = feeders.pop(fut)
                seeds_n = 0
                try:
                    result = fut.result()
                    if not _stop_requested():
                        seeds_n = enqueue_seeds(kind, nv, result)
                except Exception as exc:
                    _log_feeder_failure(kind + '_future', exc)
                ep += 1
                if ep % 5 == 0:
                    _update_learner_state(
                        5, 0.0,
                        dax_idx=feeder_sched.dax_idx,
                        triple_idx=feeder_sched.triple_idx,
                        oblique_idx=feeder_sched.oblique_idx,
                        feeder_turn=feeder_sched.turn,
                    )
                    print(
                        f'[v21-CPU] ep={ep} kind={kind} n={nv:4d} seeds={seeds_n} '
                        f'q={len(cand_queue)} pol={len(pending)}/{n_polish_workers} best={float(bm.worse_score):.9f}',
                        flush=True,
                    )
                if ep % 10 == 0 and not _stop_requested():
                    if _hot_sync_book(bm, find_best_book):
                        print(f'>>> [HOT-SYNC] {bm.path.name}', flush=True)
            cands = collect_polish(done & set(pending))
            dispatch_polish()
            refill_feeders()
            publish_candidates(cands)
    finally:
        cand_queue.clear()
        for fut in list(feeders):
            fut.cancel()
        for fut in list(pending):
            if not fut.running() and not fut.done():
                fut.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        feeder_pool.shutdown(wait=True, cancel_futures=True)
        publish_candidates(collect_polish(list(pending)))
        _update_learner_state(
            0, 0.0,
            dax_idx=feeder_sched.dax_idx,
            triple_idx=feeder_sched.triple_idx,
            oblique_idx=feeder_sched.oblique_idx,
            feeder_turn=feeder_sched.turn,
        )
    return bm.path
