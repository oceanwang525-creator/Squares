"""Squares v20 Unified Offline Desktop Hyper-Engine.

Combines ALL verified breakthroughs into one 100% offline, STOP.txt-safe desktop engine:
  1. Gen 49 RTX 5090 Hyper-Engine:
     - 0.15s B=170 Kink-Free 4-Corner FP64 ALM-LBFGS (`gen_47/gpu_alm_lbfgs_5090.cu`)
     - Rejection-Free Event-Chain MC (`gen_49/gpu_ecmc_5090.cu`)
     - Deformable-Cell Anisotropic Shear Cycling (ASC)
     - König SCC + Epitaxial + Memetic BHPT + Elite BHPT + Live Pareto Brick Factory
     - Strict 72°C hardware thermal guard (`thermal_guard.gpu_guard`)
  2. Gen 47 Fast Exact Polish (`gen_47/fast_exact_polish.py`):
     - Infeasible Corner-SQP + Exact-Hessian IPM + Sparse Corner-SOC (`run_crossover='off'` + 2ms SuperLU)
  3. Domain-Aware Oblique-Lattice (a1, a2(sigma)) Stepped Seam + Dinic König (`oblique_seam/seam_compiler.py`):
     - Background CPU seed feeder in `both` mode + pure-CPU engine in `cpu` mode (alongside Gen 38 XDK)
  4. Strict Official 1000x2 Dual Certification (`gen_35/cert_publish.py`):
     - Raw CSV + full 500,500-row pandas transport via `_official_metric.py` + recursive L-shell cascade
     - Automatic milestone archiving into `results/` and live `.learner_state.json` telemetry updates.
"""
from __future__ import annotations

import collections
import ctypes as c
import json
import math
import os
import sys
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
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
GEN12_SQP = SCRATCH / 'gen_12' / 'sqp'
OBLIQUE = SCRATCH / 'oblique_seam'

for _p in (GEN49, GEN47, GEN38, GEN36, GEN35, GEN12_SQP, OBLIQUE, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

STOP_FILES = (ROOT / 'STOP.txt', ROOT / 'STOP_CODEX.txt')
ELITE_DIR = ROOT / '.elite_archive'
HANDOFF_DIR = SCRATCH / 'handoff_from_cpu_session'
STATE_FILE = ROOT / '.learner_state.json'

WAVE_PRIORITY_TARGETS = [
    804, 602, 853, 636, 530, 585, 461, 449, 401, 341,
    303, 582, 643, 685, 553, 370, 371, 373, 448, 342,
    748, 861, 499, 232, 327, 199, 989, 758, 866, 876,
    105, 103, 147, 175, 264, 258, 106, 151, 177, 266,
    201, 125, 122, 124, 274, 383, 903, 910, 924, 975,
]


def _stop_requested() -> bool:
    return any(p.exists() for p in STOP_FILES)


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for _p in (GEN49, GEN47, GEN38, GEN36, GEN35, GEN12_SQP, OBLIQUE, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
        if _p.exists() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def _cpu_polish_job(task):
    n, q_in, L_inc, L_ref, tag, budget = task
    if _stop_requested():
        return (n, 1e9, None, tag)
    try:
        from fast_exact_polish import fast_polish_candidate
        bL, bq = fast_polish_candidate(q_in, L_inc, L_ref, budget=budget)
        return (n, float(bL), bq, tag)
    except Exception:
        return (n, 1e9, None, tag)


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
    except Exception:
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


def _update_learner_state(ep_delta: int, gain_delta: float):
    try:
        st = json.loads(STATE_FILE.read_text(encoding='utf-8')) if STATE_FILE.exists() else {}
        st['episodes'] = int(st.get('episodes', 0)) + ep_delta
        st['total_gain'] = float(st.get('total_gain', 0.0)) + gain_delta
        st['engine'] = 'v20_hyper_ecmc_alm_oblique'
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
    """Unified v20 RTX 5090 + Fast Exact Polish + Oblique-Seam Desktop Engine."""
    target_str = target_str or os.environ.get('SQUARES_TARGET', '22.00')
    target_score = float(target_str)

    from scipy.optimize import linprog, OptimizeWarning
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

    from cert_publish import CertifiedBookManager
    from hyper_konig_ecmc_alm_5090 import _build_hyper_engine
    from self_learner import build_l_shell_lift
    from family_bricks import BrickCatalog

    cpu_total = os.cpu_count() or 8
    if max_workers is not None:
        n_polish_workers = max(2, int(max_workers))
    elif mode == 'gpu':
        n_polish_workers = max(2, min(4, cpu_total // 4))
    else:
        n_polish_workers = max(4, min(12, cpu_total // 2))

    use_oblique_feeder = (mode == 'both')
    bm = CertifiedBookManager()
    if _record_milestone_if_due(bm.path, target_str):
        print(f'Already reached target <= {target_str}! Best: {bm.path.name}', flush=True)
        return bm.path

    # Spawn pure-CPU workers BEFORE initializing CUDA in parent process (saves ~5.7GB VRAM!)
    pool = ProcessPoolExecutor(max_workers=n_polish_workers, initializer=_worker_init)
    _ = [f.result() for f in [pool.submit(os.getpid) for _ in range(n_polish_workers)]]

    seam_pool = None
    if use_oblique_feeder:
        seam_pool = ProcessPoolExecutor(max_workers=2, initializer=_worker_init)
        _ = [f.result() for f in [seam_pool.submit(os.getpid) for _ in range(2)]]

    eng, D4BasinSet, normalize_pose, topo_sig, _is_diff_topo = _build_hyper_engine(int(time.time()) & 0x7FFFFFFF)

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

    def build_all_movable_targets() -> List[int]:
        ranked = []
        for nv in range(50, 1001):
            m = math.isqrt(nv)
            if nv == m * m or nv not in bm.Ls:
                continue
            Ln = bm.Ls[nv]
            Lref = bm.ref.get(nv, Ln)
            gap = (Ln - Lref) / math.sqrt(nv)
            lev = 1.0 / math.sqrt(nv)
            if gap > 2e-6 or nv <= 385:
                ranked.append((max(gap, 0.0) + (0.00018 * lev if nv <= 385 else 0.0), nv))
        ranked.sort(reverse=True)
        return [nv for _, nv in ranked]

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

    ops_cycle = [
        'konig_crush',
        'ecmc_konig_alm',
        'sa_epitaxial_crush',
        'deformable_asc_alm',
        'memetic_konig_bhpt',
        'elite_bhpt_crush',
        'family_brick_melt',
    ]

    wave_a_queue = collections.deque(WAVE_PRIORITY_TARGETS)
    wave_b_list = build_all_movable_targets()
    wave_b_idx = 0
    cascade_stack: List[Tuple[int, int]] = []
    in_cascade: Dict[int, int] = {}
    n_op_idx: Dict[int, int] = collections.defaultdict(int)
    pending: List[Tuple] = []
    seam_futs: List = []
    processed_handoffs = set()
    max_pending = n_polish_workers * 2 + 4

    ep_count = 0
    ep_since_save = 0
    gain_since_save = 0.0
    total_wins = 0
    total_gain = 0.0
    seam_idx = 0

    print(
        f'Squares v20 Desktop Hyper-Engine ready | mode={mode} | target<={target_str} | '
        f'book={bm.path.name} ({float(bm.worse_score):.12f}) | elites={el_cnt} | '
        f'polish_workers={n_polish_workers} | oblique_feeder={"ON" if use_oblique_feeder else "OFF"} | 72C thermal guard ON',
        flush=True,
    )

    def drain_polish(force_all: bool = False):
        nonlocal total_wins, total_gain, gain_since_save, ep_since_save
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
            try:
                rn, bL, bq, rtag = fut.result()
                if bq is not None and bL < float(bm.Ls[rn]) - 1e-9:
                    cands.append((rn, bq, rtag))
            except Exception:
                continue
        if cands and not _stop_requested():
            old_sc = float(bm.worse_score)
            rep = bm.try_certify_and_publish(cands, gen_tag='v20_hyper', cascade_lshell=True, polish_cascade=True)
            if rep is not None:
                new_sc = float(bm.worse_score)
                dg = old_sc - new_sc
                total_wins += len(rep['wins'])
                total_gain += dg
                gain_since_save += dg
                print(
                    f'>>> WIN [v20 CERTIFIED!] score {old_sc:.12f} -> {new_sc:.12f} '
                    f'(dg={dg:+.9f}, cum_wins={total_wins}, cum_gain={total_gain:+.9f}) wins={rep["wins"]}',
                    flush=True,
                )
                _update_learner_state(ep_since_save, gain_since_save)
                ep_since_save = 0
                gain_since_save = 0.0
                _record_milestone_if_due(bm.path, target_str)
                for nw in rep['wins']:
                    if in_cascade.get(nw, 0) < 10:
                        in_cascade[nw] = in_cascade.get(nw, 0) + 1
                        cascade_stack.append((nw, in_cascade[nw]))
                    for nb in (nw + 1, nw - 1):
                        if 50 <= nb <= 1000 and nb not in in_cascade:
                            wave_a_queue.appendleft(nb)

    def drain_oblique_and_handoffs():
        nonlocal seam_idx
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
                                    fut = pool.submit(_cpu_polish_job, (nv, qi, Ln, float(bm.ref.get(nv, Ln)), 'v20_oblique', 16.0))
                                    pending.append((fut, nv, 'oblique'))
                            print(f'  [OBLIQUE-5090] n={nv:4d} seeds={len(q_list)} best_dL={best_dL:+.6f}', flush=True)
                    except Exception:
                        pass
                else:
                    keep_f.append(sf)
            seam_futs[:] = keep_f

        # Keep up to 2 oblique-seam feeder tasks queued when in `both` mode
        if seam_pool is not None and len(seam_futs) < 2 and not _stop_requested():
            nv = WAVE_PRIORITY_TARGETS[seam_idx % len(WAVE_PRIORITY_TARGETS)]
            seam_idx += 1
            if nv in bm.Ls:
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
                    d = np.load(fp)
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
                                fut = pool.submit(_cpu_polish_job, (nv, qi, Ln, float(bm.ref.get(nv, Ln)), f'ho_{fp.stem[:10]}', 16.0))
                                pending.append((fut, nv, 'handoff'))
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
            if ep_count % 12 == 0:
                drain_oblique_and_handoffs()

            while len(pending) >= max_pending and not _stop_requested():
                time.sleep(0.15)
                drain_polish(force_all=False)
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
                if wave_b_idx >= len(wave_b_list):
                    wave_b_list = build_all_movable_targets()
                    wave_b_idx = 0
                nv = wave_b_list[wave_b_idx]
                wave_b_idx += 1

            p0 = normalize_pose(bm.gs[nv])
            Ln = float(bm.Ls[nv])
            Lref = float(bm.ref.get(nv, Ln))
            op = ops_cycle[n_op_idx[nv] % len(ops_cycle)]
            n_op_idx[nv] += 1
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
                if op == 'ecmc_konig_alm':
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
                continue

            add_elites(nv, new_el)
            n_sub = 0
            inc_topo = topo_sig(p0)
            ref_base = max(Ln, inc_inf)
            for dL_i, qi, inf_i, _, _ in top_cands[:3]:
                diff_t = _is_diff_topo(topo_sig(qi), inc_topo)
                gate = 0.0014 if diff_t else 0.00065
                if inf_i < ref_base + gate:
                    bud = 18.0 if (dL_i > 1e-6 or nv >= 500) else 12.0
                    fut = pool.submit(_cpu_polish_job, (nv, qi, Ln, Lref, f'v20_{op[:6]}', bud))
                    pending.append((fut, nv, op))
                    n_sub += 1

            if is_casc and casc_step < 6 and (best_dL > -0.00015 or n_sub > 0):
                cascade_stack.append((nv, casc_step + 1))

            if ep_count <= 15 or ep_count % 10 == 0 or best_dL > -0.00010 or n_sub > 0:
                print(
                    f'ep={ep_count} n={nv:4d} op={op:20s} ({dt:.2f}s) dL={best_dL:+.6f} '
                    f'inc_dL={Ln - inc_inf:+.6f} d4={best_dist:.3f} gate={n_sub}/{len(top_cands)} | sc={float(bm.worse_score):.9f}',
                    flush=True,
                )
            if ep_since_save >= 10:
                _update_learner_state(ep_since_save, gain_since_save)
                ep_since_save = 0
                gain_since_save = 0.0
    finally:
        drain_polish(force_all=True)
        pool.shutdown(wait=True, cancel_futures=True)
        if seam_pool is not None:
            seam_pool.shutdown(wait=False, cancel_futures=True)
        if ep_since_save > 0 or gain_since_save > 0:
            _update_learner_state(ep_since_save, gain_since_save)
        print(
            f'=== SQUARES v20 HYPER-ENGINE STOPPED | eps={ep_count} wins={total_wins} '
            f'gain={total_gain:+.9f} best={bm.path.name} ===',
            flush=True,
        )
    return bm.path


def run_desktop_cpu(target_str: Optional[str] = None) -> Path:
    """Pure-CPU v20 offline engine (0% GPU usage): Oblique-Lattice Stepped Seam + Gen38 XDK + Fast Exact Polish."""
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    target_str = target_str or os.environ.get('SQUARES_TARGET', '22.00')
    target_score = float(target_str)

    from cert_publish import CertifiedBookManager
    bm = CertifiedBookManager()
    cpu_total = os.cpu_count() or 8
    n_workers = max(2, min(10, cpu_total // 2))

    print(
        f'Squares v20 Pure-CPU Engine ready (0% GPU) | workers={n_workers} | target<={target_str} | book={bm.path.name}',
        flush=True,
    )
    pool = ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init)
    idx = 0
    ep = 0
    try:
        while not _stop_requested() and float(bm.worse_score) > target_score:
            nv = WAVE_PRIORITY_TARGETS[idx % len(WAVE_PRIORITY_TARGETS)]
            idx += 1
            ep += 1
            donors = _pick_shell_donors(nv, bm.Ls, k_max=6)
            d_arrs = [(k, bm.gs[k].copy()) for k in donors if k in bm.gs]
            if not d_arrs:
                continue
            _, seeds = pool.submit(_oblique_seam_job, (nv, float(bm.Ls[nv]) - 0.0005, d_arrs, 1.0, 0.03)).result()
            if not seeds or _stop_requested():
                continue
            Ln = float(bm.Ls[nv])
            Lref = float(bm.ref.get(nv, Ln))
            futs = [pool.submit(_cpu_polish_job, (nv, q, Ln, Lref, 'v20_cpu_oblique', 14.0)) for q in seeds[:4]]
            cands = []
            for f in futs:
                rn, bL, bq, rtag = f.result()
                if bq is not None and bL < Ln - 1e-9:
                    cands.append((rn, bq, rtag))
            if cands and not _stop_requested():
                rep = bm.try_certify_and_publish(cands, gen_tag='v20_cpu', cascade_lshell=True, polish_cascade=True)
                if rep is not None:
                    print(f'>>> WIN [v20-CPU CERTIFIED!] score={float(bm.worse_score):.12f} wins={rep["wins"]}', flush=True)
                    _record_milestone_if_due(bm.path, target_str)
            if ep % 5 == 0:
                _update_learner_state(5, 0.0)
                print(f'[v20-CPU] ep={ep} n={nv:4d} seeds={len(seeds)} best={float(bm.worse_score):.9f}', flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return bm.path
