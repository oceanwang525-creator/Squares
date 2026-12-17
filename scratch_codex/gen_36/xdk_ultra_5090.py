"""Gen 36D / Gen 37: XDK-Ultra Multi-Step Cross-Shell Crystal Transplant + L-Arm Splicer!

Directly scales up the algorithm (`G36_XDKi_746d+2_5way`) that just delivered our
+2.59 mm (+0.000088352 certified score gain) breakthrough on #15 n=859!

Key upgrades over v1 (`cross_shell_chevron_5090.py`):
  1. Multi-Step Chained Cross-Shell Copies for ALL dk in [-5..-1, +1..+5]:
     - `DCHAIN`: copies along the full integer diagonal (0,0), (s,s), ..., (dk,dk) + TL + BR!
     - `ACHAIN`: adds intermediate wall-shifted arm copies (0,s), (s,0) so tilted bands stitch
       seamlessly across dk = +-2, +-3, +-4, +-5!
     - `TPHASE`: adds tilted-lattice-vector shifted arm copies for dk = +-1!
  2. Multi-Cavity Insertion (top-3 distinct seam cavities for diff == -1, AND 2-cavity insertion
     for diff == -2 — directly unlocking 981<-746(d+4), 303<-237(d+2), 853<-974(d-2),
     585<-686(d-2), 602<-507(d+2)!)
  3. L-Shaped Whole-Arm Swap (`LARM`: keeps Left Arm of A + Bottom Arm of B without slicing
     through either tilted band!) + Wide Diagonal TRSP (`d_off in [-8..+8]`)!
  4. RTX 5090 B=512 2-Stage Masked-Seam Melt (700k + 1.0M steps) + 10-round Aniso-Shear Crush +
     2-Stage FP64 varL (4000 + 8500 steps) + 14-CPU Exact ALM/SQP/IPM/SOC + Auto Win-Chaining!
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
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
sys.path[:0] = [
    str(HERE), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import cKDTree

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, rect_bbox, sat_max_overlap, sat_total_penalty, extract_subbricks_from_packing
from periodic_grow import _canon_tr, _konig_mis_merge, _filter_in_box
from self_learner import build_l_shell_lift
from cert_publish import CertifiedBookManager
from cross_shell_chevron_5090 import (
    _worker_init, _swap_xy, _dom_ang, _overlap_seam_mask, _drop_worst_overlapping,
    _sqp_and_exact_polish_worker,
)


def _insert_k_cavities(arr: np.ndarray, L: float, k_ins: int, n_variants: int = 2) -> List[np.ndarray]:
    """Insert k_ins squares (1 or 2) into spatially separated high-clearance cavities near tilted/seam zones."""
    if k_ins <= 0:
        return [arr]
    g_n = min(56, max(24, int(L * 2.0)))
    xs = np.linspace(0.55, L - 0.55, g_n)
    ys = np.linspace(0.55, L - 0.55, g_n)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.column_stack([XX.ravel(), YY.ravel()])

    def _top_cavities(q_cur: np.ndarray, want: int) -> List[Tuple[float, float, float]]:
        tree = cKDTree(q_cur[:, :2])
        dists, nn = tree.query(pts, k=1)
        ang = np.abs(((q_cur[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
        near_tilt = (ang[nn] > 0.03).astype(float)
        # Prefer away from deep TR corner
        in_tr = ((pts[:, 0] > 0.55 * L) & (pts[:, 1] > 0.55 * L)).astype(float)
        sc = dists + 0.12 * near_tilt - 0.10 * in_tr
        ord_i = np.argsort(-sc)
        picked = []
        for idx in ord_i:
            x, y = float(pts[idx, 0]), float(pts[idx, 1])
            if any(math.hypot(x - px, y - py) < 1.5 for px, py, _ in picked):
                continue
            a_nn = float(q_cur[nn[idx], 2])
            best_th, best_p = a_nn, 1e18
            for th in (a_nn, -a_nn, 0.0, math.pi / 4.0):
                cand = np.vstack([q_cur, [[x, y, th]]])
                pv = sat_total_penalty(cand)
                if pv < best_p:
                    best_p, best_th = pv, th
            picked.append((x, y, best_th))
            if len(picked) >= want:
                break
        return picked

    out = []
    if k_ins == 1:
        for x, y, th in _top_cavities(arr, n_variants):
            out.append(np.vstack([arr, [[x, y, th]]]))
    else:
        for x1, y1, th1 in _top_cavities(arr, n_variants):
            q1 = np.vstack([arr, [[x1, y1, th1]]])
            c2 = _top_cavities(q1, 1)
            if c2:
                x2, y2, th2 = c2[0]
                out.append(np.vstack([q1, [[x2, y2, th2]]]))
    return out


def generate_xdk_ultra_seeds(
    n: int,
    gs: Dict[int, np.ndarray],
    Ls: Dict[int, float],
    ref: Dict[int, float],
    max_seeds: int = 48,
) -> List[Tuple[float, float, float, np.ndarray, np.ndarray, float, str]]:
    """Build up to 48 high-diversity XDK-Ultra + L-Arm + Wide-TRSP exact-n seeds!"""
    L_inc = Ls[n]
    L_ref = ref.get(n, L_inc - 0.005)
    m = int(math.isqrt(n))
    S = n - m * m
    f_inc = L_inc - m
    f_ref = L_ref - m

    raw_cands: List[Tuple[float, float, float, np.ndarray, np.ndarray, float, str]] = []
    seen_sig = set()

    def _add(arr: np.ndarray, L_est: float, tag: str, bonus: float = 0.0):
        if len(arr) != n or not np.isfinite(arr).all():
            return
        ov = float(sat_max_overlap(arr))
        pen = float(sat_total_penalty(arr))
        max_ov = 0.68 if tag.startswith('LL') else 0.42
        max_pen = 2.40 if tag.startswith('LL') else 1.50
        if ov > max_ov or pen > max_pen:
            return
        sig = (tag[:15], round(L_est, 4), round(pen, 2), round(ov, 2))
        if sig in seen_sig:
            return
        seen_sig.add(sig)
        msk = _overlap_seam_mask(arr, radius=4.2)
        sc = pen + 1.0 * ov + 20.0 * (L_est - L_inc) - bonus
        raw_cands.append((sc, L_est, ov, arr, msk, _dom_ang(arr), tag))

    # --- STREAM 0: EXACT ZERO-SEAM 4-Orientation k x L-Shell Lift + INS1 / INS2 / DEL1! ---
    # Directly generalizes the exact mechanism (`746 dm=2 + INS1`) that won +2.59mm on #15 n=859!
    # Rotating donor by 4 corner flips places the new L-shell flush against the tilted bands so
    # they can immediately grow into the new shell and absorb the +1 inserted square!
    def _d4_corner(q_in: np.ndarray, L_in: float, cid: int) -> np.ndarray:
        q = q_in.copy()
        if cid in (1, 3):
            q[:, 0] = L_in - q[:, 0]; q[:, 2] = -q[:, 2]
        if cid in (2, 3):
            q[:, 1] = L_in - q[:, 1]; q[:, 2] = -q[:, 2]
        return q

    def _lift_k(q_in: np.ndarray, L_in: float, k_steps: int, cid: int) -> Tuple[np.ndarray, float]:
        q = _d4_corner(q_in, L_in, cid)
        Lc = L_in
        for _ in range(k_steps):
            q = build_l_shell_lift(q, Lc)
            # Re-anchor strictly into [0, Lc]^2 (build_l_shell_lift returns centered coords!)
            he = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
            q[:, 0] -= float((q[:, 0] - he).min())
            q[:, 1] -= float((q[:, 1] - he).min())
            Lc = float(max((q[:, 0] + he).max(), (q[:, 1] + he).max()))
        return q, Lc

    lift_donors_m1 = []
    lift_donors_m2 = []
    lift_donors_p1 = []
    for dm in range(1, 7):
        md = m - dm
        if md < 10:
            break
        n_m1 = md * md + (S - 1)
        if S >= 2 and n_m1 in gs and n_m1 in Ls and (Ls[n_m1] - md) < f_inc - 0.0005:
            lift_donors_m1.append((Ls[n_m1] - md + 0.0006 * dm, n_m1, dm))
        n_m2 = md * md + (S - 2)
        if S >= 3 and n_m2 in gs and n_m2 in Ls and (Ls[n_m2] - md) < f_inc - 0.0040:
            lift_donors_m2.append((Ls[n_m2] - md + 0.0006 * dm, n_m2, dm))
        n_p1 = md * md + (S + 1)
        if n_p1 < (md + 1) ** 2 and n_p1 in gs and n_p1 in Ls and (Ls[n_p1] - md) < f_inc + 0.014:
            lift_donors_p1.append((Ls[n_p1] - md + 0.0006 * dm, n_p1, dm))
    lift_donors_m1.sort(); lift_donors_m2.sort(); lift_donors_p1.sort()

    for _, nd, dm in lift_donors_m1[:4]:
        qd, Ld = _canon_tr(gs[nd])
        # cid=0 puts L-shell at TR; cid=3 puts L-shell at BL (flush against BOTH tilted arms!)
        # cid=1 puts L-shell against Left arm; cid=2 puts L-shell against Bottom arm!
        for cid in (3, 0, 1, 2):
            ql, Ll = _lift_k(qd, Ld, dm, cid)
            if len(ql) != n - 1:
                continue
            for vi, qi in enumerate(_insert_k_cavities(ql, Ll, 1, n_variants=2)):
                _add(qi, Ll, f'LL1_{nd}d{dm}c{cid}v{vi}', bonus=0.22)

    for _, nd, dm in lift_donors_m2[:2]:
        qd, Ld = _canon_tr(gs[nd])
        for cid in (3, 0):
            ql, Ll = _lift_k(qd, Ld, dm, cid)
            if len(ql) != n - 2:
                continue
            for vi, qi in enumerate(_insert_k_cavities(ql, Ll, 2, n_variants=1)):
                _add(qi, Ll, f'LL2_{nd}d{dm}c{cid}v{vi}', bonus=0.12)

    for _, nd, dm in lift_donors_p1[:2]:
        qd, Ld = _canon_tr(gs[nd])
        ql, Ll = _lift_k(qd, Ld, dm, 3)
        if len(ql) == n + 1:
            ang = np.abs(((ql[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
            tidx = np.flatnonzero(ang > 0.04)
            if len(tidx) >= 4:
                for vi in range(min(4, len(tidx))):
                    di = int(tidx[int(vi * len(tidx) / 4)])
                    _add(np.delete(ql, di, axis=0), Ll, f'LLD_{nd}d{dm}v{vi}', bonus=0.14)

    # --- STREAM 1: XDK-ULTRA Multi-Step Cross-Shell Transplants (dk in [-5..+5]) ---
    donors_x = []
    for dk in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):
        md = m - dk
        if md < 11 or md > 31:
            continue
        for nd in range(md * md + 1, min(1001, (md + 1) * (md + 1))):
            if nd not in gs or nd not in Ls:
                continue
            if nd in ref and (Ls[nd] - ref[nd]) > 0.0018:
                continue
            fd = Ls[nd] - md
            if fd <= f_inc + 0.006 and abs(fd - f_ref) < 0.030:
                est_n = nd + (m * m - md * md) + int(round(dk * (nd - md * md) / max(1, md)))
                if abs(est_n - n) <= 8:
                    donors_x.append((abs(fd - f_ref) + 0.0012 * abs(dk), nd, dk, fd))
    donors_x.sort()

    for _, nd, dk, fd in donors_x[:18]:
        qd, Ld = _canon_tr(gs[nd])
        L_new = Ld + dk
        c_bl = _filter_in_box(qd, L_new, wtol=0.03)
        c_tr = _filter_in_box(qd + [dk, dk, 0.0], L_new, wtol=0.03)
        c_tl = _filter_in_box(qd + [0.0, dk, 0.0], L_new, wtol=0.03)
        c_br = _filter_in_box(qd + [dk, 0.0, 0.0], L_new, wtol=0.03)

        # Build integer diagonal chain (0,0), (s,s), ..., (dk,dk)
        sgn = 1 if dk > 0 else -1
        d_chain = [_filter_in_box(qd + [sgn * t, sgn * t, 0.0], L_new, wtol=0.03) for t in range(1, abs(dk))]
        # Build intermediate arm chain (0, s*t) and (s*t, 0)
        a_chain = []
        for t in range(1, abs(dk)):
            a_chain.append(_filter_in_box(qd + [0.0, sgn * t, 0.0], L_new, wtol=0.03))
            a_chain.append(_filter_in_box(qd + [sgn * t, 0.0, 0.0], L_new, wtol=0.03))

        modes = [
            ('DCH', [c_tl, c_br] + d_chain + [c_tr, c_bl]),
            ('4W', [c_tl, c_br, c_tr, c_bl]),
        ]
        if d_chain:
            modes.append(('ACH', [c_tl, c_br] + d_chain + a_chain[:2] + [c_tr, c_bl]))
            modes.append(('5W', [c_tl, c_br, _filter_in_box(qd + [0.5 * dk, 0.5 * dk, 0.0], L_new, wtol=0.03), c_tr, c_bl]))
        if abs(dk) == 1:
            # Tilted lattice phase-shifted copy for |dk|=1!
            th = ((qd[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
            t_arr = np.abs(th[np.abs(th) > 0.04])
            tm = float(np.median(t_arr)) if len(t_arr) >= 8 else 0.40
            ct, st = math.cos(tm), math.sin(tm)
            c_tlp = _filter_in_box(qd + [-dk * st, dk * ct, 0.0], L_new, wtol=0.03)
            c_brp = _filter_in_box(qd + [dk * ct, -dk * st, 0.0], L_new, wtol=0.03)
            modes.append(('TPH', [c_tlp, c_brp, c_tr, c_bl]))

        for mname, parts in modes:
            for tol in (0.018, 0.055, 0.12, 0.22):
                acc = parts[0]
                for pt in parts[1:]:
                    if len(pt) > 0:
                        acc = _konig_mis_merge(acc, pt, tol=tol)
                diff = len(acc) - n
                if diff == 0:
                    _add(acc, L_new, f'XU_{nd}d{dk:+d}_{mname}_t{int(tol*100)}', bonus=0.14)
                    break
                elif 1 <= diff <= 3:
                    _add(_drop_worst_overlapping(acc, diff), L_new, f'XUd{diff}_{nd}d{dk:+d}_{mname}', bonus=0.07)
                    break
                elif diff in (-1, -2) and tol <= 0.055:
                    for vi, q_ins in enumerate(_insert_k_cavities(acc, L_new, -diff, n_variants=2 if diff == -1 else 1)):
                        _add(q_ins, L_new, f'XUi{-diff}_{nd}d{dk:+d}_{mname}v{vi}', bonus=0.10 if diff == -1 else 0.05)

    # --- STREAM 2: Wide-Offset TRSP + L-Shaped Whole-Arm Swap! ---
    canon: Dict[int, Tuple[np.ndarray, float]] = {}
    for dn in (-3, -2, -1, 1, 2, 3):
        mn = n + dn
        if mn in gs:
            canon[mn] = _canon_tr(gs[mn])

    pair_list = []
    for da in (-2, -1, 1, 2):
        if (n + da) in canon:
            pair_list.append((n + da, n + da))
    for a in (1, 2, 3):
        for b in (1, 2, 3):
            if a + b <= 4 and (n - a) in canon and (n + b) in canon:
                pair_list.append((n - a, n + b))

    for na, nb in pair_list:
        qa, La = canon[na]
        qb, Lb = canon[nb]
        L_mid = 0.5 * (La + Lb)
        if L_mid > L_inc + 0.024:
            continue
        for sa_f, qa_c in (('N', qa), ('T', _swap_xy(qa))):
            for sb_f, qb_c in (('N', qb), ('T', _swap_xy(qb))):
                if na == nb and sa_f == sb_f:
                    continue
                xa = qa_c.copy(); xa[:, 0] += L_mid - La; xa[:, 1] += L_mid - La
                xb = qb_c.copy(); xb[:, 0] += L_mid - Lb; xb[:, 1] += L_mid - Lb

                # 2a. Wide diagonal cuts d_off in [-8..+8]
                for d_off in (-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0):
                    ul = _filter_in_box(xa[(xa[:, 1] - xa[:, 0]) >= d_off - 0.5], L_mid, wtol=0.05)
                    lr = _filter_in_box(xb[(xb[:, 1] - xb[:, 0]) < d_off + 0.5], L_mid, wtol=0.05)
                    for tol in (0.02, 0.06, 0.14, 0.24):
                        mis = _konig_mis_merge(ul, lr, tol=tol)
                        diff = len(mis) - n
                        if diff == 0:
                            _add(mis, L_mid, f'WSP_{na}{sa_f}+{nb}{sb_f}_d{d_off:+.0f}', bonus=0.09)
                            break
                        elif diff == -1 and tol == 0.02:
                            for vi, qi in enumerate(_insert_k_cavities(mis, L_mid, 1, n_variants=1)):
                                _add(qi, L_mid, f'WSPi_{na}{sa_f}+{nb}{sb_f}_d{d_off:+.0f}', bonus=0.04)

                # 2b. L-Shaped Whole-Arm Swap: Left Arm + Upper TR of A, Bottom Arm + Lower TR of B!
                for cut_f in (0.30, 0.38, 0.46):
                    xc = cut_f * L_mid
                    # A owns Left vertical strip (x <= xc + 0.5) & y >= xc - 0.5; B owns everything else!
                    m_a = (xa[:, 0] <= xc + 0.5) & (xa[:, 1] >= xc - 0.5)
                    m_b = ~((xb[:, 0] < xc - 0.5) & (xb[:, 1] > xc + 0.5))
                    pa = _filter_in_box(xa[m_a], L_mid, wtol=0.05)
                    pb = _filter_in_box(xb[m_b], L_mid, wtol=0.05)
                    for tol in (0.02, 0.07, 0.16):
                        mis = _konig_mis_merge(pa, pb, tol=tol)
                        diff = len(mis) - n
                        if diff == 0:
                            _add(mis, L_mid, f'LARM_{na}{sa_f}+{nb}{sb_f}_{int(cut_f*100)}', bonus=0.10)
                            break
                        elif diff == 1:
                            _add(_drop_worst_overlapping(mis, 1), L_mid, f'LARMd_{na}{sa_f}+{nb}{sb_f}', bonus=0.05)
                            break

    raw_cands.sort(key=lambda x: x[0])
    # Stratify: 40% Zero-Seam L-Shell Lift (`LL*`), 35% XDK-Ultra (`XU*`), 25% Wide-TRSP/L-Arm!
    ll = [c for c in raw_cands if c[6].startswith('LL')][:int(max_seeds * 0.42)]
    xu = [c for c in raw_cands if c[6].startswith('XU')][:int(max_seeds * 0.36)]
    sp = [c for c in raw_cands if not c[6].startswith(('LL', 'XU'))][:max_seeds - len(ll) - len(xu)]
    out = ll + xu + sp
    if len(out) < max_seeds:
        used = set(id(c) for c in out)
        for c in raw_cands:
            if id(c) not in used:
                out.append(c)
                if len(out) >= max_seeds:
                    break
    out.sort(key=lambda x: x[0])
    return out[:max_seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--top', type=int, default=120)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--only', type=int, nargs='*', default=None)
    args = ap.parse_args()

    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    cat = BrickCatalog()
    cat.load()
    stones_dir = GEN35 / 'stones'
    stones_dir.mkdir(exist_ok=True)
    stop_path = ROOT / 'STOP_CODEX.txt'

    from family_gpu import FamilyGPUEngine, _center_rect, _inflated_rect_f
    from gpu_engine import normalize_pose, basin_dist_d4, D4BasinSet
    from brick_sniper import extract_extended_bricks
    feng = FamilyGPUEngine()

    if args.only:
        queue = list(args.only)
    else:
        ranked = []
        for n in range(50, 1001):
            m = math.isqrt(n - 1) + 1
            if n == m * m or n not in mgr.ref:
                continue
            gap = (mgr.Ls[n] - mgr.ref[n]) / math.sqrt(n)
            if gap > 1.2e-5:
                ranked.append((gap, n))
        ranked.sort(reverse=True)
        queue = [n for _, n in ranked[args.offset:args.offset + args.top]]

    print(f'Gen 36D/37 XDK-Ultra + L-Arm Splicer (RTX 5090 B={args.B} + {args.workers} CPU) attacking {len(queue)} groups (offset={args.offset})', flush=True)
    print(f'Queue front 20: {queue[:20]}', flush=True)

    wins_log = []
    total_wins = 0
    total_stones = 0
    chained = set()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        idx = 0
        while idx < len(queue):
            if stop_path.exists():
                break
            n = queue[idx]
            idx += 1
            L_inc = mgr.Ls[n]
            L_ref = mgr.ref.get(n, L_inc - 0.005)
            t_n = time.monotonic()

            seeds = generate_xdk_ultra_seeds(n, mgr.gs, mgr.Ls, mgr.ref, max_seeds=48)
            if not seeds:
                continue

            print(f'\n[{idx:3d}/{len(queue)}] n={n:4d} (inc={L_inc:.6f} ref={L_ref:.6f} dL_ref={L_inc-L_ref:+.5f}) '
                  f'seeds={len(seeds)} best=({seeds[0][6]} L={seeds[0][1]:.5f} ov={seeds[0][2]:.3f})', flush=True)

            B = args.B
            n_sd = min(36, len(seeds))
            pos_list = []
            masks = np.zeros((B, n), dtype=np.uint8)
            dom_a = np.zeros(B, dtype=np.float32)
            wx0 = np.zeros(B, dtype=np.float32)
            wx1 = np.zeros(B, dtype=np.float32)
            t0_s1 = np.zeros(B, dtype=np.float32)
            t0_s2 = np.zeros(B, dtype=np.float32)
            s_tags = []
            tgt_lo = min(L_ref - 0.003, L_inc - 0.015)

            for b in range(B):
                si = b % n_sd
                _, s_L, s_ov, s_arr, s_msk, s_da, s_tg = seeds[si]
                q0, W0, H0 = _center_rect(s_arr)
                pos_list.append(q0)
                masks[b] = s_msk
                dom_a[b] = float(s_da)
                br = (0.015 + 0.065 * ((b // n_sd) % 4) / 3.0) if s_ov < 0.10 else (0.035 + 0.135 * ((b // n_sd) % 4) / 3.0)
                wx0[b] = float(max(max(W0, H0), L_inc) + br)
                tf = ((b % 8) / 7.0)
                wx1[b] = float((L_inc - 0.0015) * (1.0 - tf) + tgt_lo * tf)
                t0_s1[b] = float(10.0 ** (-3.6 + 1.6 * ((b % 4) / 3.0)))
                t0_s2[b] = float(10.0 ** (-4.0 + 1.3 * ((b % 4) / 3.0)))
                s_tags.append(s_tg)

            t1_a = np.full(B, 1e-9, dtype=np.float32)
            nw = np.zeros(B, dtype=np.float32)
            nm = np.zeros(B, dtype=np.int32)

            p_m, _ = feng.run_sa_rect(
                pos_list, wx0, wx0, 0.45 * wx0 + 0.55 * wx1, 0.45 * wx0 + 0.55 * wx1,
                t0_s1, t1_a, dom_a, nw, nm, masks, np.ones(B, dtype=np.float32), 680_000,
            )
            sprob = np.array([0.70 if (b % 2 == 0) else 0.35 for b in range(B)], dtype=np.float32)
            p_sa, e_sa = feng.run_sa_rect(
                [p_m[b] for b in range(B)],
                0.45 * wx0 + 0.55 * wx1, 0.45 * wx0 + 0.55 * wx1,
                wx1, wx1, t0_s2, t1_a, dom_a, nw, nm, masks, sprob, 980_000,
            )
            picked = []
            per_sd = max(1, 36 // max(1, n_sd))
            for si in range(n_sd):
                idxs = np.arange(si, B, n_sd)
                for bi in idxs[np.argsort(e_sa[idxs])[:per_sd]]:
                    picked.append(int(bi))
            picked = list(dict.fromkeys(picked))[:36]
            K = len(picked)
            p_cr = p_sa[picked]
            le = np.array([min(L_inc - 0.002, float(wx1[k])) for k in picked], dtype=np.float32)
            for rd in range(10):
                sh = feng.rng.uniform(-0.026, 0.026, K).astype(np.float32) if (rd % 2 == 1) else np.zeros(K, np.float32)
                cr = feng.rng.uniform(0.004, 0.024, K).astype(np.float32)
                p_cr, _ = feng.run_f32_rect_crush(p_cr, le - cr + sh, le - cr - sh, le, le, 280, 160, 850)
            l_heal = np.full(K, float(L_inc), dtype=np.float32)
            p_cr, _ = feng.run_f32_rect_crush(p_cr, l_heal, l_heal, l_heal, l_heal, 0, 0, 1200)

            L_in = np.array([min(L_inc + 0.14, max(L_inc, _inflated_rect_f(p_cr[k], 0, 0)[0])) for k in range(K)])
            p64, _, _ = feng.run_f64_rect_varF(p_cr, np.zeros(K), np.zeros(K), L_in, steps=3800, gamma_start=0.0012, gamma_end=1e-7)
            sc_g = [(_inflated_rect_f(p64[k], 0, 0)[0], k) for k in range(K)]
            sc_g.sort(key=lambda x: x[0])

            top14 = [x[1] for x in sc_g[:14]]
            L_in2 = np.array([min(L_inc + 0.10, max(L_inc - 0.02, _inflated_rect_f(p64[k], 0, 0)[0])) for k in top14])
            p64_2, _, _ = feng.run_f64_rect_varF(p64[top14], np.zeros(len(top14)), np.zeros(len(top14)), L_in2, steps=8500, gamma_start=0.00018, gamma_end=1.5e-7)

            cpu_jobs = []
            g_best = 1e9
            j_set = D4BasinSet(thresh=0.015)
            for i2, orig_k in enumerate(top14):
                li2, gp2, _ = _inflated_rect_f(p64_2[i2], 0, 0)
                if li2 < g_best:
                    g_best = li2
                qn = normalize_pose(p64_2[i2])
                if j_set.is_novel(qn) and li2 < L_inc + 0.0038:
                    j_set.add(qn)
                    cpu_jobs.append((n, p64_2[i2], L_inc, L_ref, f'XU_{s_tags[picked[orig_k]]}', 26.0))
            print(f'  GPU(B={B}, {time.monotonic()-t_n:.1f}s) best_inf={g_best:.6f} (dL={L_inc-g_best:+.6f}) -> {len(cpu_jobs)} CPU jobs', flush=True)

            if not cpu_jobs:
                continue
            t_c = time.monotonic()
            results = list(pool.map(_sqp_and_exact_polish_worker, cpu_jobs[:args.workers]))
            win_cands = []
            best_cL = 1e9
            best_cTag = ''
            p0_norm = normalize_pose(mgr.gs[n])
            for rn, rL, rq, rtg in results:
                if rq is None:
                    continue
                if rL < best_cL:
                    best_cL, best_cTag = rL, rtg
                if rL < L_inc - 1e-11:
                    win_cands.append((rn, rq, rtg))
                elif rL < L_inc + 0.0010:
                    d4_v = basin_dist_d4(normalize_pose(rq), p0_norm)
                    if d4_v > 0.04:
                        st_f = stones_dir / f'stone-n{n}-{int(round(1e6*(rL-L_inc))):+d}u-d4_{d4_v:.3f}.npz'
                        if not st_f.exists():
                            np.savez_compressed(st_f, Q=rq, L=rL, deficit=rL - L_inc, d4=d4_v, tag=rtg)
                            total_stones += 1
            print(f'  CPU({len(cpu_jobs[:args.workers])} jobs, {time.monotonic()-t_c:.1f}s) '
                  f'best_L={best_cL:.6f} (dL={L_inc-best_cL:+.6f} [{best_cTag}]) wins={len(win_cands)}', flush=True)

            if win_cands:
                win_cands.sort(key=lambda x: float(rect_bbox(x[1])[1]))
                rep = mgr.try_certify_and_publish(win_cands, gen_tag='gen36xu', cascade_lshell=True, polish_cascade=True)
                if rep:
                    wins_log.append(rep)
                    total_wins += len(rep['wins'])
                    added_b = 0
                    for wn in rep['wins']:
                        for b in extract_subbricks_from_packing(mgr.gs[wn], f'g36xu_{wn}') + extract_extended_bricks(mgr.gs[wn], f'eg36xu_{wn}'):
                            if cat.add(b, check_ov=False):
                                added_b += 1
                    if added_b:
                        cat.save()
                    # Chain neighbors n-1, n+1 if substantial win!
                    if float(rep['total_gain']) > 1e-6:
                        for nb in (n - 1, n + 1):
                            if 50 <= nb <= 1000 and nb not in chained and nb in mgr.ref and (mgr.Ls[nb] - mgr.ref[nb]) > 0.0005:
                                chained.add(nb)
                                queue.insert(idx, nb)
                                print(f'  >>> CHAINED neighbor n={nb} after win on {n}!', flush=True)

    out_sum = HERE / f'gen36_xdk_ultra_summary_{args.offset}_{args.top}.json'
    out_sum.write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t_start, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        total_wins=total_wins,
        total_stones=total_stones,
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nXDK-Ultra DONE in {time.monotonic()-t_start:.1f}s | best={mgr.path.name} ({mgr.worse_score}) | wins={total_wins} stones={total_stones}', flush=True)


if __name__ == '__main__':
    main()
