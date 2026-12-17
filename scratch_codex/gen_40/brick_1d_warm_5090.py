"""Gen 40F RTX 5090 Engine: Warm-Start 1D-Tight (`lock_x=1`) Asymmetric Brick Factory + Instant K=0 Zero-Overlap Assembler!

Why 1D-tight bricks (`W <= a`, `H = b + fy`) are the holy grail for 2-brick K=0 packings:
  - Two 2D-loose bricks `(a+f) x (b+f)` collide in the center `[b, b+f]^2` corner (ov = 0.35..0.85).
  - A 1D-tight brick `a x (b + fy)` placed at BR (`[b, b+a] x [0, b+fy]` -> no: `[L-a, L] x [0, b+fy]`
    with `TR = a x a`? Wait: check exact geometry!):
      * BL = `b x b` orth: `[0, b] x [0, b]`
      * TR = `a x a` orth: `[b+fy, L] x [b+fy, L]` (where `L = a + b + fy = m + fy`)
      * BR = `a x (b+fy)` 1D-tight brick (`W <= a`, `H <= b+fy`): sits at `[b+fy, L] x [0, b+fy]` -> wait:
        its width is `a`, height is `b+fy`, so it NEVER enters `x < b+fy`!
        Its top `y <= b+fy` NEVER enters TR (`y >= b+fy`)!
      * TL = `(b+fy) x a` 1D-tight brick (`W <= b+fy`, `H <= a`): sits at `[0, b+fy] x [b+fy, L]` ->
        Wait: `y >= b+fy`, height is `a`, so `y in [b+fy, L]` NEVER enters BL (`y <= b`) or BR (`x >= b+fy`)!
      * CHECK TOTAL BOX: `L = a + b + fy = m + fy`!
        - BL `[0, b] x [0, b]` (b^2 squares)
        - TR `[b+fy, L] x [b+fy, L]` (a^2 squares)
        - BR `[b+fy, L] x [0, b+fy]` (a*b + g1 squares, width=a, height=b+fy)
        - TL `[0, b+fy] x [b+fy, L]` (a*b + g2 squares, width=b+fy, height=a)
      * CHECK PAIRWISE INTERSECTIONS OF ALL 4 RECTANGLES:
        - BL vs BR: `x <= b < b+fy` -> DISJOINT!
        - BL vs TL: `y <= b < b+fy` -> DISJOINT!
        - BL vs TR: `x <= b < b+fy` -> DISJOINT!
        - BR vs TL: `x >= b+fy` vs `x <= b+fy` AND `y <= b+fy` vs `y >= b+fy` -> **DISJOINT!! ZERO OVERLAP!!**
        - BR vs TR: `y <= b+fy` vs `y >= b+fy` -> DISJOINT!
        - TL vs TR: `x <= b+fy` vs `x >= b+fy` -> DISJOINT!
      * TOTAL SQUARES: `a^2 + b^2 + (ab + g1) + (ab + g2) = (a+b)^2 + g1 + g2 = m^2 + S = n`!!
      * **EXACT ZERO-OVERLAP (`ov = 0.000000`) `K=0` PACKING AT `L = m + max(fy1, fy2)`!!**

Synthesizes warm-started 1D-tight bricks (`W <= a`, minimizing `fy = H - b`) from our best existing
`.brick_catalog/` 2D-loose bricks + Karimi sec(alpha) wall-flush seeds on RTX 5090 B=512 (`lock_x=1`),
polishes with Exact-Hessian IPM (`lock_x=True, max_iters=36`), saves to `.brick_catalog/`, and
IMMEDIATELY assembles, polishes, and dual-certifies any unlocked zero-overlap `K=0` winners!

Strict Windows CUDA hygiene: ALL GPU modules are lazy-imported ONLY inside `main()`!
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
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
OUT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT_DIR), str(GEN35), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    _w = linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
    assert _w.success

from family_bricks import BrickCatalog, make_brick, rect_bbox, sat_max_overlap
from cert_publish import CertifiedBookManager


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [str(OUT_DIR), str(GEN35), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]
    import warnings as _wm
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _wm.catch_warnings():
        _wm.filterwarnings('ignore', 'Unrecognized options', _OW)
        _r = _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1})
        assert _r.success


def _polish_1d_worker(task: Tuple[int, int, int, np.ndarray, str]) -> Tuple[int, int, int, float, float, Optional[np.ndarray], str]:
    w, h, g, arr, tg = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (w, h, g, 9.0, 9.0, None, tg)
    try:
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from family_bricks import rect_bbox as _rb, sat_max_overlap as _smo

        _, q_ipm = ipm_exact_hessian_polish(arr, w_base=float(w), h_base=float(h), lock_x=True, max_iters=36, do_buckling=True)
        if q_ipm is None:
            return (w, h, g, 9.0, 9.0, None, tg)
        q_c, Wc, Hc = _rb(q_ipm)
        ov = float(_smo(q_c))
        if ov > 0.0:
            q_c[:, :2] *= (1.0 + 1e-11) / (1.0 - ov)
            q_c, Wc, Hc = _rb(q_c)
        return (w, h, g, float(Wc - w), float(Hc - h), q_c, tg)
    except Exception:
        return (w, h, g, 9.0, 9.0, None, tg)


def _polish_square_win_worker(task: Tuple[int, np.ndarray, float, str]) -> Tuple[int, float, Optional[np.ndarray], str]:
    n, q_in, L_inc, tg = task
    try:
        from sqp_ipm_polish import ipm_exact_hessian_polish
        from corner_soc_sparse import run_sparse_soc, _precision_clearance
        from family_bricks import sat_max_overlap as _smo

        q_c, L_c = _precision_clearance(q_in)
        best_q, best_L = (q_c, float(L_c)) if float(_smo(q_c)) < 0.0 else (None, 1e9)
        if best_q is not None:
            _, qp = ipm_exact_hessian_polish(best_q, w_base=0.0, h_base=0.0, max_iters=32, do_buckling=True)
            if qp is not None:
                qp_c, Lp_c = _precision_clearance(qp)
                if float(_smo(qp_c)) < 0.0 and Lp_c < best_L:
                    best_q, best_L = qp_c, float(Lp_c)
            qs = run_sparse_soc(best_q, steps=44, budget=18.0, initial_radius=0.00045, max_rad=0.0014, finish=True)
            if qs is not None:
                qs_c, Ls_c = _precision_clearance(qs)
                if float(_smo(qs_c)) < 0.0 and Ls_c < best_L:
                    best_q, best_L = qs_c, float(Ls_c)
        return (n, best_L, best_q, tg)
    except Exception:
        return (n, 1e9, None, tg)


def _make_orth(nx: int, ny: int, x0: float, y0: float) -> np.ndarray:
    xs = np.arange(nx, dtype=np.float64) + 0.5 + x0
    ys = np.arange(ny, dtype=np.float64) + 0.5 + y0
    xx, yy = np.meshgrid(xs, ys)
    return np.column_stack([xx.ravel(), yy.ravel(), np.zeros(nx * ny, dtype=np.float64)])


def assemble_zero_ov_k0(a: int, b: int, q1: np.ndarray, q2: np.ndarray) -> Tuple[np.ndarray, float]:
    """Assemble exact zero-overlap K=0 2-brick square from two 1D-tight bricks:
      q1: W1 <= a, H1 = b + fy1
      q2: W2 <= a, H2 = b + fy2 (transposed to (b+fy2) x a at TL!)
    """
    b1, W1, H1 = rect_bbox(q1)
    b2_raw, W2, H2 = rect_bbox(q2)
    # Transpose b2_raw -> width H2 = b+fy2, height W2 <= a
    b2 = np.column_stack([b2_raw[:, 1], b2_raw[:, 0], math.pi / 2.0 - b2_raw[:, 2]])
    b2, W2t, H2t = rect_bbox(b2)
    fy = max(H1 - b, W2t - b, 0.0)
    ex_x = max(W1 - a, H2t - a, 0.0)
    L = a + b + fy + ex_x
    # BL: [0, b]^2, TR: [L - a, L]^2
    # BR: [L - W1, L] x [0, H1], TL: [0, W2t] x [L - H2t, L]
    bl = _make_orth(b, b, 0.0, 0.0)
    tr = _make_orth(a, a, L - a, L - a)
    br = b1.copy(); br[:, 0] += L - W1
    tl = b2.copy(); tl[:, 1] += L - H2t
    full = np.vstack([bl, tr, br, tl])
    full, Wf, Hf = rect_bbox(full)
    return full, max(Wf, Hf)


def synthesize_1d_warm_gpu(
    eng, w: int, h: int, g: int, target_fy: float, warm_bricks: List[np.ndarray], B: int = 512,
) -> List[Tuple[float, float, np.ndarray, str]]:
    """Warm-started RTX 5090 B=512 1D-tight (`W <= w`, minimize `fy = H - h`) brick synthesizer."""
    from family_gpu import _center_rect, _inflated_rect_f
    from strip_1d_factory import seed_karimi_sec_strip

    N = w * h + g
    rng = eng.rng
    alphas = [math.radians(d) for d in (12.0, 14.5, 17.0, 19.5, 22.0, 24.5, 27.0, 30.0)]

    pos_list = []
    wx0 = np.zeros(B, dtype=np.float32)
    hy0 = np.zeros(B, dtype=np.float32)
    wx1 = np.full(B, float(w) - 0.00015, dtype=np.float32)
    hy1 = np.zeros(B, dtype=np.float32)
    t0_a = np.zeros(B, dtype=np.float32)
    t1_a = np.full(B, 1e-9, dtype=np.float32)
    dom_a = np.zeros(B, dtype=np.float32)
    nem_w = np.zeros(B, dtype=np.float32)
    nem_m = np.zeros(B, dtype=np.int32)
    tags = []

    n_warm = len(warm_bricks)
    warm_cut = (B * 3) // 5 if n_warm > 0 else 0

    for b in range(B):
        al = alphas[b % len(alphas)]
        if b < warm_cut:
            src = warm_bricks[b % n_warm].copy()
            # Ensure centered and scaled smoothly toward W ~ w + 0.15, H ~ h + target_fy + 0.15
            src, W0, H0 = rect_bbox(src)
            src[:, 0] -= 0.5 * W0
            src[:, 1] -= 0.5 * H0
            # Squeeze X toward w (with slight breathing room) and expand Y slightly to absorb area!
            sx = (w + 0.08 + 0.18 * rng.random()) / max(1.0, W0)
            sy = (h + target_fy + 0.18 + 0.18 * rng.random()) / max(1.0, H0)
            src[:, 0] *= sx
            src[:, 1] *= sy
            if b % 4 == 1:
                src[:, 0] = -src[:, 0]; src[:, 2] = -src[:, 2]
            elif b % 4 == 2:
                src[:, 1] = -src[:, 1]; src[:, 2] = -src[:, 2]
            src[:, :2] += rng.normal(0.0, 0.02, (N, 2))
            src[:, 2] += rng.normal(0.0, 0.03, N)
            pos_list.append(src)
            # Dominant angle from warm brick
            ang = np.minimum(np.mod(src[:, 2], math.pi / 2), math.pi / 2 - np.mod(src[:, 2], math.pi / 2))
            t_a = ang[ang > 0.06]
            dom_a[b] = float(np.median(t_a)) if len(t_a) >= 4 else float(al)
            nem_m[b] = 0 if (b % 3 == 0) else 1
            nem_w[b] = 0.0015 if nem_m[b] > 0 else 0.0
            wx0[b] = float(w) + 0.10 + 0.22 * rng.random()
            tags.append(f'warm1d_{b%n_warm}')
        else:
            q = seed_karimi_sec_strip(w, h, g, al, rng)
            pos_list.append(q)
            dom_a[b] = float(al)
            nem_m[b] = 1
            nem_w[b] = 0.0022 if (b % 3 != 2) else 0.0
            wx0[b] = float(w) + 0.18 + 0.25 * rng.random()
            tags.append(f'ksec_{int(round(math.degrees(al)))}d')

        fy_e = target_fy - 0.004 - 0.022 * ((b % 4) / 3.0)
        hy0[b] = float(h) + min(1.08, fy_e + 0.18 + 0.18 * rng.random())
        hy1[b] = float(h) + fy_e
        t0_a[b] = 10.0 ** float(rng.uniform(-3.3, -1.6))

    n_steps = max(800_000, min(1_800_000, 5200 * N))
    p_sa, e_sa = eng.run_sa_rect(
        pos_list, wx0, hy0, wx1, hy1, t0_a, t1_a, dom_a, nem_w, nem_m,
        None, np.zeros(B, dtype=np.float32), n_steps,
    )

    # Top 48 stratified (32 warm + 16 ksec)
    if warm_cut > 0:
        o1 = np.argsort(e_sa[:warm_cut])[:32]
        o2 = warm_cut + np.argsort(e_sa[warm_cut:])[:16]
        picked = np.concatenate([o1, o2])
    else:
        picked = np.argsort(e_sa)[:48]
    K = len(picked)
    p_cr = p_sa[picked]

    lx1 = np.full(K, float(w) - 0.0001, dtype=np.float32)
    ly1 = np.full(K, float(h) + target_fy - 0.002, dtype=np.float32)
    for rd in range(10):
        cr_y = rng.uniform(0.004, 0.024, K).astype(np.float32)
        p_cr, _ = eng.run_f32_rect_crush(p_cr, lx1, ly1 - cr_y, lx1, ly1, 300, 180, 900)
    p_cr, _ = eng.run_f32_rect_crush(p_cr, lx1, ly1 + 0.012, lx1, ly1 + 0.012, 0, 0, 1200)

    wb = np.full(K, float(w), dtype=np.float64)
    hb = np.full(K, float(h), dtype=np.float64)
    f_init = np.array([min(1.12, max(target_fy, _inflated_rect_f(p_cr[k], w, h)[0])) for k in range(K)], dtype=np.float64)
    p64, _, _ = eng.run_f64_rect_varF(p_cr, wb, hb, f_init, steps=3600, gamma_start=4e-4, gamma_end=5e-7, lock_x=1)

    sc = []
    for k in range(K):
        q, Wk, Hk = rect_bbox(p64[k])
        ov = float(sat_max_overlap(q))
        if ov > 0.0:
            q[:, :2] *= (1.0 + 1e-11) / (1.0 - ov)
            q, Wk, Hk = rect_bbox(q)
        fx, fy = Wk - w, Hk - h
        sc.append((fy + max(0.0, fx) * 12.0, fx, fy, q, tags[picked[k]]))
    sc.sort(key=lambda x: x[0])

    top10 = np.stack([x[3] for x in sc[:10]], axis=0)
    f_t10 = np.array([max(0.45, x[2] + 0.002) for x in sc[:10]], dtype=np.float64)
    p_dp, _, _ = eng.run_f64_rect_varF(top10, np.full(10, float(w)), np.full(10, float(h)), f_t10, steps=6500, gamma_start=1e-4, gamma_end=2e-7, lock_x=1)
    out = []
    for k in range(10):
        q, Wk, Hk = rect_bbox(p_dp[k])
        ov = float(sat_max_overlap(q))
        if ov > 0.0:
            q[:, :2] *= (1.0 + 1e-11) / (1.0 - ov)
            q, Wk, Hk = rect_bbox(q)
        out.append((float(Wk - w), float(Hk - h), q, sc[k][4]))
    out.sort(key=lambda x: x[1] + max(0.0, x[0]) * 12.0)
    return out


def main():
    from family_gpu import FamilyGPUEngine
    from thermal_guard import gpu_guard

    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--top', type=int, default=20)
    args = ap.parse_args()

    mgr = CertifiedBookManager()
    cat = BrickCatalog()
    cat.load()
    ref = {int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()}

    # High-value symmetric 2-brick K=0 targets where a 1D-tight brick (a x (b+fy)) unlocks instant ZERO-OVERLAP win!
    # Tuple: (target_n, a_locked, b_free, g, desc)
    # Note: try BOTH (a locked, b free) AND (b locked, a free) when a != b (usually longer side locked or shorter side locked!)
    raw_specs = [
        # (n, w_short, h_long, g)
        (853, 10, 19, 6),  # #6 (+7.5mm)
        (582, 9, 15, 3),   # #12 (+5.4mm) — 2D f=0.6087 vs inc=0.6276 (+18.9mm margin!!)
        (449, 7, 14, 4),   # #9 (+5.2mm) — 2D f=0.6989 vs inc=0.7067 (+7.9mm margin!)
        (637, 7, 18, 6),   # #16 (+5.2mm)
        (635, 9, 16, 5),   # #31 (+4.3mm)
        (553, 7, 16, 12),  # #25 (+4.4mm)
        (698, 7, 19, 11),  # #33 (+4.4mm)
        (751, 8, 19, 11),  # #24 (+5.2mm)
        (643, 8, 17, 9),   # #13 (+5.7mm)
        (863, 8, 21, 11),  # #32 (+4.9mm) — 2D f=0.8221 vs inc=0.8352 (+13.1mm margin!)
        (977, 11, 20, 8),  # #47 (+4.4mm)
        (416, 6, 14, 8),   # #39 (+3.2mm)
        (459, 6, 15, 9),   # (+3.1mm)
        (975, 11, 20, 7),  # (+3.8mm)
        (690, 8, 18, 7),   # (+5.2mm)
        (851, 9, 20, 5),   # (+1.9mm)
        (918, 9, 21, 9),   # (+6.7mm margin!)
        (910, 10, 20, 5),  # (+11.3mm margin!)
        (849, 10, 19, 4),  # (+23.3mm margin!)
        (338, 5, 13, 7),   # #23 (+3.5mm)
    ]

    # Look up existing warm bricks in .brick_catalog/
    eng = FamilyGPUEngine()
    print(f'=== GEN 40F WARM-START 1D-TIGHT (lock_x=1) BRICK FACTORY | specs={len(raw_specs[:args.top])} B={args.B} ===', flush=True)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for idx, (nt, ws, hl, g) in enumerate(raw_specs[:args.top], 1):
            if (ROOT / 'STOP_CODEX.txt').exists():
                break
            mgr.reload()
            m = int(math.isqrt(nt))
            L_inc = float(mgr.Ls[nt])
            f_inc = L_inc - m
            f_ref = float(ref[nt]) - m
            if L_inc - ref[nt] < 1e-4:
                continue

            # Gather warm bricks from catalog for (ws, hl, g)
            blist = cat.by_shape.get((ws, hl, g), [])
            # Try locking the LONGER side hl first (hl x (ws + fy) — remember n=973 locks 21.000 x 10.667!!),
            # AND also try locking ws (ws x (hl + fy))!
            for orient_name, w_lock, h_free, do_t in (('LOCK_LONG', hl, ws, True), ('LOCK_SHORT', ws, hl, False)):
                gpu_guard.check()
                warm = []
                for rec in blist[:3]:
                    arr = rec['arr'].copy()
                    if do_t:
                        arr = np.column_stack([arr[:, 1], arr[:, 0], math.pi / 2.0 - arr[:, 2]])
                    warm.append(arr)
                t0 = time.time()
                g_out = synthesize_1d_warm_gpu(eng, w_lock, h_free, g, target_fy=max(0.50, f_inc - 0.002), warm_bricks=warm, B=args.B)
                dt_g = time.time() - t0
                jobs = [(w_lock, h_free, g, qg, tg) for (fxg, fyg, qg, tg) in g_out[:8]]
                best_1d = None
                for _, _, _, fx, fy, qp, tg in ex.map(_polish_1d_worker, jobs):
                    if qp is not None and fx <= 1e-4:
                        if best_1d is None or fy < best_1d[0]:
                            best_1d = (fy, fx, qp, tg)
                if best_1d is not None:
                    fy, fx, qp, tg = best_1d
                    print(f'[{idx:2d}/{len(raw_specs[:args.top])}] n={nt:4d} {orient_name} ({w_lock}x{h_free}g{g}) [{dt_g:.1f}s] -> 1D-TIGHT fx={fx:+.5f} fy={fy:.5f} (vs f_inc={f_inc:.5f}, df={(f_inc-fy)*1000:+.2f}mm) [{tg}]', flush=True)
                    nb = make_brick(w_lock, h_free, g, qp, tag=f'g40f_1d_{tg[:10]}', check_ov=True)
                    if nb is not None:
                        cat.add(nb, check_ov=False)
                        cat.save()
                    if fy < f_inc - 1e-4:
                        # INSTANT ZERO-OVERLAP K=0 ASSEMBLY & CERTIFICATION!!
                        full, L_asm = assemble_zero_ov_k0(w_lock, h_free, qp, qp)
                        ov_asm = float(sat_max_overlap(full))
                        print(f'  >>> ASSEMBLED K=0 ZERO-OV n={nt}: L={L_asm:.6f} (dL={(L_inc-L_asm)*1000:+.3f}mm) ov={ov_asm:.2e}!', flush=True)
                        if len(full) == nt and ov_asm < 1e-6:
                            _, bL, bq, btg = _polish_square_win_worker((nt, full, L_inc, f'G40F_K0_{w_lock}x{h_free}g{g}'))
                            if bq is not None and bL < L_inc - 1e-6:
                                mgr.reload()
                                mgr.try_certify_and_publish([(nt, bq, btg)], gen_tag='gen40f-1d-k0', cascade_lshell=True, polish_cascade=True)
                                break
                else:
                    print(f'[{idx:2d}/{len(raw_specs[:args.top])}] n={nt:4d} {orient_name} ({w_lock}x{h_free}g{g}) [{dt_g:.1f}s] -> no strict fx<=1e-4 (best gpu fx={g_out[0][0]:+.4f} fy={g_out[0][1]:.4f})', flush=True)

    print(f'=== GEN 40F 1D-TIGHT DONE | book={mgr.path.name} ({mgr.worse_score}) ===', flush=True)


if __name__ == '__main__':
    main()
