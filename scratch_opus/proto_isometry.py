"""Prototype P1: Isometric Block Teleport (IBT) -- zero-cost topology changes + GPU ALM compression.

A rectangle R is a "free cut" if every square's AABB is either inside R or disjoint from R's interior.
Reflecting / rotating R's contents onto itself keeps the packing exactly feasible at the same L but
changes every contact across R's boundary. We then let the FP32->FP64 ALM-LBFGS compress each variant
and measure whether any reaches a lower side than the (identically processed) incumbent.

Read-only w.r.t. the book; GPU only (thermal guard inside the ALM engine).
"""
from __future__ import annotations
import math, sys, time, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'scratch_codex' / 'gen_35', ROOT / 'scratch_codex' / 'gen_47', ROOT / '.public-merge-inputs'):
    sys.path.insert(0, str(p))
import cert_publish as cp  # noqa: E402
import numpy as np  # noqa: E402
from family_bricks import sat_max_overlap, half_extent  # noqa: E402


def exact_L(q):
    h = half_extent(q[:, 2])
    return max(float((q[:, 0] + h).max() - (q[:, 0] - h).min()), float((q[:, 1] + h).max() - (q[:, 1] - h).min()))


def aabbs(q):
    h = half_extent(q[:, 2])
    return q[:, 0] - h, q[:, 0] + h, q[:, 1] - h, q[:, 1] + h


def free_rects(q, rng, max_rects=4000, min_side=2.0, eps=1e-9):
    """Enumerate free-cut rectangles from AABB edge coordinates (sampled)."""
    x0, x1, y0, y1 = aabbs(q)
    xs = np.unique(np.round(np.concatenate([x0, x1]), 9))
    ys = np.unique(np.round(np.concatenate([y0, y1]), 9))
    out = []
    tries = 0
    while len(out) < max_rects and tries < max_rects * 40:
        tries += 1
        a, b = np.sort(rng.choice(xs, 2, replace=False))
        c, d = np.sort(rng.choice(ys, 2, replace=False))
        if b - a < min_side or d - c < min_side:
            continue
        inside = (x0 >= a - eps) & (x1 <= b + eps) & (y0 >= c - eps) & (y1 <= d + eps)
        disjoint = (x1 <= a + eps) | (x0 >= b - eps) | (y1 <= c + eps) | (y0 >= d - eps)
        if np.all(inside | disjoint) and inside.sum() >= 4:
            out.append((a, b, c, d, np.nonzero(inside)[0]))
    return out


def apply_iso(q, rect, kind):
    a, b, c, d, idx = rect
    r = q.copy()
    if kind == 'fx':
        r[idx, 0] = a + b - r[idx, 0]
        r[idx, 2] = -r[idx, 2]
    elif kind == 'fy':
        r[idx, 1] = c + d - r[idx, 1]
        r[idx, 2] = -r[idx, 2]
    elif kind == 'r180':
        r[idx, 0] = a + b - r[idx, 0]
        r[idx, 1] = c + d - r[idx, 1]
    return r


def main():
    targets = [int(a) for a in sys.argv[1:]] or [853, 303, 602]
    cp.CertifiedBookManager._append_cache = lambda self, d: None
    bm = cp.CertifiedBookManager()
    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine, default_top_f64
    alm = GPUAlmLbfgsEngine()
    topk = default_top_f64(170)
    rng = np.random.default_rng(7)
    report = {}
    for n in targets:
        q0 = np.asarray(bm.gs[n], float)
        L_inc = bm.Ls[n]
        t0 = time.time()
        rects = free_rects(q0, rng)
        # distinct rects by member set
        seen, uniq = set(), []
        for r in rects:
            key = tuple(r[4])
            if key not in seen:
                seen.add(key)
                uniq.append(r)
        kinds = ['fx', 'fy', 'r180']
        variants = []
        for r in uniq:
            for kd in kinds:
                v = apply_iso(q0, r, kd)
                if np.abs(v - q0).max() > 1e-7:
                    variants.append((len(r[4]), kd, v))
        rng.shuffle(variants)
        # compose pairs for more distance
        comp = []
        for i in range(min(len(variants), 400)):
            r1 = uniq[rng.integers(len(uniq))]
            r2 = uniq[rng.integers(len(uniq))]
            v = apply_iso(apply_iso(q0, r1, kinds[rng.integers(3)]), r2, kinds[rng.integers(3)])
            if np.abs(v - q0).max() > 1e-7 and float(sat_max_overlap(v)) < 1e-9:
                comp.append((len(r1[4]) + len(r2[4]), 'pair', v))
        pool = variants[:339] + comp[:339]
        ov_max = max(float(sat_max_overlap(v)) for _, _, v in pool[:20]) if pool else 0
        print(f'n={n} L_inc={L_inc:.9f} free_rects={len(uniq)} single_variants={len(variants)} pairs={len(comp)} '
              f'(sample ov_max={ov_max:.2e}) build {time.time()-t0:.1f}s', flush=True)
        res_L = []
        L0_alm = None
        for s in range(0, len(pool), 169):
            chunk = pool[s:s + 169]
            batch = [q0.copy()] + [v for _, _, v in chunk]
            t1 = time.time()
            P, Lo, Vo = alm.polish_two_stage(batch, top_f64=topk, pin=(0,))
            dt = time.time() - t1
            if L0_alm is None:
                L0_alm = float(Lo[0]); v0 = float(Vo[0])
            for i, (sz, kd, _) in enumerate(chunk):
                res_L.append((float(Lo[1 + i]), float(Vo[1 + i]), sz, kd, P[1 + i]))
            print(f'   batch {s//169}: {len(chunk)} variants ALM {dt:.2f}s  inc_alm_L={Lo[0]:.9f} v0={Vo[0]:.1e}', flush=True)
        if not res_L:
            continue
        arrL = np.array([r[0] for r in res_L]); arrV = np.array([r[1] for r in res_L])
        feas = arrV < 1e-6
        d = (arrL - L0_alm) * 1000
        print(f'   variants feasible(v<1e-6)={feas.sum()}/{len(res_L)}  dL_vs_inc_alm (mm): '
              f'min={d[feas].min() if feas.any() else float("nan"):+.4f} p10={np.percentile(d[feas],10) if feas.any() else float("nan"):+.4f} '
              f'median={np.median(d[feas]) if feas.any() else float("nan"):+.4f}  better={(d[feas] < -1e-3).sum() if feas.any() else 0}')
        best = sorted([r for r in res_L if r[1] < 1e-6], key=lambda r: r[0])[:5]
        for bL, bV, sz, kd, P in best:
            q = P
            print(f'     cand L_alm={bL:.9f} v={bV:.1e} block={sz} {kd} exact_L={exact_L(q):.9f} ov={float(sat_max_overlap(q)):.2e}')
        report[n] = dict(L_inc=L_inc, inc_alm=L0_alm, n_var=len(res_L), n_feas=int(feas.sum()),
                         best_mm=float(d[feas].min()) if feas.any() else None)
    out = ROOT / 'scratch_opus' / 'proto_isometry_report.json'
    out.write_text(json.dumps(report, indent=1))
    alm.close()


if __name__ == '__main__':
    main()
