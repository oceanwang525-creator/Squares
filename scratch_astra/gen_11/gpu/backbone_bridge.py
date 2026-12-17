"""v17 production cut-seam GPU operator. No runtime CUDA import on CPU prefetch."""
import ctypes as c
from pathlib import Path
import time

import numpy as np
from merge_contact_opt import contacts, extent

MAX_PARENTS = 6
SA_STEPS = 128000
ROUNDS = 24
FP64_STEPS = (2500, 8000)
KERNEL = Path(__file__).with_name('family_gpu_trust.cu')


def _fire(engine, q, side, widths=None, pulse=(160, 100, 920), stage=None):
    """Single verified FIRE dispatch. The resident CUDA runtime guards every allocation and launch."""
    from gpu_runtime import upload, download, launch, check, drv
    engine.guard.check()
    batches, n, xyz = q.shape
    if not 1 <= batches <= 4 * MAX_PARENTS + 1 or not 2 <= n <= 1000 or xyz != 3:
        raise ValueError('bridge launch dimensions')
    dtype = np.float64 if stage is not None else np.float32
    pos = np.zeros((batches, n, 4), dtype)
    pos[:, :, :3] = q
    L = np.ascontiguousarray(side, dtype=dtype).copy()
    energy = np.zeros((batches, n), dtype)
    if stage is None:
        w, h = [np.ascontiguousarray(a, dtype=dtype) for a in widths]
        args = [pos, w, h, L, energy]
        kernel = engine.k_f32_crush
        tail = (c.c_int(n), *map(c.c_int, pulse), c.c_float(.00012), c.c_float(1.e-7))
    else:
        args = [pos, L, energy]
        kernel = engine.k_f64_varL
        a, b = ((.0012, 1.e-7), (.00010, 2.e-7))[stage]
        tail = (c.c_int(n), c.c_int(FP64_STEPS[stage]), c.c_double(a), c.c_double(b))
    if any(a.shape != (batches,) or not np.isfinite(a).all() for a in args[1:-1]):
        raise ValueError('invalid bridge boundary arrays')
    buffers = []
    try:
        for a in args:
            buffers.append(upload(a))
        launch(kernel, batches, ((n + 31) // 32) * 32, *buffers, *tail)
        for k in (0, -1, -2):
            download(buffers[k], args[k])
    finally:
        for dev in buffers:
            check(drv.cuMemFree_v2(dev))
    if not (np.isfinite(pos).all() and np.isfinite(L).all() and np.isfinite(energy).all()):
        raise ArithmeticError('nonfinite GPU bridge state')
    return pos[:, :, :3].astype(float), L.astype(float), energy.sum(1).astype(float)


def _pack(n, side, prepared, normalize):
    """Reject unsafe seeds; permit mild overlaps from exact-count cut surgery."""
    from scipy.spatial import cKDTree
    starts, masks, tags = [], [], []
    if prepared is None:
        return starts, masks, tags
    for item in prepared:
        if len(starts) >= MAX_PARENTS:
            break
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError('pre_bridge expected (pose, mask, metadata)')
        q, m, meta = item
        q, m = np.asarray(q, float), np.asarray(m)
        if (q.shape != (n, 3) or m.shape != (n,) or not np.isfinite(q).all()
                or not np.isin(m, [0, 1]).all() or not isinstance(meta, dict)):
            raise ValueError('invalid bridge seed or mask')
        q = normalize(q)
        # Reject degenerate clusters before the CUDA cell list. Do not launch an all-zero mask.
        if not 0 < m.sum() < n or extent(q) > side + .035 or cKDTree(q[:, :2]).query_pairs(.70):
            print('[bridge17] skipped unsafe seam, box or density', n, flush=True)
            continue
        starts.append(q)
        masks.append(m.astype(bool, copy=True))
        tags.append(str(meta.get('tag', meta.get('source', 'cut')))[:96])
    return starts, masks, tags


def _metrics(q):
    gap = float(contacts(q)[4].min(initial=0.))
    return float(extent(q)) / max(.5, 1. + gap), gap


def _solve(engine, family, starts, masks, p0, side, stop, seed, trust, fire=_fire):
    """Equal-dispatch matched kernel path; cold incumbent is measured but never a candidate."""
    n, k = len(p0), len(starts)
    if not 1 <= k <= MAX_PARENTS:
        raise ValueError('bridge requires one to six parents')
    rng = np.random.default_rng(seed)
    family.rng = np.random.default_rng(seed ^ 0x5AC37)
    parents = np.repeat(np.asarray(starts, float), 4, axis=0)
    mask = np.repeat(np.asarray(masks, bool), 4, axis=0)
    count = len(mask)
    target = np.full(count, side - .00060)
    opening = target + .003
    if stop.exists():
        return None
    q, esa = family.run_sa_rect(
        parents, opening, opening, target, target, np.tile(np.geomspace(5.e-9, 4.e-6, 4), k),
        np.full(count, 1.e-10), np.full(count, np.arctan(.5)), np.zeros(count),
        np.zeros(count, np.int32), mask, np.ones(count), SA_STEPS)
    if not np.isfinite(q).all() or not np.isfinite(esa).all():
        raise ArithmeticError('nonfinite bridge SA')
    if not np.array_equal(q[~mask].astype(np.float32), parents[~mask].astype(np.float32)):
        raise ArithmeticError('unmasked motion in strict SA')
    drift = np.abs(q - parents).max(axis=1)
    caps = .002 * (1 + np.arange(count) % 4)
    excess = np.any(drift > caps[:, None] * [1., 1., 2.] + 3.e-6, axis=1)
    if trust and np.any(excess):
        raise ArithmeticError('seam motion escaped CUDA trust box')
    # Non-movable coordinates may have been rounded to float in the warp.
    q[~mask] = parents[~mask]
    if stop.exists():
        return None
    q, _, energy = fire(engine, q, target, (target, target), pulse=(0, 0, 1250))
    champ, best = q.copy(), energy.copy()
    temp = np.tile([.002, .012, .075, .26], k) * np.repeat(
        np.maximum(np.median(energy.reshape(k, 4), 1), 1.e-14), 4)
    accepts = swaps = 0
    for rd in range(ROUNDS):
        if stop.exists():
            return None
        shift = np.tile([.00004, .00012, .00032, .00068], k) * rng.uniform(.5, 1.25, count)
        kick = q + mask[:, :, None] * rng.normal(size=q.shape) * shift[:, None, None] * [1., 1., .45]
        squeeze = rng.uniform(.00002, .00038, count)
        shear = rng.uniform(.00011, .00105, count) * np.where((np.arange(count) + rd) % 2, -1., 1.)
        prop, _, en = fire(engine, kick, target, (target-squeeze-shear, target-squeeze+shear))
        good = en < best
        best[good], champ[good] = en[good], prop[good]
        take = en < energy - temp*np.log(np.maximum(1.e-14, rng.random(count)))
        q[take], energy[take] = prop[take], en[take]
        accepts += int(take.sum())
        ii = np.arange(rd % 2, count - 1, 2)
        ii = ii[ii % 4 != 3]  # never swap between mothers
        jj = ii + 1
        swap = (np.log(np.maximum(1.e-14, rng.random(len(ii))))
                < (1./temp[ii] - 1./temp[jj]) * (energy[ii] - energy[jj]))
        x, y = ii[swap], jj[swap]
        q[x], q[y] = q[y].copy(), q[x].copy()
        energy[x], energy[y] = energy[y].copy(), energy[x].copy()
        swaps += len(x)
    if stop.exists():
        return None
    q1, _, _ = fire(engine, np.concatenate([p0[None], champ]), np.r_[side, target], stage=0)
    if stop.exists():
        return None
    q2, _, _ = fire(engine, q1, np.asarray([extent(q) for q in q1]), stage=1)
    # Keep the better of the two actual FP64 states, not the original seed.
    ranked = []
    for a, b in zip(q1, q2):
        chosen = min(((*_metrics(p), p) for p in [a, b]), key=lambda z: z[0])
        ranked.append(chosen)
    diag = dict(sa_steps=SA_STEPS, bhpt=ROUNDS, fp64=FP64_STEPS,
                sa_box_violations=int(excess.sum()), seed=int(seed),
                accepts=accepts, swaps=swaps, angle_max=float(drift[:, 2].max()),
                input_best=[min(r[0] for r in ranked[1+i*4:5+i*4]) for i in range(k)])
    return ranked[0][0], sorted(ranked[1:], key=lambda row: row[0]), diag


def run_bridge(engine, p0, side, pre_bridge, stop, *, trust=True, seed=None):
    """No production fallback to a differently-labelled CUDA route."""
    from gpu_engine import normalize_pose, D4BasinSet
    from family_gpu import FamilyGPUEngine
    from scipy.spatial import cKDTree
    tic = time.monotonic()
    n = len(p0)
    if not 2 <= n <= 1000 or not np.isfinite(side) or side <= 0:
        raise ValueError('invalid bridge dimension or side')
    starts, masks, tags = _pack(n, side, pre_bridge, normalize_pose)
    if not starts or stop.exists():
        if not stop.exists():
            print('[bridge17] empty prefetch; no GPU work n=', n, flush=True)
        return (-1., side, side + 1., 0., [], [], time.monotonic() - tic)
    engine.guard.check()
    if trust:
        if getattr(engine, '_bridge_family', None) is None:
            engine._bridge_family = FamilyGPUEngine(KERNEL)
        family = engine._bridge_family
    else:
        if engine._fam_eng is None:
            engine._fam_eng = FamilyGPUEngine()
        family = engine._fam_eng
    family.thermal = engine.guard
    if seed is None:
        seed = int(engine.rng.integers(1, 2**31 - 1))
    result = _solve(engine, family, starts, masks, p0, side, stop, seed, trust)
    if result is None:
        return (-1., side, side + 1., 0., [], [], time.monotonic() - tic)
    inc_inf, rows, diag = result
    top, elites = [], []
    tree = cKDTree(p0[:, :2])
    seen = D4BasinSet(thresh=.025)
    for inf_L, gap, q in rows:
        q = normalize_pose(q)
        if not seen.is_novel(q):
            continue
        seen.add(q)
        dist = float(D4BasinSet.dist_to_tree(q, tree))
        if len(top) < 4:
            top.append((float(side - inf_L), q, inf_L, dist, gap))
        if len(elites) < 3 and dist > .055 and inf_L - side < .0018:
            elites.append((float(inf_L - side), q))
        if len(top) == 4 and len(elites) == 3:
            break
    dt = time.monotonic() - tic
    mode = 'trust' if trust else 'legacy'
    engine.bridge_stats = dict(diag, n=n, tags=tags, mode=mode, seconds=dt)
    print(f'[bridge17] n={n} parents={len(starts)} seam={sum(int(m.sum()) for m in masks)} '
          f'bhpt={ROUNDS} fp64={FP64_STEPS[0]}+{FP64_STEPS[1]} mode={mode} '
          f'box_miss={diag["sa_box_violations"]} deficit={top[0][2]-side:+.12g}', flush=True)
    return top[0][0], inc_inf, top[0][2], top[0][3], top, elites, dt

