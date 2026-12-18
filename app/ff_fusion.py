"""Optional, local FamilyForge candidate source. No network or score publishing."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree
from v23_periodic import _center, _same, _index
from v23_cut import _stress
from v231_seam import _fit, _relax, _exchange

EXE = Path(__file__).with_name('ff_bridge.exe')
FAMILIES = ('motif_step_surgical','motif_param_evolve','cross_elite_graft',
            'motif_shell_peel','dual_axis_konig','soft_triple_konig')


def native(bank, n, family, count, seed, parents=(), timeout=10):
    if not (12 <= n <= 1000 and 1 <= count <= 128 and family in FAMILIES):
        raise ValueError("Invalid FamilyForge task")
    with tempfile.TemporaryDirectory(prefix='square_ff_') as tmp:
        path = Path(tmp) / 'out.bin'
        cmd = [str(EXE), str(bank), str(n), str(seed), family, str(count), str(path)]
        if len(parents):
            ps = np.asarray(parents,dtype='<f8')
            if ps.shape != (len(ps),n,3) or not np.isfinite(ps).all():
                raise ValueError("Invalid parent array")
            source = path.with_name('parents.bin')
            ps.tofile(source)
            cmd.append(str(source))
        result = subprocess.run(cmd, timeout=timeout, capture_output=True,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:
            raise RuntimeError(result.stderr.decode('utf8','replace')[-500:])
        size = path.stat().st_size
        if size != count*n*24:
            raise ValueError("Malformed native output")
        arr = np.fromfile(path,dtype='<f8').reshape(-1,n,3)
        if not np.isfinite(arr).all() or (np.abs(arr)>1000).any():
            raise ValueError("Invalid native poses")
        return arr


def fuse(inc, L, raw, seed, *, keep=8):
    """Retain good motifs. Recover poor joins by trading a patch with the incumbent."""
    rng = np.random.default_rng(seed)
    target = L - .001
    a = _fit(inc, target)
    tree = cKDTree(a[:,:2])
    seen = [_index(_center(inc)[0])]
    ranked = []
    for q in raw:
        if q.shape != a.shape or not np.isfinite(q).all():
            continue
        q = _fit(q, target)
        peak, _ = _stress(q)
        if peak > .095:
            # Remove the most compressed tiles before mixing. A min cut
            # assumes each donor is itself free of large internal conflicts.
            for _ in range(5):
                peak, stress = _stress(q)
                if peak <= .095:
                    break
                q = np.delete(q, int(stress.argmax()), axis=0)
            if len(q) < 4 or _stress(q)[0] > .095:
                continue
        variants = [q] if len(q) == len(a) else []
        if peak > .025 or len(q) < len(a) or rng.random() < .5:
            crossed = _exchange(a, q, tree, target, rng.uniform(.03,.085), rng)
            if crossed is not None:
                variants.append(crossed[0])
        for z in variants:
            z = _center(_relax(z,target,rounds=18))[0]
            peak, stress = _stress(z)
            if peak <= .024 and np.isfinite(z).all():
                ranked.append((peak + .14*np.sqrt(stress.sum()), z))
    selected = []
    for _,q in sorted(ranked,key=lambda r:r[0]):
        if any(_same(q,t,.035) for t in seen):
            continue
        seen.append(_index(q))
        selected.append(q)
        if len(selected) == keep:
            break
    return selected


def bank_file(gs, path):
    """Write exactly the 1..1000 groups in native input order, radians."""
    with path.open('xb') as out:
        for n in range(1,1001):
            q = np.asarray(gs[n],dtype='<f8')
            if q.shape != (n,3) or not np.isfinite(q).all():
                raise ValueError(f'Bad group n={n}')
            q.tofile(out)
    return path


def construct(bridge, n, L, parents, seed):
    families = ('motif_step_surgical','cross_elite_graft','motif_param_evolve')
    raw = [q for family in families for q in bridge.generate(n, family, 12, seed, parents)]
    return fuse(parents[0], L, raw, seed)
