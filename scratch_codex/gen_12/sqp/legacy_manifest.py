"""Build a bounded advisory seed queue, not a new archive or certification."""
import os
import sys
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from infeasible_corner_sqp import ROOT, HERE, DATA, _sat, _center, _STOP

from collections import defaultdict, Counter
from decimal import Decimal
import hashlib
import json
import zipfile
import numpy as np
from scipy.spatial import cKDTree
from score_union import split


def incumbent():
    valid = []
    for p in sorted(ROOT.glob('optimized-*.json')):
        info = json.loads(p.read_bytes())
        if info.get('valid') == [1000, 1000] and p.with_suffix('.csv').is_file():
            valid.append((max(map(Decimal, info['scores'])), p, info['sha256']))
    _, path, sha = min(valid)
    raw = path.with_suffix('.csv').read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('incumbent metadata SHA mismatch')
    return path.with_suffix('.csv').name, raw.decode('utf8')


def from_block(block):
    q = np.array([r.split(',')[-3:] for r in block.splitlines()[1:]], dtype=float)
    return _center(q)


def d4(a, b):
    """Symmetric D4 center Hausdorff distance in a single common pose."""
    t, u = cKDTree(b[:, :2]), cKDTree(a[:, :2])
    result = float('inf')
    for order in (1, -1):
        for signs in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            p = a[:, :2][:, ::order] * signs
            d = t.query(p, distance_upper_bound=result)[0].max()
            if d < result:
                inv = (b[:, :2] * signs)[:, ::order]
                result = min(result, max(d, u.query(inv, distance_upper_bound=result)[0].max()))
    return float(result)


def scan():
    name, raw = incumbent()
    blocks = split(raw)
    by_n, ref = defaultdict(list), {}
    stat = Counter()
    seen = set()
    home = DATA / 'experimental-stepping-stones'
    current = json.loads((home / 'CURRENT.json').read_bytes())
    snap = (home / current['version']).resolve()
    assert snap.parent == home.resolve()
    folders = [snap] + [ROOT / 'scratch_astra' / ('gen_%d' % i) for i in (11, 10, 9)]
    for folder in folders:
        for p in sorted(folder.rglob('*.npz')):
            if _STOP.exists():
                return
            if not p.resolve().is_relative_to(folder.resolve()) or p.is_symlink():
                continue
            stat['files'] += 1
            with zipfile.ZipFile(p) as f:
                if sum(a.file_size for a in f.infolist()) > 32*1024**2:
                    stat['oversize'] += 1
                    continue
            with np.load(p, allow_pickle=False) as z:
                key = next((k for k in ('Q', 'q') if k in z), None)
                if not key:
                    stat['no_Q_q'] += 1
                    continue
                arr = z[key]
                if arr.ndim != 3 or arr.shape[-1] != 3 or not 1 < arr.shape[1] <= 1000:
                    stat['other_shape'] += 1
                    continue
            n = arr.shape[1]
            if n not in ref:
                ref[n] = from_block(blocks[n-1])
            _, inc = ref[n]
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            for k, q in enumerate(arr):
                stat['rows'] += 1
                if not np.isfinite(q).all():
                    continue
                q, side = _center(q)
                sig = hashlib.sha256(q.tobytes()).digest()
                if sig in seen:
                    continue
                seen.add(sig)
                deficit = side - inc
                if not -.08 <= deficit <= .0008:
                    continue
                loss, peak = _sat(q, -.5*side, side)
                if peak > .025 or loss > 1.5:
                    continue
                stat['near'] += 1
                row = dict(path=p.relative_to(ROOT).as_posix(), key=key, index=k, k=k, n=n,
                           deficit=deficit, L=side, peak=peak, l1=loss, inc=inc, sha256=sha)
                by_n[n].append((row, q))
    queue = []
    for n, entries in sorted(by_n.items()):
        if _STOP.exists():
            return
        # Require novelty against the incumbent and against every selected
        # parent. Mix a soft, repairable candidate into each eligible group.
        def key(pair):
            r = pair[0]
            return (r['deficit'] + r['peak'] * 1.5 + .01*r['l1'], r['path'], r['index'])
        entries.sort(key=key)
        pending = [next((v for v in entries if v[0]['peak'] >= 1.e-11), None),
                   next((v for v in entries if v[0]['peak'] < 1.e-11), None)]
        chosen = []
        visited = set()
        for item in pending + entries:
            if item is None:
                continue
            row, q = item
            slot = (row['path'], row['index'])
            if slot in visited:
                continue
            visited.add(slot)
            dist = d4(q, ref[n][0])
            if dist <= .04 or any(d4(q, prev) <= .04 for prev in chosen):
                continue
            row['d4'] = dist
            row['incumbent'] = name
            queue.append(row)
            chosen.append(q)
            if len(chosen) == 4:
                break
    queue.sort(key=lambda r: (r['deficit'] + 1.5*r['peak'] + .01*r['l1'], r['n'], r['path'], r['index']))
    stat.update(selected=len(queue), groups=len(set(r['n'] for r in queue)),
                infeasible=sum(r['peak'] >= 1.e-11 for r in queue))
    out = HERE / 'legacy.json'
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(queue, allow_nan=False, indent=2), encoding='utf8')
    os.replace(tmp, out)
    print(name, json.dumps(dict(stat)), 'n:', sorted(set(r['n'] for r in queue)))


if __name__ == '__main__':
    scan()

