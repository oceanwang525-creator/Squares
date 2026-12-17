"""Protected v17 topology parents, not incumbent scores or writable elite slots.

Consume one immutable local snapshot. Hashes check consistency; the official
raw/transport scorer, not this advisory seed loader, authorizes merges.
"""
import hashlib
import io
import json
import math
import re
import stat
import zipfile
from pathlib import Path
from types import MappingProxyType

import numpy as np
from scipy.spatial import cKDTree


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _mapping(pairs):
    out = {}
    for k, v in pairs:
        _require(k not in out, 'duplicate metadata key')
        out[k] = v
    return out


def _json(data):
    return json.loads(data, object_pairs_hook=_mapping)


def _under(base, name):
    # Check the literal component before resolving: no absolute/UNC/ADS read.
    _require(isinstance(name, str) and name not in ('.', '..') and
             re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', name), 'unsafe path')
    p = base / name
    _require(not p.is_symlink() and not getattr(p, 'is_junction', lambda: False)()
             and p.resolve(strict=True).parent == base, 'snapshot path escaped')
    return p


def _bytes(base, name, cap):
    p = _under(base, name)
    st = p.stat()
    _require(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= cap, 'file size')
    with p.open('rb') as f:
        data = f.read(st.st_size + 1)
    _require(len(data) == st.st_size, 'changed during read')
    return data


def _positive(s):
    n = float(s)
    _require(math.isfinite(n) and n > 0 and not isinstance(s, bool), 'nonpositive side')
    return n


def _arrays(buf, n, k):
    # Bound uncompressed storage and declared array dimensions BEFORE loading.
    specs = {
        'Q': ((k, n, 3), 'f'), 'masks': ((k, n), 'b'),
        'L': ((k,), 'f'), 'deficit': ((k,), 'f'), 'd4': ((k,), 'f'),
        'raw_ok': ((k,), 'b'), 'tags': ((k,), 'U'), 'source': ((k,), 'U'),
        'book': ((), 'U'), 'sha256': ((), 'U'),
    }
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        infos = z.infolist()
        _require(len(infos) == len(specs) and
                 {a.filename for a in infos} == {a+'.npy' for a in specs} and
                 sum(a.file_size for a in infos) <= 16*1024**2, 'NPZ container')
        for name, (dims, kind) in specs.items():
            entry = z.getinfo(name+'.npy')
            with z.open(entry) as f:
                fmt = np.lib.format
                v = fmt.read_magic(f)
                _require(v in ((1, 0), (2, 0)), 'NPY version')
                read = fmt.read_array_header_1_0 if v == (1, 0) else fmt.read_array_header_2_0
                shape, _, dt = read(f, max_header_size=4096)
                _require(shape == dims and dt.kind == kind and not dt.hasobject and dt.isnative and
                         (dt.itemsize == 8 if kind == 'f' else dt.itemsize <= 4096)
                         and f.tell()+math.prod(dims)*dt.itemsize == entry.file_size,
                         'NPZ dimensions or dtype')
    with np.load(io.BytesIO(buf), allow_pickle=False, max_header_size=4096) as z:
        return {key: z[key] for key in specs}


def _geometry(q):
    # SAT over all potentially overlapping unit squares. This only checks
    # archive corruption, not the high-precision final judge predicate.
    p = q[:, :2]
    c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
    r = 0.5*(np.abs(c) + np.abs(s))[:, None]
    low, high = (p-r).min(0), (p+r).max(0)
    _require(np.abs(low+high).max() <= 1e-8, 'uncentered seed')
    i, j = cKDTree(p).query_pairs(math.sqrt(2.)+1e-10, output_type='ndarray').T
    dx, dy = (p[i]-p[j]).T
    sep = np.maximum.reduce([np.abs(c[a]*dx+s[a]*dy) for a in (i, j)] +
                            [np.abs(c[a]*dy-s[a]*dx) for a in (i, j)])
    gap = sep - 0.5*(1+np.abs(c[i]*c[j]+s[i]*s[j])+np.abs(s[i]*c[j]-c[i]*s[j]))
    _require(np.min(gap, initial=0.) >= -1e-10, 'overlapping seed')
    return float((high-low).max())


def _same(q, tree):
    # With unit-square-separated centers this radius test is bijective.
    for order in (1, -1):
        p = q[:, :2][:, ::order]
        for signs in ((1,1), (-1,1), (1,-1), (-1,-1)):
            if np.isfinite(tree.query(p*signs, distance_upper_bound=.0400000000001)[0]).all():
                return True
    return False


def _load(data_dir):
    data = Path(data_dir).resolve(strict=True)
    home = _under(data, 'experimental-stepping-stones')
    head = _bytes(home, 'CURRENT.json', 256*1024)
    ref = _json(head)
    version = ref['version']
    _require(re.fullmatch(r'gen[1-9][0-9]{0,3}-[0-9]{8}-[0-9]{6}', version), 'version')
    folder = _under(home, version)
    _require(_json(_bytes(folder, 'INDEX.json', 256*1024)) == ref, 'index disagreement')
    book = ref['source_book']
    identity = ref['source_sha256']
    _require(re.fullmatch(r'optimized-[0-9]{1,5}\.[0-9]{1,30}\.csv', book) and
             re.fullmatch('[a-f0-9]{64}', identity), 'invalid source book')
    meta = _json(_bytes(data.parent, book[:-4]+'.json', 2*1024**2))
    _require(meta['valid'] == [1000,1000] and meta['sha256'] == identity and
             len(meta['scores']) == 2 and all(_positive(s) for s in meta['scores']),
             'uncertified source book')
    _require(hashlib.sha256(_bytes(data.parent, book, 96*1024**2)).hexdigest() == identity,
             'stale source book')
    files = ref['files']
    count, groups = ref['count'], ref['groups']
    _require(type(count) is int and type(groups) is int and 1 <= groups <= 1000 and
             groups <= count <= 4096 and len(files) == groups+3, 'declared counts')
    remain = 96*1024**2

    def read(name):
        nonlocal remain
        content = _bytes(folder, name, min(remain, 32*1024**2))
        remain -= len(content)
        _require(hashlib.sha256(content).hexdigest() == files[name], 'artifact SHA mismatch')
        return content

    manifest = _json(read('manifest.json'))
    pools = manifest['manifest']
    transport = _json(read('transport.json'))
    summary = transport['summary']
    _require(all(d['book'] == book and d['sha256'] == identity and d['current'] is True
                 for d in (summary, manifest)), 'certificate source mismatch')
    _require(manifest['count'] == count == summary['checked'] == summary['valid']
             == len(transport['results']) and len(pools) == groups and
             summary['pairs'] == sum(len(v)*(len(v)-1)//2 for v in pools.values()) and
             _positive(summary['min_inc_d4']) > .04 and _positive(summary['min_pair_d4']) > .04,
             'invalid transport summary')
    _require(set(files) == set(pools) | {'manifest.json', 'catalog.jsonl', 'transport.json'},
             'unexpected snapshot artifacts')
    proofs = {r['tag']: r for r in transport['results']}
    catalog = {}
    for line in read('catalog.jsonl').splitlines():
        row = _json(line)
        if row['state'] == 'raw_only':
            _require(row['tag'] not in catalog, 'duplicate certified tag')
            catalog[row['tag']] = row
    _require(len(proofs) == count and set(proofs) == set(catalog), 'missing certificate')
    out = {}
    used = set()
    for name, tags in pools.items():
        match = re.fullmatch(r'pool([1-9][0-9]{0,3})\.npz', name)
        _require(match is not None and int(match[1]) <= 1000 and
                 isinstance(tags, list) and 0 < len(tags) <= 256, 'pool format')
        n = int(match[1])
        z = _arrays(read(name), n, len(tags))
        _require(str(z['book']) == book and str(z['sha256']) == identity and
                 z['tags'].tolist() == tags and z['raw_ok'].all() and
                 all(np.isfinite(z[key]).all() for key in ('Q', 'L', 'deficit', 'd4'))
                 and (np.abs(z['Q']) < 1000).all(), 'unverified or invalid pool')
        rows = []
        for j, tag in enumerate(tags):
            rec, proof = catalog[tag], proofs[tag]
            q, m = z['Q'][j], z['masks'][j]
            d4 = float(z['d4'][j])
            gap = float(z['deficit'][j])
            _require(tag not in used and proof['valid'] is True and
                     n == rec['n'] == proof['n'] and rec['raw'] == proof['raw']
                     and str(z['source'][j]) == rec['source'] and
                     d4 == rec['d4'] == proof['d4'] and d4 > .04 and
                     gap == rec['deficit'] and gap < .00060 and 0 < m.sum() < n,
                     'inconsistent seed proof')
            sides = [_positive(proof[field]) for field in ('raw', 'solo', 'full')]
            _require(max(abs(s-z['L'][j]) for s in sides) < 1e-9 and
                     abs(_geometry(q)-z['L'][j]) < 1e-9 and
                     abs(sides[0]-_positive(rec['inc'])-gap) < 1e-9, 'incorrect side')
            used.add(tag)
            rows.append((q.tobytes(), m.tobytes(), tag, rec['source'], max(sides), d4))
        out[n] = tuple(rows)
    _require(len(used) == count and _bytes(home, 'CURRENT.json', 256*1024) == head,
             'partial snapshot or version changed')
    return MappingProxyType(out), version, count


class TopoNiche:
    """A read-only, seed-only companion to the existing MAP-Elites archive.

    The original certified book must still verify. After any later win, sample
    rechecks the gap and optionally rejects matches to the live incumbent.
    phase is supplied by the scheduler so no mutable cross-thread cursor exists.
    """
    __slots__ = ('_rows', 'version', 'count', 'groups', 'error')

    def __init__(self, data_dir):
        try:
            self._rows, self.version, self.count = _load(data_dir)
            self.error = None
        except Exception as exc:
            self._rows, self.version, self.count = MappingProxyType({}), '', 0
            self.error = type(exc).__name__ + ': ' + str(exc)[:160]
        self.groups = tuple(sorted(self._rows))

    def sample(self, n, L_cur, phase=0, limit=4, inc_arr=None):
        """Return independent mutable (pose, neighborhood, metadata) copies."""
        candidates = self._rows.get(int(n), ())
        if not candidates or limit <= 0 or not math.isfinite(L_cur) or L_cur <= 0:
            return []
        tree = None
        if inc_arr is not None:
            p = np.asarray(inc_arr, dtype=np.float64)
            if p.shape != (n, 3) or not np.isfinite(p).all():
                return []
            h = .5*(np.abs(np.cos(p[:,2]))+np.abs(np.sin(p[:,2])))[:,None]
            xy = p[:,:2]
            tree = cKDTree(xy-.5*((xy-h).min(0)+(xy+h).max(0)))
        items = []
        for j in range(len(candidates)):
            buf, bits, tag, source, side, d4 = candidates[(int(phase)+j) % len(candidates)]
            gap = side-float(L_cur)
            if gap >= .00060:
                continue
            q = np.frombuffer(buf, dtype=np.float64).reshape(n,3)
            if tree is not None and _same(q, tree):
                continue
            meta = dict(tag=tag, source=source, side=side, d4=d4, deficit=gap)
            items.append((q.copy(), np.frombuffer(bits, dtype=np.bool_).copy(), meta))
            if len(items) >= limit:
                break
        return items

    def elites(self, n, L_cur, phase=0, limit=4, inc_arr=None):
        return [(meta['deficit'], q) for q, _, meta in
                self.sample(n, L_cur, phase, limit, inc_arr)]

