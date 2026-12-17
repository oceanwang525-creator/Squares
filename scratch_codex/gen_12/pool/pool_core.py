"""Bounded, CPU-only input helpers for the Gen12 scratch certifier."""
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = os.environ["NUMEXPR_NUM_THREADS"] = "1"
HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
DATA = ROOT / ".public-merge-inputs"
sys.path[:0] = [str(ROOT / d) for d in (".public-merge-inputs", "", ".cert-runtime", ".optimization-deps")]

import csv
import hashlib
import io
import json
import math
import re
import stat
import uuid
import zipfile
from decimal import Decimal as D, InvalidOperation, localcontext

import numpy as np
from scipy.spatial import cKDTree
from score_union import header, judge, key, mp, split, transport
from topo_niche import TopoNiche

METRIC = ROOT / "contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py"
SEED_FIELDS = ("Q", "q", "arrs", "P", "alm", "original")
LIMIT = 64 * 1024**2
D4_CUTOFF = 0.04
GAP_LIMIT = D(".0008")
V17_LIMIT = D(".00060")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, ensure_ascii=True)


def write(path, buf):
    """Write only into a new, dedicated scratch output directory."""
    require(path.resolve().is_relative_to(HOME) and not path.exists(), "existing or unsafe output")
    tmp = path.with_name(uuid.uuid4().hex + ".part")
    with tmp.open("xb") as f:
        f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    require(sha(path.read_bytes()) == sha(buf), "output readback mismatch")
    return sha(buf)


def latest():
    records = []
    for meta in ROOT.glob("optimized-*.json"):
        try:
            record = json.loads(meta.read_bytes())
            p = meta.with_suffix(".csv")
            scores = tuple(D(v) for v in record["scores"])
            if (p.is_file() and record.get("valid") == [1000, 1000] and len(scores) == 2
                    and all(0 < v < 1_000 and v.is_finite() for v in scores)
                    and re.fullmatch(r"[0-9a-f]{64}", record["sha256"])):
                records.append((max(scores), p.name, p, record))
        except (OSError, KeyError, ValueError, InvalidOperation, TypeError):
            continue
    require(records, "no certified incumbent")
    _, _, p, m = min(records, key=lambda t: t[:2])
    return p, m


def total(sides):
    # Match official merge_cycle: order 1..1000, 28-digit Decimal accumulation.
    with localcontext() as ctx:
        ctx.prec = 28
        return sum(x / D(n).sqrt() - 1 for n, x in enumerate(sides, 1))


class Baseline:
    """SHA pin, verify complete cached Decimal sums; rejudge every touched group."""
    def __init__(self):
        self.book, self.meta = latest()
        payload = self.book.read_bytes()
        self.digest = sha(payload)
        require(self.digest == self.meta["sha256"], "baseline SHA mismatch")
        text = payload.decode("utf8")
        self.raw, self.rt = split(text), split(transport(text))
        self.metric_sha = sha(METRIC.read_bytes())
        version = self.metric_sha[:12] + "-" + mp.__version__
        cache = {}
        for p in (ROOT / f"merge-metric-{version}.jsonl", DATA / f"checked-{version}.jsonl"):
            if p.is_file():
                with p.open(encoding="utf8") as f:
                    for line in f:
                        if line.strip():
                            h, val = json.loads(line)
                            cache[h] = val
        sides = []
        for mode in (self.raw, self.rt):
            lengths = []
            for n, b in enumerate(mode, 1):
                value = cache.get(key(b))
                require(value is not None, f"missing trusted baseline metric {version} at {n}")
                length = D(value)
                require(length.is_finite() and length > 0, "invalid baseline side")
                lengths.append(length)
            sides.append(lengths)
        self.sides = sides
        self.scores = tuple(total(a) for a in sides)
        require(self.scores == tuple(map(D, self.meta["scores"])), "baseline Decimal mismatch")
        self.checked = set()

    def fresh(self):
        p, m = latest()
        require(p == self.book and m["sha256"] == self.digest and
                sha(p.read_bytes()) == self.digest and tuple(map(D, m["scores"])) == self.scores
                and sha(METRIC.read_bytes()) == self.metric_sha, "base or metric changed; rerun")

    def old(self, n):
        old = tuple(side[n-1] for side in self.sides)
        if n not in self.checked:
            actual = tuple(D(judge((n, blocks[n-1]))[1]) for blocks in (self.raw, self.rt))
            require(old == actual, f"baseline rejudge mismatch at n={n}")
            self.checked.add(n)
        return old

    def transport_batch(self, edits):
        """Full pandas path for one new row block per group, no group slicing shortcuts."""
        rows = self.raw.copy()
        for n, block in edits.items():
            rows[n-1] = block
        text = header + "".join(row[len(header):] for row in rows)
        moved = split(transport(text))
        require(all(moved[i] == b or i+1 in edits for i, b in enumerate(self.rt)),
                "transport altered non-target groups")
        return {n: moved[n-1] for n in edits}, key(text)


def checked_path(s):
    raw = Path(s)
    require(not str(s).startswith(("\\\\", "//")) and raw.drive.lower() in ("", ROOT.drive.lower())
            and ".." not in raw.parts and all(":" not in x for x in raw.parts if x != raw.anchor),
            "non-local input")
    f = (ROOT / raw).resolve(strict=True)
    require(f.is_relative_to(ROOT) and f.suffix.lower() in (".npz", ".csv"),
            "input must be local .npz or .csv under this checkout")
    st = f.stat()
    require(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= LIMIT, "candidate file size/type")
    return f


def npz_specs(buf):
    """Never extract files. Bound declared payload, dtype and dimensions before NumPy reads."""
    specs = {}
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        infos = z.infolist()
        require(1 <= len(infos) <= 128 and sum(i.file_size for i in infos) <= LIMIT,
                "NPZ count/size exceeds limit")
        for item in infos:
            name = item.filename
            require(re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}\.npy", name) and name[:-4] not in specs,
                    "unsafe or duplicate array name")
            with z.open(item) as f:
                fmt = np.lib.format
                v = fmt.read_magic(f)
                require(v in ((1, 0), (2, 0)), "unsupported NPY version")
                read = fmt.read_array_header_1_0 if v == (1, 0) else fmt.read_array_header_2_0
                dims, _, dt = read(f, max_header_size=4096)
                require(len(dims) <= 8 and all(0 <= d <= 16_000_000 for d in dims)
                        and not dt.hasobject and dt.kind in "biufUS" and 0 < dt.itemsize <= LIMIT
                        and f.tell() + math.prod(dims) * dt.itemsize == item.file_size,
                        "invalid or pickled NPZ array")
                specs[name[:-4]] = (dims, str(dt))
    return specs


def serialize(q):
    n = len(q)
    return header + "".join(
        f"{n*(n-1)//2+i},{n},{i},{float(x)!r},{float(y)!r},{float(a)!r}\n"
        for i, (x, y, a) in enumerate(q)
    )


def parse(block):
    require(block.startswith(header) and block.endswith("\n"), "invalid CSV envelope")
    rows = list(csv.DictReader(io.StringIO(block)))
    n = len(rows)
    require(1 <= n <= 1000 and all(None not in row and
            (row["id"], row["n"], row["square_id"]) ==
            (str(n*(n-1)//2+i), str(n), str(i)) for i, row in enumerate(rows)), "invalid group IDs")
    return np.array([[r[k] for k in ("x", "y", "angle")] for r in rows], dtype=np.float64)


def unpack(path, take=None):
    buf = path.read_bytes()
    require(len(buf) <= LIMIT, "candidate changed during read")
    if path.suffix.lower() == ".csv":
        require(len(buf) <= 1024*1024, "expected a single group CSV")
        block = buf.decode("utf8").replace("\r\n", "\n")
        yield "csv:0", parse(block), None, block
        return
    specs = npz_specs(buf)
    key_name = next((k for k in SEED_FIELDS if k in specs), None)
    require(key_name, f"no Q/q/arrs/P/alm/original in {path.name}")
    dims, dt = specs[key_name]
    require(2 <= len(dims) <= 4 and 2 <= dims[-2] <= 1000 and dims[-1] == 3
            and 0 < math.prod(dims[:-2]) <= 4096 and np.dtype(dt).kind == "f",
            "expected (b,n,3) or (n,3) floating poses")
    with np.load(io.BytesIO(buf), allow_pickle=False, max_header_size=4096) as z:
        poses = z[key_name].reshape(-1, dims[-2], 3)
        mk = next((k for k in ("masks", "mask") if k in specs), None)
        masks = None
        if mk and math.prod(specs[mk][0]) == poses.shape[0]*poses.shape[1]:
            masks = z[mk].reshape(poses.shape[:2]).astype(bool)
        for i, row in enumerate(poses[:take]):
            q = np.array(row, dtype=np.float64, order="C", copy=True)
            yield f"{key_name}:{i}", q, masks[i] if masks is not None else None, None


def center(q):
    x = q.copy()
    r = .5 * (np.abs(np.cos(x[:, 2])) + np.abs(np.sin(x[:, 2])))[:, None]
    low, high = (x[:, :2] - r).min(0), (x[:, :2] + r).max(0)
    x[:, :2] -= .5 * (low + high)
    return x, float((high-low).max())


def d4(a, b):
    """Bidirectional Hausdorff distance on centers under SAME D4 action, never binned."""
    ta, tb = cKDTree(a[:, :2]), cKDTree(b[:, :2])
    best, dist = math.inf, None
    for order in (1, -1):
        for signs in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            xy = a[:, :2][:, ::order] * signs
            d, ids = tb.query(xy)
            if d.max() >= best:
                continue
            rev, inv = ta.query((b[:, :2] * signs)[:, ::order])
            value = float(max(d.max(), rev.max()))
            if value <= D4_CUTOFF:
                require(np.array_equal(inv[ids], np.arange(len(a))), "non-bijective near-duplicate")
            if value < best:
                best, dist = value, d
    return best, dist


def change_mask(q, mask, distance):
    n = len(q)
    if mask is not None and 0 < mask.sum() < n:
        return mask.copy()
    focus = np.argsort(distance)[-min(8, max(1, n//8)):]
    halo = cKDTree(q[focus, :2]).query(q[:, :2])[0] <= 2.3
    if not 0 < halo.sum() < n:
        halo[:] = False
        halo[focus] = True
    return halo

