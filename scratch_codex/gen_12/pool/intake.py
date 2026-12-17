"""Gen12 independent candidate intake. Local scratch output only; never hot-drops.

Example: runtime/python.exe -I -B -X utf8 -u scratch_codex/gen_12/pool/intake.py
         --tag smoke001 --input scratch_astra/gen_10/stonesgpu/post-636-1B.npz
"""
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / p) for p in (".public-merge-inputs", "", ".cert-runtime", ".optimization-deps")] + [str(HERE)]

import argparse
from collections import Counter, defaultdict
from decimal import Decimal as D, localcontext
import io
import re
import time

import numpy as np
from pool_core import (Baseline, DATA, D4_CUTOFF, GAP_LIMIT, V17_LIMIT, TopoNiche,
                       center, change_mask, checked_path, d4, encode, judge, key,
                       parse, require, serialize, sha, total, transport, unpack, write)


def quality(row):
    return D(row["worst_deficit"]), D(row["raw"]), row["tag"]


def check_side(n, block):
    result = judge((n, block))[1]
    if result is None:
        return None
    value = D(result)
    require(value.is_finite() and value > 0, f"bad judge result n={n}")
    return value


def board_variants(path, take):
    """Keep literal solver input for the strict gate. Archive only the serialized pose tested."""
    name = path.relative_to(ROOT).as_posix()
    for token, q, mask, literal in unpack(path, take):
        tag = f"{name}:{token}"
        if (len(q) < 2 or not np.isfinite(q).all() or (np.abs(q) >= 1000).any()):
            yield tag, q, mask, None, False
            continue
        centered, _ = center(q)
        data = literal or serialize(q)
        centered_input = np.max(np.abs(q[:, :2]-centered[:, :2])) < 1.e-9
        canonical = serialize(q) == data
        yield tag, q, mask, data, (centered_input and canonical)
        if not (centered_input and canonical):
            # A different serialization must be judged independently before archival.
            raw = serialize(centered)
            if raw != data:
                yield tag + ":centered", centered, mask, raw, True


def screen(paths, base, take):
    rows, pending, incumbents, seen = [], defaultdict(list), {}, {}
    for path in paths:
        for tag, q, mask, block, can_archive in board_variants(path, take):
            n = len(q)
            r = dict(tag=tag, n=n, source=path.relative_to(ROOT).as_posix())
            rows.append(r)
            if block is None:
                r.update(state="invalid_input")
                continue
            digest = key(block)
            if digest in seen:
                r.update(state="identical_block", representative=seen[digest])
                continue
            seen[digest] = tag
            r["raw_sha256"] = digest
            c, side = center(q)
            if side - float(base.sides[0][n-1]) > float(GAP_LIMIT) + 1e-9:
                r.update(state="outside_budget_estimate", span_estimate=side)
                continue
            old = base.old(n)
            r.update(before=[str(v) for v in old], inc=str(old[0]))
            raw = check_side(n, block)
            if raw is None:
                r.update(state="failed_raw")
                continue
            r["raw"] = str(raw)
            if raw-old[0] >= GAP_LIMIT:
                r.update(state="outside_budget_raw")
                continue
            if n not in incumbents:
                incumbents[n] = center(parse(base.raw[n-1]))[0]
            delta, dist = d4(c, incumbents[n])
            r["d4"] = delta
            archive = can_archive and delta > D4_CUTOFF
            # Strict winners never have to pass ANY novelty gate.
            if not archive and raw >= old[0]:
                r.update(state="incumbent_like" if can_archive else "literal_not_shorter")
                continue
            solo_block = transport(block).replace("\r\n", "\n")
            solo = check_side(n, solo_block)
            if solo is None:
                r.update(state="failed_solo")
                continue
            r["solo"] = str(solo)
            r["solo_sha256"] = key(solo_block)
            if solo-old[1] >= GAP_LIMIT or (not archive and solo >= old[1]):
                r.update(state="outside_budget_solo" if archive else "not_strict_solo")
                continue
            r.update(state="pending_full", archive_eligible=archive)
            pending[n].append((r, block, q, change_mask(c, mask, dist)))
    return rows, pending


def certify(pending, base):
    accepted, winners = defaultdict(list), {}
    rounds = max(map(len, pending.values()), default=0)
    for j in range(rounds):
        batch = {n: vals[j] for n, vals in pending.items() if j < len(vals)}
        moved, digest = base.transport_batch({n: b for n, (_, b, _, _) in batch.items()})
        for n, item in batch.items():
            r, block, q, mask = item
            full = check_side(n, moved[n])
            if full is None:
                r.update(state="failed_full")
                continue
            old = base.old(n)
            raw, solo = D(r["raw"]), D(r["solo"])
            worst = max(raw-old[0], solo-old[1], full-old[1])
            win = worst < 0
            r.update(full=str(full), full_sha256=key(moved[n]), full_book_sha256=digest,
                     valid=True, round=j, strict=win, deficit=float(raw-old[0]),
                     worst_deficit=str(worst), state="verified")
            if win:
                r["gains"] = [str((old[0]-raw)/D(n).sqrt()), str((old[1]-full)/D(n).sqrt())]
                if n not in winners or quality(r) < quality(winners[n][0]):
                    winners[n] = item
            if r["archive_eligible"] and worst < GAP_LIMIT:
                accepted[n].append(item)
            elif not win:
                r.update(state="outside_budget_full" if worst >= GAP_LIMIT else "not_strict_full")
        print(f"full pandas round {j+1}/{rounds}: changed={len(batch)}, strict groups={len(winners)}")
    return accepted, winners


def combine_winners(winners, base):
    """Recheck the *chosen* set jointly, not just its independent trial batches."""
    if not winners:
        return base.scores, base.digest
    edited = {n: b for n, (_, b, _, _) in winners.items()}
    moved, digest = base.transport_batch(edited)
    new = [s.copy() for s in base.sides]
    for n, (r, b, _, _) in winners.items():
        require(key(moved[n]) == r["full_sha256"], "combined full transport differs")
        raw, full = check_side(n, b), check_side(n, moved[n])
        require(raw == D(r["raw"]) and full == D(r["full"]), "combined judge mismatch")
        require(raw < new[0][n-1] and full < new[1][n-1], "not a strict dual improvement")
        new[0][n-1], new[1][n-1] = raw, full
    result = tuple(total(a) for a in new)
    require(all(a < b for a, b in zip(result, base.scores)), "no strict Decimal aggregate gain")
    return result, digest


def archive(accepted, base, out, bank):
    manifest, digests = {}, {}
    count = novel = compatible = 0
    for n, vals in sorted(accepted.items()):
        legacy = bank.sample(n, float(base.sides[0][n-1]), limit=256)
        kept = []
        for item in sorted(vals, key=lambda a: quality(a[0])):
            r, _, q, _ = item
            cq = center(q)[0]
            near = next((old["tag"] for old, _, other, _ in kept
                         if d4(cq, center(other)[0])[0] <= D4_CUTOFF), None)
            if near is not None:
                r.update(archive="duplicate", representative=near)
                continue
            match = next((meta["tag"] for p, _, meta in legacy
                          if d4(cq, center(p)[0])[0] <= D4_CUTOFF), None)
            v17 = D(r["worst_deficit"]) < V17_LIMIT
            r.update(archive="kept", existing_parent=match, v17_gap_ok=v17)
            count += 1
            novel += match is None
            compatible += v17
            kept.append(item)
        if not kept:
            continue
        rows, _, poses, masks = zip(*kept)
        tags = [r["tag"] for r in rows]
        name = f"pool{n}.npz"
        manifest[name] = tags
        blob = io.BytesIO()
        np.savez_compressed(blob, Q=np.stack(poses), masks=np.stack(masks),
                            L=np.array([float(r["raw"]) for r in rows]),
                            deficit=np.array([r["deficit"] for r in rows]),
                            d4=np.array([r["d4"] for r in rows]),
                            raw_ok=np.ones(len(rows), bool), tags=tags,
                            source=[r["source"] for r in rows],
                            book=base.book.name, sha256=base.digest)
        payload = blob.getvalue()
        from topo_niche import _arrays, _geometry
        # V17 wire format/geometry checked here; the wider gap does not authorize
        # insertion into the older (<.00060) live loader.
        data = _arrays(payload, n, len(rows))
        for i, r in enumerate(rows):
            require(abs(_geometry(data["Q"][i])-data["L"][i]) < 1.e-9 and
                    key(serialize(data["Q"][i])) == r["raw_sha256"], "archive changed after judge")
        digests[name] = write(out/name, payload)
    return dict(archive_count=count, novel_vs_v17=novel, v17_gap_ok=compatible,
                manifest=manifest, archive_sha256=digests)


def run(paths, tag, take=None):
    start = time.monotonic()
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", tag) and not tag.endswith("."),
            "invalid run tag")
    out = HERE / tag
    require(not out.exists() and out.resolve().parent == HERE, "tag in use; choose a new tag")
    require(paths and (take is None or take > 0), "no input or invalid --take")
    inputs = [checked_path(p) for p in paths]
    base = Baseline()
    bank = TopoNiche(DATA)
    require(not bank.error, "old snapshot cannot be authenticated: " + str(bank.error))
    print(f"baseline {base.book.name} sha256={base.digest}; official parents={bank.count}")
    with localcontext() as ctx:
        ctx.prec = 80
        rows, pending = screen(inputs, base, take)
        print(f"screened {len(rows)} candidates; queued {sum(map(len, pending.values()))} full checks")
        accepted, winners = certify(pending, base)
        scores, combined = combine_winners(winners, base)
        base.fresh()
        out.mkdir(exist_ok=False)
        summary = archive(accepted, base, out, bank)
        wins = []
        if winners:
            (out/"wins").mkdir(exist_ok=False)
            for n, (r, block, _, _) in sorted(winners.items()):
                fname = f"wins/verified-{n}-{r['raw_sha256'][:16]}.csv"
                require(write(out/fname, block.encode()) == r["raw_sha256"], "win readback mismatch")
                wins.append(dict(n=n, file=fname, tag=r["tag"], sha256=r["raw_sha256"], gains=r["gains"]))
        base.fresh()
    report = dict(book=base.book.name, sha256=base.digest, metric_sha256=base.metric_sha,
                  base_scores=[str(v) for v in base.scores], scores=[str(v) for v in scores],
                  combined_sha256=combined, mode="scratch_only", valid=[1000, 1000],
                  baseline_rejudged=sorted(base.checked), archive_version=bank.version,
                  archive_baseline_count=bank.count, strict_groups=len(wins), wins=wins,
                  states=dict(Counter(r["state"] for r in rows)), records=rows,
                  seconds=round(time.monotonic()-start, 3), **summary)
    write(out/"report.json", (encode(report)+"\n").encode())
    print(encode({k: v for k, v in report.items() if k not in
                  ("records", "archive_sha256", "manifest", "baseline_rejudged")}))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True, help="new output directory inside pool")
    ap.add_argument("--input", required=True, action="append", help="checkout-relative NPZ or single board CSV")
    ap.add_argument("--take", type=int, help="max rows per NPZ, default all")
    options = ap.parse_args()
    run(options.input, options.tag, options.take)


if __name__ == "__main__":
    main()

