"""Score recorded official A/B adjudications; does not perform certification."""
import argparse
import json
import re
from decimal import Decimal as D, InvalidOperation, localcontext
from pathlib import Path

HEX = re.compile(r"[0-9a-f]{64}\Z")


def audit(manifest, rows):
    sha = manifest["board_sha256"]
    ns = manifest["holdout_n"]
    seeds = manifest["seeds"]
    donor_ids = set(manifest["donor_n"])
    if (not HEX.fullmatch(sha) or len(ns)!=24 or len(set(ns))!=24
            or not all(type(n) is int and 1<=n<=1000 for n in ns)
            or set(ns)&donor_ids
            or not seeds or len(set(seeds))!=len(seeds)):
        raise ValueError("invalid 24-target freeze manifest or donor leakage")
    expected = {(arm,n,seed) for n in ns for seed in seeds for arm in ("A","B")}
    seen = set()
    best = {arm:{n:D(0) for n in ns} for arm in ("A","B")}
    with localcontext() as ctx:
        ctx.prec = 40
        for r in rows:
            arm,n,seed=r["arm"],r["n"],r["seed"]
            key=(arm,n,seed)
            if (r["board_sha256"]!=sha or key not in expected or key in seen
                    or r["status"] not in ("CERTIFIED","NO_SEED","TIMEOUT","REJECTED")):
                raise ValueError(f"wrong board, unexpected status or duplicate attempt {key}")
            seen.add(key)
            if r["status"]!="CERTIFIED":
                continue
            if not HEX.fullmatch(r["verified_artifact_sha256"]):
                raise ValueError("missing certified artifact hash")
            if n not in donor_ids and r.get("donor_n") not in donor_ids:
                raise ValueError("unexpected donor")
            if any(type(r[f]) is not str for f in
                   ("L_inc_raw","L_inc_transport","L_raw","L_transport")):
                raise ValueError("use exact decimal strings from official judges")
            try:
                a,b,c,d=[D(r[k]) for k in ("L_inc_raw","L_inc_transport","L_raw","L_transport")]
            except InvalidOperation as e:
                raise ValueError("invalid decimal") from e
            if not all(v.is_finite() and v>0 for v in (a,b,c,d)):
                raise ValueError("nonphysical score")
            frozen=manifest["incumbents"][str(n)]
            if (a,b)!=(D(frozen["raw"]),D(frozen["transport"])):
                raise ValueError(f"incumbent differs from frozen board for {n}")
            g=min(a-c,b-d)/D(n).sqrt()
            if g>best[arm][n]:
                best[arm][n]=g
        if seen!=expected:
            raise ValueError(f"missing {len(expected-seen)} A/B results; record failures too")
        total={a:sum(b.values(),D(0)) for a,b in best.items()}
        win={a:sum(v>0 for v in b.values()) for a,b in best.items()}
        advance=win["B"]>=6 and total["B"]>=D(".003") and total["B"]>total["A"]
        return dict(wins=win,gain={a:str(v) for a,v in total.items()},
                    delta_B_over_A=str(total["B"]-total["A"]),
                    advance_ab_gate=advance,
                    best={a:{str(n):str(v) for n,v in b.items()} for a,b in best.items()},
                    official_merged_score_still_required=True)


def sample():
    ns=list(range(100,124))
    sha="a"*64
    manifest=dict(board_sha256=sha,holdout_n=ns,seeds=[17],donor_n=[95],
                  incumbents={str(n):dict(raw="20",transport="20") for n in ns})
    base=dict(board_sha256=sha,seed=17)
    rows=[dict(base,arm=a,n=n,status="NO_SEED") for a in ("A","B") for n in ns]
    assert not audit(manifest,rows)["advance_ab_gate"]
    for r in rows[len(ns):len(ns)+6]:
        r.update(status="CERTIFIED",verified_artifact_sha256="b"*64,donor_n=95,
                 L_inc_raw="20",L_inc_transport="20",L_raw="19.99",L_transport="19.99")
    assert audit(manifest,rows)["advance_ab_gate"]
    for invalid in (rows[:-1],rows+[rows[0]]):
        try:
            audit(manifest,invalid)
        except ValueError:
            continue
        raise AssertionError("accepted missing or duplicate rows")
    print("PASS: zero-hit, six-hit, missing and duplicate trials")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--rows",type=Path)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        sample()
    elif args.manifest and args.rows:
        m=json.loads(args.manifest.read_text(encoding="utf-8"))
        rows=[json.loads(l) for l in args.rows.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(json.dumps(audit(m,rows),indent=2))
    else:
        p.error("provide --manifest and --rows")
if __name__=="__main__":
    main()

