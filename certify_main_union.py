import csv, hashlib, io, json, math, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal as D
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'.cert-runtime'),str(ROOT/'contribution_checkout/poc/baseline/poc/src')]
import pandas as pd
import mpmath as mp
from squares.core import evaluate
DL=ROOT/'results'
COLS=['id','n','square_id','x','y','angle']
def parse(text):
    groups=defaultdict(list)
    for row in csv.DictReader(io.StringIO(text)):
        groups[int(row['n'])].append(row)
    return groups
def transport(text):
    return pd.read_csv(io.StringIO(text)).to_csv(index=False)
def render(rows):
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=COLS,lineterminator='\n');w.writeheader();w.writerows(rows);return buf.getvalue()
def metric(task):
    n,rows=task
    _,_,side,reason=evaluate(n,rows)
    return side if reason=='ok' else None
def pack(n,rows):
    if sorted(int(r['id'].split('_')[1]) for r in rows)!=list(range(n)):raise ValueError(n)
    out=[]
    for row in sorted(rows,key=lambda r:int(r['id'].split('_')[1])):
        i=int(row['id'].split('_')[1]);x,y,deg=(row[k].removeprefix('s') for k in ('x','y','deg'))
        a=mp.nstr(mp.radians(mp.mpf(deg)),78) if D(deg) else '0'
        out.append(dict(id=str(n*(n-1)//2+i),n=str(n),square_id=str(i),x=x,y=y,angle=a))
    return out
def run():
    mp.mp.dps=95
    raw=(DL/'merged.csv').read_text();base=parse(raw);bt=parse(transport(raw))
    sources=['hybrid_cycle3_bundle','hybrid_cycle2_bundle','hybrid_cycle1_bundle','row_shake_squeeze22','row_squeeze_watch24']
    pool=ProcessPoolExecutor(max_workers=4)
    candidates=[]
    for idx,source in enumerate(sources,1):
        g=defaultdict(list)
        for row in csv.DictReader((DL/f'final ({idx}).csv').open()):g[int(row['id'].split('_')[0])].append(row)
        for n,rows in g.items():
            rows=pack(n,rows);rt=parse(transport(render(rows)))[n]
            candidates.append((source,n,rows,pool.submit(metric,(n,rows)),pool.submit(metric,(n,rt))))
    pending={n:(pool.submit(metric,(n,base[n])),pool.submit(metric,(n,bt[n]))) for n in sorted({r[1] for r in candidates})}
    best={n:tuple(D(t.result()) for t in ts) for n,ts in pending.items()}
    original=best.copy();winner={};merged=base.copy()
    for src,n,rows,fa,fb in candidates:
        a,b=fa.result(),fb.result()
        if a and b and D(a)<best[n][0] and D(b)<best[n][1]:
            best[n]=(D(a),D(b));winner[n]=src;merged[n]=rows
    print('selected',len(winner),sorted(winner),flush=True)
    text=render(r for n in range(1,1001) for r in merged[n])
    modes=[parse(text),parse(transport(text))]
    assert list(modes[0])==list(range(1,1001))
    futures=[]
    for mode,groups in enumerate(modes):
        for n,rows in groups.items():
            assert len(rows)==n and all(int(r['id'])==n*(n-1)//2+i and int(r['square_id'])==i for i,r in enumerate(rows))
            futures.append((mode,n,pool.submit(metric,(n,rows))))
            if n not in winner:assert rows==(base,bt)[mode][n]
    scores=[[],[]]
    for mode,n,future in futures:
        v=future.result()
        if v is None:raise ValueError(('invalid',mode,n))
        v=D(v)
        if n in winner:assert v==best[n][mode] and v<original[n][mode]
        scores[mode].append(v/D(n).sqrt()-1)
        if n%250==0:print('verified',mode,n,flush=True)
    pool.shutdown()
    path=ROOT/'certified-main-union.csv'
    path.write_bytes(text.encode())
    report=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),base_sha256=hashlib.sha256((DL/'merged.csv').read_bytes()).hexdigest(),pandas=pd.__version__,mpmath=mp.__version__,scores=[str(sum(s)) for s in scores],valid=[len(s) for s in scores],regressions=[0,0],wins={str(n):dict(source=src,gains=[str(original[n][i]-best[n][i]) for i in range(2)]) for n,src in sorted(winner.items())})
    (ROOT/'certified-main-union.json').write_text(json.dumps(report,indent=2))
    print('DONE',report['scores'],flush=True)
if __name__=='__main__':run()
