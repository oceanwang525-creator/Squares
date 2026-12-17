import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\scratch_astra\coordinator',rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
from decimal import Decimal as D
import hashlib,json,math,io,numpy as np
from verify_hotdrop import get_best
from score_union import split,transport,key,mp,pd
r=Path(ROOT); data=r/'.public-merge-inputs'; path,m=get_best(); payload=path.read_bytes()
assert hashlib.sha256(payload).hexdigest()==m['sha256']
raw=payload.decode('utf-8')
metric=r/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py'
fp=hashlib.sha256(metric.read_bytes()).hexdigest()[:12]+'-'+mp.__version__
cache={}
for f in (r/f'merge-metric-{fp}.jsonl',data/f'checked-{fp}.jsonl'):
    if f.exists():
        for line in f.read_text(encoding='utf-8').splitlines():
            if line.strip():
                try: k,v=json.loads(line);cache[k]=v
                except ValueError: pass
modes=[split(raw),split(transport(raw))]
sides=[[D(cache[key(b)]) for b in mode] for mode in modes]
tot=[str(sum(x/D(i).sqrt()-1 for i,x in enumerate(side,1))) for side in sides]
assert tot==m['scores']
leader=json.loads((data/'leader_ref.json').read_text(encoding='utf-8'))
frame=pd.read_csv(io.StringIO(raw),usecols=['n','angle'])
known={
 'dual_V':[499,341,602,449,853,461],
 'single_band':[804,303,636,585,643,981],
 'S1_3_slab':[401,530,785,786,903,199],
 'orth_cliff':[556,762,655,1000,877,605],
 'frontier':[491,810,730,842,677,962],
}
rows=[]
for n,g in frame.groupby('n',sort=True):
    n=int(n); k=math.isqrt(n)
    a=(g.angle.to_numpy()+np.pi/4)%(np.pi/2)-np.pi/4
    lo=max(s[n-1] for s in sides)
    ref=leader.get(str(n))
    gap=(lo-D(str(ref)))/D(n).sqrt() if ref is not None else None
    rows.append(dict(n=n,m=k,S=n-k*k,L=str(lo),ref=ref,weighted_gap=(str(gap) if gap is not None else None),
                     pos=int(sum(a>.08)),neg=int(sum(a<-.08)),near_axis=int(sum(abs(a)<=.08))))
top=sorted([x for x in rows if x['weighted_gap'] is not None],key=lambda x:D(x['weighted_gap']),reverse=True)
result=dict(data=path.name,sha256=m['sha256'],raw_transport=tot,metric=fp,selected=known,
            heldout={k:vs[-2:] for k,vs in known.items()},top30=top[:30],rows=rows)
out=Path(__file__).with_name('gen1_baseline.json')
with out.open('x',encoding='utf-8',newline='\n') as f: json.dump(result,f,indent=2)
print(json.dumps(dict(file=path.name,count=len(rows),scores=tot,
 gap_above_1e5=sum(D(x['weighted_gap'])>D('1e-5') for x in top),
 positive_reference_gap=str(sum(max(D(0),D(x['weighted_gap'])) for x in top)),
 top10=[(x['n'],float(x['weighted_gap']),x['pos'],x['neg']) for x in top[:10]],
 benchmark_count=sum(map(len,known.values())))))