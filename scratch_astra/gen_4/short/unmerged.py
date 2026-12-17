import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\coordinator']
from pathlib import Path
from decimal import Decimal as D
import hashlib,json
from score_union import split,transport,key,mp,root
from verify_hotdrop import get_best
p,m=get_best();raw=p.read_bytes()
assert hashlib.sha256(raw).hexdigest()==m['sha256']
blocks=(split(raw.decode()),split(transport(raw.decode())))
h=hashlib.sha256((root/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py').read_bytes()).hexdigest()[:12]+'-'+mp.__version__
cache={}
for f in (root/f'merge-metric-{h}.jsonl',root/'.public-merge-inputs'/f'checked-{h}.jsonl'):
    cache.update(json.loads(s) for s in f.read_text().splitlines() if s.strip())
d=Path('scratch_astra/gen_3/spread'); seq=[json.loads(l) for l in (d/'wins.jsonl').read_text().splitlines()]
b={}
for r in seq:
    n=r['n'];old=[D(cache[key(x[n-1])]) for x in blocks];t=tuple(map(D,r['cert']))
    gain=min((a-z)/D(n).sqrt() for a,z in zip(old,t))
    if gain>0 and (n not in b or gain>b[n][0]):
        b[n]=(gain,d/r['path'])
print(p.name,m['scores'],flush=True)
for n,(gain,f) in sorted(b.items(),key=lambda z:-z[1][0]):
    print(n,str(gain),f,flush=True)

