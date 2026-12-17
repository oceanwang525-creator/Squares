import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'D:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
from pathlib import Path
import hashlib, json
here=Path(ROOT)/'scratch_astra/gen_2/integration'
root=Path(ROOT)

from decimal import Decimal as D
import argparse
from score_union import split, transport, key, judge, mp
from run import best

def sha(b):
    return hashlib.sha256(b).hexdigest()

parser=argparse.ArgumentParser(description='Read-only verifier: no production writes, no merge, no solver.')
parser.add_argument('before', help='existing optimized-*.csv basename')
parser.add_argument('--before-sha', help='optional pre-merge sha256; guards same-name rewrites')
parser.add_argument('--fresh', action='store_true',help='independently rejudge each changed group, both files and modes')
args=parser.parse_args()
before=root/args.before
if before.parent != root or not before.match('optimized-*.csv'):
    raise ValueError('expected optimized-*.csv basename')
after=best()
version=sha((root/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py').read_bytes())[:12]+'-'+mp.__version__
cache={}
for path in (root/f'merge-metric-{version}.jsonl',root/f'.public-merge-inputs/checked-{version}.jsonl'):
    for line in path.read_text(encoding='utf8').splitlines():
        if line.strip():
            k,v=json.loads(line)
            if k in cache and cache[k]!=v:raise RuntimeError('cache collision')
            cache[k]=v
def read(p):
    b=p.read_bytes();meta=json.loads(p.with_suffix('.json').read_bytes())
    if sha(b)!=meta['sha256'] or meta['valid']!=[1000,1000]:
        raise RuntimeError(f'bad provenance or counts {p.name}')
    raw=b.decode('utf8');groups=(split(raw),split(transport(raw)))
    scores=[]
    for i,g in enumerate(groups):
        if len(g)!=1000:raise RuntimeError('group count')
        sides=[D(cache[key(x)]) for x in g]
        if not all(x.is_finite() and x>=1 for x in sides):raise RuntimeError('invalid score')
        total=sum(v/D(n).sqrt()-1 for n,v in enumerate(sides,1))
        if total!=D(meta['scores'][i]):raise RuntimeError('score mismatch')
        scores.append(total)
    return groups,scores,meta
a,sc1,ma=read(before)
if args.before_sha and ma['sha256']!=args.before_sha.lower():raise RuntimeError('same-name pre-merge baseline modified')
b,sc2,mb=read(after)
changes=[]
for j in range(1000):
    if all(a[i][j]==b[i][j] for i in range(2)):continue
    gains=[]
    for i in range(2):
        old,new=a[i][j],b[i][j]
        if args.fresh:
            for z in old,new:
                if D(judge((j+1,z))[1])!=D(cache[key(z)]):raise RuntimeError(f'judge disagreement n={j+1}')
        gains.append(D(cache[key(old)])-D(cache[key(new)]))
    if min(gains)<0:raise RuntimeError(f'group regression n={j+1} {gains}')
    changes.append(dict(n=j+1,side_gains=list(map(str,gains))))
if any(x<y for x,y in zip(sc1,sc2)):raise RuntimeError('score regression')
if (best()!=after or sha(after.read_bytes())!=mb['sha256'] or sha(before.read_bytes())!=ma['sha256']):
    raise RuntimeError('files changed during verification')
print(json.dumps(dict(before=before.name,before_sha=ma['sha256'],after=after.name,after_sha=mb['sha256'],
    raw_and_pandas=list(map(str,sc2)),delta=str(max(sc1)-max(sc2)),changed=changes,
    fresh=args.fresh,verified_modes=2,verified_groups=1000)))
