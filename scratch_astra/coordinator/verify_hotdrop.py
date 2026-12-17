import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import argparse,csv,hashlib,io,json,uuid
from decimal import Decimal as D
from pathlib import Path
from score_union import split,transport,key,judge,mp,header
root=Path(ROOT).resolve(); source=root/'.public-merge-inputs'; scratch=(root/'scratch_astra').resolve()
metric=root/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py'

def get_best():
    good=[]
    for f in root.glob('optimized-*.json'):
        try:
            m=json.loads(f.read_text(encoding='utf-8')); p=f.with_suffix('.csv')
            if p.is_file() and m.get('valid')==[1000,1000] and len(m['scores'])==2:
                scores=tuple(map(D,m['scores']))
                if all(x.is_finite() for x in scores): good.append((max(scores),p.name,p,m))
        except (OSError,ValueError,KeyError,TypeError): pass
    _,_,p,m=min(good,key=lambda x:x[:2])
    return p,m

def verify(candidate,publish):
    if not candidate.resolve().is_relative_to(scratch):
        raise ValueError('Candidate must be in the dedicated scratch directory.')
    raw=candidate.read_text(encoding='utf-8')
    if not raw.startswith(header) or not raw.endswith('\n'):
        raise ValueError('Invalid candidate header or trailing newline.')
    data=list(csv.DictReader(io.StringIO(raw)))
    n=len(data)
    if not 1<=n<=1000 or any(
        (r['id'],r['n'],r['square_id'])!=(str(n*(n-1)//2+i),str(n),str(i))
        or None in r or any(not D(r[k]).is_finite() for k in ('x','y','angle'))
        for i,r in enumerate(data)):
        raise ValueError('Candidate must contain exactly one canonical group.')
    p,m=get_best()
    payload=p.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=m['sha256']:
        raise ValueError('Incumbent SHA mismatch.')
    base_raw=payload.decode('utf-8')
    original=(split(base_raw),split(transport(base_raw)))
    version=hashlib.sha256(metric.read_bytes()).hexdigest()[:12]+'-'+mp.__version__
    cache={}
    for f in (root/f'merge-metric-{version}.jsonl',source/f'checked-{version}.jsonl'):
        if f.is_file():
            for line in f.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    k,v=json.loads(line);cache[k]=v
    old=tuple(D(cache[key(blocks[n-1])]) for blocks in original)
    totals=tuple(sum(D(cache[key(b)])/D(i).sqrt()-1 for i,b in enumerate(blocks,1)) for blocks in original)
    if totals!=tuple(map(D,m['scores'])): raise ValueError('Incumbent dual-score cache mismatch.')
    blocks=original[0].copy(); blocks[n-1]=raw
    combined=header+''.join(b[len(header):] for b in blocks)
    transported=split(transport(combined))
    if any(a!=b for i,(a,b) in enumerate(zip(transported,original[1]),1) if i!=n):
        raise ValueError('Other groups changed in full CSV transport.')
    scores=[judge((n,block))[1] for block in (raw,transport(raw),transported[n-1])]
    if any(v is None for v in scores): raise ValueError('Candidate failed original judge.')
    scores=tuple(map(D,scores))
    margin=D('1e-9')
    if not (scores[0] < old[0]-margin and scores[1] < old[1]-margin and
            scores[2] < old[1]-margin and max(scores)<max(old)-margin):
        raise ValueError(f'Candidate does not clear side margin; incumbent={old}, trial={scores}.')
    now,meta=get_best()
    if now!=p or meta['sha256']!=m['sha256']:
        raise ValueError('Incumbent advanced; retry against latest before publishing.')
    wins=[str((a-b)/D(n).sqrt()) for a,b in zip(old,(scores[0],scores[2]))]
    result=dict(n=n,incumbent=p.name,formerly=[str(x) for x in old],trial=[str(x) for x in scores],normalized_gains=wins)
    if publish:
        dest=source/f'eligible-cycle-astra-coordinator-{n}-{uuid.uuid4().hex}.csv'
        pending=dest.with_suffix('.tmp')
        try:
            with pending.open('xb') as f:
                f.write(raw.encode('utf-8'));f.flush();os.fsync(f.fileno())
            os.replace(pending,dest)
        finally:
            pending.unlink(missing_ok=True)
        if dest.read_bytes()!=raw.encode('utf-8'):raise RuntimeError('Hotdrop readback mismatch.')
        result['queued']=dest.name
    print(json.dumps(result))

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('candidate',type=Path)
    args.add_argument('--publish',action='store_true')
    opt=args.parse_args()
    verify(opt.candidate,opt.publish)