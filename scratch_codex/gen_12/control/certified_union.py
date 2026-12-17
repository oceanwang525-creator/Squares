"""Certified, monotone merge against the actual accepted book; accepts only scoped paths."""
import os, sys, json, hashlib, re, uuid, argparse
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from decimal import Decimal as D
R=Path(__file__).resolve().parents[3]; PUB=R/'.public-merge-inputs'; LOCAL=R/'scratch_codex'; C=Path(__file__).resolve().parent
sys.path[:0]=list(map(str,(PUB,R,R/'.cert-runtime',R/'.optimization-deps')))
from score_union import header,split,transport,judge,key,mp
metric=R/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py'
md=hashlib.sha256(metric.read_bytes()).hexdigest()[:12]+'-'+mp.__version__
paths=(R/f'merge-metric-{md}.jsonl',PUB/f'checked-{md}.jsonl')
def best():
    result=[]
    for p in R.glob('optimized-*.json'):
        try:
            m=json.loads(p.read_bytes())
            ss=tuple(map(D,m['scores']))
            z=p.with_suffix('.csv')
            if len(ss)==2 and all(x.is_finite() for x in ss) and m['valid']==[1000,1000] and z.is_file():
                result.append((max(ss),z.name,z,m))
        except (OSError,ValueError,KeyError):pass
    return min(result)[2:]
def atomic(p,s):
    t=p.parent/('.gen12-'+uuid.uuid4().hex+'.tmp')
    with t.open('xb') as f:f.write(s);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def canonical(block):
    lines=block.splitlines()
    n=len(lines)-1
    assert 1<=n<=1000 and lines[0]==header.strip()
    assert all(a.split(',',3)[:3]==[str(n*(n-1)//2+i),str(n),str(i)] for i,a in enumerate(lines[1:]))
    return n
def main():
    a=argparse.ArgumentParser()
    a.add_argument('source',nargs='*',type=Path)
    a.add_argument('--apply',action='store_true')
    x=a.parse_args()
    if (R/'STOP_CODEX.txt').exists():raise SystemExit('stop marker')
    p,m=best();oldpayload=p.read_bytes()
    assert hashlib.sha256(oldpayload).hexdigest()==m['sha256']
    oldraw=oldpayload.decode('utf8')
    ca={}
    for f in paths:
        with f.open(encoding='utf8') as s:
            for line in s:
                if line.strip():
                    k,v=json.loads(line);ca[k]=v
    extra={}
    def lengths(blocks):
        ret=[]
        for i,b in enumerate(blocks,1):
            k=key(b)
            if k not in ca:ca[k]=extra[k]=judge((i,b))[1]
            if not ca[k]:raise ValueError('invalid judge group '+str(i))
            z=D(ca[k]);assert z.is_finite();ret.append(z)
        return ret
    def score(lens):return sum(z/D(i).sqrt()-1 for i,z in enumerate(lens,1))
    baseline=(split(oldraw),split(transport(oldraw)));L0=tuple(map(lengths,baseline))
    old=tuple(map(score,L0));assert old==tuple(map(D,m['scores']))
    selected=baseline[0].copy()
    candidates={}
    for path in x.source:
        f=path.resolve();assert f.is_relative_to(LOCAL.resolve())
        text=f.read_bytes().decode('utf8')
        lines=text.splitlines()
        if len(lines)==500501:
            incoming=split(text);assert len(incoming)==1000
            for n,part in enumerate(incoming,1):
                if part!=baseline[0][n-1]:candidates.setdefault(n,[]).append(part)
        else:
            n=canonical(text);candidates.setdefault(n,[]).append(text)
    def cert(n,b):
        assert canonical(b)==n
        k=key(b)
        if k not in ca:ca[k]=extra[k]=judge((n,b))[1]
        return D(ca[k]) if ca[k] else None
    for n,choices in candidates.items():
        wins=[]
        for s in set(choices):
            z=cert(n,s)
            if z is None or z>=L0[0][n-1]:continue
            t=cert(n,transport(s))
            if t is not None and t<L0[1][n-1]:wins.append((max(z,t),z,t,s))
        if wins:selected[n-1]=min(wins)[-1]
    groups=[n for n,(s,t) in enumerate(zip(selected,baseline[0]),1) if s!=t]
    if not groups:
        print(json.dumps(dict(book=p.name,wins=[],baseline=list(map(str,old)),applied=False)));return
    joined=header+''.join(b[len(header):] for b in selected)
    after=(selected,split(transport(joined)))
    assert tuple(map(len,after))==(1000,1000)
    assert all(after[1][n-1]==baseline[1][n-1] for n in range(1,1001) if n not in groups)
    LL=tuple(map(lengths,after));oo=tuple(map(score,LL))
    assert all(LL[k][n-1]<L0[k][n-1] for n in groups for k in (0,1))
    assert max(oo)<max(old)
    b=joined.encode('utf8');h=hashlib.sha256(b).hexdigest()
    dest=R/('optimized-'+str(oo[0].quantize(D('0.00000000000000000000000001')))+'.csv')
    emitted=[]
    if x.apply:
        assert not (R/'STOP_CODEX.txt').exists() and best()[0]==p and p.read_bytes()==oldpayload
        assert not dest.exists() and not dest.with_suffix('.json').exists()
        for j in groups:
            payload=selected[j-1].encode('utf8');d=hashlib.sha256(payload).hexdigest()[:20]
            out=PUB/f'eligible-cycle-codex-{d}-{j}.csv'
            if not out.exists():atomic(out,payload)
            else:assert out.read_bytes()==payload
            emitted.append(out.relative_to(R).as_posix())
        with paths[1].open('a',encoding='utf8') as f:
            for k,v in extra.items():f.write(json.dumps([k,v])+'\n')
            f.flush();os.fsync(f.fileno())
        atomic(dest,b)
        atomic(dest.with_suffix('.json'),json.dumps(dict(scores=list(map(str,oo)),valid=[1000,1000],source=p.name,sha256=h,
            improvements={str(n):'codex-gen12' for n in groups},gains={str(n):[str((L0[k][n-1]-LL[k][n-1])/D(n).sqrt()) for k in (0,1)] for n in groups}),indent=2).encode())
    print(json.dumps(dict(book=dest.name,wins=groups,scores=list(map(str,oo)),sha256=h,applied=x.apply,eligible=emitted)))
if __name__=='__main__':main()

