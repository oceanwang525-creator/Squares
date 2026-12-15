import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from certify_main_union import pd, D, mp, metric, transport
import numpy as np

header = 'id,n,square_id,x,y,angle\n'
folder = Path(__file__).parent
def split(text):
    lines = text.replace('\r\n','\n').splitlines(True)
    assert lines[0] == header and len(lines) == 500501
    return [header + ''.join(lines[1+n*(n-1)//2:1+n*(n+1)//2]) for n in range(1,1001)]

def key(s):
    return hashlib.sha256(s.encode()).hexdigest()

def judge(job):
    n, data = job
    rows = list(csv.DictReader(io.StringIO(data)))
    assert len(rows)==n and all((r['id'],r['n'],r['square_id'])==(str(n*(n-1)//2+i),str(n),str(i)) for i,r in enumerate(rows))
    return key(data), metric((n,rows))

def main():
    paths = {'team':Path.home()/'Downloads/merged-22.08513365066.csv','local':root/'contact-round2-full.csv'}
    paths.update({s:folder/(s+'.download') for s in ['register','atlas','starter']})
    texts, sizes, jobs, refs = {}, {}, {}, {}
    cache = {}
    metric_hash=hashlib.sha256((root/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py').read_bytes()).hexdigest()[:12]
    cachefiles = [root/f'merge-metric-{metric_hash}-{mp.__version__}.jsonl',folder/f'checked-{metric_hash}-{mp.__version__}.jsonl']
    for f in cachefiles:
        if f.exists():
            cache.update(json.loads(line) for line in f.read_text().splitlines())
    for name,path in paths.items():
        raw=path.read_text()
        frame=pd.read_csv(io.StringIO(raw))
        assert np.array_equal(frame.id,np.arange(500500))
        assert np.array_equal(frame.n,np.repeat(np.arange(1,1001),np.arange(1,1001)))
        assert np.array_equal(frame.square_id,frame.id-frame.n*(frame.n-1)//2)
        r=(np.abs(np.sin(frame.angle))+np.abs(np.cos(frame.angle)))/2
        span=lambda x:(x+r).groupby(frame.n).max()-(x-r).groupby(frame.n).min()
        sizes[name]=np.maximum(span(frame.x),span(frame.y)).to_numpy()
        texts[name]=split(raw)
        rt=split(frame.to_csv(index=False))
        for i,(lit,tr) in enumerate(zip(texts[name],rt)):
            if name not in ('team','local') and sizes[name][i]>=sizes['team'][i]-1e-13:
                continue
            refs[name,i]=[key(lit),key(tr)]
            for h,s in zip(refs[name,i],(lit,tr)):
                if h not in cache: jobs[h]=(i+1,s)
    print('layout variants',len(refs),'uncached checks',len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool,cachefiles[1].open('a') as out:
        for j,(h,v) in enumerate(pool.map(judge, jobs.values(),chunksize=2),1):
            cache[h]=v
            out.write(json.dumps([h,v])+'\n')
            if j%20==0: out.flush()
            if j%100==0: print('verified',j,flush=True)
    total=[D(0),D(0)]
    picked=[]
    for i in range(1000):
        opts=[]
        for name in paths:
            keys=refs.get((name,i),[])
            if keys and all(cache[k] for k in keys):
                a,b=[D(cache[k]) for k in keys]
                opts.append((max(a,b),a,b,list(paths).index(name),name))
        _,a,b,_,name=min(opts)
        for j,v in enumerate((a,b)): total[j]+=v/D(i+1).sqrt()-1
        picked.append(name)
    result=header+''.join(texts[name][i][len(header):] for i,name in enumerate(picked))
    dest=root/'solution-team-public-20261206.csv'
    dest.write_bytes(result.encode())
    actual=dest.read_text()
    for j,mode in enumerate([actual,transport(actual)]):
        for i,s in enumerate(split(mode)):
            assert key(s)==refs[picked[i],i][j]
    print('SCORES',total,'SOURCES',Counter(picked),'SHA256',key(actual),flush=True)
    for name in ['team','local']:
        print(name,[str(sum(D(cache[refs[name,i][j]])/D(i+1).sqrt()-1 for i in range(1000))) if all(cache[refs[name,i][j]] for i in range(1000)) else 'invalid' for j in (0,1)])

