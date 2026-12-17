from score_union import *
from score_union import judge

def read_source(path):
    with path.open(encoding='utf-8-sig',errors='replace') as f:
        if f.readline().strip()!=header.strip():return
    try:
        raw=path.read_text(encoding='utf-8-sig')
        df=pd.read_csv(io.StringIO(raw))
        if not len(df):return
        r=(abs(np.sin(df.angle))+abs(np.cos(df.angle)))/2
        def span(col):return (col+r).groupby(df.n).max()-(col-r).groupby(df.n).min()
        return raw,np.maximum(span(df.x),span(df.y))
    except (ValueError,TypeError,UnicodeError):return
def _current_best_seed():
    cands=[]
    for p in root.glob('optimized-*.csv'):
        jf=p.with_suffix('.json')
        if not jf.exists():continue
        try:
            meta=json.loads(jf.read_text(encoding='utf-8'))
            if meta.get('valid')!=[1000,1000]:continue
            sc=[D(v) for v in meta['scores']]
            if len(sc)!=2:continue
            cands.append((max(sc),p))
        except Exception:
            continue
    if cands:
        cands.sort(key=lambda x:x[0])
        return cands[0][1]
    return root/'optimized-22.069494878855373.csv'

def main():
    seed=_current_best_seed()
    print('merge base:',seed.name,flush=True)
    blocks=split(seed.read_text(encoding='utf-8'))
    raw,limits=read_source(seed)
    choices={n:[] for n in range(1,1001)}
    best={};seen=set()
    paths=list(folder.glob('eligible-cycle-*.csv'))
    for path in paths:
        data=read_source(path)
        if data is None:continue
        raw,sides=data
        keep={n for n,L in sides.items() if n in choices and L<limits[n]-(1e-13 if path.name in {"trial-rigid.csv","polish-dec11.csv","trial-hops.csv"} else 1e-14)}
        if not keep:continue
        parts={n:[] for n in keep}
        for line in raw.splitlines():
            if line.startswith('id,'):continue
            n=int(line.split(',',2)[1])
            if n in keep:parts[n].append(line+'\n')
        for n,lines in parts.items():
            if len(lines)!=n:continue
            block=header+''.join(lines)
            h=key(block)
            if h in seen:continue
            seen.add(h)
            if all(s.split(',',3)[:3]==[str(n*(n-1)//2+i),str(n),str(i)] for i,s in enumerate(lines)):
                choices[n].append((sides[n],path.name,block))
    cache={}
    version=hashlib.sha256((root/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py').read_bytes()).hexdigest()[:12]+'-'+mp.__version__
    cachepath=folder/('checked-'+version+'.jsonl')
    for f in [root/('merge-metric-'+version+'.jsonl'),cachepath]:
        if f.exists():
            cache.update(json.loads(line) for line in f.read_text().splitlines() if line.strip())
    originals=[blocks,split(transport(seed.read_text(encoding='utf-8')))]
    for n in choices:
        choices[n].sort()
        choices[n].append((limits[n],seed.name,blocks[n-1]))
    with ProcessPoolExecutor(max_workers=2) as pool,cachepath.open('a') as log:
        orig_jobs={key(s):(i,s) for mode in originals for i,s in enumerate(mode,1) if key(s) not in cache}
        for k,v in pool.map(judge,orig_jobs.values()):
            cache[k]=v
            log.write(json.dumps([k,v])+'\n')
        while True:
            selected=[choices[n][0] for n in range(1,1001)]
            result=header+''.join(s[2][len(header):] for s in selected)
            modes=[split(result),split(transport(result))]
            jobs={key(s):(i,s) for mode in modes for i,s in enumerate(mode,1) if key(s) not in cache}
            for k,v in pool.map(judge,jobs.values()):
                cache[k]=v
                log.write(json.dumps([k,v])+'\n')
            failed=[n for n in choices if not all(cache[key(m[n-1])] for m in modes)]
            failed.extend(n for n in choices if n not in failed and selected[n-1][1]!=seed.name and any(D(cache[key(m[n-1])])>=D(cache[key(b[n-1])]) for m,b in zip(modes,originals)))
            if not failed:break
            for n in failed:choices[n].pop(0)
    wins={n:v[1] for n,v in enumerate(selected,1) if v[1]!=seed.name}
    orig_scores=[sum(D(cache[key(s)])/D(n).sqrt()-1 for n,s in enumerate(m,1)) for m in originals]
    scores_d=[sum(D(cache[key(s)])/D(n).sqrt()-1 for n,s in enumerate(m,1)) for m in modes]
    scores=[str(v) for v in scores_d]
    print('wins',len(wins),'score',scores,flush=True)
    if wins and max(scores_d)<max(orig_scores):
        worse=max(scores_d)
        dest=root/f'optimized-{worse:.15f}.csv'
        if dest==seed or dest.exists():
            dest=root/f'optimized-{worse:.18f}.csv'
        assert dest != seed
        dest.write_bytes(result.encode())
        assert key(dest.read_text())==key(result)
        dest.with_suffix('.json').write_text(json.dumps(dict(scores=scores,valid=[1000,1000],source=seed.name,improvements=wins,gains={n:[str((D(cache[key(b[n-1])])-D(cache[key(m[n-1])]))/D(n).sqrt()) for m,b in zip(modes,originals)] for n in wins},sha256=key(result)),indent=2))
if __name__=='__main__':main()









