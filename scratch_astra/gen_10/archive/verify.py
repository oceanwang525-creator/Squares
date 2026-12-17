import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_10\archive']
from catalog import *
from score_union import transport,header
from itertools import combinations
def verify(out):
    t=time.monotonic()
    dec=lambda name:json.loads((out/name).read_bytes())
    man=dec('manifest.json')
    book=Path(ROOT)/man['book'];data=book.read_bytes()
    assert hashlib.sha256(data).hexdigest()==man['sha256']
    incumb=split(data.decode('utf8'))
    baseline=split(transport(data.decode('utf8')))
    checked={r['tag']:r for r in map(json.loads,(out/'catalog.jsonl').read_text().splitlines()) if r['state']=='raw_only'}
    queues={};distances=[]
    for name,tags in man['manifest'].items():
        with np.load(out/name,allow_pickle=False) as z:
            assert list(z['tags'])==tags and z['raw_ok'].all()
            assert str(z['sha256'])==man['sha256']
            q=z['Q'];n=q.shape[1]
            p=center(np.asarray([[r[k] for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(incumb[n-1]))],float))[0]
            assert np.min([d4(x,p)[0] for x in q])>.04
            for x,y in combinations(q,2):
                distances.append(min(d4(x,y)[0],d4(y,x)[0]))
            assert min(distances,default=1)>.04
            queues[n]=list(zip(q,tags))
    print('pairwise D4 verified',len(distances),min(distances),flush=True)
    results=[]
    for index in range(max(map(len,queues.values()))):
        active={n:v[index] for n,v in queues.items() if len(v)>index}
        lines=incumb.copy()
        for n,(x,tag) in active.items():lines[n-1]=_serialize(x)
        rt=split(transport(header+''.join(x[len(header):] for x in lines)))
        assert all(x==y for n,(x,y) in enumerate(zip(rt,baseline),1) if n not in active)
        for n,(x,tag) in active.items():
            s=judge((n,rt[n-1]))[1]
            loc=transport(lines[n-1]).replace('\r\n','\n')
            single=s if loc==rt[n-1] else judge((n,loc))[1]
            row=checked[tag]
            results.append(dict(tag=tag,raw=row['raw'],full=s,solo=single,valid=(s is not None and single is not None),n=n,d4=row['d4'],round=index))
        print(index+1,len(results),sum(r['valid'] for r in results),flush=True)
    assert len(checked)==len(results)==man['count']
    summary=dict(book=book.name,current=book==best(),sha256=man['sha256'],checked=len(results),valid=sum(r['valid'] for r in results),seconds=round(time.monotonic()-t,2),min_pair_d4=min(distances),min_inc_d4=min(r['d4'] for r in results),pairs=len(distances))
    (out/'transport.json').write_text(encode(dict(summary=summary,results=results)),encoding='utf8')
    print(summary,flush=True)
if __name__=='__main__':
    from corner_soc import _serialize
    verify(H)

