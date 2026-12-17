import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_11\mincut']
from backbone_mincut import analyze,_route
import json,time,hashlib,io,csv,math,itertools
from pathlib import Path
import numpy as np
from corner_soc import _clearance
from concurrent.futures import ProcessPoolExecutor
from score_union import split
from run import best
D=Path(__file__).parent;G10=D.parent.parent/'gen_10';R=Path(ROOT);archive=R/'.public-merge-inputs/experimental-stepping-stones'
def refs():
    for n,f in [(401,'post-401-0B'),(636,'post-636-1B'),(582,'post-582-0B'),(758,'post-758-0B'),(989,'post-989-0B')]:
        with np.load(G10/'stonesgpu'/(f+'.npz')) as z:yield f,z['q'][0]
    for f,key in [('bridge/post-ab582B','q'),('bridge/prep582','original')]:
        with np.load(G10/(f+'.npz')) as z:
            q=z[key]
            yield f.split('/')[1],q[0] if q.ndim==3 else _clearance(q)[0]
    m=json.loads((archive/'CURRENT.json').read_bytes())
    assert (archive/m['version']).resolve().parent==archive.resolve()
    for file,h in m['files'].items():
        if file.startswith('pool') and file.endswith('.npz'):
            raw=(archive/m['version']/file).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==h
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                for i,q in enumerate(z['Q']):yield f'{file[:-4]}-{i}',q
    blocks=split(best().read_text())
    for item in json.loads((D.parent.parent/'gen_9/targets.json').read_bytes())['top60'][:30]:
        n=item['n']
        p=np.asarray([[r[k] for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(blocks[n-1]))],float)
        yield f'top{n}',p
def reference(n,arcs,source,sink,removed):
    seen=set(source)-set(removed)
    for it in range(n):
        nxt=seen|{j for i,j in arcs if i in seen and j not in removed}
        if nxt==seen:break
        seen=nxt
    return bool(seen&set(sink))
def toy():
    rng=np.random.default_rng(5382)
    for n in range(1,9):
        for j in range(20):
            arcs=[(i,k) for i in range(n) for k in range(n) if i!=k and rng.random()<.40]
            start=list(np.flatnonzero(rng.random(n)<.5));end=list(np.flatnonzero(rng.random(n)<.5))
            r=_route(n,arcs,start,end,rng.random(n))
            vals=[tuple(u) for size in range(n+1) for u in itertools.combinations(range(n),size)]
            cuts=[]
            for u in vals:
                mask=sum(1<<i for i in u)
                assert reference(n,arcs,start,end,u)==r.reaches(mask)
                if not r.reaches(mask):cuts.append(u)
            assert len(r.cut)==len(cuts[0]) and not reference(n,arcs,start,end,r.cut)
    print('160 exhaustive small-graph tests passed')
    q=np.asarray([[x,y,0.] for x in range(3) for y in range(3)])
    b=analyze(q)
    assert b is not None and any(b.connected)
    assert abs(b.wall_totals[1]+b.wall_totals[3]-1)<1e-7
    assert abs(sum(b.wall_totals)-2)<1e-7
    assert not b.hard_reject([],target=2.9)
    assert b.survives(range(len(q)))==(False,False)
    assert analyze(q,cancelled=lambda:True) is None
    print('grid',b.wall_totals,b.cut_x,b.cut_y,b.balance_error,b.trust_reaction,b.connected)
def run(pair):
    label,q=pair;n=len(q);start=time.perf_counter()
    b=analyze(q,budget=2.5)
    elapsed=time.perf_counter()-start
    row=dict(tag=label,n=n,seconds=elapsed)
    if b is None:return dict(**row,ok=False)
    assert b.balance_error<5e-7 and b.stress.min()>=0
    assert b.connected==b.survives([]) and b.survives(range(n))==(False,False)
    assert not b.survives(b.cut_x)[0] and not b.survives(b.cut_y)[1]
    assert not b.hard_reject(b.cut_x,frozen=False,target=b.side-.0005)
    rng=np.random.default_rng(1234+n);subsets=rng.choice(n,(100,5)).tolist()
    tic=time.perf_counter()
    events=[b.survives(S) for S in subsets]
    timing=(time.perf_counter()-tic)/len(events)*1e6
    row.update(ok=True,method=b.method,x=b.cut_x.tolist(),y=b.cut_y.tolist(),
               wall=b.wall_totals.tolist(),max_load=float(b.stress.max()),rattlers=int((b.stress<=1e-9).sum()),
               arc_count=len(b.edges),balance=b.balance_error,trust=b.trust_reaction,stationary=b.stationary,
               lp_gain=b.lp_gain,gate_us=timing,both_survive=sum(all(x) for x in events))
    np.savez(D/(label+'.npz'),q=q,stress=b.stress,wall=b.wall,edges=b.edges,loads=b.loads,
             cut_x=b.cut_x,cut_y=b.cut_y,lam=b.lam,gaps=b.gaps,**{'c'+str(k):v for k,v in enumerate(b.contacts)})
    return row
if __name__=='__main__':
    toy()
    cases=list(refs())
    print('cases',len(cases))
    rows=[];t=time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(run,cases):
            rows.append(row)
            if len(rows)<9 or not row['ok']:print(json.dumps(row),flush=True)
            with (D/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print('finished',len(rows),sum(r['ok']for r in rows),time.monotonic()-t)

