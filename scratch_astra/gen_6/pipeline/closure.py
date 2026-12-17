import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
from pathlib import Path
import time, json, numpy as np
from runner import incumbent,stats,pose,extent,contacts
from corner_soc import corner_soc,_certify
from score_union import split,transport
out=Path(__file__).parent
runs=Path(ROOT,'scratch_astra/gen_2/pipeline/runs')
t0=time.monotonic();p,get=incumbent();rows=[]
def safe(q):
    q=pose(q)
    g=float(contacts(q)[4].min(initial=0))
    q[:,:2]*=(1+3e-13)/(1+g)
    return q
for d in sorted(runs.glob('g6affine-*')):
    m=json.loads((d/'report.json').read_text()); n=m['n']; L=m['L']; sec=time.monotonic()+5
    if time.monotonic()-t0>=27:break
    with np.load(d/'raw.npz',allow_pickle=False) as z:
        sx=np.minimum(z['stats1'][1:,2],z['stats2'][1:,2])
        tags=z['tags'].astype(str); good=np.flatnonzero(np.char.startswith(tags,'block-')); checks=np.flatnonzero(~np.char.startswith(tags,'block-'))
        i=good[np.argmin(sx[good])];j=checks[np.argmin(sx[checks])]
        ix=[('block',int(i),z['q'][i]),('control',int(j),z['q'][j])]
        print('winning raw',n,[(tags[k],float(sx[k]-L)) for k in (i,j)],flush=True)
    for arm,k,q in ix:
        q0=safe(q)
        sec=time.monotonic()+2.2
        q1=corner_soc(q0,steps=4,cancelled=lambda:time.monotonic()>=sec)
        delta=float(extent(q0 if q1 is None else q1)-extent(get(n)))
        row=dict(n=n,arm=arm,seed=tags[k],raw=float(extent(q0)-L),post=delta)
        if delta<-1e-9:
            raw=p.read_text(encoding='utf8'); win=_certify((split(raw),split(transport(raw))),n,q1)
            row['official']=None if win is None else win[1]
            if win:
                f=out/f'candidate-{n}-{arm}.csv'
                with f.open('x',encoding='utf8',newline='') as file:file.write(win[0])
        rows.append(row)
        print(row,flush=True)
(out/'closure.json').write_text(json.dumps(dict(reference=p.name,elapsed=time.monotonic()-t0,rows=rows),indent=2),encoding='utf8')
