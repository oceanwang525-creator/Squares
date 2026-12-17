import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\chain',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive']
import numpy as np
from pathlib import Path
import time,json,warnings,hashlib
from scipy.optimize import OptimizeWarning
warnings.simplefilter('ignore', OptimizeWarning)
H=Path(__file__).resolve().parent
sys.path.append(str(H))
import push
from push import center,d4,transform,case,graph,wrap,cKDTree,run
from lift import lift
from corner_soc import _serialize
from score_union import judge
A=H.parent/'archive'
manifest=json.loads((A/'manifest.json').read_text())
book=Path(ROOT)/manifest['book'];assert hashlib.sha256(book.read_bytes()).hexdigest()==manifest['sha256']
db=np.loadtxt(book,delimiter=',',skiprows=1,usecols=(3,4,5))
def restore(parent,ref,inc,entry,gen):
    p=center(parent)[0];p[:,2]=wrap(p[:,2])
    seed=p.copy()
    ix=entry['path']
    seed[ix,:2]+=np.asarray(entry['dx'])[:,None]*np.asarray(entry['dir'])
    q,L=lift(seed,bnd=.009)
    if q is None or L>inc+.000599:return
    q,L=center(q); d=d4(q,ref)[0];dp=d4(q,p)[0]
    if min(d,dp)<=.04:return
    r=transform(p,ref);ig=graph(r);pg=graph(p);qg=graph(q)
    keep=len((pg^ig)&(qg^ig));total=len(pg^ig)
    extra=len((qg^ig)-(pg^ig));n=len(q)
    if keep<.65*total or not extra:return
    raw=judge((n,_serialize(q)))[1]
    if raw is None or float(raw)>=inc+.0006:return
    note=dict(gen=gen,n=n,tag=entry['tag'],trial=entry['trial'],raw=raw,d4=d,dp=dp,deficit=float(raw)-inc,keep=keep,total=total,new=extra)
    mask=cKDTree(q[ix,:2]).query(q[:,:2])[0]<1.72
    return q,mask,note
def save(n,arr,gen,inc):
    if not arr:return
    p=H/f'feasible{gen}_{n}.npz'
    tmp=p.with_suffix('.tmp.npz')
    Q,M,log=zip(*arr)
    np.savez(tmp,Q=Q,q=Q,mask=M,masks=M,L=[float(r['raw']) for r in log],incumbent=inc,target=inc-.0006,tags=[f'feasible{gen}_{n}_{i}' for i in range(len(arr))],meta=[json.dumps(v) for v in log])
    tmp.replace(p)
    print('RAW',gen,n,len(arr),log[0],flush=True)
    with (H/'feasible.jsonl').open('a') as f:
        for row in log:f.write(json.dumps(row)+'\n')
def parents(row):
    tag,k=row['tag'].split(':')
    with np.load(A/f"pool{row['n']}.npz",allow_pickle=False) as pool:
        ix=np.flatnonzero(pool['tags']==row['tag'])
        if len(ix):return pool['Q'][ix[0]]
    f=(H.parent if tag.startswith('chain341') else H.parents[1])/tag
    with np.load(f,allow_pickle=False) as z:
        x=z['q' if 'q' in z else 'Q'];orig=center(x.reshape(-1,*x.shape[-2:])[int(k)])[0]
        return orig
tic=time.monotonic()
allrows=[json.loads(v) for f in ['trials.jsonl','trials341.jsonl'] for v in (H/f).read_text().splitlines()]
for n in [636,989,758,602,401,341,804,449,499,641,981,303]:
    if (H/'STOP.txt').exists():break
    if (H/f'done{n}.ok').exists() or (H/f'feasible2_{n}.npz').exists():continue
    ref,inc=case(db,n)
    valid=[];seen=[];third=[]
    for row in sorted([r for r in allrows if r['n']==n and r['keep'] and not r['tag'].startswith('feasible')],key=lambda r:r['post']):
        if len(valid)>=3:break
        q=parents(row)
        x=restore(q,ref,inc,row,2)
        if not x or any(d4(x[0],z[0])[0]<=.04 for z in valid):continue
        valid.append(x)
    save(n,valid,2,inc)
    if valid:
        p=valid[0][0]
        descendants=run(n,ref,inc,p,f'feasible2_{n}.npz:0',0)
        for _,_,_,row in sorted(descendants,key=lambda t:t[0]):
            x=restore(p,ref,inc,row,3)
            if x and all(d4(x[0],z[0])[0]>.04 for z in valid+third):third.append(x)
            if len(third)>=2:break
        save(n,third,3,inc)
print('END',time.monotonic()-tic,flush=True)

