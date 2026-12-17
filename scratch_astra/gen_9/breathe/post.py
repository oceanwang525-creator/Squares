import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
import numpy as np, time,json
from pathlib import Path
import runner as r
from corner_soc_sparse import run_sparse_soc
import corner_soc
from corner_soc import _clearance,_serialize
from score_union import split,transport
from decimal import Decimal
from merge_contact_opt import extent
from sqp_ipm_polish import ipm_exact_hessian_polish
D=Path(__file__).resolve().parent
book,get=r.incumbent(); corner_soc.MARGIN=Decimal('0')
seen=set()
if (D/'post.jsonl').is_file():
    seen={json.loads(line)['id'] for line in (D/'post.jsonl').read_text().splitlines()}
def one(path,k):
    with np.load(path,allow_pickle=False) as z:
        x=r.pose(z['q'][k]); d=float(z['deficit'][k]); src=str(z['source'][k])
    n=len(x); L=float(extent(get(n))); t=time.monotonic()
    a=r._alm_prepolish(x,L,outer_iters=9,inner_iters=110)
    if a is None:a=x
    _,h=ipm_exact_hessian_polish(a,max_iters=28,do_buckling=True)
    q,s=_clearance(min((o for o in [x,a,h] if o is not None),key=lambda v:r.stats(v)[2]))
    trace={};stop=lambda: (D/'STOP_POST.txt').exists() or (Path(ROOT)/'STOP.txt').exists()
    v=run_sparse_soc(q,steps=8,budget=4.,initial_radius=.0015,engine='ipm',trace=trace,cancelled=stop)
    if v is None:v=q
    result=dict(id=f'{path.name}:{k}',n=n,base=book.name,input=src,deficit=d,restored=s-L,final=float(extent(v))-L,soc=trace)
    np.savez(D/f'post-{path.stem}-{k}.npz',q=v[None],source=np.asarray([src]),deficit=[result['final']])
    if result['final']<0.0:
        txt=book.read_text()
        proof=corner_soc._certify((split(txt),split(transport(txt))),n,v)
        if proof:
            target=D/f'candidate-{path.stem}-{k}.csv'
            target.write_bytes(proof[0].encode('utf8'))
            result.update(csv=target.name,cert=proof[1])
    result['seconds']=time.monotonic()-t
    print(json.dumps(result),flush=True)
    with (D/'post.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
def run():
    choices=[]
    for p in D.glob('wave*-*.npz'):
        with np.load(p,allow_pickle=False) as z:
            for i,(source,d) in enumerate(zip(z['source'],z['deficit'])):
                if not source.startswith(('rect/','chain/','motif/','enum/','anchor/saw')):continue
                if not np.isfinite(d):continue
                choices.append((d,p,i,source))
    used=set()
    for d,p,i,source in sorted(choices):
        n=int(p.stem.split('-')[1]); key=f'{p.name}:{i}'
        if n in used:continue
        if (D/'STOP_POST.txt').exists() or (Path(ROOT)/'STOP.txt').exists():break
        used.add(n)
        if len(used)>4:break
        if key not in seen:one(p,i)
if __name__=='__main__':run()

