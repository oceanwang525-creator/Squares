import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_11\surgery',rf'{ROOT}\scratch_astra\gen_11\mincut',rf'{ROOT}\scratch_astra\gen_9\chain']
from abtest import *
from lift import lift,_serialize
import warnings
from scipy.optimize import OptimizeWarning
warnings.filterwarnings('ignore','Unrecognized options',OptimizeWarning)
for n in [401,582,636,758,989]:
    with np.load(H/f'ab2{n}.npz',allow_pickle=False) as z:
        P=z['Q']; M=z['masks'];A=list(map(json.loads,z['meta']))
    ix=sorted(range(len(A)),key=lambda i:(not A[i]['active_changed'],A[i]['ratio']))
    out=[];x=get(n);inc=center(x)[1]
    for i in ix[:4]:
        v,L=lift(P[i],bnd=.005)
        if v is None or L>=inc+.0006:continue
        v=center(v)[0]
        raw=judge((n,_serialize(v)))[1]
        if raw is None:continue
        d=d4(v,x)[0]
        if d<.04 or any(d4(v,j[0])[0]<=.04 for j in out):continue
        row=dict(n=n,label=A[i]['tag'],seed=int(A[i]['k']),index=i,d4=d,raw=raw,deficit=float(raw)-inc,route=A[i]['seed'])
        print(json.dumps(row),flush=True);out.append((v,M[i],row))
    if out:
        q,m,meta=zip(*out);np.savez(H/f'valid{n}.npz',Q=q,masks=m,deficit=[r['deficit'] for r in meta],L=[float(r['raw']) for r in meta],tags=[f'kktflow-{n}-{r["index"]}' for r in meta],meta=[json.dumps(r) for r in meta])
print('done')


