import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
from pathlib import Path
from decimal import Decimal as D
from io import StringIO
import hashlib,json,time
import numpy as np
import pandas as pd
import soc
from score_union import judge,transport,split
from corner_soc import _serialize,_certify
from corner_soc_sparse import run_sparse_soc
from long_ipm import _alm_prepolish
from sqp_ipm_polish import ipm_exact_hessian_polish
from family_bricks import sat_max_overlap
n=451
here=Path(__file__).resolve().parent
root=Path(ROOT)
source=root/'optimized-22.065069244871364.csv'
old_file=here.parent/'451.json'
ref=json.loads(old_file.read_bytes())
r=next(x for x in ref['arm_records'] if x['arm']=='fixed_center' and x['motif']==[415])
p=source.read_bytes();sha=hashlib.sha256(p).hexdigest()
assert sha==json.loads(source.with_suffix('.json').read_bytes())['sha256']
raw=p.decode('utf8');base=(split(raw),split(transport(raw)))
q=pd.read_csv(StringIO(base[0][n-1]))[['x','y','angle']].to_numpy(copy=True)
q,side=soc.norm(q)
q0=q.copy();q0[415,2]=0.
perm=np.array([i for i in range(n) if i!=415]+[415]);inv=np.argsort(perm)
q0=q0[perm]
q0,l=soc.norm(_alm_prepolish(q0,side,outer_iters=6,inner_iters=70))
_,q0=ipm_exact_hessian_polish(q0,max_iters=22,do_buckling=False);q0,l=soc.norm(q0)
stages=[l]
for radius in (.003,.005,.005):
    q0,l,trace=soc.soc_step(q0,l,radius);stages.append(float(l))
    if not trace.get('accepted'):break
assert abs(l-r['side'])<=1.e-10,(l,r['side'])
q0=q0[inv]
txt=_serialize(q0)
(here/'451_seed_fixed_center.csv').write_bytes(txt.encode())
print('REPRODUCED',src:=source.name,sha,'stages',stages,'seed overlap',sat_max_overlap(q0),'seed raw / transport', [judge((n,b))[1] for b in (txt,transport(txt))],flush=True)
for label,arr in (('unchanged',q),('fixed_center',q0)):
    for eng,radius in (('ds-control',.0002),('ipm',.0004)):
        start=time.monotonic();ct=time.process_time()
        trace={}
        v=run_sparse_soc(arr,steps=8,budget=6.5,initial_radius=radius,engine=eng,trace=trace)
        elapsed=time.monotonic()-start;cpu=time.process_time()-ct
        outson={'seed':label,'solver':eng,'radius':radius,'source':source.name,'cpu_seconds':cpu,'wall_search':elapsed,'metrics':trace}
        if v is not None:
            txt=_serialize(v)
            name=f'451_{label}_{eng}.csv'
            (here/name).write_bytes(txt.encode())
            outson.update(artifact=name,side=soc.norm(v)[1],side_delta=soc.norm(arr)[1]-soc.norm(v)[1])
            before=[D(judge((n,b[n-1]))[1]) for b in base]
            vals=[judge((n,t))[1] for t in (txt,transport(txt))]
            outson.update(standalone=vals,margin=min(float(a-D(b)) for a,b in zip(before,vals)) if all(vals) else None,
                retained_theta=float(abs((v[415,2]-q[415,2]+np.pi/4)%(np.pi/2)-np.pi/4)))
            if outson.get('margin') and outson['margin']>1e-9:
                proof=_certify(base,n,v)
                if proof:outson['full_win']=proof[1]
        print(json.dumps(outson),flush=True)
        with (here/'replay.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(outson)+'\n')
