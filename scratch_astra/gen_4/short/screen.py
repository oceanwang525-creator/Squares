import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares';sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt',rf'{ROOT}\scratch_astra\coordinator']
from pathlib import Path
import json, math,time
import soc
from verify_hotdrop import get_best
from score_union import split
import pandas as pd
from io import StringIO
o=Path(ROOT)/'scratch_astra/gen_4/short'
p,meta=get_best();print(p.name,flush=True)
cohort=json.loads(Path('scratch_astra/gen_2/coord/baseline.json').read_text(encoding='utf8'))
ns=[x['n'] for x in cohort['donors'] if 30<=x['n']<=400 and x['n']!=341]+[491,730,810,842,677,962]
raw=split(p.read_text(encoding='utf8'))
prior=[]
for n in ns:
    q,L=soc.norm(pd.read_csv(StringIO(raw[n-1]))[['x','y','angle']].to_numpy())
    w=time.perf_counter()
    try:
        z,cs,g,J,H,lam,rawL,res,d=soc.dual(q,L,.0002)
        pred=-rawL-.5*d@(H@d)
        if not math.isfinite(pred): continue
        prior.append((pred/math.sqrt(n),n,float(pred),float(res),float(time.perf_counter()-w)))
    except Exception as ex:
        print('screen error',n,str(ex),flush=True)
prior.sort(reverse=True)
(o/'screen.json').write_text(json.dumps(dict(source=p.name,screened=len(ns),prior=prior),indent=2),encoding='utf8')
print('SCREEN',len(ns),prior[:12],flush=True)
for _,n,pred,_,_ in prior[:12]:
    if pred<=1e-10: break
    q,L=soc.norm(pd.read_csv(StringIO(raw[n-1]))[['x','y','angle']].to_numpy())
    r=.0002; steps=[]
    for i in range(10):
        try: q,L,res=soc.soc_step(q,L,r)
        except RuntimeError: break
        steps.append(res)
        r=min(.009,r*2.2*res['rate']) if res['accepted'] else r*.1
        if r<2e-7:break
    soc.OUT=o
    f=soc.save(q,max(soc.rect_bbox(pd.read_csv(StringIO(raw[n-1]))[['x','y','angle']].to_numpy())[1:]),'lagfront')
    (o/f'trace-{n}.json').write_text(json.dumps(steps,indent=2),encoding='utf8')

