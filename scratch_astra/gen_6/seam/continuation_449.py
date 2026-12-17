import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_6\seam']
import reinsert as r
import hashlib,json
from time import process_time
from decimal import Decimal as D
n=449
f=r.OUT/'trial_449_reinsert_0_SOC.csv'
block=f.read_text(encoding='utf8')
base=(D(r.judge((n,block))[1]),D(r.judge((n,r.transport(block)))[1]))
p,L=r.soc.norm(r.pd.read_csv(r.StringIO(block))[['x','y','angle']].to_numpy(copy=True))
t0=process_time(); initial=L; rad=.0075; rec=[]
for i in range(24):
    if process_time()-t0>14:break
    try:
        q,c,step=r.soc.soc_step(p,L,rad)
    except RuntimeError as e:
        rec.append(str(e));break
    rec.append(step)
    print(i,rad,L-c,step,flush=True)
    if step['accepted']:
        p,L=q,c
        rad=min(.015,rad*2*step['rate'])
    else:
        rad*=.25
    if rad<1e-7:break
gain,modes,path=r.verify(n,p,*base,'continuation')
summary=dict(baseline=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),gain=str(gain),modes=modes,artifact=path,trace=rec,cpu=process_time()-t0)
(r.OUT/'continuation_449.json').write_text(json.dumps(summary,indent=2))
print('DECISION',summary,flush=True)

