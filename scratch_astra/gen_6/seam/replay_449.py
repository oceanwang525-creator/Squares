import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_6\seam']
import reinsert as r
import hashlib
import json
from time import process_time
import numpy as np
from decimal import Decimal as D
n=449
t0=process_time()
raw=r.SRC.read_text(encoding='utf8')
block=r.split(raw)[n-1]
base=(D(r.judge((n,block))[1]),D(r.judge((n,r.transport(block)))[1]))
p,L=r.soc.norm(r.pd.read_csv(r.StringIO(block))[['x','y','angle']].to_numpy(copy=True))
c,tree,load,ids,theta=r.contacts(p,L);i=7
assert i in ids and c[i]!=0
a=r.best_insert(p,L,tree,i,{i},0.)
choices=[]
for e,m in a:
    q=p.copy();q[i]=m
    choices.append((r.soc.sat_max_overlap(q),float(e),q))
seed=min(choices,key=lambda x:x[:2])[2]
fixed=p.copy();fixed[i,2]=0.
perm=np.r_[np.arange(n)[np.arange(n)!=i],i]
inv=np.argsort(perm)
out=[]
for tag,q in [('reinsert',seed),('fixed',fixed)]:
    t=process_time()
    q0=q[perm]
    p1,L1=r.soc.norm(r._alm_prepolish(q0,L,outer_iters=6,inner_iters=70))
    candidates=[(L1,p1)]
    g,p2=r.ipm_exact_hessian_polish(p1,max_iters=22,do_buckling=False)
    p2,L2=r.soc.norm(p2);candidates.append((L2,p2))
    for rad in (.003,.005,.005):
        if L2>=L+.001:break
        p3,L3,step=r.soc.soc_step(p2,L2,rad)
        candidates.append((L3,p3))
        if not step.get('accepted'):break
        p2,L2=p3,L3
    side,best=min(candidates,key=lambda x:x[0])
    qf, side=r.soc.check(best[inv])
    s=r.header+''.join('%d,%d,%d,%s,%s,%s\n'%(n*(n-1)//2+j,n,j,*(repr(float(x)) for x in row)) for j,row in enumerate(qf))
    scores=[r.judge((n,s))[1],r.judge((n,r.transport(s)))[1]]
    assert all(scores)
    h=hashlib.sha256(s.encode()).hexdigest()
    expected=r.OUT/'trial_449_reinsert_0_SOC.csv'
    original=hashlib.sha256(expected.read_bytes()).hexdigest()
    a=dict(arm=tag,cpu_s=process_time()-t,seed_max_sat=float(r.soc.sat_max_overlap(q)),candidate= scores,delta=[str(x-D(y)) for x,y in zip(base,scores)],sha256=h,candidate_match=(h==original),stage_side=[x[0] for x in candidates],retained_rotation=float(np.abs(r.wrapped(qf[i,2]-p[i,2]))))
    out.append(a);print(a,flush=True)
audit=dict(verified_baseline_path=r.SRC.name,verified_baseline_sha256=hashlib.sha256(r.SRC.read_bytes()).hexdigest(),slot_zero_index=7,seed_offset=(seed[i,:2]-p[i,:2]).tolist(),loaded_contact=float(load[i]),incident_neighbors=len(set(tree.query_ball_point(p[i,:2],2.3))-{i}),base=[str(x) for x in base],cpu_s=process_time()-t0,result=out)
(r.OUT/'replay_449.json').write_text(json.dumps(audit,indent=2))
print('AUDIT',audit,flush=True)

