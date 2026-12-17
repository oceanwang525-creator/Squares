import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
from pathlib import Path
import hashlib,json,csv,io
from decimal import Decimal as D
import numpy as np
from score_union import judge,transport,key,split,header,mp
from soc import norm,dual,ev
from family_bricks import sat_max_overlap
import time
import soc
from sqp_ipm_polish import ipm_exact_hessian_polish as ipm
from family_bricks import rect_bbox
red=Path(ROOT)/'scratch_astra/gen_2/red'
sig={'soc':key(Path(soc.__file__).read_text(encoding='utf8')),'ipm':key((Path(ROOT)/'.public-merge-inputs/sqp_ipm_polish.py').read_text(encoding='utf8'))}
base=Path(ROOT)/'optimized-22.065090033194635.csv'
info=json.loads(base.with_suffix('.json').read_bytes())
raw=base.read_bytes()
assert hashlib.sha256(raw).hexdigest()==info['sha256']
modes=[split(raw.decode()),split(transport(raw.decode()))]
cands=modes[0].copy()
for n in (341,449): cands[n-1]=(Path('scratch_astra/gen_2/kkt')/f'trial_{n}_best.csv').read_text(encoding='utf8')
roundtripped=split(transport(header+''.join(s[len(header):] for s in cands)))
assert all(key(x)==key(y) for i,(x,y) in enumerate(zip(modes[1],roundtripped),1) if i not in (341,449))
result={'sig':sig,'freeze':base.name,'sha256':info['sha256'],'rows':{}}
sums=list(map(D, info['scores']))
for n in (341,449):
 old=[D(judge((n,m[n-1]))[1]) for m in modes]
 new=[D(judge((n,b))[1]) for b in (cands[n-1],roundtripped[n-1],transport(cands[n-1]))]
 assert new[0]<old[0]-D('1e-9') and max(new[1:])<old[1]-D('1e-9')
 print(n,old,new,'gain',[(a-b)/D(n).sqrt() for a,b in zip(old,new)])
 sums=[x-(a-b)/D(n).sqrt() for x,a,b in zip(sums,old,new)]
 def arr(text):return np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(text))])
 q=arr(cands[n-1]); assert np.isfinite(q).all() and q.shape==(n,3)
 p,L=norm(arr(modes[0][n-1])); print('maxpenetration',sat_max_overlap(q))
 z,c,g,J,H,lam,obj,err,d=dual(p,L)
 print('lam.min',min(lam), 'count negative',sum(lam<0),'J.shape',J.shape,'H.shape',H.shape, 'expected',len(g),3*n+3)
 v=np.random.default_rng(341).uniform(-1,1,len(z));h=3e-6
 gp,Jp,_=ev(z+h*v,n,c,0.,0.,False); gm,Jm,_=ev(z-h*v,n,c,0.,0.,False)
 deJ=max(abs((gp-gm)/(2*h)-J@v));deH=max(abs(-((Jp-Jm).T@lam)/(2*h)-H@v))
 assert deJ < 1e-7 and deH < 1e-7 and min(lam)>-1.5e-9
 rec={'old':list(map(str,old)),'joint':list(map(str,new)),'candidate_sha':key(cands[n-1]),'J_error':float(deJ),'H_error':float(deH),'min_lam':float(min(lam)),'dual_err':float(err)}
 result['rows'][n]=rec
 print('J/H nnz',J.nnz,H.nnz,'derivative errors',max(abs((gp-gm)/(2*h)-J@v)),max(abs(-((Jp-Jm).T@lam)/(2*h)-H@v)),'dual norm',err)
print('projected only',sums)

result['projected']=list(map(str,sums))
def emit():
    (red/'ab_result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
emit()
def render(q):
    return header+''.join(f'{n*(n-1)//2+i},{n},{i},{repr(float(x))},{repr(float(y))},{repr(float(a))}\n' for i,(x,y,a) in enumerate(q))
def score(q,L0,label,t):
    elapsed=time.perf_counter()-t
    q,L=soc.check(q)
    text=render(q); v=[judge((n,s))[1] for s in (text,transport(text))]
    outcome={'time_s':elapsed,'local_only':v,'gain_vs_frozen':str(L0-max(map(D,v))) if all(v) else None, 'key':key(text),'matches_prechecked':key(text)==result['rows'][n]['candidate_sha']}
    print(n,label,outcome,flush=True)
    result['rows'][n][label]=outcome;emit()
for n in (341,449):
    p,L=norm(arr(modes[0][n-1])); old=min(map(D,result['rows'][n]['old']))
    t=time.perf_counter()
    _,qi=ipm(p.copy(),max_iters=28,do_buckling=True)
    score(qi,old,'v13_ipm_28',t)
    t=time.perf_counter()
    z,c,g,J,H,lam,obj,err,d=dual(p,L)
    qa,La=norm(p+d[:-3].reshape(n,3))
    score(qa,old,'slp_linear_trial',t)
    t=time.perf_counter()
    r=2e-4
    for k in range(12):
        p,L,b=soc.soc_step(p,L,r)
        if k==0: 
            ii=time.perf_counter()
            score(p,old,'soc_first',t)
            t+=time.perf_counter()-ii
        if b['accepted']:
            r=min(.009,r*2.2*b['rate'])
            if b['gain']<4e-11: break
        else: r*=.1
        if r<2e-7: break
    score(p,old,'soc_full',t)
    assert result['rows'][n]['soc_full']['matches_prechecked']
print('Both SOC runs reproduce the simultaneous exact full replacement.',flush=True)

