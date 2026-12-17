import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
from decimal import Decimal as D
import csv,io,numpy as np
from scipy.spatial import cKDTree
from verify_hotdrop import get_best
from merge_contact_opt import extent
from score_union import split,transport,judge,header
from family_polish import free_slp_polish,fixed_angle_lp_repair
from time import perf_counter
n=500
p,m=get_best()
raw=p.read_text(encoding='utf-8'); block=split(raw)[n-1]
old=[judge((n,b))[1] for b in (block,split(transport(raw))[n-1])]
assert all(old)
data=list(csv.DictReader(io.StringIO(block)))
q=np.asarray([[float(row[k]) for k in ('x','y','angle')] for row in data])
q[:,:2]-=q[:,:2].mean(0)
def repair(p):
    p=p.copy()
    x,y,a=p.T
    c,s=np.cos(a),np.sin(a)
    i,j=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray').T
    co=c[i]*c[j]+s[i]*s[j]
    si=s[i]*c[j]-c[i]*s[j]
    radius=.5*(1+abs(co)+abs(si))
    dx=x[j]-x[i];dy=y[j]-y[i]
    d=np.maximum.reduce([abs(dx*c[i]+dy*s[i]),abs(dy*c[i]-dx*s[i]),abs(dx*c[j]+dy*s[j]),abs(dy*c[j]-dx*s[j])])
    gap=(d-radius).min(initial=0.)
    if gap<0:
        if (d==0).any():return float('inf'),p
        p[:,:2]*=((radius+1e-12)/d).max(initial=1.)
    return float(extent(p)),p

t=perf_counter()
qlp=fixed_angle_lp_repair(q,.035)
_,qslp=free_slp_polish(q,iters=22,trust0=.014)
trials=sorted((repair(v) for v in (q,qlp,qslp) if v is not None),key=lambda v:v[0])
print('incumbent',p.name,old,'best float',trials[0][0],'elapsed',perf_counter()-t,flush=True)
for _,x in trials:
    x=x.copy()
    x[:,:2]*=1+4e-12
    b=header+''.join(f'{n*(n-1)//2+k},{n},{k},{a!r},{c!r},{h!r}\n' for k,(a,c,h) in enumerate(x.tolist()))
    got=[judge((n,b))[1],judge((n,transport(b)))[1]]
    print('local dual',got,flush=True)
    if all(got) and all(D(v)<D(o)-D("1e-9") for v,o in zip(got,old)):
        fname=Path(__file__).with_name('candidate-n500-reproduced.csv')
        with fname.open('x',encoding='utf-8',newline='\n') as f: f.write(b)
        print('staged',fname.name,flush=True);break