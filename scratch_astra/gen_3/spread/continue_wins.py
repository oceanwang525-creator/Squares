import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt',rf'{ROOT}\scratch_astra\gen_3\spread']
import numpy as np
import time,json,io
from pathlib import Path
from scipy.optimize import linprog
from score_union import judge,transport,split
import soc, spread
from decimal import Decimal as D
OUT=Path(__file__).resolve().parent
def fastdual(p,L,rad):
    n=len(p); z=np.r_[p.ravel(),0.,0.,L]
    slop=max(7.25*rad,5e-9)
    cs=soc.select(p,0.,0.,L,gap_cut=slop)
    g,J,_=soc.ev(z,n,cs,0.,0.,False); mask=g < slop
    js=J.tocsr()[mask]
    rhs=np.zeros(len(z));rhs[-1]=1.
    opt=linprog(rhs,-js,g[mask]/rad,bounds=(-1.,1.),method='highs-ipm',options={'threads':1,'primal_feasibility_tolerance':2e-9,'dual_feasibility_tolerance':2e-9,'ipm_optimality_tolerance':1e-9,'time_limit':1.5})
    if not opt.success:return fallback(p,L,rad)
    lam=np.zeros(len(g));lam[mask]=-opt.ineqlin.marginals
    _,_,H=soc.ev(z,n,cs,0.,0.,False,lam=lam)
    return z,cs,g,J.tocsr(),H.tocsr(),lam,opt.fun*rad,float(max(abs(rhs-J.T@lam))),opt.x*rad
fallback=soc.dual; soc.dual=fastdual
ns=[int(s) for s in sys.argv[1:]]
rows=soc.read(ns); allrows=split(soc.SRC.read_text(encoding='utf8')); print('EARLY',soc.SRC,ns,flush=True)
for n in ns:
    seed=rows[n]
    outputs=[json.loads(s) for s in (OUT/'wins.jsonl').read_text().splitlines() if json.loads(s)['n']==n]
    if outputs:
        infile=OUT/min(outputs,key=lambda x:max(map(float,x['cert'])))['path']
        q0=soc.pd.read_csv(infile)[['x','y','angle']].to_numpy()
        if soc.norm(q0)[1]<soc.norm(seed)[1]:seed=q0
    p,L=soc.norm(seed);L0=L
    t=time.monotonic();hist=[];saved=0.
    old=[judge((n,b))[1] for b in (allrows[n-1],transport(allrows[n-1]))]
    rad=.006 if n==749 else .00055
    for i in range(20):
        try:q,Lq,b=soc.soc_step(p,L,rad)
        except RuntimeError as ex:print('ERROR',n,ex);break
        hist.append(b)
        if b['accepted']:
            p,L=q,Lq;rad=min(.0065,rad*(1.9 if b['rate']==1 else .78))
            if L0-L-saved>1e-9 and (i==0 or i==4 or i==9):
                win=spread.save(n,p,L0,L0-L,'continue_s%d'%i,old)
                if win:saved=L0-L
            if b['gain']<3e-11:break
        else:rad*=.22
        if rad<1e-7 or time.monotonic()-t>(30 if n==749 else 18):break
    if L0-L-saved>1e-9:spread.save(n,p,L0,L0-L,'continue_final',old)
    z=dict(n=n,L0=L0,L=L,dL=L0-L,trace=hist,elapsed=time.monotonic()-t,src=soc.SRC.name)
    spread.record('continue.jsonl',z)
    print('RESTORE',n,'dL',L0-L,'seconds',z['elapsed'],flush=True)

