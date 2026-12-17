import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt',rf'{ROOT}\scratch_astra\gen_3\spread']
import numpy as np
import time,json,math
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


def main():
    rawlist=lambda name:[json.loads(s) for s in (OUT/name).read_text().splitlines()] if (OUT/name).exists() else []
    all0=rawlist('first_lag.jsonl')
    first={r['n']:r for r in all0+rawlist('retry.jsonl')+rawlist('backfill.jsonl')}
    ns=[n for n,r in first.items() if r['state']!='ok']
    print('BACKFILL',len(ns),ns)
    t=time.monotonic()
    rows=soc.read(list(first));allrows=split(soc.SRC.read_text(encoding='utf8'))
    for n in ns:
        q,L=soc.norm(rows[n]);tic=time.monotonic()
        try:
            *_,H,lam,obj,err,d=fastdual(q,L,.00024)
            delta=-obj;dH=delta-.5*d@(H@d);state='ok'
        except RuntimeError as e:
            delta=dH=0.;state=str(e)[:160]
        z=dict(n=n,L=L,delta=delta,dH=dH,state=state,secs=time.monotonic()-tic,src=soc.SRC.name)
        spread.record('backfill.jsonl',z)
        first[n]=z
    print('SCREEN',len(first),sum(x['state']=='ok' for x in first.values()),time.monotonic()-t)
    done={r['n'] for r in rawlist('wins.jsonl')+rawlist('matched.jsonl')}|{920,706,915}
    rank=sorted([(max(x['dH'],x['delta']*.4)/math.sqrt(x['n']),x['n']) for x in first.values() if x['n'] not in done and max(x['delta'],x['dH'])>1.e-9],reverse=True)
    print('TOP',rank[:12])
    for _,n in rank[:1]:
        if time.monotonic()-t>24:break
        q,L=soc.norm(rows[n]); L0=L
        old=[judge((n,b))[1] for b in (allrows[n-1],transport(allrows[n-1]))]
        rad=.00029; hist=[];t0=time.monotonic()
        for k in range(6):
            try:q,L,b=soc.soc_step(q,L,rad)
            except RuntimeError as ex:print('POLISHFAIL',n,ex);break
            hist.append(b)
            if b['accepted']:
                rad=min(.0065,rad*(2.1 if b['rate']>.6 else .84))
                if b['gain']<3e-11:break
            else:rad*=.21
            if rad<3e-7 or time.monotonic()-t0>11:break
        if L0-L>1e-9:spread.save(n,q,L0,L0-L,'bf',old)
        z=dict(n=n,L0=L0,L=L,dL=L0-L,trace=hist,elapsed=time.monotonic()-t0,src=soc.SRC.name)
        spread.record('bf_soc.jsonl',z)
        print('BF_RESTORE',n,'dL',L0-L,'seconds',z['elapsed'],flush=True)
if __name__=='__main__':main()

