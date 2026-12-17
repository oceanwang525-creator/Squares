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
    t=time.monotonic()
    lag={int(x['n']) for x in json.loads((Path(ROOT)/'scratch_astra/gen_2/coord/baseline.json').read_text())['donors'] if int(x['n'])>400 and int(x['n']) not in (449,499)}
    rows=soc.read(lag);allrows=split(soc.SRC.read_text(encoding='utf8'))
    rec=[];hits=set();skip=set()
    for file in ('retry.jsonl','early.jsonl'):
        if (OUT/file).exists():
            for line in (OUT/file).read_text().splitlines():
                if file=='early.jsonl':skip.add(json.loads(line)['n'])
                else:rec.append(json.loads(line))
    seen={r['n'] for r in rec}
    def polish(n,idx):
        t0=time.monotonic()
        q,L=soc.norm(rows[n]); L0=L
        old=[judge((n,b))[1] for b in (allrows[n-1],transport(allrows[n-1]))]
        rad=.0004; hist=[]
        for k in range(8):
            try:q,L,b=soc.soc_step(q,L,rad)
            except RuntimeError as ex:print('POLISHFAIL',n,ex);break
            hist.append(b)
            if b['accepted']:
                rad=min(.007,rad*(2.0 if b['rate']>.6 else .85))
                if b['gain']<3e-11:break
            else:rad*=.2
            if rad<3e-7 or time.monotonic()-t0>13:break
        if L0-L>1e-9:spread.save(n,q,L0,L0-L,'ipm'+str(idx),old)
        z=dict(n=n,L0=L0,L=L,dL=L0-L,trace=hist,elapsed=time.monotonic()-t0,src=soc.SRC.name)
        spread.record('retry_soc.jsonl',z)
        print('RESTORE',n,'dL',L0-L,'seconds',z['elapsed'],flush=True)
    first=True
    while time.monotonic()-t<170:
        lines=(OUT/'first_lag.jsonl').read_text().splitlines()
        current=[]
        for line in lines:
            try:current.append(json.loads(line))
            except ValueError:pass
        failed=[r['n'] for r in current if r['state']!='ok' and r['n'] not in seen]
        for n in failed[:0 if first else 14]:
            q,L=soc.norm(rows[n]);tic=time.monotonic()
            try:
                *_,H,lam,obj,err,d=fastdual(q,L,.0003)
                delta=-obj;dH=delta-.5*d@(H@d);state='ok'
            except RuntimeError as e:
                delta=dH=0.;state=str(e)[:160]
            z=dict(n=n,L=L,delta=delta,dH=dH,state=state,secs=time.monotonic()-tic,src=soc.SRC.name)
            rec.append(z);spread.record('retry.jsonl',z);seen.add(n)
        first=False
        print('RETRY',len(seen),'of',len(current),'elapsed',time.monotonic()-t)
        rank=sorted([(max(x['dH'],x['delta']*.4)/math.sqrt(x['n']),x['n']) for x in rec if x['n'] not in hits and max(x['delta'],x['dH'])>9.e-10],reverse=True)
        if rank:
            for sc,n in rank[:2]:
                polish(n,int(time.monotonic()-t));hits.add(n)
        elif not failed:
            if len(current)==len(lag):break
            # Optional tested subset not strong enough for primary restoration, or wait briefly.
            opts=sorted([(max(x['dH'],x['delta']*.6)/math.sqrt(x['n']),x['n']) for x in current if x['n'] not in (skip|hits) and x['state']=='ok' and max(x['dH'],x['delta'])>1.5e-9],reverse=True)
            if opts:
                n=opts[0][1];polish(n,int(time.monotonic()-t));hits.add(n)
            else:time.sleep(1.5)
    print('RETRY_DONE',len(seen),len(hits),time.monotonic()-t,flush=True)
if __name__=='__main__':main()

