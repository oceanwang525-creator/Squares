import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
import time,json,math,argparse,hashlib,warnings
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import soc
from score_union import header,judge,transport,split
from decimal import Decimal as D
OUT=Path(__file__).resolve().parent
def record(name,item):
    with (OUT/name).open('a',encoding='utf8') as fp:fp.write(json.dumps(item)+'\n')
def first(q,L,r=.00030):
    n=len(q);z=np.r_[q.ravel(),0.,0.,L]
    cs=soc.select(q,0,0,L,gap_cut=.0022)
    g,J,_=soc.ev(z,n,cs,0.,0.,False)
    mask=g<6*r
    J=J.tocsr()[mask];g=g[mask]
    vec=np.zeros(len(z));vec[-1]=1.
    op=linprog(vec,-J,g/r,bounds=(-1.,1.),method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'time_limit':1.25})
    if not op.success:return 0,0,'failed'
    d=op.x*r
    lam=np.zeros(len(mask));lam[mask]=-op.ineqlin.marginals
    _,_,H=soc.ev(z,n,cs,0.,0.,False,lam=lam)
    return float(-op.fun*r),float(-op.fun*r-.5*d@(H@d)),'ok'
def save(n,q,b0,gain,tag,old):
    q,L=soc.check(q)
    s=header+''.join('%d,%d,%d,%s,%s,%s\n'%(n*(n-1)//2+i,n,i,repr(float(x)),repr(float(y)),repr(float(a))) for i,(x,y,a) in enumerate(q))
    scores=[judge((n,x))[1] for x in (s,transport(s))]
    if not all(scores):return None
    delta=min(D(a)-D(b) for a,b in zip(old,scores))
    if delta <= D('1e-9'):return None
    fname='soc_%d_%s_%s.csv'%(n,tag,hashlib.sha256(s.encode()).hexdigest()[:10])
    (OUT/fname).write_bytes(s.encode())
    x=dict(n=n,dL=float(delta),gain=float(delta/D(n).sqrt()),path=fname,src=soc.SRC.name,old=old,cert=scores)
    record('wins.jsonl',x);print('WIN',x,flush=True);return x
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--iters',type=int,default=10)
    ap.add_argument('--budget',type=float,default=180)
    ap.add_argument('--skip',type=int,default=0)
    ap.add_argument('--take',type=int,default=200)
    ap.add_argument('--min',type=int,default=401)
    ap.add_argument('--max',type=int,default=1000)
    ap.add_argument('--tag',default='lag')
    ap.add_argument('--frontier',action='store_true')
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    t=time.monotonic()
    groups=json.loads((Path(ROOT)/'scratch_astra/gen_2/coord/baseline.json').read_text())['donors'];lag=[j['n'] for j in groups]
    ns=[n for n in (lag if not a.frontier else sorted(set(range(1,1001))-set(lag))) if a.min<=n<=a.max and n not in (449,499)]
    print('SOURCE',soc.SRC.name,'GROUPS',len(ns),'tag',a.tag)
    rows=soc.read(ns);allrows=split(soc.SRC.read_text(encoding='utf8'))
    candidates=[]
    checked={}
    if a.resume and (OUT/f'first_{a.tag}.jsonl').is_file():
        checked={r['n']:r for r in map(json.loads,(OUT/f'first_{a.tag}.jsonl').read_text().splitlines())}
    for j,n in enumerate(ns):
        q,L=soc.norm(rows[n])
        if n in checked and abs(checked[n]['L']-L)<1e-12:
            z=checked[n]
        else:
            tic=time.monotonic()
            d,p,ok=first(q,L)
            z=dict(n=n,L=L,delta=d,dH=p,state=ok,secs=time.monotonic()-tic,src=soc.SRC.name)
            record(f'first_{a.tag}.jsonl',z)
        if max(z['delta'],z['dH'])>1.8e-10:candidates.append((max(z['dH'],z['delta']*.35)/math.sqrt(n),n,z['delta'],z['dH']))
        if j%25==24:print('SCREEN',j+1,'elapsed',round(time.monotonic()-t,1),'top',sorted(candidates,reverse=True)[:4])
    top=sorted(candidates,reverse=True)
    print('FULLSCREEN',len(ns),len(top),round(time.monotonic()-t,1),top[:15])
    (OUT/f'rank_{a.tag}.json').write_text(json.dumps(top,indent=2))
    soc.OUT=OUT
    for _,n,d,p in top[a.skip:a.skip+a.take]:
        if time.monotonic()-t>a.budget:break
        q,L=soc.norm(rows[n]);b0=L
        old=[judge((n,b))[1] for b in (allrows[n-1],transport(allrows[n-1]))]
        rad=.0003;hist=[];tic=time.monotonic()
        for k in range(a.iters):
            try:q,L,rec=soc.soc_step(q,L,rad)
            except RuntimeError as ex:print('LP_FAILURE',n,k,ex);break
            hist.append(rec)
            if rec['accepted']:
                rad=min(.008,rad*2.2*rec['rate'])
                if rec['gain']<5e-11:break
            else:rad*=.18
            if rad<5.e-7 or time.monotonic()-tic>18:break
        z=dict(n=n,L0=b0,L=L,dL=b0-L,trace=hist,elapsed=time.monotonic()-tic,src=soc.SRC.name)
        record('restoration.jsonl',z);print('RESTORE',n,'dL',b0-L,'seconds',z['elapsed'],flush=True)
        if b0-L>1e-9:save(n,q,b0,b0-L,a.tag,old)
    print('DONE',time.monotonic()-t,flush=True)
if __name__=='__main__':main()

