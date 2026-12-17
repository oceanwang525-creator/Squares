import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_6\seam',rf'{ROOT}\scratch_astra\gen_2\kkt']
from pathlib import Path
from decimal import Decimal as D
import hashlib,json,csv,time,numpy as np
from io import StringIO
from score_union import split,transport,judge,header,key
root=Path(ROOT);here=Path(__file__).resolve().parent
source=root/'scratch_astra/gen_6/seam/trial_449_reinsert_0_SOC.csv'
n=449
def checks(file,candidate):
    old=file.read_bytes();m=json.loads(file.with_suffix('.json').read_bytes())
    assert m['valid']==[1000,1000] and m['sha256']==hashlib.sha256(old).hexdigest()
    old=old.decode('utf8');blocks=split(old);tb=split(transport(old))
    trial=candidate.read_text('utf8')
    assert len(list(csv.DictReader(StringIO(trial))))==n
    cmp=blocks.copy();cmp[n-1]=trial
    tt=split(transport(header+''.join(c[len(header):] for c in cmp)))
    assert all(x==y for k,(x,y) in enumerate(zip(tb,tt),1) if k!=n)
    ld=[judge((n,p))[1] for p in (blocks[n-1],tb[n-1])]
    cs=[judge((n,p))[1] for p in (trial,transport(trial),tt[n-1])]
    if any(s is None for s in cs):raise RuntimeError(cs)
    dg=[D(ld[0])-D(cs[0]), D(ld[1])-D(cs[1]),D(ld[1])-D(cs[2])]
    normalized=[dg[0]/D(n).sqrt(),dg[-1]/D(n).sqrt()]
    return dict(baseline=file.name,before=ld,trial=cs,side_delta=list(map(str,dg)),score_delta=list(map(str,normalized)),expected_worst=str(max(D(s)-a for s,a in zip(m['scores'],normalized))),candidate_sha=hashlib.sha256(candidate.read_bytes()).hexdigest())
base=root/'optimized-22.065078151074303.csv'
valid=checks(base,source);print('VERIFIED',valid,flush=True)
(here/'verified_source.json').write_text(json.dumps(valid,indent=2),encoding='utf8')
if '--verify-only' in sys.argv:sys.exit(0)
import reinsert as ri,soc
raw=base.read_text(encoding='utf8');p=ri.pd.read_csv(StringIO(split(raw)[n-1]))[['x','y','angle']].to_numpy(copy=True)
p,L=soc.norm(p)
ri.OUT=here
t0=time.perf_counter()
seeds,direct,count=ri.seeds(p,L,n,time.process_time()+3.)
tseed=time.perf_counter()-t0
chosen=min(seeds,key=lambda e:(e[0],e[1]));assert chosen[3]==(7,)
other=next(e for e in direct if e[3:5]==chosen[3:5])
rows=[]
for tag,ent in [('reinsert',chosen),('fixed_center',other),('unchanged',(float(soc.sat_max_overlap(p)),0.,p,chosen[3],chosen[4],p[np.array(chosen[3])]))]:
    st=time.perf_counter()
    v,err,q,ii,aa,move=ent
    perm=np.array([k for k in range(n) if k not in ii]+list(ii))
    q=q[perm]
    data=[]
    def snap(stage,u):
        x,a=soc.norm(u);data.append((stage,a,float(soc.sat_max_overlap(x)),x));return x,a
    q,L1=snap('ALM',ri._alm_prepolish(q,L,outer_iters=6,inner_iters=70))
    _,returned=ri.ipm_exact_hessian_polish(q,max_iters=22,do_buckling=False)
    q,L2=snap('IPM',returned)
    stepinfo=[]
    for rr in (.003,.005,.005):
        if L2>=L+1e-3:break
        q,L2,tr=soc.soc_step(q,L2,rr);stepinfo.append(tr)
        if not tr['accepted']:break
        q,L2=snap('SOC',q)
    stage,bs,bv,win=min(data,key=lambda x:x[1]);win=win[np.argsort(perm)]
    drift=((win[ii[0],2]-p[ii[0],2]+np.pi/4)%(np.pi/2)-np.pi/4)
    cert,pair,f=ri.verify(n,win,*map(D,valid['before']),f'reproduced_{tag}')
    row=dict(tag=tag,motif=ii,shift=float(np.max(abs(np.asarray(move)[:,:2]-p[np.array(ii),:2]))),radians_change=float(drift),seed_overlap=v,seconds=time.perf_counter()-st,final_side=bs,stage=stage,stages=[x[:3] for x in data],local_dual=pair,strict_gain=str(cert),artifact=f,trace=stepinfo)
    if f:
        row['cert']=checks(base,here/f)
        row['identical']=source.read_bytes()==(here/f).read_bytes()
    rows.append(row);print('REPLAY',row,flush=True)
(here/'reproduced.json').write_text(json.dumps(dict(tseed=tseed,nseeds=len(seeds),nmotifs=count,arms=rows),indent=2),encoding='utf8')

