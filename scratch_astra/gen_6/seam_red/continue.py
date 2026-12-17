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

import reinsert as ri,soc
reference=root/'optimized-22.065078151074303.csv'
ri.OUT=here
n=449
arms=[('original_basin',here/'trial_449_reproduced_unchanged.csv'),('seam_basin',source)]
results=[]
for tag,path in arms:
    raw=path.read_text('utf8');olds=[D(judge((n,x))[1]) for x in (raw,transport(raw))]
    p=ri.pd.read_csv(StringIO(raw))[['x','y','angle']].to_numpy(copy=True)
    order=np.r_[np.where(np.arange(n)!=7)[0],7]
    q,L=soc.norm(p[order])
    r=.0075;st=time.perf_counter();rows=[]
    for i in range(10):
        if time.perf_counter()-st>=18:break
        try:q,L,t=soc.soc_step(q,L,r)
        except RuntimeError:break
        rows.append(t)
        if t['accepted']:r=min(.012,r*(1.6 if t['rate']>.5 else .93))
        else:r*=.32
        if r<1e-7 or (t['accepted'] and t['gain']<=2e-11):break
    q=q[np.argsort(order)]
    _,_,f=ri.verify(n,q,*olds,tag)
    ans=dict(arm=tag,start_lengths=list(map(str,olds)),after=L,seconds=time.perf_counter()-st,trace=rows,artifact=f)
    if f:
        ans['against_original']=checks(reference,here/f)
        latest=min(((max(D(i) for i in (json.loads(j.read_bytes())['scores'])),j.with_suffix('.csv')) for j in root.glob('optimized-*.json') if j.with_suffix('.csv').is_file()))[1]
        ans['against_latest']=checks(latest,here/f)
    results.append(ans);print('CONT',ans,flush=True)
    (here/'continue.json').write_text(json.dumps(results,indent=2),encoding='utf8')

