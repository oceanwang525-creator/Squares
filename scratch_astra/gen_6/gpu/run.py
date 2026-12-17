import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
import numpy as np
from decimal import Decimal as D
from pathlib import Path
import json,hashlib,time,ctypes as c
from types import SimpleNamespace
import runner as r
from run import load_incumbents
from score_union import judge,split,transport,header
from self_learner import SelfLearner
root=Path(ROOT);here=Path(__file__).resolve().parent
file=root/'optimized-22.065078151074303.csv'
if not file.exists(): raise FileNotFoundError(file)
raw=file.read_bytes();meta=json.loads(file.with_suffix('.json').read_bytes())
assert hashlib.sha256(raw).hexdigest()==meta['sha256']
assert not (root/'app/solver.pid').exists() and not (root/'STOP.txt').exists()
gs,Ls,tilts=load_incumbents(file)
txt=raw.decode('utf8')
base=(split(txt),split(transport(txt)))
def measures(f,rt,events):
    def wrapped(*a,**k):
        h,t=c.c_void_p(),c.c_void_p()
        for q in (h,t):rt.check(rt.drv.cuEventCreate(c.byref(q),0))
        try:
            rt.check(rt.drv.cuEventRecord(h,None));out=f(*a,**k)
            rt.check(rt.drv.cuEventRecord(t,None));rt.check(rt.drv.cuEventSynchronize(t))
            s=c.c_float();rt.check(rt.drv.cuEventElapsedTime(c.byref(s),h,t))
            events.append(float(s.value)*.001);return out
        finally:
            for q in (h,t):rt.check(rt.drv.cuEventDestroy_v2(q))
    return wrapped
def certify(n,path):
    a=path.read_text(encoding='utf8')
    old=[D(judge((n,x[n-1]))[1]) for x in base]
    cand=[judge((n,x))[1] for x in (a,transport(a))]
    if any(x is None for x in cand) or any(D(q)>=o-D('1e-9') for q,o in zip(cand,old)):return None
    b=base[0].copy();b[n-1]=a
    t=split(transport(header+''.join(x[len(header):] for x in b)))
    assert all(x==y for i,(x,y) in enumerate(zip(t,base[1]),1) if i!=n)
    v=judge((n,t[n-1]))[1]
    if v is None or D(v)>=old[1]-D('1e-9'):return None
    delta=min(old[0]-D(cand[0]),old[1]-D(v))
    return dict(lengths=[str(q) for q in [*cand,v]],raw_position=str(path),side=str(delta),gain=str(delta/D(n).sqrt()))
sched=json.loads((root/'scratch_astra/gen_4/sched/paired_live/report.json').read_bytes())
p={a['op']:a['params'] for a in sched if a['n']==449}
s=SelfLearner.__new__(SelfLearner);s.elite_dir=root/'.elite_archive'
jobs=[(636,18641),(530,14207),(706,24983),(863,19633),(587,14809),(937,19081),(499,17823),(602,17347),(341,16599)]
reports=[];events=[]
st=time.perf_counter()
with r.Guard() as g:
    import gpu_engine as E,gpu_runtime as R
    e=E.GPUEngine(r.DATA/'packing_gpu_fire.cu');e.guard=g
    E.launch=measures(E.launch,R,events);E._launch_smem=measures(E._launch_smem,R,events)
    for i,(n,seed) in enumerate(jobs):
        if time.perf_counter()-st>=72.: break
        L=Ls[n];elite=s.load_elites(n)
        gs0={k:gs[k] for k in range(n-5,n+7)};Ls0={k:Ls[k] for k in gs0}
        nbs=[a for d in (1,-1,2,-2,3,-3,4,-4,5,-5) for _,a in s.load_elites(n+d)[:2]]
        for op in (list(p) if i%2==0 else list(p)[::-1]):
            dest=here/f'{n}-{seed}-{op}';dest.mkdir(exist_ok=False)
            t0=time.perf_counter();events.clear()
            e.rng=np.random.default_rng(seed)
            dL,inc,best,d4,top,el,spent=e.run_episode(n,op,p[op],gs0,Ls0,elite,root/'STOP.txt',nbr_elites=nbs)
            report=dict(n=n,op=op,L=L,seed=seed,cuda_s=sum(events),launches=len(events),episode_s=time.perf_counter()-t0,dL=float(dL),raw_deficit=float(best)-L,d4=float(d4),safe=None,wins=[])
            if top:
                qs=np.stack([x[1] for x in top])
                np.savez_compressed(dest/'raw.npz',q=qs,L=L)
                m=r.polish(dict(q=qs,source=np.arange(len(qs))),L,dest,SimpleNamespace(polish=min(3,len(qs)),alm=9,ipm=28))
                report['safe']=min(x['safe'][2] for x in m['polished'])-L
                for f in dest.glob('potential-*.csv'):
                    res=certify(n,f)
                    if res:
                        report['wins'].append(res);print('WIN',n,op,res,flush=True)
            report.update(wall_s=time.perf_counter()-t0,peak=g.peak.copy())
            reports.append(report)
            (here/'report.json').write_text(json.dumps(reports,indent=2),encoding='utf8')
            print('ARM',n,op,'cuda',round(report['cuda_s'],4),'total',round(report['wall_s'],3),'safe',report['safe'],'peak',g.peak,flush=True)
print('DONE',len(reports),'elapsed',time.perf_counter()-st)

