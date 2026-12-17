import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_4\sched',rf'{ROOT}\scratch_astra\gen_2\pipeline']
from shadow import *
from types import SimpleNamespace
from decimal import Decimal as D
import ctypes as c, runner as r
from score_union import split,judge,transport,header
def measure(f,rt,events):
    def y(*args,**kwargs):
        h,k=c.c_void_p(),c.c_void_p()
        for t in (h,k):rt.check(rt.drv.cuEventCreate(c.byref(t),0))
        try:
            rt.check(rt.drv.cuEventRecord(h,None));out=f(*args,**kwargs)
            rt.check(rt.drv.cuEventRecord(k,None));rt.check(rt.drv.cuEventSynchronize(k))
            ms=c.c_float()
            rt.check(rt.drv.cuEventElapsedTime(c.byref(ms),h,k))
            events.append(float(ms.value)/1000.)
            return out
        finally:
            for t in (h,k):rt.check(rt.drv.cuEventDestroy_v2(t))
    return y
def attest(n,path,base):
    txt=path.read_text(encoding='utf8');a=base[0].copy();a[n-1]=txt
    tr=split(transport(header+''.join(x[len(header):] for x in a)))
    assert all(x==y for i,(x,y) in enumerate(zip(tr,base[1]),1) if i!=n)
    old=[D(judge((n,x[n-1]))[1]) for x in base]
    val=[judge((n,b))[1] for b in (txt,transport(txt),tr[n-1])]
    if any(v is None for v in val):return 0.
    vals=list(map(D,val))
    if not (vals[0]<old[0]-D('1e-9') and max(vals[1:])<old[1]-D('1e-9')):return 0.
    return float(min(old[0]-vals[0],old[1]-vals[-1])/D(n).sqrt())
s,base,gs,Ls,tilts=init()
plan=json.loads((here/'schedule.json').read_bytes())
assert s.state['episodes']==plan['episodes'] and base.name==plan['base']
assert not (root/'app/solver.pid').exists() and not (root/'STOP.txt').exists()
r0=json.loads((here/'paired_live/report.json').read_bytes())
win={x['arm']:x['params'] for x in r0 if x['n']==449}
jobs=[dict(n=n,seed=seed,u=None,A='sa_epitaxial_crush',B='memetic_konig_bhpt') for n,seed in [(449,2655),(449,2656),(602,2808),(341,2547)]]
for j in jobs:
    n=j['n']
    assert n in Ls
print('PIN',base.name,plan['episodes'],[j['n'] for j in jobs],flush=True)
if sys.argv[1:]!=['--opt-in-gpu']:sys.exit(0)
out=here/'repeat_live'
out.mkdir(exist_ok=False)
events=[];reports=[]
with r.Guard() as guard:
    import gpu_engine as ge,gpu_runtime as rt
    eng=ge.GPUEngine(r.DATA/'packing_gpu_fire.cu');eng.guard=guard
    ge.launch=measure(ge.launch,rt,events)
    ge._launch_smem=measure(ge._launch_smem,rt,events)
    begin=time.perf_counter()
    for idx,j in enumerate(jobs):
        if time.perf_counter()-begin>42:break
        n=j['n'];seed=j['seed'];L=Ls[n]
        elites=s.load_elites(n)
        near=[eq for d in (1,-1,2,-2,3,-3) for _,eq in s.load_elites(n+d)[:2]]
        local={k:gs[k] for k in range(n-5,n+6)}
        sides={k:Ls[k] for k in local}
        for arm in ('AB' if idx%2==0 else 'BA'):
            op=j[arm];target=out/f'{n}_{seed}_{arm}'; target.mkdir()
            s.rng=np.random.default_rng(seed);params=win[arm].copy()
            eng.rng=np.random.default_rng(seed+100)
            events.clear()
            t0=time.perf_counter()
            vals=eng.run_episode(n,op,params,local,sides,elites,root/'STOP.txt',nbr_elites=near)
            dL,inc_inf,best_inf,best_dist,top,elite_update,reported=vals
            wall=time.perf_counter()-t0;assert events and sum(events)>0
            report=dict(n=n,arm=arm,seed=seed,u=j['u'],op=op,params=params,episode_s=wall,cuda_s=sum(events),launches=len(events),top=len(top),dL=float(dL),d4=float(best_dist),cert_gain=0.,nchecks=0)
            checks=[(q,p,th) for _,q in elite_update for _,p in elites for th in (.055,.065)]
            old=[];new=[]
            st=time.perf_counter()
            old=[sl._basin_dist_d4(q,p)<=th for q,p,th in checks]
            mid=time.perf_counter()
            new=[d4_leq(q,p,th) for q,p,th in checks]
            report.update(old_d4_s=mid-st,new_d4_s=time.perf_counter()-mid,nchecks=len(checks))
            assert old==new
            if top:
                Y=np.stack([i[1] for i in top])
                meta=r.polish(dict(q=Y,source=np.arange(len(Y))),L,target,SimpleNamespace(polish=2,alm=9,ipm=28))
                report['post_s']=meta['post_s'];report['excess']=min(i['safe'][2] for i in meta['polished'])-L
                for f in target.glob('potential*.csv'):
                    txt=base.read_text(encoding='utf8')
                    val=attest(n,f,(split(txt),split(transport(txt))))
                    if val>report['cert_gain']:report.update(cert_gain=val,winning_csv=str(f))
            report.update(wall_s=time.perf_counter()-t0,guard_peak=guard.peak.copy())
            reports.append(report);print('arm',report,flush=True)
            (out/'report.json').write_text(json.dumps(reports,indent=2),encoding='utf8')
    print('DONE',guard.peak,guard.n)

