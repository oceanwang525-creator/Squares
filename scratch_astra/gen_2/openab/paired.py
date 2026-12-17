import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
import runner as r, numpy as np, json, time, ctypes as c, hashlib
from pathlib import Path
from types import SimpleNamespace
from family_bricks import BrickCatalog
from score_union import judge,transport,header
root=Path(ROOT);here=Path(__file__).resolve().parent
base,get=r.incumbent();print('base',base)
def measured_launch(f):
    import gpu_runtime as rt
    curs=[]
    def run(*aa):
        e1,e2=c.c_void_p(),c.c_void_p()
        for ev in [e1,e2]:rt.check(rt.drv.cuEventCreate(c.byref(ev),0))
        try:
            rt.check(rt.drv.cuEventRecord(e1,None))
            v=f(*aa)
            rt.check(rt.drv.cuEventRecord(e2,None))
            rt.check(rt.drv.cuEventSynchronize(e2))
            ms=c.c_float()
            rt.check(rt.drv.cuEventElapsedTime(c.byref(ms),e1,e2));curs.append(float(ms.value)*.001)
            return v
        finally:
            for ev in [e1,e2]: rt.check(rt.drv.cuEventDestroy_v2(ev))
    return run,curs
with r.Guard() as guard:
    import gpu_runtime as rt,gpu_engine as ge,family_gpu as fg
    eng=ge.GPUEngine(r.DATA/'packing_gpu_fire.cu');fam=fg.FamilyGPUEngine()
    eng.guard=fam.thermal=guard
    f=rt.launch
    wrap,times=measured_launch(f)
    for mod in [rt,ge,fg]:
        if getattr(mod,'launch',None) is f:mod.launch=wrap
    cat=BrickCatalog();assert cat.load();bg=cat.oriented_pareto_by_g(include_secondary=True)
    jobs=[]
    for n in [303,499,804,449,636,585,602,341]:
        L=float(r.extent(get(n)));arr=eng.prepare_family_candidates(n,L,bg,cat)
        print('actual families',n,len(arr))
        if len(arr)!=8:continue
        q=np.array([r.pose(a[0]) for a in arr]);m=np.array([a[1] for a in arr],dtype=np.uint8)
        tags=np.array([a[3] for a in arr]);np.savez(here/f'seeds_{n}.npz',q=q,mask=m,tags=tags,L=L)
        jobs.append((n,q,m,tags))
        if len(jobs)>=3:break
    assert len(jobs)>=2
    def run(tag,n,q,m,tags,op,seed,direct=0):
        t0=time.perf_counter();d=here/tag;d.mkdir(exist_ok=False)
        L=float(r.extent(get(n)))
        a=SimpleNamespace(B=192,sa=180000,sprob=.82,crush=3,breathe=1.,opening=op,rng=seed,keep=24,direct=direct,polish=2,ipm=28,alm=9)
        times.clear()
        y,meta=r.run_gpu(eng,fam,guard,q,m,L,get(n),a)
        meta.update(tag=tag,n=n,L=L,seed=seed,incumbent=base.name,opening=op,S=len(q),method=vars(a),cuda_s=sum(times),events=times.copy(),seed_tags=tags.tolist(),seed_hash=hashlib.sha256(q.tobytes()+m.tobytes()).hexdigest(),sa_min=float(np.min(y['sa_cost'])),sa_mean=float(np.mean(y['sa_cost'])),coverage=[int(len(set(y['opening'][y['sa_source']==s]))) for s in range(len(q))])
        assert meta['cuda_s']>0
        np.savez(d/'raw.npz',**y)
        meta.update(r.polish(y,L,d,a))
        meta['excess']=min(rw['safe'][2] for rw in meta['polished'])-L
        meta['wall_s']=time.perf_counter()-t0
        (d/'report.json').write_text(json.dumps(meta,indent=2))
        print('RESULT',tag,'excess',meta['excess'],'event_s',meta['cuda_s'],'coverage',meta['coverage'],'wall_s',meta['wall_s'])
    for j,seed in enumerate([47179,74939]):
        for i,(n,q,m,tags) in enumerate(jobs):
            for op in (['repeat','block'] if (i+j)%2==0 else ['block','repeat']):
                run(f'ab_{n}_{seed}_{op}',n,q,m,tags,op,seed)
    for n in [804,303,401,785]:
        q,m,tags,t=r.load_batch(here.parent/'soft'/f'crystal_{n}.npz')
        run(f'crystal_{n}',n,q,m,tags,'latin',47179,len(q))
print('slot closed')
