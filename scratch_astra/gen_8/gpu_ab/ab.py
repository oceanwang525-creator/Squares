import os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
from pathlib import Path
import time, json, inspect, textwrap, subprocess
import numpy as np
import runner as r
here=Path(__file__).resolve().parent
r.GEN=here
src=here.parents[1]/'gen_7'/'anchor'
base,get=r.incumbent()
def trials(eng,fam,g,ge):
    code=textwrap.dedent(inspect.getsource(ge.GPUEngine._run_family_brick_melt_op))
    assert code.count('(b % 8)')==1
    code=code.replace('except Exception:\n','except Exception:\n        raise\n')
    assert '        raise\n' in code
    for n,seed in ((804,87503),(303,94389),(499,18373),(641,91435)):
        start=get(n); L=float(r.extent(start)); z=np.load(src/('DK641.npz' if n==641 else f"saw{'DK' if n==303 else 'seed'}{n}.npz"),allow_pickle=False)
        pre=[]
        for ix in [0,1,2,3,4,5,2,5]:
            j=ix%len(z['P'])
            p=z['P'][j].copy()
            if len(pre)>=6:
                p[:,0]=z['L'][j]-p[:,0]
                p[:,2]*=-1
            a=np.abs(p[:,2]);ang=float(np.median(a[a>.05])) if (a>.05).any() else .46
            pre.append((p,z['masks'][j].astype(np.uint8),ang,j))
        assert len(pre)==8 and all(x[0].shape==(n,3) for x in pre)
        for arm in ('legacy','dealias'):
            variant=code if arm=='legacy' else code.replace('(b % 8)','((b // n_sd) % 8)')
            ns={}
            exec(compile(variant,'<validated-family-'+arm+'>','exec'),ge.__dict__,ns)
            run=ns['_run_family_brick_melt_op']
            eng.rng=np.random.default_rng(seed);fam.rng=np.random.default_rng(seed+1)
            widths=[]
            raw_sa=fam.run_sa_rect
            def audited(*args,**kw):
                widths.append(np.asarray(args[1],float))
                return raw_sa(*args,**kw)
            fam.run_sa_rect=audited
            t=time.monotonic();g.check()
            try: result=run(eng,n,start,L,{'breathe':.045},{n:start},{n:L},[],pre,Path(ROOT)/'STOP.txt',t)
            finally:fam.run_sa_rect=raw_sa
            gain,inf,best,dist,cands,elites,elapsed=result
            counts=[len(np.unique(widths[0][i::8])) for i in range(8)]
            assert counts==[1 if arm=='legacy' else 8]*8 and np.isfinite(best)
            row=dict(n=n,seed=seed,arm=arm,L=L,deficit=float(best-L),inc_inflated=float(inf),elapsed=elapsed,widths=counts,chains=len(widths[0]),passes=len(widths),survivors=len(cands),elites=len(elites),peak=g.peak,base=base.name)
            if cands:
                np.savez(here/f'{n}_{arm}.npz',q=np.array([x[1] for x in cands]),dL=np.array([x[0] for x in cands]))
            print(json.dumps(row),flush=True)
            with (here/'report.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
if __name__=='__main__':
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],creationflags=subprocess.CREATE_NO_WINDOW,timeout=3).strip()
    display_pids={2300,11488,11092,13064,13272,16244,16844,18332,6048,20112,21500,18868,23280,23912,22432,23920,25604,18832,30368,13860,26324,30436,14600,4208,28600,31868,23200,4360,22376}
    other=[l for l in apps.splitlines() if int(l.split(b',')[0]) not in display_pids]
    if other:raise RuntimeError(('unexpected processes',other))
    with r.Guard() as g:
        import gpu_engine as ge
        from family_gpu import FamilyGPUEngine
        eng=ge.GPUEngine(r.DATA/'packing_gpu_fire.cu'); fam=FamilyGPUEngine()
        eng.guard=fam.thermal=g;eng._fam_eng=fam
        trials(eng,fam,g,ge)
