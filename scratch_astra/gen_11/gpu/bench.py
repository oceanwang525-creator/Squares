import os, sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import json,hashlib,time
D=Path(__file__).resolve().parent
R=Path(ROOT);DATA=R/'.public-merge-inputs'
sys.path[:0]=[str(D), str(D.parent/'toponiche'), str(R/'scratch_astra/gen_2/pipeline')]
from topo_niche import TopoNiche
import backbone_bridge as b
import runner as r
import numpy as np
from corner_soc import _clearance,_serialize
from score_union import judge
from run import load_incumbents,best
r.GEN=D
sys.path.insert(0,str(D))
from importlib.util import find_spec
assert Path(find_spec('gpu_engine').origin).resolve().parent==D
def key(q):
    h=hashlib.sha256()
    for arr,mask,meta in q:
        h.update(np.asarray(arr).tobytes())
        h.update(np.asarray(mask).tobytes())
    return h.hexdigest()
def specs(ns):
    base=best()
    gs,Ls,_=load_incumbents(base)
    archive=TopoNiche(DATA)
    print('archive',archive.count,archive.error,flush=True)
    assert archive.count>=133 and not archive.error
    out={}
    for n in ns:
        p=r.pose(gs[n])
        items=archive.sample(n,Ls[n],limit=2,inc_arr=p)
        surgical=D.parent/'surgery'/f'ab2{n}.npz'
        if surgical.exists():
            with np.load(surgical,allow_pickle=False) as z:
                if len(z['Q']):
                    for j in range(min(2,len(z['Q']))):
                        meta=json.loads(str(z['meta'][j]))['seed']
                        assert not all(meta['survives']) and meta['source_load']>1.e-4
                        items.append((z['Q'][j],z['masks'][j],dict(tag='cut:'+str(j),**meta)))
        a,m,t=b._pack(n,Ls[n],items,r.pose)
        assert len(a)==len(items)>0 and len(a)<=6
        print('SPEC',n,len(items),key(items)[:16],t,flush=True)
        out[n]=(p,Ls[n],items)
    return out
class Mock:
    def __init__(self):self.calls=[]
    def run_sa_rect(self,P,wx,wy,lx,ly,t0,t1,ang,nem,mode,m,prob,steps):
        assert steps==128000 and np.all(prob==1) and np.all(m.sum(1)>0)
        assert np.allclose(wx-lx,.003) and np.max(t0)<1e-4
        self.calls.append('sa')
        return P.astype('f').astype('d'),np.zeros(len(P))
    def fire(self,eng,Q,L,widths=None,pulse=None,stage=None):
        self.calls.append('f32' if stage is None else 'f64:'+str(stage))
        return Q,L,np.arange(len(Q),dtype=float)*1.e-9
def dry(spec):
    for n,(p,L,items) in spec.items():
        x=Mock();s,m,t=b._pack(n,L,items,r.pose)
        initial=key(items)
        result=b._solve(None,x,s,m,p,L,D/'STOP_GPU.txt',123,True,x.fire)
        assert x.calls==['sa']+['f32']*25+['f64:0','f64:1']
        assert len(result[1])==4*len(s) and result[2]['sa_box_violations']==0
        assert key(items)==initial
        assert b._pack(n,L,[],r.pose)==([],[],[])
        try:b._pack(n,L,[(p[:-1],np.ones(n),{})],r.pose)
        except ValueError:pass
        else:raise AssertionError('accepted wrong count')
    assert 'gpu_runtime' not in sys.modules
    print('DRY OK',len(spec),flush=True)
def gpu(spec):
    if (R/'STOP.txt').exists() or (R/'app/solver.pid').exists():
        raise RuntimeError('solver or stop')
    with r.Guard() as guard:
        from gpu_engine import GPUEngine
        import gpu_engine
        assert Path(gpu_engine.__file__).resolve().parent==D
        from family_gpu import FamilyGPUEngine
        eng=GPUEngine(DATA/'packing_gpu_fire.cu')
        eng.guard=guard
        eng._fam_eng=FamilyGPUEngine()
        eng._bridge_family=FamilyGPUEngine(b.KERNEL)
        table=[]
        start=time.monotonic()
        for index,(n,(p,L,items)) in enumerate(spec.items()):
            arms={}
            before=key(items)
            # Alternate the order between boards. Both use identical arrays and seed.
            for arm in ('AB' if index%2==0 else 'BA'):
                if time.monotonic()-start>155.:raise TimeoutError('fixed work wall cap')
                seed=int(np.random.default_rng(18001+n).integers(1,2**31-1))
                if arm=='A':
                    a=b.run_bridge(eng,p,L,items,R/'STOP.txt',trust=False,seed=seed)
                else:
                    eng.rng=np.random.default_rng(18001+n)
                    a=eng.run_episode(n,'backbone_bridge_crush',{}, {n:p},{n:L},[],R/'STOP.txt',pre_bridge=items)
                assert key(items)==before and len(a)==7 and a[4]
                stats=eng.bridge_stats.copy()
                assert stats['mode']==('trust' if arm=='B' else 'legacy')
                assert stats['seed']==seed and len(stats['input_best'])==len(items)
                final=a[4][0][1].copy()
                clean,side=_clearance(final)
                raw=judge((n,_serialize(clean)))[1]
                np.savez(D/f'paired{n}{arm}.npz',q=final[None],restored=clean,deficit=[a[2]-L],d4=[a[3]])
                arms[arm]=dict(stats,proxy=a[2]-L,d4=a[3],raw=raw,raw_gap=None if raw is None else float(raw)-L)
            A,B=arms['A'],arms['B']
            assert A['sa_steps']==B['sa_steps'] and A['bhpt']==B['bhpt']==24
            assert A['fp64']==B['fp64']==(2500,8000)
            valid=(B['raw'] is not None and A['raw'] is not None and B['raw_gap']<=A['raw_gap'] and B['proxy']<=A['proxy'])
            row=dict(n=n,identical_seeds=before,arms=arms,allow=valid)
            table.append(row)
            with (D/'bench.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print('PAIRED',n,'control',A['raw_gap'],'trust',B['raw_gap'],'allow',valid,flush=True)
        summary=dict(GPU_peak=guard.peak,seconds=time.monotonic()-start,
            allowed=[x['n'] for x in table if x['allow']],rows=table)
        (D/'summary.json').write_text(json.dumps(summary,indent=2))
        print('FINISHED',summary['allowed'],guard.peak,flush=True)
if __name__=='__main__':
    ns=[int(v) for v in sys.argv[2:]] or [401,582,636,758,989]
    assert len(set(ns))==len(ns)<=13
    spec=specs(ns)
    if sys.argv[1]=='dry':dry(spec)
    elif sys.argv[1]=='gpu':gpu(spec)
    else:raise ValueError('use dry or gpu')

