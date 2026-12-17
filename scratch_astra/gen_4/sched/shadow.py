import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import json,time,inspect,itertools,math,ast,hashlib
from pathlib import Path
import self_learner as sl
from self_learner import *
from run import load_incumbents
root=Path(ROOT); here=Path(__file__).parent; gen=here.parents[1]
def fixture(file,name):
    src=(gen/'attack2_engine'/file).read_text(encoding='utf8')
    f=next(f for f in ast.parse(src).body if isinstance(f,ast.FunctionDef) and f.name==name)
    exec(compile(ast.Module([f],type_ignores=[]),file,'exec'),globals())
fixture('offline_scheduler_ab.py','bounded');fixture('offline_d4_ab.py','d4_leq')
def init():
    base=root/'optimized-22.065089685662251.csv'
    assert hashlib.sha256(base.read_bytes()).hexdigest()==json.loads(base.with_suffix('.json').read_bytes())['sha256']
    gs,Ls,tilts=load_incumbents(base)
    s=SelfLearner.__new__(SelfLearner)
    s.state=json.loads((root/'.learner_state.json').read_text(encoding='utf8'))
    s.elite_dir=root/'.elite_archive'
    s._elite_ns={int(f.stem[2:]) for f in s.elite_dir.glob('n_*.npz')}
    s.leader_ref={int(n):v for n,v in json.loads((root/'.public-merge-inputs/leader_ref.json').read_bytes()).items()}
    return s,base,gs,Ls,tilts
src=inspect.getsource(SelfLearner.select_episode)
src=src[src.index('        reg = get_regime(n, Ls[n], tilts[n])'):src.index('        time_w = self._bound_probs')]
exec('def raw(self,n,Ls,tilts):\n'+src+'        return cand_ops,time_w,floors,ceils,roi\n')
def scan():
    s,base,gs,Ls,tilts=init()
    bench=json.loads((gen/'gen_2/coord/baseline.json').read_bytes()); ids=sum(bench['selected'].values(),[])
    stats=[];jobs=[];rng=np.random.default_rng(2205)
    for n in range(105,1001):
        ops,w,f,c,roi=raw(s,n,Ls,tilts)
        a=s._bound_probs(w,f,c);b=bounded(w,f,c)
        vio=lambda x:max(0.,(f-x).max(),(x-c).max(),abs(x.sum()-1.))
        feasible=f.sum()<=1<=c.sum()
        sec=np.array([roi[o][1] for o in ops]);pa=a/sec;pa/=pa.sum();pb=b/sec;pb/=pb.sum()
        draws=rng.random(128);ia=np.searchsorted(pa.cumsum(),draws);ib=np.searchsorted(pb.cumsum(),draws)
        lag=s.gap_score(n,Ls[n])>1e-5
        stats.append([n,bool(feasible),float(vio(a)),float(vio(b)),int(sum(ia!=ib)),bool(lag)])
        if n in ids and feasible:
            for i in np.flatnonzero(ia!=ib):
                oa,ob=ops[ia[i]],ops[ib[i]]
                allowed={'elite_bhpt_crush','konig_crush','memetic_konig_bhpt','sa_epitaxial_crush'}
                if oa not in allowed or ob not in allowed:continue
                jobs.append(dict(n=n,seed=2205+n,u=float(draws[i]),index=int(i),A=oa,B=ob,ops=ops,pa=pa.tolist(),pb=pb.tolist(),wa=a.tolist(),wb=b.tolist(),floor=f.tolist(),ceil=c.tolist(),sec=sec.tolist()))
                break
    jobs.sort(key=lambda j: ids.index(j['n']))
    out=dict(base=base.name,episodes=s.state['episodes'],jobs=jobs,stats=stats)
    for label,t in [('all',stats),('lag',[i for i in stats if i[5]])]:
        out[label]=dict(groups=len(t),infeas=sum(not i[1] for i in t),old_bad=sum(i[1] and i[2]>1e-10 for i in t),new_bad=sum(i[1] and i[3]>1e-10 for i in t),worst=max(i[2] for i in t if i[1]),draws=128*len(t),different=sum(i[4] for i in t))
    print(out['all'],out['lag'],'jobs',[(j['n'],j['A'],j['B']) for j in jobs],flush=True)
    (here/'schedule.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    samples=[];cuda=[]
    for n in ids:
        elites=s.load_elites(n)
        samples.extend(itertools.combinations([gs[n]]+[q for _,q in elites[:5]],2))
    for rawp in sorted((gen/'gen_2/pipeline/runs').glob('pilot*/raw.npz')):
        with np.load(rawp,allow_pickle=False) as z:
            arrs=z['q'][:8]
            cuda.extend([(gs[len(q)],q) for q in arrs])
            cuda.extend(itertools.combinations(arrs,2))
    print('archive',len(samples),'real GPU',len(cuda),flush=True)
    timings=[]
    for label,pairs in [('archive',samples),('GPU',cuda)]:
        for threshold in [.055,.065]:
            old,new=[],[]
            t=time.perf_counter()
            if threshold<.06:
                old=[sl._basin_dist_d4(p,q)<=threshold for p,q in pairs]
                m=time.perf_counter()
                new=[d4_leq(p,q,threshold) for p,q in pairs]
            else:
                new=[d4_leq(p,q,threshold) for p,q in pairs]
                m=time.perf_counter()
                old=[sl._basin_dist_d4(p,q)<=threshold for p,q in pairs]
            e=time.perf_counter()
            a,b=(m-t,e-m) if threshold<.06 else (e-m,m-t)
            row=dict(label=label,threshold=threshold,positive=int(sum(old)),checks=len(pairs),mismatch=sum(int(x!=y) for x,y in zip(old,new)),old_s=a,new_s=b)
            print(row,flush=True);timings.append(row)
            assert old==new
    (here/'d4.json').write_text(json.dumps(timings,indent=2),encoding='utf8')
if __name__=='__main__':scan()

