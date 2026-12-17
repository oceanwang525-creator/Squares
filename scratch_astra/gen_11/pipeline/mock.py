import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
P=Path(ROOT)
D=Path(__file__).resolve().parent
G=D.parent

"""Staging-only, offline CPU integration; no GPU, solver lock, production writes, or merge."""
import types, inspect, json, hashlib
import concurrent.futures as fut
import numpy as np
overlay=[str(G/k) for k in ('learner','toponiche','gpu','mincut','surgery','soc','lp_integration','fullspan')]
M=types.ModuleType('run')
M.__file__=str(P/'run.py')
M.overlay=overlay
sys.modules['run']=M
src=(D/'run.py').read_text('utf8')
src=src.replace('sys.path[:0]=[str(DATA)','sys.path[:0]=overlay+[str(DATA)').replace('OUTPUT.mkdir(exist_ok=True)','')
exec(compile(src,M.__file__,'exec'),M.__dict__)
M._pin_bridge_highs()
import self_learner, backbone_bridge, corner_soc, corner_soc_sparse, long_ipm
for m in (self_learner,backbone_bridge,corner_soc,corner_soc_sparse,long_ipm):
    assert Path(m.__file__).resolve().is_relative_to(G),m.__file__
assert 'stage4_v17' in inspect.signature(M.polish_seed).parameters
assert 'margin' in inspect.signature(corner_soc._certify).parameters
assert 'max_rad' in inspect.signature(corner_soc_sparse.run_sparse_soc).parameters
p=M.best()
gs,Ls,ts=M.load_incumbents(p)

"""Simulate cold dispatch and prefetch using real scheduler, real KKT & signatures; no GPU."""
for f in ('qa/qa5-582-B.csv','qa/qa5-989-B.csv'):
    a,b,c=M.load_incumbents(G/f)
    gs.update(a);Ls.update(b);ts.update(c)
print('MOCK ONLY. No GPU, LP submissions, STOP or production state writes.')
import threading, time
ended=threading.Event()
def no_op(*args,**kwargs):return None
class NoBackground:
    def __init__(self,*args,**kwargs):pass
    def start(self):pass
def stop_errors(seconds):
    raise RuntimeError('mock dispatch aborted')
M.time=types.SimpleNamespace(monotonic=time.monotonic,sleep=stop_errors)
M.threading=types.SimpleNamespace(Lock=threading.Lock,Event=lambda:ended,Thread=NoBackground)
M.ROOT=D
M.load_incumbents=lambda p:(gs,Ls,ts)
seen=[];bridges=[];sent=[]
class MockLearner(self_learner.SelfLearner):
    def __init__(self,root,data):
        assert root==D
        super().__init__(D,data)
        self.rng=np.random.default_rng(92517)
        global learner
        learner=self
    save=no_op
    write_cpu_targets=no_op
    def should_polish_varL(self,*args,**kwargs):
        return True,'diff_topo'
self_learner.SelfLearner=MockLearner
class NoLP:
    def __init__(self,*,max_workers,initializer):initializer()
    def submit(self,solver,job):
        name,q,L,trust=job
        sent.append(len(q))
        f=fut.Future()
        f.set_result((name,len(q),None,0.))
        return f
    def shutdown(self,wait=True):pass
M.futures=types.SimpleNamespace(ProcessPoolExecutor=NoLP,ThreadPoolExecutor=fut.ThreadPoolExecutor)
class MockGPU:
    def __init__(self,*args):pass
    prepare_konig_hybrids=prepare_family_candidates=prepare_brick_factory=_get_dual_weights=no_op
    def run_episode(self,n,op,params,gs_snap,Ls_snap,elites,stopfile,*,pre_bridge,**kwargs):
        seen.append(op)
        assert gs_snap[n] is not gs[n] and np.array_equal(gs_snap[n],gs[n])
        side=Ls_snap[n]
        candidates=[]
        if op==M.BRIDGE_OP:
            a,m,t=backbone_bridge._pack(n,side,pre_bridge,lambda q:q.copy())
            assert len(a)==4 and len(t)==4 and any(x.startswith('kkt:') for x in t)
            bridges.append((len(seen),n))
            candidates=[(-1.e-4,a[0],side+.0001,.1,-.00001)]
        else:
            assert pre_bridge is None
        if len(seen)>=14:ended.set()
        return (-.00045,side,side+.00045,.1,candidates,[],.03)
class Catalog:
    by_shape={}
    def load(self):return True
    def oriented_pareto_by_g(self,**k):return {}
sys.modules['gpu_engine']=types.SimpleNamespace(GPUEngine=MockGPU)
sys.modules['periodic_grow']=types.SimpleNamespace(build_periodic_donor_bank=lambda *a,**k:{})
import family_bricks
family_bricks.BrickCatalog=Catalog
sys.modules['brick_sniper']=types.SimpleNamespace(extract_extended_bricks=no_op)
assert M.run_async_self_learning(p,use_cpu_search=False)==p
assert len(seen)==14 and bridges==[(1,758),(13,989)],bridges
assert sent==[758,989] and set(learner.topology_gate.rows)=={758,989},sent
assert not learner.admit_topology(758,learner.topo_niche.sample(758,Ls[758],limit=1,inc_arr=gs[758])[0][0],-.0001,Ls[758]+.0001,Ls[758])
print('PASS: MOCK COLD & PREFETCH',bridges,'D4 no-gain tickets',sent,'total episodes',len(seen))

