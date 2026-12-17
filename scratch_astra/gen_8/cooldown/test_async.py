import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
H=Path(__file__).resolve().parent
R=Path(ROOT)
import ast,threading,types
from concurrent.futures import Future
from collections import deque
import numpy as np
def load_learner():
    s=types.ModuleType('learner_test')
    exec(compile((H/'self_learner.py.new').read_text(encoding='utf8'),'held','exec'),s.__dict__)
    x=object.__new__(s.SelfLearner)
    x._failed_diff=deque(maxlen=64)
    x.state={'episodes':3}
    x.record_lp_result=lambda *args:None
    return x
tree=ast.parse((H/'run.py.new').read_text(encoding='utf8'))
names={'drain_lp','submit_lp'}
nodes=[node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name in names]
assert len(nodes)==2
exec(compile(ast.Module(nodes,type_ignores=[]),'queued','exec'))
ROOT=H
state_lock=threading.Lock()
stop_event=threading.Event()
inflight={}
max_inflight=4
learner=load_learner()
def solve_v16(job):raise RuntimeError
def submit(fn,job):
    f=Future(); return f
lp_pool=types.SimpleNamespace(submit=submit)
n=605
Ls={n:25.}
q=np.load(R/'.elite_archive/n_605.npz',allow_pickle=False)['arrs'][0]
def submit_one(bucket='diff_topo'):
    tok=(.997,q,-1e-6,25.,25.)
    assert submit_lp(n,q,'noop','mock',{},bucket,trust=.01,diff_ticket=tok)
    return next(iter(inflight))
for mode in ['raised','stop','stale','other','loss']:
    f=submit_one('beat_Ln' if mode=='other' else 'diff_topo')
    if mode=='raised':f.set_exception(RuntimeError('mock failure'))
    elif mode=='stop':f.set_result(None)
    else:f.set_result(('noop',605,None,0.))
    Ls[n]=24.999 if mode=='stale' else 25.
    drain_lp()
    Ls[n]=25.
    assert not inflight
    assert len(learner._failed_diff)==int(mode=='loss')
print('async callbacks OK: raised, cancelled, stale and non-target do not cool; loss cools')
