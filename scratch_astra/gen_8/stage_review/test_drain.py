import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import ast,types,py_compile,threading,math,hashlib,json,csv,io,contextlib
from concurrent.futures import Future
from unittest.mock import Mock,patch
import numpy as np
here=Path(__file__).resolve().parent
root=Path(ROOT)
def load(name,path):
    src=here/(name+'.py.new')
    py_compile.compile(str(src),cfile=str(here/(name+'.pyc')),doraise=True)
    mod=types.ModuleType(name)
    sys.modules[name]=mod
    mod.__file__=str(path)
    exec(compile(src.read_text(encoding='utf8'),str(path),'exec'),mod.__dict__)
    return mod
lp=load('long_ipm',root/'.public-merge-inputs/long_ipm.py')
app=load('run',root/'run.py')
src=root/'optimized-22.065064333777370.csv'
app.best=lambda:src
app.DATA=here/'TEST_QUEUE'
app.DATA.mkdir(exist_ok=True)
gs,ls,ts=app.load_incumbents(src)
task=next(node for node in ast.walk(ast.parse((here/'run.py.new').read_text(encoding='utf8'))) if isinstance(node,ast.FunctionDef) and node.name=='drain_lp')
exec(compile(ast.Module([task],type_ignores=[]),'candidate_drain.py','exec'),app.__dict__)
app.state_lock=threading.Lock()
app.learner=Mock()
app.current_best=[src]
app.pending_merges=[0]
app.urgent_gen=[0]
app.write_eligible_csv=Mock(side_effect=AssertionError('unsafe emission'))
app.gs,app.Ls,app.tilts=gs,ls,ts
app.build_l_shell_lift=Mock(side_effect=AssertionError('unexpected lift'))
app.extract_subbricks_from_packing=Mock(side_effect=AssertionError('unexpected extract'))
class Tracked:
    def __init__(self):self.calls=0
    def run(self,tag,n,q):
        f=Future()
        f.set_result((tag,n,q,1.e-10))
        app.inflight={f:(n,'fixture','fixture',None,'diff_topo')}
        log=io.StringIO()
        with contextlib.redirect_stdout(log):app.drain_lp()
        assert not app.inflight
        self.calls+=1
        return log.getvalue()
n=587
p=next((here/'TEST_QUEUE').glob('eligible-*-587.csv'))
raw=p.read_text(encoding='utf8')
q=np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(raw))])
assert ls[n]-5e-7<=app.extent(q)<ls[n]
tag=('soc16',src.name,raw,json.loads(src.with_suffix('.json').read_bytes())['sha256'],('fixture',n,None,0.))
check=Tracked()
assert check.run('fixture',n,q)==''
assert app.pending_merges==[0]
assert check.run(tag[:1]+('stale',)+tag[2:],n,q)==''
assert app.pending_merges==[0]
msg=check.run(tag,n,q)
assert 'SOC16 n=587' in msg and 'e-' in msg and '>>> WIN' not in msg
assert app.pending_merges==[1] and app.urgent_gen==[0]
assert ls[n]==app.extent(q) and gs[n] is q and ts[n]==app.count_tilts(q)
assert app.learner.record_lp_result.call_args.args[-1]>0
assert check.run(tag,n,q)==''
assert app.pending_merges==[1] and app.urgent_gen==[0]
app.learner.shift_elites_on_win.assert_not_called()
app.learner.enqueue_causal.assert_not_called()
app.write_eligible_csv.assert_not_called()
app.build_l_shell_lift.assert_not_called()
app.extract_subbricks_from_packing.assert_not_called()
print('Real drain_lp candidate: 4 cases PASS, legacy and stale skipped, certified accepted once, duplicate skipped. No cascade, shift, urgent queue, unsafe publish.',msg)
