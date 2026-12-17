import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import types,py_compile,time,hashlib,json
import numpy as np
from unittest.mock import patch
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
app._init_v16_lp()
assert app.ipm_slow.IPM_OPTS['threads']==app.ipm_slow.DS_OPTS['threads']==1
assert lp.step==app.ipm_slow.step
import corner_soc_sparse as soc
import corner_soc
src=root/'optimized-22.065064333777370.csv'
old=root/'optimized-22.065078151074303.csv'
app.best=lambda:src
app.DATA=here/'TEST_QUEUE'
app.DATA.mkdir(exist_ok=True)
gs,ls,_=app.load_incumbents(src)
prior,_,_=app.load_incumbents(old)
trace={}
original=soc.run_sparse_soc
def tracer(*args,**kw):
    before=args[0].copy()
    q=original(*args,trace=trace,**kw)
    assert np.array_equal(before,args[0])
    return q
soc.run_sparse_soc=tracer
for n in map(int,sys.argv[1:]):
    if (root/'STOP.txt').exists() or (root/'app/solver.pid').exists(): break
    trace.clear()
    seed=prior[n].copy()
    old_L=ls[n]
    start=time.monotonic()
    out=app.solve_v16(('ab',seed,old_L,.0004))
    tag,n,q,gain=out
    assert len(out)==4 and np.array_equal(seed,prior[n])
    print('SOLVED',n,time.monotonic()-start,trace,'normalized gain',gain,flush=True)
    if isinstance(tag,tuple):
        assert tag[0]=='soc16' and tag[1]==src.name and gain>tag[4][-1]
        assert len(tag[4])==4
        assert not app._publish_v16(tag,n,old_L,old_L,src)
        assert not app._publish_v16(tag,n,app.extent(q),old_L,old)
        tamper=tag[:3]+('x',)+tag[4:]
        assert not app._publish_v16(tamper,n,app.extent(q),old_L,src)
        assert app._publish_v16(tag,n,app.extent(q),old_L,src)
        print('CERT',n,'stage3 gain',tag[4][-1],'dL',old_L-app.extent(q),'correct sidecar, stale and same-length rejects, atomic scratch queue OK',flush=True)
        def fallback_mock(job,*,stage4=None):
            stage4.append(tag[4])
            return job[0],n,q,gain
        with patch.object(app,'polish_seed',fallback_mock),patch.object(corner_soc,'_certify',return_value=None):
            fb=app.solve_v16(('ab',seed,old_L,.0004))
            assert fb is tag[4]
            print('FALLBACK',n,'preserves legacy on certificate failure',flush=True)
print('DONE')
