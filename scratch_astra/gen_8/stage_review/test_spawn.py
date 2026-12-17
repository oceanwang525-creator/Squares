import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import types,concurrent.futures,inspect
import numpy as np
here=Path(__file__).resolve().parent
root=Path(ROOT)
def load(name,path):
    src=here/(name+'.py.new')
    mod=types.ModuleType(name)
    sys.modules[name]=mod
    mod.__file__=str(path)
    exec(compile(src.read_text(encoding='utf8'),str(path),'exec'),mod.__dict__)
    return mod
lp=load('long_ipm',root/'.public-merge-inputs/long_ipm.py')
app=load('run',root/'run.py')
app.best=lambda:root/'optimized-22.065064333777370.csv'
def check_threads():
    assert app.ipm_slow.IPM_OPTS['threads']==app.ipm_slow.DS_OPTS['threads']==1
    assert lp.step==app.ipm_slow.step
    return os.getpid()
if __name__=='__main__':
    if (root/'STOP.txt').exists() or (root/'app/solver.pid').exists():raise SystemExit('guard')
    gs,ls,_=app.load_incumbents(root/'optimized-22.065078151074303.csv')
    with concurrent.futures.ProcessPoolExecutor(max_workers=1,initializer=app._init_v16_lp) as pool:
        pid=pool.submit(check_threads).result(timeout=50)
        job=('ab',gs[587],ls[587],.0004)
        tag,n,q,gain=pool.submit(app.solve_v16,job).result(timeout=90)
        print('real pool, worker pinned before LP, result queue survived pickle',pid,n,gain,'S4' if isinstance(tag,tuple) else 'fallback',flush=True)
        assert pid!=os.getpid() and n==587 and gain>=0
        if isinstance(tag,tuple): assert tag[0]=='soc16' and len(tag)==5 and gain>tag[4][-1]
        assert pool.submit(check_threads).result()==pid
