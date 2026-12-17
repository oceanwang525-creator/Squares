import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import json,time,types,hashlib,concurrent.futures as futures,multiprocessing as mp
from decimal import Decimal as D
HERE=Path(__file__).resolve().parent
G=HERE.parent
R=Path(ROOT)
CASES=['stonesgpu/post-582-0B','stonesgpu/post-636-1B','post/post-wave1-989-old-2']
def trial(task):
    path,arm=task
    if (R/'STOP.txt').exists():return dict(path=path,cancelled=True)
    import numpy as np
    if arm=='B':
        sys.path[:0]=[str(G/'lp_integration'),str(G/'soc')]
        import long_ipm,corner_soc
        sys.path.insert(0,str(G/'soc'))
        import corner_soc_sparse
        run=types.ModuleType('run')
        sys.modules['run']=run
        run.__file__=str(R/'run.py')
        f=G/'pipeline'/'run.py'
        exec(compile(f.read_bytes(),str(f),'exec'),vars(run))
    else:
        import run
    import corner_soc_sparse as soc,corner_soc,long_ipm
    mods=[long_ipm,corner_soc,soc]
    assert all((Path(x.__file__).resolve().is_relative_to(G))==(arm=='B') for x in mods),[x.__file__ for x in mods]
    calls=[]
    oldrun=soc.run_sparse_soc
    def observe(q,**kwargs):
        trace={}
        tic=time.monotonic()
        calls.append(dict(trace=trace,finish=str(kwargs.get('finish')),budget=kwargs.get('budget')))
        z=oldrun(q,trace=trace,**kwargs)
        calls[-1].update(seconds=time.monotonic()-tic)
        return z
    soc.run_sparse_soc=observe
    run._init_v16_lp()
    q=np.load(G.parent/'gen_10'/(path+'.npz'),allow_pickle=False)['q'][0]
    n=len(q);book=run.best()
    inc=run.judge((n,run.split(book.read_text())[n-1]))[1]
    t=time.monotonic()
    ans=run.solve_v16(('backbone_bridge_crush',q.copy(),float(inc),.014))
    if ans is None:return dict(path=path,n=n,arm=arm,cancelled=True)
    tag,nn,qout,gain=ans
    assert nn==n
    res=dict(path=path,n=n,arm=arm,book=book.name,tag=tag if type(tag)==str else tag[0],calls=calls,seconds=time.monotonic()-t,gain=float(gain))
    if qout is not None:
        raw=run.judge((n,corner_soc._serialize(qout)))[1]
        res['raw']=raw
        if raw is not None:res['delta']=str(D(inc)-D(raw))
    if type(tag) is tuple:
        (HERE/f'wrapper-{n}-{arm}.csv').write_text(tag[2],encoding='utf8',newline='')
    return res
if __name__=='__main__':
    with mp.get_context('spawn').Pool(2,maxtasksperchild=1) as pool:
        for rec in pool.imap_unordered(trial,[(x,arm) for x in CASES for arm in 'AB']):
            print(json.dumps(rec),flush=True)


