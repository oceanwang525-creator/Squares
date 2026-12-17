import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import time,json,io,csv
from decimal import Decimal
import numpy as np
from run import best,load_incumbents
import long_ipm, ipm_slow
if '--single-highs' in sys.argv:
    sys.argv.remove('--single-highs')
    ipm_slow.IPM_OPTS['threads']=1
    ipm_slow.DS_OPTS['threads']=1
from corner_soc import _clearance,sat_max_overlap,_certify
from corner_soc_sparse import run_sparse_soc
from score_union import split,transport
S=Path(ROOT)/'STOP.txt'
def stage4(name,n,saved,gain,p,L):
    if S.exists(): return name,n,saved,gain,{}
    q0=saved if saved is not None else p
    q0,side=_clearance(q0)
    if side>=L+.00025 or sat_max_overlap(q0)>1e-8: return name,n,saved,gain,{}
    trace={}
    q=run_sparse_soc(q0,steps=10,cancelled=S.exists,budget=5.,engine='ipm',trace=trace)
    if q is None or S.exists(): return name,n,saved,gain,trace
    side2=long_ipm.extent(q)
    gain2=(L-side2)/np.sqrt(n)
    return (name,n,q,gain2,trace) if gain2>gain else (name,n,saved,gain,trace)
def main():
    src=best()
    expected='optimized-22.065064333777370.csv'
    if src.name!=expected: raise SystemExit('baseline moved')
    raw=src.read_text(encoding='utf8')
    book=(split(raw),split(transport(raw)))
    gs,ls,_=load_incumbents(src)
    here=Path(__file__).parent
    history=Path(ROOT)/'optimized-22.065078151074303.csv'
    old_g,old_l,_=load_incumbents(history)
    for n in map(int,sys.argv[1:]):
        if S.exists() or (Path(ROOT)/'app/solver.pid').exists(): break
        L=ls[n]
        p=(old_g[n] if n in (449,707,937,919,915,587,341,706) else gs[n]).copy()
        t=time.monotonic()
        name,m,q,g=long_ipm.polish_seed(('stage4ab',p,L,.0004))
        s3=time.monotonic()-t
        t=time.monotonic()
        _,_,q2,g2,trace=stage4(name,m,q,g,p,L)
        s4=time.monotonic()-t
        arr=[]
        for label,v in (('control',q),('stage4',q2)):
            out=_certify(book,n,v) if v is not None else None
            if out:
                data,report=out
                (here/f'candidate-{n}-{label}.csv').write_bytes(data.encode('utf8'))
                arr.append(report)
            else: arr.append(None)
        print(json.dumps(dict(n=n,baseline=src.name,L=L,s3=s3,s4=s4,legacyProxyGain=g,newProxyGain=g2,trace=trace,control=arr[0],stage4=arr[1])),flush=True)
if __name__=='__main__': main()
