import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt',rf'{ROOT}\scratch_astra\gen_3\spread',rf'{ROOT}\scratch_astra\coordinator']
import numpy as np
from pathlib import Path
import csv,math,json,time
from io import StringIO
import soc,retry
from verify_hotdrop import get_best
from score_union import judge,split,transport
from self_learner import build_l_shell_lift
out=Path(ROOT)/'scratch_astra/gen_6/n707'
p,meta=get_best();base=split(p.read_text(encoding='utf8'))
def arr(s):
    return np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(StringIO(s))])
def run(n,fn):
    raw=Path(fn).read_text(encoding='utf8')
    q,L=soc.norm(arr(raw));oldL=L;trace=[]
    rad=.0045;t=time.perf_counter()
    for it in range(24):
        if time.perf_counter()-t>64: break
        try:q,L,b=soc.soc_step(q,L,rad)
        except RuntimeError as ex:
            print('STEP_FAIL',n,it,str(ex),flush=True);rad*=.36
            if rad<2e-7:break
            continue
        trace.append(b)
        rad=min(.012,rad*(1.7 if b['rate']>.6 else .82)) if b['accepted'] else rad*.32
        print(n,it,'gain',oldL-L,'rad',rad,b,flush=True)
        if rad<2e-7:break
        if it in (3,9,15) and oldL-L>1e-9: soc.save(q,oldL,f'c{it}')
    soc.save(q,oldL,'v4cont')
    (out/f'trace{n}.json').write_text(json.dumps(dict(n=n,oldL=oldL,new=L,traces=trace,elapsed=time.perf_counter()-t),indent=2),encoding='utf8')
    for f in (arr(raw),q):
        a,L0=soc.norm(f)
        while len(a)<=1000:
            a=build_l_shell_lift(a,L0)
            if len(a)>1000:break
            a,L0=soc.check(a)
            nup=len(a);Lu=soc.norm(arr(base[nup-1]))[1]
            print('SHELL',n,nup,'advantage',Lu-L0,flush=True)
            if Lu-L0>1e-9: soc.save(a,Lu,f'lift{n}')
soc.OUT=out
run(707,'.public-merge-inputs/eligible-cycle-astra-soc15ipm-8ec8a1ca68f158dea3f2b1f2-707.csv')


