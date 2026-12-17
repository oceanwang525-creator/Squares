import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
import argparse,json,time
from pathlib import Path
import soc
import numpy as np
from score_union import split,judge,transport
from io import StringIO
from decimal import Decimal as D
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('n',type=int,nargs='+');args=p.parse_args()
out=Path(ROOT)/'scratch_astra/gen_3/continuation'
def run(n):
    path=sorted(Path(ROOT).glob('optimized-*.csv'))[0]
    raw=path.read_text(encoding='utf8');block=split(raw)[n-1]
    local=pd.read_csv(StringIO(block))[['x','y','angle']].to_numpy()
    q,b=soc.norm(local);best=q
    rad=.005 if n==341 else .0006
    t=time.perf_counter(); hist=[]
    for k in range(24):
        if time.perf_counter()-t>38:break
        try: qt,l1,row=soc.soc_step(q,b,rad)
        except RuntimeError as e: print('halt',n,str(e),flush=True); break
        hist.append(row)
        if row['accepted']:
            if b-l1<1e-11:break
            q,b=qt,l1
            rad=min(.011,rad*(1.7 if row['rate']>.5 else .9))
        else:
            rad*=.35
            if rad<1e-7:break
        if k%4==3: print(n,k,'L',b,'rad',rad,flush=True)
    soc.OUT=out; soc.save(q,soc.norm(local)[1],f'continue_{n}')
    (out/f'n{n}.json').write_text(json.dumps(dict(n=n,src=path.name,final=b,trace=hist,elapsed=time.perf_counter()-t),indent=2),encoding='utf8')
for n in args.n:run(n)

