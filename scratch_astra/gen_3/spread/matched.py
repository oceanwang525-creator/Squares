import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt',rf'{ROOT}\scratch_astra\gen_3\spread']
import time,json,hashlib,math
from pathlib import Path
import numpy as np
import scipy
import scipy.optimize as opt
import corner_soc as base
import soc,spread
from score_union import judge,transport,split
from decimal import Decimal as D
OUT=Path(__file__).resolve().parent
soc.SRC=Path(ROOT)/'optimized-22.065089685662251.csv'
sha=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
assert sha=='e4b553cf045da2822ec4fc90541360d96e035071cb874cde9b91d3a1fee5eaeb',sha
payload=soc.SRC.read_bytes()
assert hashlib.sha256(payload).hexdigest()==json.loads(soc.SRC.with_suffix('.json').read_bytes())['sha256']
ns=[530,793];rows=soc.read(ns);allrows=split(payload.decode('utf8'))
orig=base.linprog
for method in ('highs-ds','highs-ipm'):
    orig([1.],A_ub=[[-1.]],b_ub=[0.],bounds=(-1,1),method=method,options={'threads':1})
for rep in (0,1):
    for n in ns:
        old=[judge((n,b))[1] for b in (allrows[n-1],transport(allrows[n-1]))]
        for method in (('highs-ds','highs-ipm') if rep==0 else ('highs-ipm','highs-ds')):
            counter=[]
            def switch(*args,**kwargs):
                kwargs['method']=method
                t=time.perf_counter()
                r=orig(*args,**kwargs)
                counter.append({'seconds':time.perf_counter()-t,'status':r.status,'crossover':int(r.crossover_nit or 0),'steps':r.nit})
                return r
            base.linprog=switch
            s=time.perf_counter()
            c=time.process_time()
            try:
                result=base.corner_soc(rows[n].copy(),steps=3)
            finally:
                base.linprog=orig
            cpu=time.process_time()-c
            elapsed=time.perf_counter()-s
            file=None;delta=0.;normalized=0.
            if result is not None:
                raw=base._serialize(result);test=[judge((n,b))[1] for b in (raw,transport(raw))]
                if all(test):
                    delta=float(min(D(x)-D(y) for x,y in zip(old,test)))
                    if delta>1e-9:
                        file='ab_%d_%s_%s.csv'%(n,method,hashlib.sha256(raw.encode()).hexdigest()[:8])
                        (OUT/file).write_bytes(raw.encode())
                        normalized=delta/math.sqrt(n)
            rec=dict(n=n,rep=rep,method=method,file=file,delta=delta,gain=normalized,elapsed=elapsed,cpu=cpu,trace=counter,sha=sha,src=soc.SRC.name,scipy=scipy.__version__,steps=3)
            spread.record('matched.jsonl',rec)
            print('PAIRED',n,rep,method,file,delta,normalized,elapsed,cpu,len(counter),flush=True)

