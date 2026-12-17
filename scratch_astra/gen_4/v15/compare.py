import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import argparse,csv,hashlib,io,json,time
from decimal import Decimal as D
import numpy as np
import corner_soc as legacy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from corner_soc_sparse import run_sparse_soc
from score_union import judge,split,transport

def main(args):
    src=Path(ROOT)/'optimized-22.065089639636991.csv'
    b=src.read_bytes()
    sha=hashlib.sha256(b).hexdigest()
    assert sha==json.loads(src.with_suffix('.json').read_bytes())['sha256']
    text=b.decode()
    base=split(text),split(transport(text))
    refp=here.parents[1]/'gen_3/spread/soc_919_ipm0_0c9e0e52ce.csv'
    ref=refp.read_text()
    olds=[judge((919,g[918]))[1] for g in base]
    new=[judge((919,s))[1] for s in (ref,transport(ref))]
    print('source',src.name,sha,'reference gain',str(min(D(a)-D(b) for a,b in zip(olds,new))),flush=True)
    rows=lambda n:np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(base[0][n-1]))])
    for n in args.n:
        q=rows(n); t0=time.monotonic(); before=q.copy()
        for mode in ('ipm','ds-control'):
            log={};started=time.monotonic()
            x=run_sparse_soc(q,steps=args.steps,budget=args.budget,engine=mode,trace=log,initial_radius=None if mode=='ipm' else .0002)
            assert np.array_equal(q,before)
            out=legacy._certify(base,n,x) if x is not None else None
            msg=dict(n=n,method=mode,budget=args.budget,steps=args.steps,search=log,total=time.monotonic()-started,cert=out[1] if out else None)
            print(json.dumps(msg),flush=True)
            with (here/'ab.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(msg)+'\n')
            if out:(here/f'{mode}-{n}.csv').write_bytes(out[0].encode())
        if args.legacy:
            started=time.monotonic()
            o=legacy.corner_soc(q,steps=args.steps,cancelled=lambda:time.monotonic()-started>args.budget)
            msg=dict(n=n,method='v14-native-cooperative',seconds=time.monotonic()-started,produced=o is not None)
            print(json.dumps(msg),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('n',type=int,nargs='+')
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--budget',type=float,default=18.)
    p.add_argument('--legacy',action='store_true')
    main(p.parse_args())
