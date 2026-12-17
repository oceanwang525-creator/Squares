import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
from decimal import Decimal as D
import hashlib,json,csv,io,time,argparse
import numpy as np
from corner_soc_sparse import run_sparse_soc
from corner_soc import _certify
from score_union import judge,transport,split,header

here=Path(__file__).resolve().parent
root=Path(ROOT)
src=root/'optimized-22.065087212413078.csv'
seeds={706:root/'scratch_astra/gen_3/spread/soc_706_ipm184_bed10b97a5.csv',
       919:root/'scratch_astra/gen_4/n919/trial_919_v4cont.csv'}
bud=18.
steps=8
def sha(s):
    return hashlib.sha256(s).hexdigest()

def run(n,reverse):
    base_raw=src.read_bytes()
    meta=json.loads(src.with_suffix('.json').read_bytes())
    assert sha(base_raw)==meta['sha256'] and meta['valid']==[1000,1000]
    book_raw,book_trans=split(base_raw.decode()),split(transport(base_raw.decode()))
    raw=seeds[n].read_bytes()
    txt=raw.decode()
    assert txt.startswith(header) and txt.endswith('\n')
    q=np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(txt))])
    assert q.shape==(n,3)
    book_raw[n-1]=txt
    transported=split(transport(header+''.join(b[len(header):] for b in book_raw)))
    assert all(a==b for j,(a,b) in enumerate(zip(transported,book_trans),1) if j!=n)
    olds=[judge((n,b))[1] for b in (txt,transport(txt),transported[n-1])]
    assert all(olds)
    print('START',n,sha(raw),olds,flush=True)
    for lab,radius in ([('big',.0045),('small',.0004)] if reverse else [('small',.0004),('big',.0045)]):
        t=time.monotonic();cpu=time.process_time();trace={}
        v=run_sparse_soc(q,steps=steps,budget=bud,initial_radius=radius,trace=trace)
        search_cpu=time.process_time()-cpu
        cert=_certify((book_raw,transported),n,v) if v is not None else None
        if cert:
            text, report=cert
            out=here/(f'trial-{n}-{lab}-{sha(text.encode())[:12]}.csv')
            out.write_bytes(text.encode())
        else:
            report=None
        score=D(report['score_gains'][1]) if report else D(0)
        item=dict(n=n,arm=lab,radius=radius,seed_sha256=sha(raw),book_sha256=meta['sha256'],
                  cap_seconds=bud,steps=steps,search=trace,search_cpu=search_cpu,
                  total_wall=time.monotonic()-t,score_per_search_s=str(score/D(str(max(trace['seconds'],1e-12)))),
                  cert=report)
        print(json.dumps(item),flush=True)
        with (here/'gate.jsonl').open('a',encoding='utf8') as fp:fp.write(json.dumps(item)+'\n')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('n',type=int,nargs='+',choices=seeds)
    p.add_argument('--reverse',action='store_true')
    a=p.parse_args()
    for n in a.n:run(n,a.reverse)
if __name__=='__main__':
    main()
