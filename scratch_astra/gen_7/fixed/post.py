import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_7\fixed']
from fixed import here,book,get,r,run_sparse_soc,corner_soc,split,transport,extent,np,Decimal,json,time
from sqp_ipm_polish import ipm_exact_hessian_polish
corner_soc.MARGIN=Decimal('0')
def save(q,n):
    data=book.read_text(encoding='utf8')
    obs=corner_soc._certify([split(data),split(transport(data))],n,q)
    if obs is None:return None
    raw,meta=obs;file=here/f'potential-{n}.csv'
    file.write_bytes(raw.encode())
    return meta
def one(name):
    z=np.load(here/f'{name}.npz')
    if len(z['q'])==0:return
    i=z['deficit'].argmin(); q=z['q'][i];n=len(q); inc=extent(get(n))
    t0=time.monotonic()
    a=r._alm_prepolish(r.pose(q),inc,outer_iters=9,inner_iters=110)
    _,b=ipm_exact_hessian_polish(a,max_iters=30,do_buckling=True)
    p=min((q,a,b),key=lambda x:r.stats(x)[2])
    p,L=corner_soc._clearance(p)
    trace={}
    q1=run_sparse_soc(p,steps=9,engine='ipm',trace=trace,budget=4.5,initial_radius=.003)
    if q1 is None:q1=p
    last=float(extent(q1))
    cert=save(q1,n) if last<inc else None
    row=dict(name=name,n=n,index=int(i),orig=float(z['deficit'][i]),pre_soc=float(L-inc),final=last-inc,trace=trace,cert=cert,seconds=time.monotonic()-t0)
    print('POST',row,flush=True)
    with (here/'post.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
if __name__=='__main__':
    for name in sys.argv[1:]:one(name)

