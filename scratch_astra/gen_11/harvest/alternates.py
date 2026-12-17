import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_11\harvest']
from tight import *
import importlib.util as il
from concurrent.futures import ProcessPoolExecutor
from run import _init_v16_lp
import corner_soc
_init_v16_lp()
stage=H.parent/'soc/corner_soc_sparse.py'
spec=il.spec_from_file_location('test_staged',stage)
st=il.module_from_spec(spec); spec.loader.exec_module(st)
corner_soc.MARGIN=st.MARGIN=D('0')
def solve(inputs):
    n,k,idx,old,p,baseline=inputs
    if (H/'STOP.txt').exists():return None
    with np.load(Y/f'pool{n}.npz',allow_pickle=False) as z:
        q=z['Q'][k];source=str(z['tags'][k])
    t=time.monotonic();tr={}
    cfg=dict(initial_radius=.00035 if idx==0 else 2e-6,steps=44,budget=18.,max_rad=.0012,gain_tol=1e-13,min_rad=1e-8,finish=True)
    b=st.run_sparse_soc(q,trace=tr,cancelled=lambda:(H/'STOP.txt').exists(),**cfg)
    x=b if b is not None else q
    tag=f'alt{n}-{k}-{idx}'
    r=dict(tag=tag,base=baseline,src=source,n=n,old=str(old),soc=tr,cfg=cfg,start=float(center(q)[1])-float(old),soc_delta=float(center(x)[1])-float(old),sha=hashlib.sha256(stage.read_bytes()).hexdigest())
    for pad in (6e-15,1.25e-14,2.e-14):
        v,a,pen=tighten(x,pad)
        b=center(v)[1]-float(old)
        r.update(delta=b,pen=pen,pad=pad)
        if b>=0:
            if pad==6e-15:
                val=judge((n,_serialize(v)))[1]
                if val:r.update(raw=val)
            break
        cert=save(tag,v)
        if cert:
            r.update(raw=cert[0],standalone=cert[1],dL=str(old-max(map(D,cert))),win=max(map(D,cert))<old,d4=d4(v,p)[0],**novelty(v,p));break
    r.update(seconds=round(time.monotonic()-t,3))
    (H/f'{tag}.json').write_text(json.dumps(r,indent=2))
    return r
if __name__=='__main__':
    book,meta,raw=load_raw()
    def gen():
        for n,k,idx in [(636,0,0),(989,0,1),(401,0,0),(804,0,1),(758,1,0),(582,0,1),(636,1,0),(989,1,0),(804,1,0),(602,0,1),(641,0,1),(303,0,1)]:
            p=center(arr(raw[n-1]))[0]; old=D(judge((n,raw[n-1]))[1])
            yield (n,k,idx,old,p,book.name)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(solve,gen()):print(json.dumps(r),flush=True)
    print('FINISHED',flush=True)

