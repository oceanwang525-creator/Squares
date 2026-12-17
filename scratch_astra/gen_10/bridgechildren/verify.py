import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_10\bridgechildren']
from lane import *
from audit import _serialize
from run import _init_v16_lp
from corner_soc_sparse import run_sparse_soc
import corner_soc,corner_soc_sparse
from decimal import Decimal
def go():
    _init_v16_lp();corner_soc.MARGIN=corner_soc_sparse.MARGIN=Decimal('0')
    book,get=r.incumbent()
    n=401;ref=get(n);L=center(ref)[1]
    with np.load(H/'postchildren401.npz') as f:
        v=f['parents']; tags=f['tags']; masks=f['masks']
    with np.load(G/'bridge/post-ab401A.npz') as f:q=center(f['q'][0])[0]
    seen=[];data=[]
    for j,item in enumerate(tags):
        with np.load(G/'bridge'/f'post-ab401{item[4]}.npz') as f:q=center(f['q'][0])[0]
        c=v[j].copy();o=signed_sat(c)[2].max(initial=0);c[:,:2]*=1.+o+5.e-13
        if any(d4(x,c)[0]<=.04 for x in seen):continue
        seen.append(c);val=judge((n,_serialize(c)))[1]
        assert val is not None
        row=dict(tag=str(item),n=n,raw=val,deficit=float(val)-L,d4_src=d4(c,q)[0],d4_inc=d4(c,ref)[0],edges=len(graph(c)^graph(q)))
        data.append((row,c,masks[j]))
    print('distinct',len(data),[s[0]['tag'] for s in data],flush=True)
    np.savez(H/'proved401.npz',Q=np.stack([v[1] for v in data]),L=np.array([float(v[0]['raw']) for v in data]),tags=[v[0]['tag'] for v in data],masks=np.stack([v[2] for v in data]),deficit=[v[0]['deficit'] for v in data])
    (H/'proved401.json').write_text(json.dumps([v[0] for v in data],indent=2))
    for row,c,m in data:
        if row['tag'] not in ('postA-0','postA-2'):continue
        with np.load(G/'bridge/post-ab401A.npz') as f:q=center(f['q'][0])[0]
        trace={}
        z=run_sparse_soc(c,steps=36,budget=30.,initial_radius=.00035,engine='ipm',trace=trace)
        if z is None:z=c
        k=_serialize(z);u=judge((n,k))[1]
        row=dict(**row,soc=trace,after_raw=u,after_deficit=float(u)-L if u else None,after_d4_inc=d4(center(z)[0],ref)[0],after_d4_src=d4(center(z)[0],q)[0],after_edges=len(graph(q)^graph(z)),bridge_drift=float(max(abs(wrap(z[-13:,2]-q[-13:,2])))))
        print(row,flush=True)
        (H/f"deep-{row['tag']}.json").write_text(json.dumps(row,indent=2))
        if u:
            (H/f"deep-{row['tag']}.csv").write_text(k,encoding='utf8')
            np.savez(H/f"deep-{row['tag']}.npz",Q=z[None],L=[float(u)],tags=[row['tag']],masks=m[None],deficit=[float(u)-L])
    assert 'gpu_runtime' not in sys.modules
if __name__=='__main__':go()

