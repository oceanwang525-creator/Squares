import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_10\bridge',rf'{ROOT}\scratch_astra\gen_10\stonesgpu']
from pathlib import Path
import numpy as np
import time,json
import runner as r
from merge_contact_opt import extent
from prep import metrics,wrap,incumbent,mask
import strict as s
D=Path(ROOT)/"scratch_astra/gen_10/stonesgpu"
R=D.parent
r.GEN=D
s.D=D
from prepare import ns0
def run(n,eng,fam,g,fire):
    tic=time.monotonic()
    with np.load(D/f'in{n}.npz') as z:
        Q=z['q'];A=z['a'];m=z['masks'];L=z['L'];tags=z['tags'];inc=float(z['inc'])
    k=len(Q);B=k*4;idx=np.repeat(np.arange(k),4);t=L[idx]
    t1=np.array([extent(q) for q in A])
    x=np.stack([t1,(t1+L)/2,np.full(k,inc),L],axis=1).ravel()
    print('START',n,k,flush=True)
    P,_,_=fire(eng,g,A[idx],x,steps=12000,gammas=(1e-4,1e-7))
    rng=np.random.default_rng(6765+n);fam.rng=np.random.default_rng(7683+n)
    M=m[idx];V=Q[idx];hi=t+.003
    q,esa=fam.run_sa_rect(V,hi,hi,t,t,np.tile(np.geomspace(5e-9,4e-6,4),k),np.full(B,1e-10),np.full(B,np.arctan(.5)),np.zeros(B),np.zeros(B,np.int32),M,np.ones(B),128000)
    assert np.isfinite(q).all() and np.isfinite(esa).all()
    assert np.array_equal(q[M==0].astype('f'),V[M==0].astype('f'))
    drift=np.abs(q-V).max(axis=1);limits=.002*(1+np.arange(B)%4)
    assert np.all(drift<limits[:,None]*np.array([1.,1.,2.])+3e-6),drift
    q[M==0]=V[M==0]
    q,_,e=fire(eng,g,q,t,x=t,y=t,pulse=(0,0,1250))
    champ=q.copy();best=e.copy();accept=0;swap=0
    temp=np.tile([.002,.012,.075,.26],k)*np.maximum(np.median(e.reshape(k,4),1)[idx],1e-14)
    for rd in range(24):
        kick=q.copy()
        shift=np.tile([.00004,.00012,.00032,.00068],k)*rng.uniform(.5,1.25,B)
        kick+=M[:,:,None]*rng.normal(size=kick.shape)*shift[:,None,None]*np.array([1.,1.,.45])
        cr=rng.uniform(.00002,.00038,B)
        sh=rng.uniform(.00011,.00105,B)*np.where((np.arange(B)+rd)%2,-1.,1.)
        prop,_,en=fire(eng,g,kick,t,x=t-cr-sh,y=t-cr+sh,pulse=(160,100,920))
        better=en<best;best[better]=en[better];champ[better]=prop[better]
        take=en<e-temp*np.log(np.maximum(1e-14,rng.random(B)))
        q[take]=prop[take];e[take]=en[take];accept+=int(take.sum())
        ii=np.arange(rd%2,B-1,2);ii=ii[ii%4!=3];jj=ii+1
        assert np.array_equal(idx[ii],idx[jj])
        ex=np.log(np.maximum(1e-14,rng.random(len(ii))))<((1./temp[ii]-1./temp[jj])*(e[ii]-e[jj]))
        x,y=ii[ex],jj[ex];swap+=len(x)
        q[x],q[y]=q[y].copy(),q[x].copy();e[x],e[y]=e[y].copy(),e[x].copy()
    C,_,_=fire(eng,g,champ,t,steps=12000,gammas=(1e-4,1e-7))
    allq=np.concatenate([P,C]); ds=r.batchstats(allq)[:,2]-inc;idx=np.tile(idx,2)
    dd=np.max(np.abs(wrap(allq[:,:,2]-Q[idx,:,2])),1)
    met=dict(n=n,inputs=list(tags),delta=ds.reshape(2,k,4).min(2).tolist(),sadrift=drift.max(0).tolist(),seam=M.sum(1)[::4].tolist(),maxturn=dd.reshape(2,k,4).min(2).tolist(),swaps=swap,takes=accept,peak=list(g.peak),seconds=time.monotonic()-tic)
    if eng is not None:
        tmp=D/f'out{n}.tmp.npz'
        np.savez(tmp,q=allq,deficit=ds,source=tags[idx],idx=idx,arm=np.array(list('A'*B+'B'*B)),drift=dd)
        os.replace(tmp,D/f'out{n}.npz')
        with (D/'gpu.jsonl').open('a') as f:f.write(json.dumps(met)+'\n')
    print(json.dumps(met),flush=True)
if __name__=='__main__':
    ns=list(map(int,sys.argv[2:])) or list(ns0)
    assert set(ns)<=set(ns0) and len(set(ns))==len(ns)
    kernel=s.build()
    if sys.argv[1]=='dry':
        m=s.Mock()
        for n in ns:run(n,None,m,m,m.fire)
        assert 'gpu_runtime' not in sys.modules
        print('CPU dry OK',ns)
    elif sys.argv[1]=='gpu':
        if (Path(ROOT)/'app/solver.pid').exists() or (Path(ROOT)/'STOP.txt').exists():raise RuntimeError('solver or STOP')
        with r.Guard() as g:
            deadline=time.monotonic()+90
            from gpu_engine import GPUEngine
            from family_gpu import FamilyGPUEngine
            eng=GPUEngine(r.DATA/'packing_gpu_fire.cu');fam=FamilyGPUEngine(kernel)
            eng.guard=fam.thermal=g
            for n in ns:
                if time.monotonic()>deadline:raise TimeoutError('wall cap')
                run(n,eng,fam,g,r.fire)
            print('FINISHED',ns,flush=True)
    else:raise ValueError('expected gpu/dry')

