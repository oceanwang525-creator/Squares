import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_10\bridge']
from pathlib import Path
import numpy as np
import time,json
import runner as r
from merge_contact_opt import extent
D=Path(__file__).resolve().parent;G9=D.parent.parent/'gen_9';ROOT=Path(ROOT)
r.GEN=D
from prep import cases,wrap
import argparse,hashlib
def build():
    src=(r.DATA/'family_gpu_kernels.cu').read_text(encoding='utf8')
    mark='        idx = __shfl_sync(0xffffffff, idx, 0);'
    assert src.count(mark)==1
    src=src.replace(mark,'        if (strict_mask) move_kind = 0;\n'+mark)
    mark='                float limX = hWx - 0.44f, limY = hHy - 0.44f;'
    assert src.count(mark)==2
    guard="""                // Trust box uses *initial* pose per physical square, not last accepted proposal.
                // Global input remains immutable until the warp has finished all SA steps.
                if (strict_mask) {
                    const float4 seed = positions[base+idx];
                    const float eps = 0.0020f * (1 + (b & 3));
                    nx = fminf(seed.x+eps,fmaxf(seed.x-eps,nx));
                    ny = fminf(seed.y+eps,fmaxf(seed.y-eps,ny));
                    na = fminf(seed.z+2.f*eps,fmaxf(seed.z-2.f*eps,na));
                }
"""
    left,right=src.rsplit(mark,1);src=left+guard+mark+right
    dst=D/'trust.cu'
    if dst.exists():assert dst.read_text(encoding='utf8')==src
    else:dst.write_text(src,encoding='utf8')
    print('Trust kernel',hashlib.sha256(dst.read_bytes()).hexdigest(),flush=True)
    return dst

def read(n):
    with np.load(D/f'prep{n}.npz',allow_pickle=False) as z:
        q=z['original'];a=z['alm'];m=z['mask'];L=float(z['L']);inc=float(z['inc']);tag=str(z['tag'])
        assert (q.shape==a.shape==(n,3) and m.shape==(n,) and m[-13:].all() and m.sum()<.5*n and np.isfinite(np.r_[a,q]).all() and L<inc)
        return q,a,m,L,inc,tag
def campaign(eng,fam,g,n,fire):
    start=time.monotonic();ref,a,mask,L,inc,tag=read(n)
    print('START',n,tag,L,flush=True)
    # B: 8 replicas, 2 independent ladders of 4 chains each. Hard seam sampling.
    rng=np.random.default_rng(95621+n);fam.rng=np.random.default_rng(45217+n)
    B=8;t=np.full(B,L);hi=t+.003;z=np.zeros(B)
    angle=np.full(B,np.arctan(.5))
    m=np.broadcast_to(mask,(B,n)).copy();Q=np.broadcast_to(ref,(B,n,3)).copy()
    q,esa=fam.run_sa_rect(Q,hi,hi,t,t,np.geomspace(5e-9,4e-6,B),np.full(B,1e-10),angle,z,np.zeros(B,np.int32),m,np.ones(B),128000)
    assert np.isfinite(q).all() and np.isfinite(esa).all()
    assert np.array_equal(q[m==0].astype(np.float32),Q[m==0].astype(np.float32))
    # Reject rare large SA domain flips, never silently retain a displaced core.
    bad=np.max(abs(wrap(q[:,-13:,2]-Q[:,-13:,2])),axis=1)>.075
    max_change=np.abs(q-Q).max(axis=1)
    limits=.002*(1+np.arange(B)%4)
    assert not np.any(bad) and np.all(max_change<limits[:,None]*np.array([1.,1.,2.])+3e-6),max_change
    q[m==0]=Q[m==0]
    q,_,e=fire(eng,g,q,t,x=t,y=t,pulse=(0,0,1250))
    champ=q.copy();best=e.copy()
    temp=np.tile([.002,.012,.075,.26],2)*max(float(np.median(e)),1e-14)
    accept=swap=0
    for rd in range(24):
        kick=q.copy()
        # Hard-mask stochastic proposals; mechanical compliance and FP64 recovery are full field.
        shift=np.tile([0.00004,0.00012,0.00032,0.00068],2)*rng.uniform(.5,1.25,B)
        kick+=m[:,:,None]*rng.normal(size=kick.shape)*shift[:,None,None]*np.array([1.,1.,.45])
        cr=rng.uniform(.00002,.00038,B)
        sh=rng.uniform(.00011,.00105,B)*np.where((np.arange(B)+rd)%2,-1.,1.)
        prop,_,en=fire(eng,g,kick,t,x=t-cr-sh,y=t-cr+sh,pulse=(160,100,920))
        better=en<best;best[better]=en[better];champ[better]=prop[better]
        take=en<e-temp*np.log(np.maximum(1e-14,rng.random(B)))
        q[take]=prop[take];e[take]=en[take];accept+=int(take.sum())
        ii=np.arange(rd%2,B-1,2);ii=ii[ii%4!=3];jj=ii+1
        exch=np.log(np.maximum(1e-14,rng.random(len(ii))))<((1./temp[ii]-1./temp[jj])*(e[ii]-e[jj]))
        x,y=ii[exch],jj[exch];swap+=len(x)
        q[x],q[y]=q[y].copy(),q[x].copy();e[x],e[y]=e[y].copy(),e[x].copy()
    C,bl,be=fire(eng,g,champ,t,steps=12000,gammas=(1e-4,1e-7))
    allq=C; st=r.batchstats(allq)
    delta=st[:,2]-inc
    drift=np.max(abs(wrap(allq[:,-13:,2]-ref[-13:,2])),axis=1)
    rec=dict(n=n,tag=tag,L=L,inc=inc,active=int(mask.sum()),reject_sa=int(bad.sum()),rounds=24,accepted=accept,exchanges=swap,fp64=12000,peak=list(g.peak),sa_max_change=max_change.max(axis=0).tolist(),deltaB=float(delta.min()),seconds=time.monotonic()-start)
    if eng is not None:
        dest=D/f'strict{n}.npz'
        tmp=D/f'strict{n}.tmp.npz'
        np.savez(tmp,q=allq,deficit=delta,source=np.array([f'orthbridge{n}:{tag}:{i}' for i in 'B'*len(C)]),arm=np.array(list('B'*len(C))),raw=st,drift=drift,fp64_L=bl,fp64_energy=be,sa_energy=esa,champion_energy=best)
        os.replace(tmp,dest)
        with (D/'strict.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
    print(json.dumps(rec),flush=True)
class Mock:
    peak=[0,0]
    def run_sa_rect(self,Q,hi,hiy,T,Ty,temp,te,ang,z,mode,mask,prob,steps):
        assert (np.allclose(hi-T,.003) and np.allclose(hiy-Ty,.003) and np.max(temp)<=1e-4 and np.min(prob)==1 and np.all(mask.sum(axis=1)>0) and steps==128000)
        return Q.astype('f').astype('d'),np.zeros(len(Q))
    def fire(self,eng,g,q,t,**kw):
        if 'steps' in kw:assert kw['steps']==12000 and q.dtype==np.float64
        return q,t,np.arange(len(q),dtype=float)*1e-9
if __name__=='__main__':
    mode=sys.argv[1]; ns=list(map(int,sys.argv[2:])) or [401,582,758,703,530]
    kernel=build()
    assert len(set(ns))==len(ns) and set(ns)<=set(cases)
    if mode=='dry':
        m=Mock()
        for n in ns:campaign(None,m,m,n,m.fire)
        assert 'gpu_runtime' not in sys.modules
        print('CPU dry OK',len(ns))
    elif mode=='gpu':
        if (ROOT/'app/solver.pid').exists() or (ROOT/'STOP.txt').exists():raise RuntimeError('main solver or stop')
        with r.Guard() as g:
            from gpu_engine import GPUEngine
            from family_gpu import FamilyGPUEngine
            eng=GPUEngine(r.DATA/'packing_gpu_fire.cu');fam=FamilyGPUEngine(kernel)
            eng.guard=fam.thermal=g
            deadline=time.monotonic()+180.
            for n in ns:
                if time.monotonic()>=deadline:raise TimeoutError('campaign wall cap')
                campaign(eng,fam,g,n,r.fire)
            print('FINISHED',list(ns),flush=True)
    else:raise ValueError(mode)

