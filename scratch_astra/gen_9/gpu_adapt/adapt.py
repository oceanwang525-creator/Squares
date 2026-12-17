import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\breathe']
from pathlib import Path
import time,json,math
import numpy as np
import breathe as b
from merge_contact_opt import extent
r=b.r
D=Path(__file__).parent
r.GEN=D
def inputs(n):
    seeds=[]
    for l,prefix in [('rect','step_'),('motif','motif'),('chain','hot'),('chain','chain'),('enum','zip')]:
        for f in sorted((D.parent/l).glob(prefix+'*'+str(n)+'.npz')):
            seeds.extend(b.read(f,1))
    if not seeds:return None
    return b.prep(n,seeds)

def two(fam,n,spec):
    inc,tags,Q,M,A,_=spec
    f=len(tags); count=f*4
    i=np.repeat(np.arange(f),4);tiles=np.tile(np.arange(4),f)
    t=np.full(count,inc-.00065);a=A[i];m=M[i];q=Q[i]
    zero=np.zeros(count);mode=np.zeros(count,np.int32)
    wx=t+np.linspace(.035,.085,4)[tiles]
    mid=t+.004
    fam.rng=np.random.default_rng(99310+n)
    sa,_=fam.run_sa_rect(q,wx,wx,mid,mid,np.geomspace(.0018,.012,4)[tiles],np.full(count,2.e-6),a,zero,mode,m,np.ones(count),250000)
    assert np.array_equal(sa[m==0].astype('f'),q[m==0].astype('f'))
    # Restrict displacement relative to NEW graft, not the old incumbent. This protects reconstructed lanes in the initial hot phase.
    d=sa-q;d[:,:,2]=(d[:,:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    dist=np.sqrt((d*d).sum(2))
    s=np.minimum(1.,np.array([.03,.06,.12,.16])[tiles,None]/np.maximum(dist,1.e-11))
    restrained=q+d*s[:,:,None]
    assert np.max(np.abs(restrained[m==0]-q[m==0]))<5.e-6
    out=[]
    for v in (sa,restrained):
        fam.rng=np.random.default_rng(39560+n)
        z,energy=fam.run_sa_rect(v,mid,mid,t-.002,t-.002,np.geomspace(4.5e-5,.0024,4)[tiles],np.full(count,2.e-10),a,zero,mode,m,np.linspace(.55,.75,4)[tiles],400000)
        out.append(z)
    return np.concatenate(out),np.tile(t,2),np.tile(m,(2,1)),np.tile(i,2),np.tile(a,2)
def go(eng,fam,g,n,spec):
    start=time.monotonic()
    inc,tags,Q,M,A,_=spec
    q,t,m,ids,angles=two(fam,n,spec)
    rng=np.random.default_rng(58242+n)
    h=len(q)//2; k=np.arange(2*h); ar=np.arange(h)
    q,t,e=r.fire(eng,g,q,t,x=t,y=t,pulse=(0,0,1400))
    best=e.copy();champ=q.copy()
    temp=np.tile([.001,.02,.1,.45],len(q)//4)*np.repeat(np.maximum(np.median(e.reshape(-1,4),axis=1),1.e-12),4)
    accepted=0
    for rd in range(28):
        focus=np.tile((rng.random(m[:h].shape)*m[:h]).argmax(1),2)
        dp=q[:,:,:2]-q[k,focus,:2][:,None,:]
        scale=np.tile(np.array([.11,.28,.72,1.]),h//4)*rng.uniform(.012,.125,h)
        kick=q.copy()
        # Baseline: radial kicks. Alternative: narrow, alternating tangential and transverse coherent lane slides.
        w=np.exp(-np.sum(dp[:h]*dp[:h],axis=2)/[3.,8.,21.][rd%3])
        xy=rng.normal(size=(h,2));theta=rng.uniform(-.65,.65,h)
        kick[:h,:,:2]+=w[:,:,None]*(scale[:,None,None]*xy[:,None])
        kick[:h,:,2]+=w*(scale*theta)[:,None]
        ang=q[h+ar,focus[h:],2]+(rd%2)*np.pi/2
        unit=np.stack([np.cos(ang),np.sin(ang)],axis=1)
        proj=np.sum(dp[h:]*unit[:,None],axis=2); orth=np.sum(dp[h:]*unit[:,None,::-1]*[1,-1],axis=2)
        ww=np.exp(-proj**2/36.-orth**2/.7)*(.2+.8*m[h:])
        s=scale*np.sign(xy[:,0])*.65
        kick[h:,:,:2]+=ww[:,:,None]*(s[:,None,None]*unit[:,None])
        kick[h:,:,2]+=ww*(scale*theta*.35)[:,None]
        cr=rng.uniform(.001,.016,h);sh=rng.uniform(.011,.054,h)*np.where((ar+rd)%2,-1.,1.)
        # Smaller reversible anisotropic pulses only in adaptive arm.
        dx=np.r_[cr+sh,(cr+sh)*.30];dy=np.r_[cr-sh,(cr-sh)*.30]
        prop,_,en=r.fire(eng,g,kick,t,x=t-dx,y=t-dy,pulse=(320,180,1180))
        win=en<best;best[win]=en[win];champ[win]=prop[win]
        keep=en<e-temp*np.log(np.tile(rng.uniform(1.e-14,1,h),2))
        q[keep]=prop[keep];e[keep]=en[keep];accepted+=int(keep.sum())
        if rd%2:
            ii=np.arange(rd//2%2,h-1,2);ii=ii[ii%4!=3];ii=np.r_[ii,ii+h];jj=ii+1
            swap=np.log(np.tile(rng.uniform(1.e-14,1,len(ii)//2),2))<((1./temp[ii]-1./temp[jj])*(e[ii]-e[jj]))
            x,y=ii[swap],jj[swap];q[x],q[y]=q[y].copy(),q[x].copy();e[x],e[y]=e[y].copy(),e[x].copy()
    sel=4*np.arange(len(q)//4)+np.argmin(best.reshape(-1,4),axis=1)
    c,t0,_=r.fire(eng,g,champ[sel],t[sel],x=t[sel],y=t[sel],pulse=(0,0,2200))
    one,_,_=r.fire(eng,g,c,t0,steps=2500,gammas=(.0012,1.e-7))
    twoq,_,_=r.fire(eng,g,one,np.array([extent(x) for x in one]),steps=8000,gammas=(.0001,2.e-7))
    s=r.batchstats(twoq);s1=r.batchstats(one);better=s1[:,2]<s[:,2];twoq[better]=one[better];s[better]=s1[better]
    deficit=(s[:,2]-inc).reshape(2,-1)
    np.savez(D/f'pair{n}.npz',q=twoq,deficit=deficit,tags=tags,inc=inc)
    row=dict(n=n,tags=tags,deficit=deficit.tolist(),mins=deficit.min(1).tolist(),wins=int((deficit[1]<deficit[0]).sum()),peak=g.peak,seconds=time.monotonic()-start)
    with (D/'test.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
def run():
    specs={n:inputs(n) for n in (499,989,981,641,341,303,804)}
    for n,s in specs.items():
        if s is None:continue
        q,t,m,i,a=two(b.Mock(),n,s)
        print('CPU MOCK',n,len(q),s[1],flush=True)
    assert 'gpu_runtime' not in sys.modules
    if sys.argv[1:]!=['gpu']:return
    if (Path(ROOT)/'app/solver.pid').exists() or (Path(ROOT)/'STOP.txt').exists():raise RuntimeError('GPU unavailable')
    with r.Guard() as g:
        from gpu_engine import GPUEngine
        from family_gpu import FamilyGPUEngine
        eng=GPUEngine(r.DATA/'packing_gpu_fire.cu');fam=FamilyGPUEngine();eng.guard=fam.thermal=g
        end=time.monotonic()+52.
        for n,spec in specs.items():
            if time.monotonic()>end:break
            if spec is not None:go(eng,fam,g,n,spec)
if __name__=='__main__':run()