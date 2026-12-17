import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
import json,time,hashlib,subprocess,math,argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from merge_contact_opt import contacts,extent
from family_bricks import half_extent
import runner as r
D=Path(__file__).resolve().parent; G9=D.parent; G7=G9.parent/'gen_7';G6=G9.parent/'gen_6';r.GEN=D
ROOT=Path(ROOT)
book,get=r.incumbent()
ref=json.loads((r.DATA/'leader_ref.json').read_bytes())
def mask(q,t,given):
    i,j,_,_,gap,*_=contacts(q)
    d=gap.min(axis=1)
    wall=np.max(np.abs(q[:,:2]),axis=1)+half_extent(q[:,2])-.5*t
    risk=np.zeros(len(q))
    np.maximum.at(risk,i,-d);np.maximum.at(risk,j,-d)
    risk=np.maximum(risk,wall)
    # Exclude inactive near-perfect domains: relax strongest 2% defects + one ring only.
    ids=np.flatnonzero(risk>max(1.e-6,.10*risk.max()))
    ids=ids[np.argsort(-risk[ids])[:max(3,len(q)//50)]]
    if len(ids)==0: ids=np.argsort(-wall)[:6]
    core=np.zeros(len(q),bool)
    if given is not None and 0<np.mean(given)<.6: core=np.array(given,dtype=bool)
    dist=cKDTree(q[ids,:2]).query(q[:,:2])[0]
    m=core|(dist<1.66)
    if m.mean()>.66:m=(dist<=np.quantile(dist,.27))
    if m.all():
        loc=q[ids[np.argmax(wall[ids])],:2]
        m=np.linalg.norm(q[:,:2]-loc,axis=1)<3.
    if not m.any() or m.all():raise ValueError('invalid seam mask')
    return m.astype(np.uint8)
def read(p,limit=6):
    with np.load(p,allow_pickle=False) as z:
        k=next(k for k in ['Q','P','q'] if k in z)
        a=z[k]
        if a.ndim==2:a=a[None]
        if len(a)==0: return []
        b,n,_=a.shape
        if not 2<=n<=1000 or _!=3 or not np.isfinite(a).all():raise ValueError(p)
        mm=next((np.broadcast_to(z[key],(b,n)) for key in ['mask','masks'] if key in z),None)
        tags=z['tags'] if 'tags' in z else np.arange(b).astype(str)
        q=np.stack([r.pose(x) for x in a]);stats=r.batchstats(q)
        if p.stem.startswith('saw'):idx=[i for i,x in enumerate(tags) if x in ('saw','fixed_saw','anchor','fixed_anchor')]
        else:idx=np.argsort(stats[:,1]+np.maximum(0,stats[:,0]-extent(get(n)))*.4)[:limit]
        return [(p.parent.name+'/'+p.stem+':'+str(tags[i]),q[i],mm[i] if mm is not None else None) for i in idx]
def collect(names):
    cases={}
    def add(rows):
        for lab,q,m in rows:
            cases.setdefault(len(q),[]).append((lab,q,m))
    for name in names:
        if name=='saw':
            paths=sorted((G7/'anchor').glob('saw*.npz'))
            assert len(paths)>=6
            for path in paths:add(read(path))
        elif name=='cross':
            for path in sorted((G6/'cross').glob('period*.npz')):add(read(path,3))
            for path in sorted((G7/'fixed').glob('cross*.npz')):add(read(path,2))
            sys.path.append(str(G7/'fixed'))
            from fixed import soft
            r.GEN=D
            for n in [877,654]:add([(f'soft{n}:{i}',x,None) for i,x in enumerate(soft(n))])
        elif name in ('rook','chain7'):
            for p in sorted((G7/'nonlocal').glob(('rook' if name=='rook' else 'chain')+'*.npz')): add(read(p,3))
        elif name=='dk':add(read(G7/'anchor'/'DK641.npz'))
        elif name in ('enum','motif','chain','rect','stepped'):
            for p in sorted((G9/name).glob('*.npz')): add(read(p,3))
        else:
            path=(G9/name).resolve()
            assert path.is_relative_to(G9) and path.is_file()
            add(read(path,6))
    return cases
def prep(n,seeds):
    inc=float(extent(get(n)));target=min(float(ref.get(str(n),inc-.002))+.001,inc-.00055)
    target=max(target,inc-.013)
    tags=[a for a,_,_ in seeds]
    q=np.stack([x for _,x,_ in seeds])
    m=np.stack([mask(x,target,y) for _,x,y in seeds])
    ang=np.asarray([np.median(u) if len(u:=np.abs(x[:,2][abs(x[:,2])>.06])) else np.arctan(.5) for x in q])
    t=np.full(len(q),target)
    return inc,tags,q,m,ang,t
def phase12(fam,n,npk,reps,seed):
    inc,tags,Q,M,A,targets=npk
    fam.rng=np.random.default_rng(seed)
    idx=np.repeat(np.arange(len(Q)),reps);lad=np.tile(np.arange(reps),len(Q));b=len(idx)
    assert b<=256
    T=np.where(lad%2==0,targets[idx],inc-.00055)
    start=T+np.linspace(.035,.085,reps)[lad]
    half=T+.004;end=T-.002
    a=A[idx];mask0=M[idx]
    t0=np.geomspace(.0018,.012,reps)[lad];zero=np.zeros(b);mode=np.zeros(b,np.int32)
    prime=Q[idx]
    sa1,e1=fam.run_sa_rect(prime,start,start,half,half,t0,np.full(b,2e-6),a,zero,mode,mask0,np.ones(b),250000)
    if not np.isfinite(sa1).all(): raise ValueError('SA1 invalid')
    cores=mask0==0
    if not np.array_equal(sa1[cores].astype(np.float32),prime[cores].astype(np.float32)):raise ArithmeticError('phase A moved frozen core')
    prob=np.linspace(.55,.75,reps)[lad]
    sa2,e2=fam.run_sa_rect(sa1,half,half,end,end,np.geomspace(.000045,.0024,reps)[lad],np.full(b,2e-10),a,zero,mode,mask0,prob,400000)
    assert np.isfinite(sa2).all() and np.isfinite(e2).all()
    return sa2,e1,e2,T,idx,mask0
def campaign(eng,fam,g,n,spec,reps,rounds,seed,path):
    st=time.monotonic();inc,tags,Q,M,A,targets=spec
    rng=np.random.default_rng(seed+19)
    print('START',n,'inputs',tags,'inc',inc,flush=True)
    q,e1,e2,T,idx,m=phase12(fam,n,spec,reps,seed)
    # Same seeds, boxes and initial RNG for the historical 90k two-pulse arm.
    fam.rng=np.random.default_rng(seed)
    z0=np.zeros(len(T));lad=np.tile(np.arange(reps),len(Q))
    control,co=fam.run_sa_rect(Q[idx],T,T,T,T,10**(-5.2+2.25*(lad%6)/5),np.full(len(T),1.e-9),A[idx],z0,np.zeros(len(T),np.int32),m,.78+.17*(lad%3)/2,90000)
    keep=np.concatenate([a[np.argsort(co[a])[:2]] for i in range(len(Q)) for a in [np.flatnonzero(idx==i)]])
    control=control[keep];ct=T[keep];clabel=idx[keep]
    for j in range(2):
        d=rng.uniform(.004,.024,len(ct));sgn=(-1.)**(np.arange(len(ct))+j)
        control,_,_=r.fire(eng,g,control,ct,x=ct-d*(1+sgn),y=ct-d*(1-sgn),pulse=(300,260,1750))
    control,_,_=r.fire(eng,g,control,ct,x=ct,y=ct,pulse=(0,0,2200))
    # Four replicas share IDENTICAL target box per ladder.
    idx4=np.arange(len(T)).reshape(-1,reps)
    ix=np.stack([idx4[:,::2],idx4[:,1::2]],1).reshape(-1)
    q=q[ix];T=T[ix];m=m[ix];idx=idx[ix]
    assert np.ptp(T.reshape(-1,4),axis=1).max()<1e-11
    b=len(q);k=np.arange(b)
    q,_,energy=r.fire(eng,g,q,T,x=T,y=T,pulse=(0,0,1450))
    champ=q.copy();best=energy.copy();einit=energy.copy()
    temp=np.tile([.001,.02,.1,.45],b//4)*np.repeat(np.maximum(np.median(energy.reshape(-1,4),axis=1),1.e-12),4)
    # True Metropolis + neighboring-temperature replica exchange, only within common target/source.
    accepted=exchanges=0
    for rd in range(rounds):
        amp=np.tile([.11,.28,.72,1.],b//4)
        focus=(rng.random(m.shape)*m).argmax(1)
        dp=q[:,:,:2]-q[k,focus,:2][:,None,:]
        w=np.exp(-np.sum(dp*dp,axis=2)/[3.,8.,21.][rd%3])
        kick=q.copy()
        scale=amp*rng.uniform(.012,.125,b)
        kick[:,:,:2]+=w[:,:,None]*(scale[:,None,None]*rng.normal(size=(b,1,2)))
        kick[:,:,2]+=w*(scale*rng.uniform(-.65,.65,b))[:,None]
        cr=rng.uniform(.001,.016,b)
        sh=rng.uniform(.011,.054,b)*np.where((k+rd)%2,-1.,1.)
        prop,_,en=r.fire(eng,g,kick,T,x=T-cr-sh,y=T-cr+sh,pulse=(320,180,1180))
        win=en<best;best[win]=en[win];champ[win]=prop[win]
        keep=en<energy-temp*np.log(np.maximum(1.e-14,rng.random(b)))
        q[keep]=prop[keep];energy[keep]=en[keep];accepted+=int(keep.sum())
        if rd%2==1:
            ii=np.arange((rd//2)%2,b-1,2);ii=ii[ii%4!=3];jj=ii+1
            swap=np.log(np.maximum(1.e-14,rng.random(len(ii))))<((1./temp[ii]-1./temp[jj])*(energy[ii]-energy[jj]))
            x,y=ii[swap],jj[swap]
            q[x],q[y]=q[y].copy(),q[x].copy();energy[x],energy[y]=energy[y].copy(),energy[x].copy()
            exchanges+=int(swap.sum())
    # Retain each ladder champion, including control geometry, not only a single best.
    sel=4*np.arange(b//4)+np.argmin(best.reshape(-1,4),axis=1)
    c=champ[sel];c,T0,ec=r.fire(eng,g,c,T[sel],x=T[sel],y=T[sel],pulse=(0,0,2200))
    c=np.concatenate([c,control]);T0=np.r_[T0,ct]
    one,v1,_=r.fire(eng,g,c,T0,steps=2500,gammas=(.0012,1.e-7))
    two,v2,_=r.fire(eng,g,one,np.asarray([extent(x) for x in one]),steps=8000,gammas=(.0001,2.e-7))
    ss=r.batchstats(two);s1=r.batchstats(one);better=s1[:,2]<ss[:,2]
    two[better]=one[better];ss[better]=s1[better]
    delta=ss[:,2]-inc
    ctrl=delta[len(sel):];np.savez(D/f'{path}-{n}-old.npz',q=two[len(sel):],deficit=ctrl,source=np.asarray(tags)[clabel],box=ct)
    delta=delta[:len(sel)];two=two[:len(sel)];ss=ss[:len(sel)]
    np.savez(D/f'{path}-{n}.npz',q=two,deficit=delta,source=np.asarray(tags)[idx[sel]],box=T[sel],pen=ec,active=m[sel].sum(1),raw=ss)
    j=int(np.argmin(delta))
    out=dict(n=n,tag=path,inc=inc,chains=b,rounds=rounds,fp64=len(sel),inputs=tags,sa1min=float(e1.min()),sa2min=float(e2.min()),crush0=float(einit.min()),crushMin=float(best.min()),accepted=accepted,exchanges=exchanges,deficit=delta.tolist(),control=float(ctrl.min()),best=float(delta[j]),bestTag=tags[idx[sel][j]],seconds=time.monotonic()-st,peak=g.peak)
    with (D/'gpu.jsonl').open('a') as f:f.write(json.dumps(out)+'\n')
    print('RESULT',n,out['bestTag'],round(out['best'],11),'old',round(out['control'],11),'fp64',len(sel),'sec',round(out['seconds'],2),'peak',g.peak,flush=True)
class Mock:
    def __init__(self):self.count=0
    def run_sa_rect(self,p,x,y,x1,y1,t0,t1,a,zero,mode,m,sprob,steps):
        self.count+=1
        assert np.all((m.sum(1)>0)&(m.sum(1)<len(p[0])))
        if steps==250000:assert np.all(sprob==1) and (x-x1).min()>.03 and (x-x1).max()<.082
        else:assert steps==400000 and np.all((sprob>=.55)&(sprob<=.75)) and np.allclose(x-x1,.006)
        return p.astype('f').astype('d'),np.arange(len(p))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['dry','gpu']);ap.add_argument('paths',nargs='+')
    ap.add_argument('--targets',nargs='+',type=int);ap.add_argument('--tag',default='wave1');ap.add_argument('--rounds',type=int,default=32,choices=range(28,45));ap.add_argument('--reps',type=int,default=8,choices=(8,16))
    args=ap.parse_args()
    assert args.tag.isalnum()
    all_jobs=collect(args.paths);order=args.targets if args.targets else sorted(all_jobs)
    specs={}
    for n in order:
        if n not in all_jobs:continue
        seeds=all_jobs[n][:256//args.reps]
        z=prep(n,seeds)
        mf=Mock();phase12(mf,n,z,args.reps,3477+n);assert mf.count==2
        print('MOCK OK',n,len(seeds),round(z[3].mean(),4),z[1],flush=True)
        specs[n]=z
    assert specs
    if args.mode=='dry':
        assert 'gpu_runtime' not in sys.modules, 'unexpected GPU import'
        return
    if (ROOT/'app/solver.pid').exists() or (ROOT/'STOP.txt').exists():raise RuntimeError('main solver or stop')
    with r.Guard() as g:
        from gpu_engine import GPUEngine
        from family_gpu import FamilyGPUEngine
        eng=GPUEngine(r.DATA/'packing_gpu_fire.cu');fam=FamilyGPUEngine();eng.guard=fam.thermal=g
        deadline=time.monotonic()+180.
        for n,z in specs.items():
            if time.monotonic()>deadline:print('wall cap');break
            campaign(eng,fam,g,n,z,args.reps,args.rounds,56470+n,args.tag)
if __name__=='__main__':main()
