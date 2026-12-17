import os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
import argparse, csv, ctypes as c, hashlib, io, json, math, msvcrt, re, subprocess, threading, time
from pathlib import Path
from decimal import Decimal
import numpy as np
from merge_contact_opt import contacts, extent, geometry
from long_ipm import _alm_prepolish
from sqp_ipm_polish import ipm_exact_hessian_polish

HERE=Path(__file__).resolve().parent
ROOT=Path(ROOT)
DATA=ROOT/'.public-merge-inputs'
GEN=HERE.parent
def say(*x):print(*x,flush=True)
def pose(q):
    a=np.asarray(q,dtype=np.float64).copy()
    c0=a[:,None,:2]+geometry(a)[1]
    a[:,:2]-=(c0.min((0,1))+c0.max((0,1)))/2
    a[:,2]=(a[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return a
def stats(x,protect=0.0):
    q=pose(x)
    g=float(contacts(q)[4].min(initial=0.0))
    L=float(extent(q))
    if g<=-1: return np.array([L,-g,np.inf])
    q[:,:2]*=(1.+protect)/(1.+g)
    return np.array([L,-g,float(extent(q))])
def batchstats(Q):
    return np.array([stats(q) for q in Q])
def incumbent():
    valid=[]
    for j in ROOT.glob('optimized-*.json'):
        p=j.with_suffix('.csv')
        if not p.is_file():continue
        d=json.loads(j.read_text(encoding='utf8'))
        if d.get('valid')==[1000,1000]:
            valid.append((max(map(Decimal,d['scores'])),p,d['sha256']))
    _,p,sha=min(valid)
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha
    lines=raw.splitlines()
    assert len(lines)==500501
    def get(n):
        i=1+n*(n-1)//2
        a=np.array([row.split(b',')[3:6] for row in lines[i:i+n]],dtype=float)
        assert a.shape==(n,3)
        return pose(a)
    return p,get

def load_batch(file):
    with np.load(file,allow_pickle=False) as z:
        q=np.array(z['q'],dtype=float)
        if q.ndim==2:q=q[None]
        if q.ndim!=3 or q.shape[-1]!=3 or not 1<=len(q)<=8192 or not 2<=q.shape[1]<=1000 or not np.isfinite(q).all():
            raise ValueError('q must be a finite batch of n×3 positions, angles radians')
        masks=np.broadcast_to(z['mask'],q.shape[:2]).astype(bool).copy() if 'mask' in z else np.ones(q.shape[:2],bool)
        masks[~masks.any(1)]=True
        tags=np.arange(len(q)).astype(str)
        if 'tags' in z:
            try:tags=np.broadcast_to(z['tags'],(len(q),)).astype(str)
            except ValueError:pass
        target=None
        for key in ['target','L']:
            if key in z:
                try:
                    lv=np.atleast_1d(z[key]).astype(float).ravel()
                    if len(lv)==1 and np.isfinite(lv[0]):target=float(lv[0])
                    break
                except ValueError:pass
    return np.array([pose(p) for p in q]),masks.astype(np.uint8),tags,target

class Guard:
    def __init__(self):
        self.stop=threading.Event()
        self.n=0
        self.peak=[0.,0.]
    def sample(self):
        if (ROOT/'app/solver.pid').exists() or (GEN/'STOP_GPU.txt').exists() or (ROOT/'STOP.txt').exists():
            raise RuntimeError('Host solver PID or stop marker present')
        out=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.used','--format=csv,noheader,nounits','-i','0'],timeout=2,creationflags=subprocess.CREATE_NO_WINDOW)
        t,m=map(float,out.strip().split(b','))
        if not (0<t<70 and 0<=m<7800):raise RuntimeError(f'SAFETY: {t} C / {m} MiB')
        if not self.n and (m>=6200 or t>=63):raise RuntimeError(f'No safe startup margin: {t} C / {m} MiB')
        self.peak=[max(self.peak[0],t),max(self.peak[1],m)]
        self.n+=1
        self.last=time.monotonic()
        return t,m
    def watch(self):
        try:
            while not self.stop.wait(.25):self.sample()
        except BaseException as ex:
            say('SAFETY ABORT, own GPU process only:',repr(ex))
            os._exit(71)
    def __enter__(self):
        self.lock=(GEN/'gpu.lock').open('a+b')
        self.lock.seek(0)
        msvcrt.locking(self.lock.fileno(),msvcrt.LK_NBLCK,1)
        say('guard initial C/MiB',self.sample(),'pid',os.getpid())
        self.worker=threading.Thread(target=self.watch,daemon=True)
        self.worker.start()
        return self
    def check(self):
        if (time.monotonic()-self.last)>2.7 or not self.worker.is_alive():raise RuntimeError('stale GPU telemetry')
    def __exit__(self,*_):
        self.stop.set()
        self.worker.join(timeout=3.)
        say('guard peak C/MiB',self.peak,'samples',self.n)
        self.lock.close()

def fire(eng,g,q,l,*,steps=None,gammas=None,x=None,y=None,pulse=(240,240,1000)):
    from gpu_runtime import upload,download,launch,check,drv
    g.check()
    B,n=q.shape[:2];dtype=np.float64 if steps else np.float32
    p=np.zeros((B,n,4),dtype);p[:,:,:3]=q
    E=np.zeros((B,n),dtype)
    l=np.ascontiguousarray(l,dtype=dtype).copy()
    a=[p,l,E] if steps else [p,np.asarray(x,dtype=dtype,order='C'),np.asarray(y,dtype=dtype,order='C'),l,E]
    if steps:
        fn=eng.k_f64_varL;params=[c.c_int(n),c.c_int(steps),*map(c.c_double,gammas)]
    else:
        fn=eng.k_f32_crush;params=[c.c_int(n),*map(c.c_int,pulse),c.c_float(.00012),c.c_float(1e-7)]
    d=[]
    try:
        for arr in a:d.append(upload(arr))
        launch(fn,B,((n+31)//32)*32,*d,*params)
        for idx in (0,-1,-2):download(d[idx],a[idx])
    finally:
        for buf in d:check(drv.cuMemFree_v2(buf))
    if not (np.isfinite(p).all() and np.isfinite(l).all() and np.isfinite(E).all()):raise ArithmeticError('nonfinite GPU output')
    return p[:,:,:3].astype(float),l.astype(float),E.sum(1).astype(float)

def plan(B,S,schedule):
    b=np.arange(B);src=b%S
    if schedule=='repeat':opening=b%8
    elif schedule=='block':opening=(b//S)%8
    elif schedule=='latin':opening=(b%8 + b//24 + 3*((b//8)%3))%8 if S==8 else (b//S+src)%8
    else:raise ValueError(schedule)
    return src,opening

def run_gpu(eng,fam,g,seeds,mask,L,ref,args):
    n=len(ref);S=len(seeds);B=args.B
    t0=time.perf_counter()
    rng=np.random.default_rng(args.rng);fam.rng=np.random.default_rng(args.rng+1)
    src,opening=plan(B,S,args.opening)
    wx0=L+(.012+.090*opening/7)*args.breathe
    wx1=L-.001-.014*((np.arange(B)//8)%6)/5
    T0=10.**(-3.8+1.8*(np.arange(B)%6)/5)
    A=np.array([np.median(np.abs(p[:,2][np.abs(p[:,2])>.05])) if np.any(np.abs(p[:,2])>.05) else np.arctan(.5) for p in seeds])[src]
    prob=np.full(B,args.sprob)
    # In this kernel sprob >=0.999 is a hard mask. Keep every square movable.
    prob[~mask[src].all(1)]=np.minimum(.98,prob[~mask[src].all(1)])
    qsa,esa=fam.run_sa_rect(seeds[src],wx0,wx0,wx1,wx1,T0,np.full(B,1.e-9),A,np.zeros(B),np.zeros(B,dtype=np.int32),mask[src],prob,args.sa)
    t1=time.perf_counter()
    if not(np.isfinite(qsa).all() and np.isfinite(esa).all()):raise ArithmeticError('Nonfinite SA')
    # Round-robin selection: never starve a seed by truncating a flat rank list.
    ordered=[idx[np.argsort(esa[idx])] for k in range(S) if len(idx:=np.flatnonzero(src==k))]
    picks=np.array([idx[j] for j in range(max(map(len,ordered))) for idx in ordered if j<len(idx)][:args.keep],dtype=int)
    # Direct path protects existing near-optimal structures against destructive SA.
    direct=np.arange(min(S,args.direct),dtype=int)
    q=np.concatenate((qsa[picks],seeds[direct]))
    which=np.r_[src[picks],direct]
    K=len(q)
    for rd in range(args.crush):
        cr=rng.uniform(.004,.02,K)
        sh=rng.uniform(-.022,.022,K)
        if len(direct):sh[len(picks):]=0.;cr[len(picks):]=0.
        q,_,_ = fire(eng,g,q,np.full(K,L),x=L-cr+sh,y=L-cr-sh)
    z=np.full(K,L)
    q,_,ec=fire(eng,g,q,z,x=z,y=z,pulse=(0,0,1200))
    t2=time.perf_counter()
    # No gating on noisy estimated advantage: every retained candidate runs BOTH FP64 passes.
    q=np.concatenate((np.array([ref]),q))
    q1,v1,e1=fire(eng,g,q,np.maximum(L,[extent(p) for p in q]),steps=2500,gammas=(.0012,1.e-7))
    t3=time.perf_counter()
    q2,v2,e2=fire(eng,g,q1,np.array([extent(p) for p in q1]),steps=8000,gammas=(.0001,2.e-7))
    t4=time.perf_counter()
    s1,s2=map(batchstats,[q1,q2]);champ=q2.copy()
    better=s1[:,2]<s2[:,2];champ[better]=q1[better]
    out={'q':champ[1:],'q1':q1,'q2':q2,'rawL1':v1,'rawL2':v2,'stats1':s1,'stats2':s2,'source':which,'opening':opening,'sa_source':src,'sa_cost':esa,'picks':picks,'crush_energy':ec,'fp64_energy1':e1,'fp64_energy2':e2,'sprob':prob}
    costs=np.diff([t0,t1,t2,t3,t4]);control=float(min(s1[0,2],s2[0,2]));best=float(min(s1[1:,2].min(),s2[1:,2].min()))
    say('GPU',n,'SA,crush,FP64_2500,FP64_8000',costs.round(4).tolist(),'control L',control,'candidate L',best,'vs incumbent',best-L)
    return out,dict(stage_s=costs.tolist(),control=control,GPU_best=best,guard_peak=list(g.peak),samples=g.n)

def polish(out,L,folder,args):
    start=time.perf_counter()
    s=batchstats(out['q'])
    idx=np.argsort(s[:,2])
    polished=[];rows=[]
    for k in idx[:args.polish]:
        p=pose(out['q'][k])
        a=_alm_prepolish(p,L,outer_iters=args.alm,inner_iters=110)
        if a is None:raise RuntimeError('ALM failed')
        f,h=ipm_exact_hessian_polish(a,max_iters=args.ipm,do_buckling=True)
        o=min([p,a,h],key=lambda u:stats(u)[2])
        trial=pose(o);gap=float(contacts(trial)[4].min(initial=0.))
        trial[:,:2]*=(1+3e-13)/(1.+gap)
        b=stats(trial);row=dict(k=int(k),seed=int(out['source'][k]),raw=s[k].tolist(),alm=stats(a).tolist(),ipm=stats(h).tolist(),safe=b.tolist())
        rows.append(row);polished.append(trial)
        say('ALM + IPM',len(p),'k',k,'safe side',b[2],'vs incumbent',b[2]-L)
        if b[2]<L:
            n=len(p)
            file=folder/f'potential-{n}-{k}.csv'
            with file.open('x',encoding='utf8',newline='') as fh:
                wr=csv.writer(fh,lineterminator='\n');wr.writerow(['id','n','square_id','x','y','angle'])
                wr.writerows([n*(n-1)//2+i,n,i,*row] for i,row in enumerate(trial.tolist()))
            say('PENDING OFFICIAL DUAL VERIFICATION:',file)
    if polished:np.savez(folder/'polished.npz',q=np.stack(polished),L=L,indices=idx[:len(polished)])
    return dict(post_s=time.perf_counter()-start,polished=rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--in',nargs='+',dest='files',type=Path)
    p.add_argument('--control',type=int,nargs='+')
    p.add_argument('--tag',default='pilot')
    p.add_argument('--B',type=int,default=192)
    p.add_argument('--sa',type=int,default=180000)
    p.add_argument('--sprob',type=float,default=.82)
    p.add_argument('--crush',type=int,default=3)
    p.add_argument('--breathe',type=float,default=1.)
    p.add_argument('--opening',choices=['repeat','block','latin'],default='latin')
    p.add_argument('--rng',type=int,default=47179)
    p.add_argument('--keep',type=int,default=24)
    p.add_argument('--direct',type=int,default=8)
    p.add_argument('--polish',type=int,default=2)
    p.add_argument('--ipm',type=int,default=28)
    p.add_argument('--alm',type=int,default=9)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--post',action='store_true')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--count',type=int,default=24)
    args=p.parse_args()
    if not(args.files or args.control):p.error('Supply --in batch.npz or --control n')
    assert 1<=args.B<=256 and 500<=args.sa<=500000 and 1<=args.keep<=64 and 0<=args.direct<=32 and 1<=args.crush<=12 and 0<=args.sprob<=1 and 1<=args.count<=args.B and 0<=args.offset and not(args.gpu and args.post)
    assert re.fullmatch(r'[a-zA-Z0-9_-]{1,52}',args.tag)
    base,get=incumbent()
    say('Reference',base.name)
    jobs=[]
    for path in args.files or []:
        path=path.resolve()
        assert path.is_relative_to((ROOT/'scratch_astra').resolve())
        q,m,tags,target=load_batch(path)
        sl=slice(args.offset,args.offset+args.count)
        jobs.append((path.stem,q[sl],m[sl],tags[sl],target,path))
    for n in args.control or []:
        ref=get(n)
        jobs.append((f'ctrl{n}',np.array([ref]),np.ones((1,n),np.uint8),np.array(['inc']),None,None))
    if args.gpu:
        with Guard() as g:
            from gpu_engine import GPUEngine
            from family_gpu import FamilyGPUEngine
            t=time.perf_counter()
            eng=GPUEngine(DATA/'packing_gpu_fire.cu');fam=FamilyGPUEngine()
            eng.guard=fam.thermal=g
            say('compiled kernels in',time.perf_counter()-t)
            work(jobs,args,base,get,(eng,fam,g))
    else:work(jobs,args,base,get,None)

def work(jobs,args,base,get,gpu):
    for j,(name,seeds,mask,tags,target,path) in enumerate(jobs):
        S,n=seeds.shape[:2]
        assert 1<=S<=args.B
        ref=get(n);L=float(extent(ref))
        outpath=HERE/'runs'/f'{args.tag}-{j:03d}-n{n}'
        ss=batchstats(seeds)
        say('INPUT',name,'S,n',S,n,'L',L,'requested',target,'min maxoverlap',ss[:,1].min(),'worst maxoverlap',ss[:,1].max())
        if not (args.gpu or args.post):
            src,opening=plan(args.B,S,args.opening)
            say('CPU dryrun, openings/seed',[len(set(opening[src==i])) for i in range(S)])
            continue
        outpath.mkdir(parents=True,exist_ok=False)
        meta=dict(input=str(path),seed_tags=tags.tolist(),incumbent=base.name,n=n,L=L,settings=vars(args))
        if gpu:
            out,timing=run_gpu(*gpu,seeds,mask,L,ref,args)
            np.savez(outpath/'raw.npz',**out,L=L,tags=tags[out['source']],input_stats=ss)
            meta.update(timing)
            (outpath/'report.json').write_text(json.dumps(meta,default=str,indent=2),encoding='utf8')
        else:out={'q':seeds,'source':np.arange(S)}
        if args.polish:meta.update(polish(out,L,outpath,args))
        (outpath/'report.json').write_text(json.dumps(meta,default=str,indent=2),encoding='utf8')
        say('saved',outpath)
if __name__=='__main__':main()

