import os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
import numpy as np, json, time, hashlib, subprocess, csv, io
from pathlib import Path
from scipy.spatial import cKDTree
from decimal import Decimal
import runner as r
from family_bricks import half_extent
from merge_contact_opt import contacts,extent
from corner_soc_sparse import run_sparse_soc
import corner_soc
from score_union import split,transport
here=Path(__file__).resolve().parent
r.GEN=here
g6=here.parents[1]/'gen_6'
ref=json.loads((r.DATA/'leader_ref.json').read_bytes())
book,get=r.incumbent()
print('incumbent',book)
def soft(n):
    f=Path(ROOT)/'optimized-22.065078151074303.csv'
    t=g6/'transfer'
    m=next(json.loads(a) for a in (t/'near.jsonl').read_text().splitlines() if json.loads(a)['n']==n)
    raw=f.read_bytes(); assert hashlib.sha256(raw).hexdigest()==json.loads(f.with_suffix('.json').read_bytes())['sha256']
    i=1+m['donor']*(m['donor']-1)//2
    q=np.array([x.split(b',')[3:6] for x in raw.splitlines()[i:i+m['donor']]],float)
    assert m['angle']==0 and m['strip']==[0,0]
    o=np.array(m['origin']);w=m['target']
    a=q[:,:2]-half_extent(q[:,2])[:,None]
    b=q[:,:2]+half_extent(q[:,2])[:,None]
    z=q[np.all((b-w<=o+5e-12)&(a>=o-5e-12),axis=1)]
    z[:,:2]-=o
    assert len(z)==n-1
    return np.stack([r.pose(np.vstack([z,row['xytheta']])) for row in map(json.loads,(t/'soft.jsonl').read_text().splitlines()) if row['n']==n])
def getmask(q):
    i,j,_,_,d,*_=contacts(q); d=d.min(axis=1);ii=np.unique(np.r_[i[d<-1.e-5],j[d<-1.e-5]])
    if not len(ii):return np.ones(len(q),np.uint8)
    return (cKDTree(q[ii,:2]).query(q[:,:2])[0]<2.15).astype(np.uint8)
def jobs(tag):
    if tag=='cross':
        for n in (877,654,804,303):
            if n in (877,654):Q=soft(n)
            else:Q=np.concatenate([np.load(g6/'cross'/f'period{e}{n}.npz',allow_pickle=False)['q'] for e in ('','_refill')])
            l=extent(get(n)); top=l-.000501;bot=ref[str(n)]
            if top<bot:print('skip empty interval',n,top,bot);continue
            yield f'cross{n}',Q,np.full(len(Q),top),np.stack([getmask(q) for q in Q]),l
    if tag=='anchor':
        for n in (804,499):
            file=here.parent/'anchor'/f'seed{n}.npz'
            if not file.is_file():continue
            z=np.load(file,allow_pickle=False); l=extent(get(n))
            p=z['P'].copy();a=np.broadcast_to(z['L'],(len(p),)).copy()
            p[:,:,:2]-=a[:,None,None]/2
            for k in (0,1):
                yield f'anchor{n}_{k}',p[k:k+1],a[k:k+1],np.asarray(z['masks'][k:k+1],np.uint8),l
            if len(p)>2:yield f'anchor{n}_all',p[2:34],a[2:34],np.asarray(z['masks'][2:34],np.uint8),l
    if tag=='rook':
        for file in sorted((here.parent/'nonlocal').glob('rook*.npz')):
            z=np.load(file); p=z['Q'][:32];n=p.shape[1];l=extent(get(n))
            if n not in (325,449,636):continue
            a=np.broadcast_to(z['L'],(len(p),)).copy()
            yield file.stem,p,a,np.stack([getmask(q) for q in p]),l
def fixed(eng,fam,g,name,Q,L,M,l):
    st=time.monotonic();s,n,_=Q.shape; rep=max(6,96//s);b=s*rep
    assert np.isfinite(Q).all() and np.all(L<=l+1e-10) and n<=1000 and b<=256 and M.shape==Q.shape[:2]
    idx=np.arange(b);src=idx%s;repno=idx//s
    rng=np.random.default_rng(40901+n);fam.rng=np.random.default_rng(30401+n)
    t=L[src]
    if name.startswith('cross'):
        t=np.maximum(ref[str(n)],t-.0025*(repno//3))
    prob=.78+.17*(repno%3)/2
    t0=10**(-4.4+2.4*(repno%6)/5)
    A=np.array([np.median(np.abs(p[:,2][np.abs(p[:,2])>.05])) if np.any(np.abs(p[:,2])>.05) else np.arctan(.5) for p in Q])[src]
    print('BEGIN',name,'Nseeds',s,'chains',b,'Lrange',min(t),max(t),'inc',l,'startpen',min(r.batchstats(Q)[:,1]),flush=True)
    T=np.asarray(t,np.float32)
    # FP32 bounds round DOWN; identical start and end, never larger than target.
    T=np.where(T.astype(float)>t,np.nextafter(T,np.float32(-np.inf)),T)
    sa,e=fam.run_sa_rect(Q[src],T,T,T,T,t0,np.full(b,1e-9),A,np.zeros(b),np.zeros(b,np.int32),M[src],prob,180000)
    assert np.isfinite(sa).all() and np.isfinite(e).all()
    # Keep the best two per seed + one isotropic, fixed-L no-SA lane as control.
    keep=np.concatenate([jj[np.argsort(e[jj])[:max(2,48//s)]] for k in range(s) if len(jj:=np.where(src==k)[0])])
    inp=np.concatenate([Q,sa[keep]]); side=np.r_[T[:s],T[keep]]; ids=np.r_[np.arange(s),src[keep]]
    ct=len(inp); control=np.arange(ct)<s
    for j in range(2):
        d=rng.uniform(.004,.024,ct);d[control]=0.
        sgn=(-1.)**(np.arange(ct)+j)
        x=side-d*(1+sgn);y=side-d*(1-sgn)
        assert np.all(x<=side) and np.all(y<=side)
        inp,_,cr=r.fire(eng,g,inp,side,x=x,y=y,pulse=(300,260,1750))
    inp,_,cr=r.fire(eng,g,inp,side,x=side,y=side,pulse=(0,0,6900))
    m=r.batchstats(inp);score=np.maximum(m[:,1],np.maximum(0,m[:,0]-side)/2)
    name=name+'_deep';print('CRUSH',name,'A/B',min(score[control]),min(score[~control]),'max',max(score))
    valid=np.isfinite(score)&(score<.042)
    pick=np.concatenate([js[np.argsort(score[js])[:24]] for a in (control,~control) if len(js:=np.flatnonzero(a&valid))]) if valid.any() else np.array([],int)
    row=dict(name=name,n=n,inc=float(l),s=s,SA=b,sa_steps=180000,crush=ct,fp64=len(pick),ma=float(min(score[control])),mb=float(min(score[~control])),median=float(np.median(score)),box=[float(min(t)),float(max(t))])
    if len(pick):
        q1,v1,e1=r.fire(eng,g,inp[pick],side[pick],steps=2500,gammas=(.0012,1.e-7))
        q2,v2,e2=r.fire(eng,g,q1,np.array([extent(p) for p in q1]),steps=8000,gammas=(.0001,2.e-7))
        out=q2.copy();q1better=r.batchstats(q1)[:,2]<r.batchstats(q2)[:,2];out[q1better]=q1[q1better]
        h=r.batchstats(out)[:,2]-l
        for k,arm in enumerate((control[pick],~control[pick])):row[f'arm{k}']=float(min(h[arm])) if arm.any() else None
        np.savez(here/f'{name}.npz',q=out,deficit=h,ids=ids[pick],control=control[pick],boxes=side[pick],fixed_score=score[pick],peak=g.peak)
    else:np.savez(here/f'{name}.npz',q=np.empty((0,n,3)),fixed_score=score)
    row.update(peak=g.peak,seconds=time.monotonic()-st)
    print('GPU',row,flush=True)
    (here/f'{name}.json').write_text(json.dumps(row,indent=2))
def main():
    jobs0=[j for tag in sys.argv[2:] for j in jobs(tag)]
    if sys.argv[1]=='dry':
        for name,q,t,m,l in jobs0:print(name,q.shape,t.min(),t.max(),m.mean(),l,r.batchstats(q)[:,1].min())
        return
    if not jobs0:raise ValueError('no files matching jobs')
    checkapp=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],creationflags=subprocess.CREATE_NO_WINDOW).strip()
    display_pids={2300,11488,11092,13064,13272,16244,16844,18332,6048,20112,21500,18868,23280,23912,22432,23920,25604,18832,30368,13860,26324,30436,14600,4208,28600,31868,23200,4360,22376}
    other=[x for x in checkapp.splitlines() if int(x.split(b',')[0]) not in display_pids]
    if other:raise RuntimeError(('Unexpected GPU process present',other,os.getpid()))
    with r.Guard() as g:
        from gpu_engine import GPUEngine
        from family_gpu import FamilyGPUEngine
        eng=GPUEngine(r.DATA/'packing_gpu_fire.cu');fam=FamilyGPUEngine()
        eng.guard=fam.thermal=g
        for j in jobs0:
            if j[0] in ('cross804','cross303','rook449','anchor499_all'):fixed(eng,fam,g,*j)
if __name__=='__main__':main()

