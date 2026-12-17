import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_10\d4children']
from evolve import *
from audit import full_check,novelty
import run,long_ipm,corner_soc as cs,corner_soc_sparse as sp
from score_union import split,judge,transport
from decimal import Decimal as D
run._init_v16_lp();long_ipm.ROOT=H
cs.MARGIN=sp.MARGIN=D('0')
original_lp=sp.linprog
def ipm(*args,**kw):
    if kw['method']=='highs-ipm':kw['options']=dict(kw['options'],threads=1,run_crossover='off')
    return original_lp(*args,**kw)
sp.linprog=ipm
def align(q,p):
    # Map all edges back to one common incumbent vertex numbering.
    _,_,idx,op=d4(q,p)
    if len(np.unique(idx))!=len(p):
        s,x,y=[(s,x,y) for s in (1,-1) for x in (-1,1) for y in (-1,1)][op]
        cost=cdist(q[:,:2][:,::s]*[x,y],p[:,:2],'sqeuclidean')
        _,idx=linear_sum_assignment(cost)
    return graph(q[np.argsort(idx)])^graph(p)
def finish(n):
    t=time.monotonic()
    p,inc=case(db,n)
    with np.load(H/f'd4kid{n}.npz',allow_pickle=False) as f:
        x=f['Q'][0];tag=f['tags'][0]
    with np.load(A/f'pool{n}.npz',allow_pickle=False) as f:
        par=f['Q'][list(f['tags']).index(tag)]
    old=align(par,p);child=align(x,p)
    data=dict(n=n,book=book.name,parent=tag,lenOld=len(old),kept=len(old&child),rewire=len(old^child),d4_inc=d4(x,p)[0],d4_parent=d4(x,par)[0])
    print('REPLAY',data,flush=True)
    seed,s0=cs._clearance(x)
    _,_,z,_=long_ipm.polish_seed((str(n),x,s0+1.e-10,.00035))
    if z is not None:
        h,s=cs._clearance(z)
        if s<s0:seed=h
    data['restore']=s0-inc;data['pre']=center(seed)[1]-inc
    tr={}
    v=sp.run_sparse_soc(seed,steps=32 if n>=500 else 40,budget=25. if n>=500 else 35.,initial_radius=.00035,trace=tr,engine='ipm',cancelled=(H/'STOP').exists)
    if v is None:v=seed
    raw=cs._serialize(v)
    a=judge((n,blocks[n-1]))[1];b=judge((n,raw))[1]
    deficit=float(D(b)-D(a)) if b is not None else None
    f=align(center(v)[0],p)
    data.update(soc=tr,deficit=deficit,retained=len(old&f),from_child=len(child&f),after=novelty(v,p),after_vs_parent=novelty(v,par),seconds=time.monotonic()-t)
    if b is not None:
        np.savez(H/f'recovered{n}.npz',Q=v[None],deficit=[deficit],tags=[tag])
        (H/f'recovered{n}.csv').write_bytes(raw.encode('utf8'))
        if deficit<0:data.update(proof=full_check((blocks,split(transport(txt))),n,v))
    print('FINISH',json.dumps(data),flush=True)
    (H/f'recovered{n}.json').write_text(json.dumps(data))
if __name__=='__main__':
    book=best();db=np.loadtxt(book,delimiter=',',skiprows=1,usecols=(3,4,5));txt=book.read_text(encoding='utf-8');blocks=split(txt)
    for n in map(int,sys.argv[1:]):
        if (H/'STOP').exists():break
        finish(n)

