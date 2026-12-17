import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\chain',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive']
from macro import case,wrap,relax,viol,best,signatures,satedges
from audit import center,graph
from catalog import d4
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order,min_weight_full_bipartite_matching
import json,time
H=Path(__file__).resolve().parent
A=H.parent/'archive'
def transforms(a):
    for s in (-1,1):
        for x in (1,-1):
            for y in (1,-1):
                if s==x==y==1:continue
                b=a.copy()
                b[:,:2]=a[:,:2][:,::s]*[x,y]
                b[:,2]=wrap(a[:,2]*s*x*y)
                yield (s,x,y),b
def pair(a,b):
    # Bijection: choose exactly one placement per assignment pair.  No count repair.
    n=len(a)
    sparse=cKDTree(a[:,:2]).sparse_distance_matrix(cKDTree(b[:,:2]),1.92,output_type='coo_matrix')
    sparse.data=sparse.data**2+.14*wrap(a[sparse.row,2]-b[sparse.col,2])**2+1.e-8
    try:_,p=linear_sum_assignment(cdist(a[:,:2],b[:,:2],'sqeuclidean')+.14*wrap(a[:,None,2]-b[None,:,2])**2)
    except ValueError:_,p=linear_sum_assignment(cdist(a[:,:2],b[:,:2],'sqeuclidean'))
    b=b[p]
    d=np.linalg.norm((a-b)[:,:2],axis=1)
    i,j=cKDTree(a[:,:2]).sparse_distance_matrix(cKDTree(b[:,:2]),1.43,output_type='coo_matrix').nonzero()
    keep=i!=j;i=i[keep];j=j[keep]
    u=a[i,2];v=b[j,2];x,y=(a[i,:2]-b[j,:2]).T
    pen=.5*(1.+abs(np.cos(u-v))+abs(np.sin(u-v)))-np.maximum.reduce([abs(x*np.cos(z)+y*np.sin(z)) for z in (u,v,u+np.pi/2,v+np.pi/2)])
    take=pen>1.e-10
    return b,d,i[take],j[take],pen[take]
def stitch(a,mask):
    n=len(a);idx=np.arange(n)
    for op,t in transforms(a):
        b,d,i,j,pen=pair(a,t)
        # A_i source side,B_j sink side: an arc pays the *actual* pairwise SAT contact cost iff A_i and B_j chosen. Bounded capacities to avoid CSGraph overflow.
        if d.max()<.06:continue
        cap=np.clip(np.ceil(2.e7*pen**2),1,1000000)
        ul=mask.astype(float)
        # Preserve important original contacts around the changed parent, local exchanged domain elsewhere.
        for axis in ((1,1),(1,-1),(1,0),(0,1)):
            z=a[:,:2]@axis;z/=max(abs(z))
            if z[mask].mean()<0:z=-z
            hold=(z>.30)&(d>.09);take=(z<-.30)&(d>.09)
            if not hold.any() or not take.any():continue
            h=idx[hold][(d[hold]+.4*ul[hold]+.25*z[hold]).argmax()]
            k=idx[take][(d[take]-.35*ul[take]-.25*z[take]).argmax()]
            keep=np.linalg.norm(a[:,:2]-a[h,:2],axis=1)<1.1
            grab=np.linalg.norm(a[:,:2]-a[k,:2],axis=1)<1.1
            for bias in (1.0,160.0):
                # Soft Konig cut: pair conflicts + weak source affinity / angular seam bias.
                cA=1.+np.rint(bias*(np.maximum(z,0)+.3*ul))
                cB=1.+np.rint(bias*np.maximum(-z,0))
                cA[keep]=25000000;cB[grab]=25000000
                src=np.full(n,n);sink=src+1
                C=csr_matrix((np.r_[cap,cA,cB].astype('int64'),(np.r_[i,src,idx],np.r_[j,idx,sink])),shape=(n+2,n+2))
                flow=maximum_flow(C,n,n+1)
                res=C-flow.flow;res.eliminate_zeros()
                xx=breadth_first_order(res,n,return_predecessors=False)
                isA=np.zeros(n+2,bool);isA[xx]=True;isA=isA[:n]
                assert isA[keep].all() and not isA[grab].any()
                q=np.where(isA[:,None],a,b)
                e=pen[isA[i]&~isA[j]]
                peak=float(e.max(initial=0));energy=float(e@e)
                borig=d[isA];bnew=d[~isA]
                if min((borig>.06).sum(),(bnew>.06).sum())<2:continue
                yield peak+.12*np.sqrt(energy),q,dict(initial=peak,initEnergy=energy,op=op,axis=axis,bias=bias,changed=int((bnew>.06).sum()),unchanged=int((borig>.06).sum()),seam=int(len(e)))
def changed(p,inc):
    _,_,idx,_=d4(p,inc)
    if len(np.unique(idx))!=len(idx):
        return None
    return graph(p)^graph(inc[idx])
def go(n,db,K):
    base,inc=case(db,n);L=inc-.00060
    with np.load(A/f'pool{n}.npz',allow_pickle=False) as f:
        P=f['Q'][:K];M=f['masks'][:K];tags=f['tags'][:K]
    allq=[];rows=[];enumerated=0
    for k,(a,m,tag) in enumerate(zip(P,M,tags)):
        a=a.copy();a[:,2]=wrap(a[:,2])
        if not m.any():continue
        trials=sorted(stitch(a,m),key=lambda x:x[0]);enumerated+=len(trials)
        chosen=[];old=changed(a,base)
        if not trials:continue
        ctrl,E=relax(a,L,135);v=viol(ctrl,L)
        for score,q,rec in trials:
            if any(np.abs(q-t).max()<.01 for t in chosen):continue
            chosen.append(q)
            y,F=relax(q,L,135);w=viol(y,L)
            y,side=center(y);w=max(w,viol(y,L))
            d,dist,ix,_=d4(y,a);dc=d4(y,base)[0]
            child=changed(y,base)
            inherited=None if old is None or child is None else len(child&old)
            rewired=None if child is None or old is None else len(child^old)
            row={**rec,'n':n,'parent':str(tag),'pidx':k,'inc':inc,'L':L,'parent_peak':v,'parent_E':E,'peak':w,'energy':F,'d4_parent':d,'d4_inc':dc,'parent_novel':None if old is None else len(old),'retained':inherited,'restructured':rewired}
            rows.append(row); 
            if d>.04 and dc>.04 and (inherited is None or inherited>=1) and (rewired is None or rewired>=3):
                mask=cKDTree(y[dist>.03,:2]).query(y[:,:2])[0]<1.7
                i,j,g=satedges(y);mask[np.r_[i[g<-.00012],j[g<-.00012]]]=True
                allq.append((w+.12*np.sqrt(max(0.,F)),y,mask,row))
            if len(chosen)==4:break
        if (H/'STOP').exists():break
    with (H/f'trials{n}.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    picks=[]
    for e,y,m,r in sorted(allq,key=lambda a:a[0]):
        if any(d4(y,x[1])[0]<.04 for x in picks):continue
        picks.append((e,y,m,r))
        if len(picks)>=6:break
    if picks:
        fn=H/f'd4kid{n}.npz';tmp=fn.with_suffix('.tmp.npz')
        np.savez(tmp,Q=np.stack([x[1] for x in picks]),L=np.full(len(picks),L),masks=np.stack([x[2] for x in picks]).astype('uint8'),incumbent=inc,tags=np.asarray([x[3]['parent'] for x in picks]))
        tmp.replace(fn)
    print('D4KIDS',n,'cuts',enumerated,'recovered',len(rows),'validNovel',len(allq),'saved',len(picks),'beatBoth',sum(r['peak']<r['parent_peak'] and r['energy']<r['parent_E'] for r in rows),'best',json.dumps(picks[0][3] if picks else min(rows,key=lambda r:r['peak'],default={})),flush=True)
if __name__=='__main__':
    t=time.monotonic();book=best();db=np.loadtxt(book,delimiter=',',skiprows=1,usecols=(3,4,5));print('base',book.name,flush=True)
    for n in [int(v) for v in sys.argv[2:]] or [341,602,758,989,401,636,303,449,499,804,981,641]:
        if (H/'STOP').exists():break
        go(n,db,int(sys.argv[1]))
    print('DONE',time.monotonic()-t)

