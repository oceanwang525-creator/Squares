import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import numpy as np, json,time,math,itertools,hashlib
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix,coo_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
from pathlib import Path
from family_bricks import half_extent, rect_bbox, sat_max_overlap,sat_total_penalty
from merge_contact_opt import extent
from scipy.optimize import minimize
from long_ipm import _joint_obj_grad
H=Path(__file__).parent;R=Path(ROOT);D=R/'.public-merge-inputs'
def read_data():
    src=min((p for p in R.glob('optimized-*.csv') if p.with_suffix('.json').exists() and json.loads(p.with_suffix('.json').read_text()).get('valid')==[1000,1000]),key=lambda p:float(p.stem[10:]))
    ref={int(k):float(v) for k,v in json.loads((D/'leader_ref.json').read_text()).items()}
    xy=np.loadtxt(src,delimiter=',',skiprows=1,usecols=(3,4,5))
    xy[:,2]=wrap(xy[:,2])
    ls={};d={}
    for n in range(1,1001):
        a=xy[n*(n-1)//2:n*(n+1)//2]
        q,w,h=rect_bbox(a)
        ls[n]=max(w,h);q[:,:2]+=.5*np.array([ls[n]-w,ls[n]-h]);d[n]=q
    return src,ref,ls,d
def wrap(a):return (a+np.pi/4)%(np.pi/2)-np.pi/4
def grainbank(d,ls,donors):
    bank=[]
    for n in donors:
        p=d[n];angles=p[:,2]
        ids=np.flatnonzero(abs(angles)>.095)
        if len(ids)<6:continue
        q=p[ids];ii,jj=cKDTree(q[:,:2]).query_pairs(1.44,output_type='ndarray').T
        m=abs(wrap(q[ii,2]-q[jj,2]))<.080
        k,c=connected_components(coo_matrix((np.ones(sum(m)),(ii[m],jj[m])),shape=(len(ids),len(ids))).tocsr(),directed=False)
        for g in np.where(np.bincount(c)>=6)[0]:
            a=q[c==g]
            h=half_extent(a[:,2])
            lo=(a[:,:2]-h[:,None]).min(0);hi=(a[:,:2]+h[:,None]).max(0)
            gap=np.minimum(lo,ls[n]-hi)
            if min(gap)>2.25:continue
            r=a.copy();fl=lo>ls[n]-hi
            for j in range(2):
                if fl[j]:r[:,j]=ls[n]-r[:,j];r[:,2]*=-1
            # Keep exact raster of oriented bodies. No rectangle clips, filler or rounded bins.
            # Corner phase includes source wall gap up to first integral tile.
            r[:,:2]-=np.floor(np.maximum(0.,gap+1e-7))
            edge=(r[:,:2]+h[:,None]).max(0)
            bank.append((n,r,edge))
    return bank
def pen(a,b,i,j):
    d=a[i,:2]-b[j,:2];t=a[i,2];u=b[j,2]
    x,y=d.T;c=np.cos(t);s=np.sin(t);v=np.cos(u);w=np.sin(u)
    return .5*(1+np.abs(c*v+s*w)+np.abs(s*v-c*w))-np.maximum.reduce((np.abs(x*c+y*s),np.abs(y*c-x*s),np.abs(x*v+y*w),np.abs(y*v-x*w)))
def half(a):return half_extent(a[:,2])[:,None]
def edges(a,b,tree):
    m=cKDTree(a[:,:2]).sparse_distance_matrix(tree,1.41422,output_type='coo_matrix')
    i,j=m.row,m.col
    return i,j,pen(a,b,i,j)
def saten(q):
    i,j=cKDTree(q[:,:2]).query_pairs(1.41422,output_type='ndarray').T
    k=pen(q,q,i,j)
    return np.maximum(k,0),i,j
def align(q,L,f):
    q=q.copy()
    if f&1: q[:,[0,1]]=q[:,[1,0]];q[:,2]*=-1
    if f&2:q[:,0]=L-q[:,0];q[:,2]*=-1
    if f&4:q[:,1]=L-q[:,1];q[:,2]*=-1
    return q
def scale(q,L0,L):
    r=half(q);q=q.copy();q[:,:2]=(q[:,:2]-r)*((L-2*r)/(L0-2*r))+r
    return q
def pick(a,b,tree,n,thresholds):
    # Growth across the exact Minkowski collision hypergraph: insert all bodies
    # of a grain whose full neighbors form a Pareto-light conflict closure.
    i,j,d=edges(a,b,tree)
    near=(np.hypot(a[i,0]-b[j,0],a[i,1]-b[j,1])<.10)&(abs(wrap(a[i,2]-b[j,2]))<.035)
    novel=np.ones(len(a),bool);novel[i[near]]=False
    if novel.sum()<5:return
    kk0=len(a)
    # keep complete grain first, then low-conflict connected fringe by alternating MinCut.
    for t in thresholds:
        e=d>t
        outside=np.ones(n,bool);outside[j[e]]=False
        if len(a)+outside.sum()>=n:
            # delete surplus at shared seam with positive overlap, never cut a motif to a straight boundary
            weights=np.bincount(j,weights=np.maximum(0,d)**2,minlength=n)
            pool=np.where(outside)[0]
            keep=pool[np.argsort(weights[pool],kind='stable')[:n-len(a)]]
            if len(keep)+len(a)<n:continue
            cost=weights[keep].sum()
            x=np.max(d[np.isin(j,keep)],initial=0.)
            yield (cost+.02*x,float(x),len(a),int(novel.sum()),a,keep)
            return
    for t in (.085,.135):
        e=d>t
        if not e.any():continue
        u,v=i[e],j[e]
        # maximum-cardinality left set of an L>=R alternating exchange:
        # for unit capacities, take complement of reachable left starting at unmatched RIGHT.
        match=maximum_bipartite_matching(csr_matrix((np.ones(len(u)),(u,v)),shape=(len(a),n)),perm_type='column')
        blocked_r=np.ones(n,bool);blocked_r[match[match>=0]]=False
        blocked_l=np.zeros(len(a),bool)
        for _ in range(len(a)):
            left=u[blocked_r[v]]
            if blocked_l[left].all():break
            blocked_l[left]=True;idx=match[left];blocked_r[idx[idx>=0]]=True
        ii=~blocked_l
        if (ii&novel).sum()<6:continue
        outside=np.ones(n,bool);outside[v[ii[u]]]=False
        if ii.sum()+outside.sum()<n:continue
        w=np.bincount(j,weights=ii[i]*np.maximum(d,0)**2,minlength=n);pool=np.flatnonzero(outside)
        keep=pool[np.argsort(w[pool],kind='stable')[:n-ii.sum()]]
        x=np.max(d[ii[i]&np.isin(j,keep)],initial=0.)
        yield (float(w[keep].sum()+.02*x),float(x),int(ii.sum()),int((ii&novel).sum()),a[ii],keep)
        return
def relax(q,L,it=85):
    z=q.copy();z[:,:2]-=L*.5
    def fg(x):
        f,g=_joint_obj_grad(np.r_[x,L],1000.)
        return f-L,g[:-1]
    ans=minimize(fg,z.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':it,'ftol':1e-14,'gtol':1e-9,'maxls':25})
    z=ans.x.reshape(-1,3);h=half(z);z[:,:2]=np.clip(z[:,:2]+L*.5,h,L-h)
    return z
def report(n,bank,d,ls,ref,limit=72,gen=0):
    L0=ls[n];L=max(ref[n]+.001,L0-.0022)
    if L>L0-.0005:L=L0-.000505
    b=scale(d[n],L0,L)
    rb=cKDTree(b[:,:2]);cand=[]
    eligible=[(abs(ls[m]-L-round(ls[m]-L))+max(0,8-len(q))*.002,m,q,ed) for m,q,ed in bank if max(ed)<L+1e-7 and abs(m-n)>5 and len(q)<n*.6]
    eligible.sort(key=lambda x:x[0])
    tested=0
    for rank,(_,m,a,ed) in enumerate(eligible[:limit]):
        for f in range(8):
            q=align(a,L,f);tested+=1
            for c,x,k,nv,r,keep in pick(q,b,rb,n,(.04,.08,.12,.20,.27)):
                cand.append((c,x,m,f,k,nv,r,keep))
    cand.sort(key=lambda x:x[0])
    seen=[];bqa=[];meta=[]
    for c,x,m,f,k,nv,r,keep in cand:
        if m in seen:continue
        seen.append(m)
        q=np.concatenate((r,b[keep]))
        v,i,j=saten(q)
        if len(q)!=n or np.max(abs(q[:,:2]-L/2)+half(q))>L/2+1e-6:continue
        new=relax(q,L,90)
        v2,i2,j2=saten(new)
        ix=np.unique(np.r_[i2[v2>1.5e-5],j2[v2>1.5e-5]])
        if not len(ix):m2=np.ones(n,np.uint8)
        else:m2=(cKDTree(new[ix,:2]).query(new[:,:2])[0]<2.05).astype(np.uint8)
        m2[:k]=1
        info=dict(n=n,donor=m,L=L,inc=L0,dL=L0-L,novel=nv,graft=k,flips=f,peak0=float(v.max(initial=0)),cost0=float(v@v),peak1=float(v2.max(initial=0)),cost1=float(v2@v2),mask=int(m2.sum()))
        bqa.append((new,m2,info));meta.append(info)
        if len(bqa)>=4:break
    bqa.sort(key=lambda x:x[2]['cost1'])
    if bqa:
        file=H/f'motif{n}.npz';tmp=H/f'motif{n}.tmp.npz'
        np.savez(tmp,P=np.stack([q for q,_,_ in bqa]),L=np.full(len(bqa),L),masks=np.stack([m for _,m,_ in bqa]),tags=np.array([f"md{j['donor']}"for _,_,j in bqa]))
        tmp.replace(file)
    row=dict(n=n,selected=len(bqa),eligible=len(eligible),tested=tested,donor_hits=len(cand),best=None if not bqa else bqa[0][2],seedmeta=[j for _,_,j in bqa])
    with (H/f'data{gen}.jsonl').open('a') as fp:print(json.dumps(row),file=fp,flush=True)
    print(n,len(cand),row['best'],flush=True)
if __name__=='__main__':
    src,ref,ls,d=read_data()
    donors=[n for n in ls if (ls[n]-ref[n])/np.sqrt(n)<=1.e-6]
    top=sorted((n for n in ls if n not in donors),key=lambda n:(ref[n]-ls[n])/np.sqrt(n))[:60]
    bank=grainbank(d,ls,donors)
    print('source',src.name,'donors',len(donors),'bank',len(bank),len(set(n for n,_,_ in bank)),flush=True)
    (H/'bank.json').write_text(json.dumps(dict(source=src.name,donors=donors,targets=top,grain_counts={n:[len(g) for k,g,ed in bank if k==n] for n in donors})))
    for n in top:report(n,bank,d,ls,ref,40)
