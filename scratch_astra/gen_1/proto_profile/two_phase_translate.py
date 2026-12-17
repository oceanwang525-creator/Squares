import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import numpy as np,math,time,json
import pandas as pd
from scipy.spatial import cKDTree
from pathlib import Path
import warnings
warnings.filterwarnings("ignore",message="Unrecognized options detected.*")
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from merge_contact_opt import geometry, extent
path=Path(ROOT)/"optimized-22.065097071689993.csv"
data=pd.read_csv(path)
ref=json.loads((Path(ROOT)/'.public-merge-inputs'/'leader_ref.json').read_text(encoding='utf8'))
def forbidden(corners,y,box=False,half=.5):
    """Exact x forbidden intervals for fixed y of a unit AA square center."""
    yl,yh=y-half,y+half
    X,Y=corners[:,:,0],corners[:,:,1]
    active=(Y.max(axis=1)>yl+5e-9)&(Y.min(axis=1)<yh-5e-9)
    X,Y=X[active],Y[active]
    if box: return np.column_stack((X.min(1)-half,X.max(1)+half))
    X1,Y1=np.roll(X,1,1),np.roll(Y,1,1)
    dy=Y1-Y
    xvals=[np.where((Y>=yl)&(Y<=yh),X,np.nan)]
    for yedge in (yl,yh):
        ok=(np.minimum(Y1,Y)<=yedge)&(yedge<=np.maximum(Y1,Y))&(abs(dy)>1e-15)
        frac=np.divide(yedge-Y,dy,out=np.zeros_like(Y),where=ok)
        xvals.append(np.where(ok,X+frac*(X1-X),np.nan))
    wx=np.hstack(xvals)
    return np.column_stack((np.nanmin(wx,axis=1)-half,np.nanmax(wx,axis=1)+half))

def quant(x):
    return np.round(np.quantile(x,[0,.5,.9,1]),6).tolist() if len(x) else []

def vals(aa,tc,box):
    gaps=[]
    hits=[]
    for x,y,ang in aa:
        iv=forbidden(tc,y,box,.5/(abs(np.cos(ang))+abs(np.sin(ang)))-2e-10)
        # Greatest positive penetration into any open interval.
        pen=np.minimum(x-iv[:,0],iv[:,1]-x)
        gaps.append(pen.max(initial=-np.inf))
        hits.append(np.where(pen>1e-7)[0])
    return np.array(gaps),hits

def phase_clusters(coord,tol=1e-5):
    v=np.sort(np.mod(coord,1))
    groups=np.split(v,np.where(np.diff(v)>tol)[0]+1)
    if len(groups)>1 and groups[0][0]+1-groups[-1][-1]<tol:
        groups=[np.r_[groups[-1],groups[0]+1]]+groups[1:-1]
    return [(int(len(g)),float(np.mean(g)%1.)) for g in groups]

def greedy(cap,iv,margin=1e-10):
    iv=iv[np.argsort(iv[:,0])]
    x=.5
    i=0
    px=[]
    while x<=cap-.5+1e-10:
        while i<len(iv) and iv[i,1]<x+margin:
            i+=1
        if i==len(iv) or x<=iv[i,0]+margin:
            px.append(x);x+=1.
        else:
            x=max(x,iv[i,1]);i+=1
    return px


def rows_classes(q,i,tol=1e-7):
    t=np.mod(q[:,i],1)
    order=np.argsort(t);v=t[order]
    ind=np.split(order,np.where(np.diff(v)>tol)[0]+1)
    if len(ind)>1 and t[ind[0][0]]+1-t[ind[-1][-1]]<tol:
        ind=[np.r_[ind[-1],ind[0]]]+ind[1:-1]
    return sorted(ind,key=len,reverse=True)

def refill(p,L,d,cids,box,margin):
    keep=np.delete(p,cids,axis=0)
    _,off=geometry(keep)
    tc=(keep[:,None,:2]+off)[:,[0,1,3,2]][:,:,[1-d,d]]
    if tc.min()<-margin or tc.max()>L+margin:
        return None
    coords=np.sort(p[cids,d])
    ph=coords[0]
    ys=ph+np.arange(math.ceil(.5-ph-margin),math.floor(L-.5-ph+margin)+1)
    fresh=[]
    for y in ys:
        x=greedy(L,forbidden(tc,y,box),margin)
        if x:
            new=np.c_[x,np.full(len(x),y),np.zeros(len(x))]
            fresh.append(new[:,[1,0,2]] if d==0 else new)
    return np.concatenate([keep]+fresh,axis=0)

def sat_exact(p):
    axes,offs=geometry(p)
    ij=cKDTree(p[:,:2]).query_pairs(math.sqrt(2)+1e-8,output_type='ndarray')
    i,j=ij.T
    delta=p[j,:2]-p[i,:2]
    ax=np.concatenate((axes[i],axes[j]),axis=1)
    cen=abs(np.einsum('nk,nak->na',delta,ax))
    vr=abs(np.einsum('nab,ncb->nac',ax,axes[i])).sum(axis=2)*.5
    ur=abs(np.einsum('nab,ncb->nac',ax,axes[j])).sum(axis=2)*.5
    return float((cen-vr-ur).max(1).min(initial=0))


def row_profile(core,L,phase,box):
    _,of=geometry(core)
    c=(core[:,None,:2]+of)[:,[0,1,3,2]]
    ys=phase+np.arange(math.ceil(.5-phase-1e-8),math.floor(L-.5-phase+1e-8)+1)
    return [(float(y),forbidden(c,y,box)) for y in ys]

def pool(core,L,part,phase,delta,Li,box):
    ans=[]
    for y,iv in row_profile(core,L,phase,box):
        xs=np.r_[greedy(L,iv),L-np.array(greedy(L,L-iv[:,::-1]))]
        # Add actual phase donor x's, including safely translated right-wall lattice x's.
        oldys=part[:,1]+delta
        dx=part[abs(oldys-y)<1e-6,0]
        right=abs((dx-(Li-.5))-np.rint(dx-(Li-.5)))<1e-6
        xs=np.r_[xs,dx,np.where(right,dx+(L-Li),dx)]
        xs=np.clip(xs,.5,L-.5)
        if len(xs):
            pen=np.minimum(xs[:,None]-iv[None,:,0],iv[None,:,1]-xs[:,None]).max(1,initial=-np.inf)
            xs=np.unique(np.round(xs[pen<5e-9],9))
            if len(xs): ans.append(np.c_[xs,np.full(len(xs),y),np.zeros(len(xs))])
    return np.vstack(ans) if ans else np.empty((0,3))

def select(q,limit=.3):
    i,j=cKDTree(q[:,:2]).query_pairs(math.sqrt(2)+1e-8,output_type='ndarray').T
    conflict=(abs(q[i,:2]-q[j,:2])<1-2e-9).all(1)
    i,j=i[conflict],j[conflict]
    m=len(i); l=len(q)
    if not m: return q,0.,True
    M=coo_matrix((np.ones(2*m),(np.tile(np.arange(m),2),np.r_[i,j])), shape=(m,l)).tocsc()
    r=milp(-np.ones(l),integrality=np.ones(l),bounds=Bounds(0,1),
           constraints=LinearConstraint(M,0,1),options={'time_limit':limit,'mip_rel_gap':0.,'threads':1,'parallel':False})
    return (q[r.x>.5] if r.x is not None else q[:0]), getattr(r,'mip_gap',-1),r.success

def normalize(q):
    q=q.copy();_,offset=geometry(q)
    q[:,:2]-=(q[:,None,:2]+offset).min((0,1))
    return q

def run_case(n,d):
    p=normalize(data.loc[data.n==n,['x','y','angle']].to_numpy())
    if d==0:
        p=np.column_stack([p[:,1],p[:,0],np.pi/2-p[:,2]])
    aa=(np.abs((p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)<1e-7).nonzero()[0]
    parts=[aa[u] for u in rows_classes(p[aa],1)[:2]]
    Li=float(extent(p))
    for diff in (-2e-8,-1e-6,-1e-5,-.0001):
      L=Li+diff
      for test in ['exact-two']:
        start=time.perf_counter()
        indices=parts if test.endswith('two') else parts[:1]
        keep=np.delete(p,np.concatenate(indices),axis=0)
        _,of=geometry(keep)
        c=keep[:,None,:2]+of
        lo,hi=c.min((0,1)),c.max((0,1))
        if (hi-lo>L+5e-9).any():
            print(n,test,'dL',diff,'rigid-core-out',np.round(hi-lo-L,9))
            continue
        # Give fixed core the minimum legal translation into tighter walls.
        keep[:,:2]+=np.clip(np.zeros(2),-lo,L-hi)
        best=None
        phase=[float(np.min(p[ids,1])) for ids in indices]
        right=[abs((ph-(Li-.5))-round(ph-(Li-.5)))<1e-6 for ph in phase]
        phases=[(diff if isright else 0) for isright in right]
        combos=[tuple(phases)]
        if len(indices)==2:
           for dm in (-.0002,.0002):
             combos.extend([(phases[0]+dm,phases[1]),(phases[0],phases[1]+dm)])
        else:
           combos.extend([(phases[0]+dm,) for dm in (-.0004,-.0002,.0002,.0004)])
        for sx,sy in [(x,y) for x in (0,-1,1) for y in (0,-1,1)]:
          shifted=keep.copy()
          shifted[:,:2]+=np.clip(abs(diff)*np.array([sx,sy]),-lo,L-hi)-np.clip(np.zeros(2),-lo,L-hi)
          for offs in combos:
            pl=[pool(shifted,L,p[idx],ph+delta,delta,Li,test=='box-two') for idx,ph,delta in zip(indices,phase,offs)]
            cand=np.unique(np.vstack(pl),axis=0)
            sel,mg,opt=select(cand)
            q=np.vstack((shifted,sel))
            sat=sat_exact(q)
            ex=float(extent(q))
            if sat >= -1e-8 and ex <= L+1e-8:
                key=(len(q),-ex,sat)
                if best is None or key>best[0]:
                    best=(key,offs,mg,opt,q)
        print(n,test,'dL',diff, 'phase_sizes',[len(a) for a in indices], 'best',[best[0],best[1],best[2],best[3]] if best else None,'seconds',round(time.perf_counter()-start,3))
        if best and best[0][0]>=n and -best[0][1]<Li-1e-8:
            check(n,best[4],Li)

def check(n,q,Li):
    from score_union import judge,transport
    q=normalize(q[:n])
    q[:,:2]*=(1+3e-12)/(1+sat_exact(q))
    raw='id,n,square_id,x,y,angle\n' + ''.join(f'{n*(n-1)//2+k},{n},{k},{row[0]!r},{row[1]!r},{row[2]!r}\n' for k,row in enumerate(q.tolist()))
    print('DUAL_ATTEMPT',n,'extent',float(extent(q)),'inc',Li,judge((n,raw)),judge((n,transport(raw))))

run_case(499,1)


