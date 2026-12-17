import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import numpy as np,math,time,json
import pandas as pd
from scipy.spatial import cKDTree
from pathlib import Path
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

for n in [234,273,491,730,785,803,804,805,810,842,303,499,341,602,449,853,401,530]:
 p=data.loc[data.n==n,['x','y','angle']].to_numpy().copy()
 _,off=geometry(p)
 p[:,:2]-=(p[:,None,:2]+off).min(axis=(0,1))
 aa=(np.abs((p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)<1e-7).nonzero()[0]
 L=float(extent(p))
 best=[]
 for span in [0.,-.0001]:
    for box in [False,True]:
      surv=[]
      for d in [0,1]:
          for ids in rows_classes(p[aa],d)[:5]:
              q=refill(p,L+span,d,aa[ids],box,5e-9)
              if q is not None:
                  gap=sat_exact(q)
                  if gap>=-1e-8:
                      surv.append((len(q)-n,d,len(ids),round(gap,12),round(float(extent(q))-L,12)))
      best.append(max(surv) if surv else None)
 print(n,'count/dim/old_phase_n/minSAT/dL',best)

