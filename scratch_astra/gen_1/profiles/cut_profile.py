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
    active=(Y.max(axis=1)>yl+2e-12)&(Y.min(axis=1)<yh-2e-12)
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
        if i==len(iv) or x<=iv[i,0]-margin:
            px.append(x);x+=1.
        else:
            x=max(x,iv[i,1]+margin);i+=1
    return px

work=[234,273,491,730,785,803,804,805,810,842,303,499,341,602,449,853,401,530]
for n in work:
    p=data.loc[data.n==n,['x','y','angle']].to_numpy().copy()
    _,ofs=geometry(p)
    corners=(p[:,None,:2]+ofs)[:,[0,1,3,2]]
    m = corners.min(axis=(0,1)); p[:,:2]-=m; corners-=m
    a=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    aa=abs(a)<1e-7; tilt=~aa
    gap,hits=vals(p[aa],corners[tilt],True)
    exact,_=vals(p[aa],corners[tilt],False)
    cap=float(extent(p))
    # For each fixed major orthogonal row phase, count AA fills; dynamic x, no fixed x anchor.
    counts=[]
    majors=[]
    for d in [0,1]:
      pa=p[aa][:,[1-d,d]]
      tc=corners[tilt][:,:,[1-d,d]]
      phases=sorted(phase_clusters(pa[:,1]),reverse=True)[:5]
      majors.append(phases[:3])
      def run(ph,box):
        ys=np.arange(0,math.ceil(cap)+1)+ph-.0000000000001
        ys=ys[(ys>=.5-1e-10)&(ys<=cap-.5+1e-10)]
        return sum(len(greedy(cap,forbidden(tc,y,box))) for y in ys)
      counts.append(max((run(ph,False),run(ph,True)) for _,ph in phases))
    print(n,f'aa={aa.sum()} boxReject={(gap>1e-7).sum()} trueReject={(exact>1e-7).sum()} maxExact={exact.max():.2e}', 'boxMiss',quant(gap[gap>1e-7]),'singlePhase(exact,box)',counts,'axisModes',[[c for c,s in s] for s in majors])

