"""Wall-to-wall orthogonal fault re-implantation. No GPU or production side effects.

Canonical q: n by 3, centered, angles in radians. An exact-count soft seed is
NOT a judge-valid packing. Mask is the peeled layer plus a one-ring halo.
"""
import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from long_ipm import _joint_obj_grad

def _half(a):return .5*(abs(np.cos(a))+abs(np.sin(a)))
def _wrap(a):return (a+np.pi/4)%(np.pi/2)-np.pi/4
def _center(u):
    q=np.array(u,dtype=float,copy=True);q[:,2]=_wrap(q[:,2])
    h=_half(q[:,2])[:,None]
    q[:,:2]-=.5*((q[:,:2]+h).max(0)+(q[:,:2]-h).min(0))
    return q
def _swap(q):return q[:,[1,0,2]]*np.array([1,1,-1])
def quality(q,L):
    i,j=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
    c,s=np.cos(q[:,2]),np.sin(q[:,2])
    x,y=(q[i,:2]-q[j,:2]).T
    d=np.maximum.reduce([abs(x*c[k]+y*s[k]) for k in (i,j)]+[abs(x*s[k]-y*c[k]) for k in (i,j)])
    h=.5*(1+abs(c[i]*c[j]+s[i]*s[j])+abs(c[i]*s[j]-s[i]*c[j]))
    o=np.maximum(h-d,0.)
    w=np.maximum(0,abs(q[:,:2])+_half(q[:,2])[:,None]-L/2)
    return float(max(w.max(),o.max(initial=0))),float(np.sum(w*w)+o@o)

def _hits(q,base,step,x0):
    # Exact segment intersection against each unit square using the separating
    # axes of the segment and square. Stepped path covers the vertical riser.
    x,y,t=q.T;c=np.cos(t);s=np.sin(t);h=_half(t); eps=3e-11
    if not step:return abs(y-base)<h-eps
    ext=float(max(abs(x).max(),abs(y).max())+2.)
    def line(cx,cy,hx,hy):
        u,v=x-cx,y-cy
        return ((abs(u)<h+hx-eps)&(abs(v)<h+hy-eps)&
            (abs(u*c+v*s)<.5+hx*abs(c)+hy*abs(s)-eps)&
            (abs(u*s-v*c)<.5+hx*abs(s)+hy*abs(c)-eps))
    return (line((-ext+x0)/2,base,(ext+x0)/2,0)|
            line((ext+x0)/2,base+step,(ext-x0)/2,0)|
            line(x0,base+.5*step,0.,.5*abs(step)))

def _ladder(q,L,hit,theta,loosen):
    # Project old centers onto sorted u=(cos theta,sin theta) strips.
    # Successive occupied u intervals have unit width => the refill itself
    # is SAT-disjoint, even if the outer two banks still need to move.
    r=q[hit];K=len(r);c=np.cos(theta);s=np.sin(theta)
    order=np.argsort(r[:,0]*c+r[:,1]*s)
    x,y=r[order,:2].T
    y=(1.-loosen)*y+loosen*np.mean(y)
    h=_half(theta);W=L/2-h
    lo=np.maximum.accumulate(-W*c+y*s-np.arange(K))
    hi=np.minimum.accumulate((W*c+y*s-np.arange(K))[::-1])[::-1]
    if (lo>hi+1e-10).any() or abs(y).max()>W:return None
    # Globally feasible monotone centers with bounded horizontal projections.
    ideal=x*c+y*s-np.arange(K)
    a=np.maximum.accumulate(ideal);b=np.minimum.accumulate(ideal[::-1])[::-1]
    u=np.clip((a+b)*.5,lo,hi)+np.arange(K)
    x=(u-y*s)/c
    rep=np.empty_like(r);rep[order]=np.column_stack((x,y,np.full(K,theta)))
    p=q.copy();p[hit]=rep
    return p

def _rank(p,seam,L):
    # Only contacts involving the fresh band can change. Score them explicitly.
    b=p[seam];c=p[~seam];n=len(b)
    d=b[:,None,:2]-c[None,:,:2];i,j=np.nonzero((d*d).sum(2)<2.00001)
    if not len(i):return 0.,0.
    x,y=d[i,j].T;ac=np.cos(b[i,2]);ss=np.sin(b[i,2]);cc=np.cos(c[j,2]);cs=np.sin(c[j,2])
    w=.5*(1+abs(ac*cc+ss*cs)+abs(ac*cs-ss*cc))
    gap=np.maximum.reduce([abs(ac*x+ss*y),abs(ac*y-ss*x),abs(cc*x+cs*y),abs(cc*y-cs*x)])
    v=np.maximum(0.,w-gap)
    return float(v.max(initial=0)),float(v@v)

def _candidates(q,L,axis,seed):
    r=_swap(q) if axis else q
    x,y,a=r.T;h=_half(a);orth=abs(a)<.026
    m=int(L);rng=np.random.default_rng(int(seed)+axis*131)
    # Line(s) through orthogonal centers. Test both signs on straight and stair.
    ys=np.unique(np.round(y[orth],2))
    ys=ys[abs(ys)<L/2.-1.15]
    if not len(ys):return []
    ys=np.r_[np.linspace(-.39*L,.39*L,max(3,m-1)),ys[np.unique(np.linspace(0,len(ys)-1,min(25,len(ys))).astype(int))]]
    opts=[];seen=set()
    for step in (0.,.475,-.475):
        for v in ys:
            x0=rng.uniform(-.21,.21)*L
            hit=_hits(r,v,step,x0)
            k=int(hit.sum()); count=int(np.sum(orth&hit))
            # The test covers every orthogonal tile actually intersected. A
            # square touching only the line endpoint is not counted twice.
            if not (m-1<=k<=m+1 and count>=max(4,.46*m)):continue
            key=hit.tobytes()
            if key in seen:continue
            seen.add(key)
            width=np.ptp(x[hit]);spread=np.std(y[hit]);imb=.001*abs(v)
            flat=np.ptp(y[hit])
            rank=(m-count)*.12+spread+.02*(m-width)+.09*abs(m-k)+imb
            opts.append((float(rank),hit,(float(v),step,x0),count))
    result=[]
    for stepped in (False,True):
        best=sorted([row for row in opts if bool(row[2][1])==stepped],key=lambda t:t[0])[:3]
        for _,hit,line,count in best:
            for theta in (-.075,.075,-.145,.145,-.22,.22):
                for mix in (.10,.62):
                    if (m-1)+2*_half(theta)>=L:continue
                    p=_ladder(r,L,hit,theta,mix)
                    if p is None:continue
                    peak,energy=_rank(p,hit,L)
                    # K exact reinsertions; bounded local trust and width.
                    meta=dict(axis=axis,line=list(line),k=int(hit.sum()),orth=count,angle=theta,initial_peak=peak,initial_energy=energy,blend=mix,cross_budget=float((m-1)+2*_half(theta)),projected_envelope=float(np.ptp(p[hit,0])+2*_half(theta)))
                    result.append((energy+.3*peak*peak, _swap(p) if axis else p,hit,meta))
    return result

def fullspan_seeds(q,L,seed=0,axis=None,max_seeds=4):
    """Generate ranked wall-spanning re-tilt starts with one seed per cut style."""
    q=_center(q)
    if not (len(q)>15 and np.isfinite(q).all() and np.isfinite(L) and L>4):return []
    if axis is not None and axis not in (0,1):raise ValueError('axis must be 0, 1 or None')
    rows=sum((_candidates(q,L,a,seed) for a in ((0,1) if axis is None else (axis,))),[])
    rows.sort(key=lambda r:r[0])
    done=set();out=[]
    for cost,p,hit,meta in rows:
        key=(meta['axis'],bool(meta['line'][1]))
        if key in done:continue
        done.add(key)
        seam=cKDTree(p[hit,:2]).query(p[:,:2])[0]<=1.52
        out.append((p,seam,dict(meta,ids=np.flatnonzero(hit).tolist())))
        if len(out)>=max_seeds:break
    return out
def fullspan_seed(q,L,seed=0,axis=None):
    a=fullspan_seeds(q,L,seed,axis,4)
    return a[int(seed)%len(a)] if a else None

def relax(q,L,steps=120):
    def fun(x):
        f,g=_joint_obj_grad(np.r_[x,L],1.e3)
        return f-L,g[:-1]
    sol=minimize(fun,q.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,gtol=2e-9,ftol=1.e-15,maxls=24))
    return _center(sol.x.reshape(-1,3))

def paired_fault_seed(q,L,seed=0,backbone=None):
    """Cross the two seams, resolving junction orientation from either parent.
    Soft output is rejected when it fails to disconnect any originally
    present projected route (if a validated backbone was supplied).
    """
    q=_center(q)
    a=fullspan_seeds(q,L,seed,max_seeds=4)
    pool=[]
    for u,mu,du in a:
        if du['axis']:continue
        for v,mv,dv in a:
            if not dv['axis']:continue
            ix=np.zeros(len(q),bool);iy=ix.copy()
            ix[du['ids']]=True;iy[dv['ids']]=True
            hit=ix|iy;both=ix&iy
            if backbone is not None:
                if any(backbone.survives(hit)):continue
            for s in (.0,.5,1.) if both.any() else (.0,):
                p=q.copy();p[ix]=u[ix];p[iy]=v[iy]
                p[both]=s*u[both]+(1-s)*v[both]
                peak,e=quality(p,L)
                pool.append((e+.3*peak*peak,p,mu|mv,dict(ids=np.flatnonzero(hit).tolist(),junction=np.flatnonzero(both).tolist(),factor=s,x=du,y=dv,peak=peak,energy=e)))
    if not pool:return None
    return min(pool,key=lambda z:z[0])[1:]

