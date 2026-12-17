import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_7\anchor']
from pathlib import Path
from anchored import *
from scipy.optimize import minimize
from long_ipm import _joint_obj_grad
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

import time,math
from scipy.spatial import cKDTree
from numpy import sin,cos
here=Path(__file__).resolve().parent
EPS=2e-10
def gauge(q,L):
    i,j=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
    c,s=cos(q[:,2]),sin(q[:,2]); x,y=(q[i,:2]-q[j,:2]).T
    rad=.5*(1+abs(c[i]*c[j]+s[i]*s[j])+abs(c[i]*s[j]-s[i]*c[j]))
    ov=np.maximum(0.,rad-np.maximum.reduce([abs(x*c[k]+y*s[k]) for k in (i,j)]+[abs(y*c[k]-x*s[k]) for k in (i,j)]))
    ww=np.maximum(0.,abs(q[:,:2]-.5*L)+half_extent(q[:,2])[:,None]-.5*L)
    bad=ov>1e-4
    cut=abs(q[i,2]-q[j,2])>.035
    se=np.unique(np.r_[i[bad | cut],j[bad | cut],np.where(ww.max(1)>1e-6)[0]])
    masks=(cKDTree(q[se,:2]).query(q[:,:2])[0]<1.27).astype(np.uint8) if len(se) else np.ones(len(q),np.uint8)
    return float(max(ov.max(initial=0),ww.max(initial=0))),float(ov@ov+(ww*ww).sum()),masks
def relax(q,L,it=95):
    p=q.copy();p[:,:2]-=.5*L
    def fun(x):
        f,g=_joint_obj_grad(np.r_[x,L],1000.)
        return f-L,g[:-1]
    r=minimize(fun,p.ravel(),method='L-BFGS-B',jac=True,options=dict(maxiter=it,gtol=5e-9,ftol=1e-15,maxls=25))
    f=r.x.reshape(-1,3); f[:,:2]+=.5*L
    h=half_extent(f[:,2])[:,None]
    f[:,:2]=np.clip(f[:,:2],h,L-h)
    return f
def lane(L,xmin,ymin,xmax,ymax,a,phase,mode,soft):
    # Continuous independent lane phase endpoints; each lane is an integer progression on v.
    c,s=math.cos(a),math.sin(a); r=(c+abs(s))/2
    x0=xmin+r; x1=xmax-r; y0=ymin+r; y1=ymax-r
    pitch=1-soft
    umin=x0*c+min(y0*s,y1*s);umax=x1*c+max(y0*s,y1*s)
    u=np.arange(umin+phase*pitch,umax+EPS,pitch)
    xa=(u*c-x1)/s; xb=(u*c-x0)/s
    lo=np.maximum((y0-u*s)/c,np.minimum(xa,xb)); hi=np.minimum((y1-u*s)/c,np.maximum(xa,xb))
    cnt=np.maximum(0,np.floor((hi-lo+EPS)/pitch).astype(int)+1)
    off=np.array([.03,.5,.97])[mode%3]
    if mode>2:off=np.where(np.arange(len(u))%2,off,1-off)
    v=lo+off*(hi-lo-(cnt-1)*pitch)
    vs=np.repeat(v-np.r_[0,cnt.cumsum()[:-1]]*pitch,cnt)+np.arange(cnt.sum())*pitch
    us=np.repeat(u,cnt)
    return np.c_[us*c-vs*s,us*s+vs*c,np.full(len(us),a)]
def make(L,m,k):
    rats=[(1,2),(1,3),(2,5),(3,5),(2,3),(3,7),(4,7),(1,4),(4,5)]
    rng=np.random.default_rng(17481+k)
    rat=rats[(k//6)%len(rats)]; b=rats[(k//51+3)%len(rats)]
    a=math.atan2(*rat); a2=math.atan2(*b) if k%3==1 else a
    arm=k%6
    w=rng.integers(3,max(5,m//2+1)); v=rng.integers(3,max(5,m//2+1))
    f=L-m; ph=rng.uniform(0,1); mode=k%5
    soft=[0.,.008,.018,.027,.038,.048][(k//4)%6]
    shapes=[]
    if arm==0:
        x=rng.choice([0,(m-w)/2,m-w])
        shapes=[(x,0,x+w+f,L,a)]
    elif arm==1 or arm==2:
        # Wall-separated central bridge, arbitrary opposing signs.
        shapes=[(0,0,w+f,L,a),(L-v-f,0,L,L,a2*(1 if arm==1 else -1))]
    elif arm==3:
        # Two folded arms.
        shapes=[(0,L-v,w+f,L,a),(0,0,L,v,-a2)] if v<m//3 else [(0,v,w+f,L,a),(0,0,L,v,-a2)]
    elif arm==4:
        shapes=[(0,v,w+f,L,a),(w+f,0,L,v,a2)]
    elif arm==5:
        w=min(w,m//3);v=min(v,m//3)
        shapes=[(0,0,L-w,v,a),(L-w,0,L,L-v,-a2),(w,L-v,L,L,a2)]
        if (k//6)%2:shapes.append((0,v,w,L,-a))
    parts=[lane(L,*z,(ph+.321*j)%1,(mode+j)%5,soft) for j,z in enumerate(shapes)]
    q=np.concatenate(parts)
    return q,f'A{arm}@{rat}w{w}v{v}k{k}e{soft}'
def fill(core,L,n,soft,phases=3):
    # Exact Minkowski horizontal profile of axis-aligned teeth against tilted squares,
    # then phase monotone DP giving largest compatible independent set on these row phases.
    m=math.floor((L-1)/(1-soft)+EPS)+1
    zs=np.linspace(0,L-1-(m-1)*(1-soft),phases)
    ys=.5+np.arange(m)[:,None]*(1-soft)+zs
    row,z=np.where(abs(ys.ravel()[:,None]-core[None,:,1])<1.208)
    dy=ys.ravel()[row]-core[z,1];c=cos(core[z,2]);s=sin(core[z,2]);x=core[z,0]
    d=(1+c+abs(s))/2-soft
    ax=(dy*c-d)/s;bx=(dy*c+d)/s
    lb=x+np.maximum.reduce([-d,(-d-dy*s)/c,np.minimum(ax,bx)])
    ub=x+np.minimum.reduce([ d,( d-dy*s)/c,np.maximum(ax,bx)])
    ok=(lb<ub)&(abs(dy)<d-EPS)
    rows=row[ok]; lb=lb[ok];ub=ub[ok]
    order=np.lexsort((lb,rows));borders=np.r_[0,np.bincount(rows,minlength=m*phases).cumsum()]
    ll=lb[order].tolist();rr=ub[order].tolist()
    slots=[]; counts=np.zeros(m*phases,int)
    for rid in range(m*phases):
        idx=borders[rid];e=borders[rid+1]
        if idx==e:
            slots.append([(.5,L-.5,m)]);counts[rid]=m;continue
        left=.5; spans=[]
        for a in range(idx,e):
            if ll[a]>=left-EPS:
                width=int(math.floor((ll[a]-left+EPS)/(1-soft)))+1
                if width>0:spans.append((left,ll[a],width))
            left=max(left,rr[a])
        if L-.5>=left-EPS:
            spans.append((left,L-.5,int(math.floor((L-.5-left+EPS)/(1-soft)))+1))
        slots.append(spans);counts[rid]=sum(s[2] for s in spans)
    counts=counts.reshape(m,phases)
    dp=counts.copy()
    for k in range(1,m):dp[k]+=np.maximum.accumulate(dp[k-1])
    extra=dp[-1].max()+len(core)-n
    if extra<0:return None,int(extra)
    j=np.argmax(dp[-1]); selected=[]
    for k in range(m-1,-1,-1):
        for x1,x2,cnt in slots[k*phases+j]:
            selected.append([x1,x2,cnt,ys[k,j]])
        if k>0:j=np.argmax(dp[k-1,:j+1])
    for _ in range(extra):
        worst=min((x2-x1+1)/cnt for x1,x2,cnt,y in selected if cnt)
        drop=next(r for r in selected if r[2] and (r[1]-r[0]+1)/r[2]<=worst+1e-9)
        drop[2]-=1
    teeth=[]
    for x1,x2,cnt,y in selected:
        if cnt<=0:continue
        if cnt==1: teeth.append([(x1+x2)*.5,y,0]);continue
        step=min(1.,(x2-x1)/(cnt-1))
        x=x1+.5*(x2-x1-step*(cnt-1))
        teeth.extend([[x+i*step,y,0.] for i in range(cnt)])
    return np.vstack([core,teeth]),int(extra)
def work(n,L,rounds):
    st=time.monotonic(); m=math.floor(L); shortlist={}; bestraw=[]
    for z in range(rounds):
        core,tag=make(L,m,z)
        if len(core)<8 or len(core)>=n:continue
        q,extra=fill(core,L,n,.027)
        if q is None:
            if extra<-3*m//4:continue
            q,extra=fill(core,L,n,.055)
            if q is None:continue
        ov,e,mask=gauge(q,L)
        assert len(q)==n
        tup=(e,ov,tag,q,len(core),extra)
        g=z%6
        if g not in shortlist or e<shortlist[g][0]:shortlist[g]=tup
    if not shortlist:return
    rows=[]
    for _,(e,ov,tag,q,cr,extra) in sorted(shortlist.items()):
        r=relax(q,L,85); a,b,mask=gauge(r,L)
        rows.append((a,b,tag,r,mask,e,ov,cr,extra))
    rows.sort(key=lambda x:(x[1],x[0]))
    md=[dict(tag=t,n=n,peak=a,energy=b,raw=e,rawpeak=o,crystal=c,surplus=k) for a,b,t,q,mk,e,o,c,k in rows]
    print(n,round(time.monotonic()-st,2),len(md),json.dumps(md[0]),flush=True)
    out=here/f'enum{n}.npz';tmp=out.with_suffix('.tmp.npz')
    np.savez(tmp,Q=np.stack([r[3]-.5*np.array([L,L,0.]) for r in rows]),L=np.full(len(rows),L),masks=np.stack([r[4] for r in rows]),tags=np.asarray([r[2] for r in rows]),energy=np.array([r[1] for r in rows]),peak=np.array([r[0] for r in rows]))
    tmp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(md,indent=2))
if __name__=='__main__':
    ref={int(k):float(v) for k,v in json.loads((D/'leader_ref.json').read_bytes()).items()}
    from run import best, load_incumbents
    base=best(); _,Ls,_=load_incumbents(base)
    tops=sorted(Ls,key=lambda n:(Ls[n]-ref[n])/math.sqrt(n),reverse=True)[:40]
    priority=[804,499,303,341,602,853,636,401,530,585]
    targets=priority+[n for n in tops if n not in priority]
    if len(sys.argv)>2: targets=list(map(int,sys.argv[2:]))
    print(base.name,targets)
    for n in targets:work(n,ref[n]+.001,int(sys.argv[1]))
