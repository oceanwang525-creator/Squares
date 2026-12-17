import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from merge_contact_opt import geometry, extent
import time, math, json, argparse
HERE=Path(__file__).resolve().parent

def wrap(a): return (a+np.pi/4)%(np.pi/2)-np.pi/4
def radius(a): return .5*(abs(np.cos(a))+abs(np.sin(a)))

def grains(p):
    """xray_grain's adjacency and fourfold mean. Ignore near-axis grains."""
    i,j=cKDTree(p[:,:2]).query_pairs(1.44,output_type='ndarray').T
    good=abs(wrap(p[i,2]-p[j,2]))<=.060
    g=coo_matrix((np.ones(good.sum()),(i[good],j[good])),shape=(len(p),len(p)))
    _,labels=connected_components(g.tocsr(),directed=False)
    s=np.bincount(labels)
    a=np.angle(np.bincount(labels,weights=np.cos(4*p[:,2]))+1j*np.bincount(labels,weights=np.sin(4*p[:,2])))/4
    ids=[(np.where(labels==k)[0],a[k]) for k in np.argsort(-s) if s[k]>=5 and abs(a[k])>.10]
    return ids[:2]

def boundary(q,L):
    h=radius(q[:,2])[:,None]
    return np.maximum(0.,np.maximum(h-q[:,:2],q[:,:2]+h-L)).ravel()

def pair_sat(q,i,j):
    a,b=q[i,2],q[j,2]
    dx,dy=(q[i,:2]-q[j,:2]).T
    ca,sa,cb,sb=np.cos(a),np.sin(a),np.cos(b),np.sin(b)
    sep=np.maximum.reduce([abs(ca*dx+sa*dy),abs(ca*dy-sa*dx),abs(cb*dx+sb*dy),abs(cb*dy-sb*dx)])
    return np.maximum(.5+radius(a-b)-sep,0.)

def penalty(q,L):
    i,j=cKDTree(q[:,:2]).query_pairs(np.sqrt(2)+1e-8,output_type='ndarray').T
    pp=np.r_[pair_sat(q,i,j),boundary(q,L)]
    return float(pp.max(initial=0.)),float(pp@pp)

def forbidden(p,y,eps=0.,box=False):
    """Exact forbidden x intervals (Gen1 polygon profile) using analytic SAT slicing.
    Erode ALL support bounds by eps for tightly bounded soft overlap.
    Unlike replacing AA_1 by AA_(1-eps), this gives exact max-penetration cutoff.
    """
    a=p[:,2]; c,s=np.cos(a),np.sin(a)
    R=.5+.5*(abs(c)+abs(s))-eps
    active=abs(y-p[:,1])<R-1.e-9
    R,c,s=R[active],c[active],s[active]
    x=p[active,0]; dy=y-p[active,1]
    lo=-R;hi=R
    if not box:
        for u,v in [(c,s),(-s,c)]:
            z=np.where(abs(u)>1e-12,u,1.)
            w=R/abs(z); off=-v*dy/z
            ok=abs(u)>1e-12
            lo=np.where(ok,np.maximum(lo,off-w),lo)
            hi=np.where(ok,np.minimum(hi,off+w),hi)
    return np.column_stack((x+lo,x+hi))

def fill(iv,L,eps,mirror=False):
    """Build one-dimensional extremal pack, with walls not eroded."""
    if mirror: iv=L-iv[:,::-1]
    x=.5; arr=[]; step=1.-eps
    for a,b in iv[iv[:,0].argsort()]:
        if x>b-1e-9: continue
        while x<=a+1e-9 and x<=L-.5+1e-9:
            arr.append(x);x+=step
        x=max(x,b)
        if x>L-.5+1e-9: break
    while x<=L-.5+1e-9:
        arr.append(x);x+=step
    xs=np.array(arr)
    return L-xs[::-1] if mirror else xs

def phase_ids(p):
    aa=np.where(abs(p[:,2])<1e-7)[0]
    if len(aa)==0:return []
    t=p[aa,1]%1.
    order=np.argsort(t)
    groups=np.split(order,np.where(np.diff(t[order])>1e-7)[0]+1)
    if len(groups)>1 and t[groups[0][0]]+1.-t[groups[-1][-1]]<1e-7:
        groups=[np.r_[groups[-1],groups[0]]]+groups[1:-1]
    return [aa[ids] for ids in sorted(groups,key=len,reverse=True)[:2] if len(ids)>=3]

def spread_forward_backward(iv,L,eps,target,rng):
    """Tie-robust bidirectional local equalization, never average across a blocker."""
    x=fill(iv,L,eps)
    if len(x)<target: return None
    y=fill(iv,L,eps,True)
    if len(x)!=len(y):
        z=x
    else:
        # Endpoints in each free pocket are independent of those in any other.
        ok=(~((iv[None,:,0]+1e-9<y[:,None])&(iv[None,:,1]-1e-9>x[:,None])).any(axis=1))
        f=rng.choice([0.,.25,.5,.75,1.])
        z=np.where(ok,x+(y-x)*f,x)
        if np.min(np.diff(z),initial=1.)<1.-eps-1e-8:
            z=x
    if len(x)>target:
        drop=rng.choice(len(z),size=len(z)-target,replace=False)
        z=np.delete(z,drop)
    return z

def rebuild(p,q,L,Li,rng,box=False,stats=False):
    """Exact rowwise capacity, then minimax soft reflow through same profile.
    Reinsert main AA phases in both sweeps; non-AA nuclei move on every seed.
    """
    parts=phase_ids(p)
    rows=[]
    for ids in parts:
        y0=p[ids,1].min()
        shift=(L-Li) if abs((y0+.5-Li)-round(y0+.5-Li))<1e-6 else 0.
        bins=np.rint(p[ids,1]-y0).astype(int)
        for j in np.unique(bins):
            ii=ids[bins==j]; y=np.clip(y0+j+shift,.5,L-.5)
            rows.append((ii,float(y)))
    order=rng.permutation(len(rows)) if not stats else np.arange(len(rows))
    exact_count=len(p)-sum(len(r[0]) for r in rows)
    soft=[]; touched=0
    for k in order:
        ids,y=rows[k];target=len(ids)
        active=abs(q[:,1]-y)<1.208
        active[ids]=False
        obstacle=q[active]
        for eps in [0.,.001,.003,.007,.014,.025,.044,.075,.12,.20,.30]:
            iv=forbidden(obstacle,y,eps,box)
            if eps==0.:
                exact_count+=min(len(fill(iv,L,eps)),target)
                if stats:break
            x=spread_forward_backward(iv,L,eps,target,rng)
            if x is not None:
                order_i=ids[np.argsort(p[ids,0])]
                q[order_i,0]=x; q[order_i,1]=y; q[order_i,2]=0.
                soft.append(eps)
                touched+=target
                break
    return exact_count,max(soft,default=0),touched

def exchange(q,gs,L,rng):
    """Local commensurability change: add/remove a crystalline endpoint orientational site."""
    i,j=cKDTree(q[:,:2]).query_pairs(1.32,output_type='ndarray').T
    ds=[]
    aa=abs(q[:,2])<1e-7
    for ids,a in gs:
        mask=np.zeros(len(q),dtype=bool);mask[ids]=True
        k=np.where(((mask[i]&aa[j])|(mask[j]&aa[i])))[0];rng.shuffle(k)
        if not len(k):continue
        top=[]
        for n in k[:18]:
            l,r=i[n],j[n]
            if not mask[l]:l,r=r,l
            for w,t in [(l,0.),(r,a)]:
                idx=np.where(np.linalg.norm(q[:,:2]-q[w,:2],axis=1)<1.6)[0]
                idx=idx[idx!=w]
                old=q[w,2];q[w,2]=t
                err=pair_sat(q,np.full(len(idx),w),idx)
                e=float(err@err+sum(boundary(q[[w]],L)**2))
                top.append((e,w,t))
                q[w,2]=old
        if top:
            e,w,t=sorted(top)[rng.integers(0,min(3,len(top)))]
            q[w,2]=t
            ds.append(int(w))
    return ds

def field(p,gs,L,Li,rng,mode):
    """Independent angle + phase + channel strain of each ordered tilted domain."""
    q=p.copy()
    q[:,:2]*=L/Li
    for ids,a in gs:
        root=p[ids,:2].mean(0)
        d=p[ids,:2]-root
        U=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        channel=d@U.T
        step=rng.uniform(.01,.03)*rng.choice([-1.,1.])
        if mode==0:
            theta=0.
            tangent=np.array([step,rng.uniform(-.008,.008)])
        else:
            theta=rng.uniform(-.003,.003)
            tangent=rng.uniform(-.025,.025,size=2)
        if mode==2:
            # Glide one or two complete channels along its own crystal vector.
            u=rng.integers(2);v=1-u
            center=rng.choice(channel[:,v])
            channel[np.abs(channel[:,v]-center)<rng.choice([.48,1.1]),u]+=step*2.5
        R=np.array([[np.cos(a+theta),np.sin(a+theta)],[-np.sin(a+theta),np.cos(a+theta)]])
        q[ids,:2]=root*(L/Li)+(channel+tangent)@R
        q[ids,2]=wrap(q[ids,2]+theta)
    return q

def swap(p):
    q=p[:,[1,0,2]].copy()
    q[:,2]=-q[:,2]
    return q

def make_seeds(p,L,count=24,rng_seed=1234):
    p=p.copy();p[:,2]=wrap(p[:,2])
    Li=float(extent(p));p[:,:2]-=(p[:,:2]-radius(p[:,2])[:,None]).min(0)
    st=time.perf_counter()
    rng=np.random.default_rng(rng_seed+len(p))
    warm=[]
    ab=[]
    for axis in range(2):
        b=p if not axis else swap(p)
        gs=grains(b)
        capacities=[rebuild(b,b.copy(),Li,Li,rng,box,True)[0] for box in [False,True]]
        ab.append(dict(axis=axis,old_exact=capacities[0],old_box=capacities[1],grains=[[len(ids),float(np.rad2deg(a))] for ids,a in gs]))
        for j in range((count+1)//2):
            mode=j%4
            q=field(b,gs,L,Li,rng,mode)
            exact,eps,touched=rebuild(b,q,L,Li,rng)
            changed=exchange(q,gs,L,rng) if mode==3 else []
            if axis:q=swap(q)
            assert q.shape==p.shape and np.isfinite(q).all()
            mx,ss=penalty(q,L)
            q[:,:2]-=L/2
            tag=f'profile-{len(p)}-a{axis}-m{mode}-j{j}'
            warm.append((ss,mx,q,tag,dict(tag=tag,reflow=touched,pre_soft=exact,max_budget=eps,changed=changed,max_sat=mx,sq_sat=ss)))
    # Interleave modes so the GPU batch contains channel/endpoint changes early.
    buckets=[[t for t in sorted(warm,key=lambda z:z[0]) if f'-m{j}-' in t[3]] for j in range(4)]
    rank=[b[i] for i in range(max(map(len,buckets))) for b in buckets if i<len(b)][:count]
    info=dict(n=len(p),inc=Li,L=L,ab=ab,seconds=time.perf_counter()-st,seeds=[s[4] for s in rank])
    return np.stack([s[2] for s in rank]),np.array([s[3] for s in rank]),info

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('ns',nargs='*',type=int,default=[499,804,303,636,585,602,341,449,853])
    ap.add_argument('--count',type=int,default=24)
    ap.add_argument('--rng',type=int,default=1234)
    args=ap.parse_args()
    f=min(Path(ROOT).glob('optimized-*.csv'),key=lambda f:float(f.stem[10:]))
    x=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))
    ref=json.loads((Path(ROOT)/'.public-merge-inputs/leader_ref.json').read_text())
    for n in args.ns:
        p=x[n*(n-1)//2:n*(n+1)//2]
        inc=float(extent(p));L=inc-min(.006,max(.0003,(inc-float(ref[str(n)]))*.5))
        q,tags,info=make_seeds(p,L,count=args.count,rng_seed=args.rng)
        info['source']=f.name
        penalties=np.array([[s['max_sat'],s['sq_sat']] for s in info['seeds']])
        assert q.shape==(args.count,n,3) and np.isfinite(q).all()
        np.savez(HERE/f'p{n}.npz',q=q,L=L,tags=tags,inc=inc,penalties=penalties)
        (HERE/f'p{n}.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        print(n,len(q),'source',f.name,'L',round(L,9),'A/B',[(r['old_exact'],r['old_box']) for r in info['ab']],
              'SAT range',np.round(np.quantile(penalties[:,0],[0,.5,1]),6),'seconds',round(info['seconds'],2),flush=True)
if __name__=='__main__': main()
