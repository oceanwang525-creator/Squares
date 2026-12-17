import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_10\archive']
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import minimize
from long_ipm import _joint_obj_grad
from family_bricks import half_extent
from audit import signed_sat,center,graph,judge,novelty,_serialize
from catalog import d4
import runner as r
import time,json
H=Path(__file__).resolve().parent; G=H.parent; old=G.parent/'gen_9'
def wrap(a):return (a+np.pi/4)%(np.pi/2)-np.pi/4
def flip(q):return np.column_stack([q[:,1],q[:,0],-q[:,2]])
def half(a):return .5*(np.abs(np.cos(a))+np.abs(np.sin(a)))
def interval(a,b,y,allow):
    # Forbidden SAT open interval for x_i-x_j at a given transverse separation.
    a,b,y=np.broadcast_arrays(a,b,y)
    h=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))-allow
    lo=np.full(a.shape,-np.inf);hi=np.full(a.shape,np.inf)
    for co,si in ((np.cos(a),np.sin(a)),(-np.sin(a),np.cos(a)),(np.cos(b),np.sin(b)),(-np.sin(b),np.cos(b))):
        hor=abs(co)<1.e-12;div=np.where(hor,1.,co)
        u=(-si*y)/div;v=h/abs(div)
        lo=np.maximum(lo,np.where(hor,-np.inf,u-v))
        hi=np.minimum(hi,np.where(hor,np.where(abs(si*y)>=h,-np.inf,np.inf),u+v))
    return lo,hi
def grade(q,L):
    ov=signed_sat(q)[2].clip(0)
    w=np.maximum(0,abs(q[:,:2])+half(q[:,2])[:,None]-L/2.)
    return float(max(ov.max(initial=0),w.max(initial=0))),float(ov@ov+(w*w).sum())
def relax(q,L,N):
    def fun(x):
        f,g=_joint_obj_grad(np.r_[x,L],1000.)
        return f-L,g[:-1]
    res=minimize(fun,q.ravel(),method='L-BFGS-B',jac=True,options=dict(maxiter=N,gtol=5e-9,ftol=1e-15,maxls=23))
    return center(res.x.reshape(-1,3))[0]
def movements(q,L,protected,phase):
    # x-sliding nonoverlap cone; each pair yields at most one directed constraint.
    n=len(q);x,y,a=q.T;tree=cKDTree(q[:,:2])
    i,j=tree.query_pairs(2.20,output_type='ndarray').T
    u,v=interval(a[i],a[j],y[i]-y[j],1e-11)
    dx=x[i]-x[j]; active=(v>u+1e-12)
    # Already soft pairs retain the actual SAT bound, never increase penetration.
    ii,jj,oo=signed_sat(q);soft=oo>0
    dmax=float(oo.max(initial=0)); allow=np.zeros((n,n))
    allow[ii[soft],jj[soft]]=oo[soft];allow[jj[soft],ii[soft]]=oo[soft]
    if soft.any():
        u,v=interval(a[i],a[j],y[i]-y[j],allow[i,j]+1e-11)
        active=v>u+1e-12
    keep=active&((u-dx<.55)&(dx-v<.55));i,j,dx,u,v=[p[keep] for p in (i,j,dx,u,v)]
    lft=dx<(u+v)/2
    src,dst=np.where(lft,i,j),np.where(lft,j,i)
    weight=np.maximum(0,np.where(lft,u-dx,dx-v))
    # Wall as super-source. forward dist => allowed movement left, reverse => right.
    lim=.24; W=np.maximum(0,L/2.-half(a))
    bounds=[]
    for k in (0,1):
        st,en=(src,dst) if k==0 else (dst,src)
        w=np.clip(W+(1-2*k)*x,0,lim);w[protected]=0
        A=csr_matrix((np.r_[weight,w],(np.r_[st,np.full(n,n)],np.r_[en,np.arange(n)])),shape=(n+1,n+1))
        bounds.append(dijkstra(A,indices=n,directed=True)[:n])
    l,rgt=bounds
    nb=tree.query(q[:,:2],k=12)[1];mixed=np.std(wrap(a[nb]),axis=1)
    # Prefer grain-interface sources, but do not require single-tile slide freedom.
    priority=(l+rgt+.015)*(.02+mixed)*(1+.5*(abs(wrap(a))<.01))
    priority[protected]=-1
    xs=np.argsort(-priority)[:15]
    ang=np.array([0.,.07,-.07,.16,-.16,.245,-.245,.32175,-.32175,.463648,-.463648,.61548,-.61548,.785398])
    cand=[]
    for k in xs:
        near=np.array([v for v in tree.query_ball_point(q[k,:2],2.15) if v!=k],dtype=int)
        alts=np.unique(wrap(np.r_[ang,a[k],a[k]+np.array([.09,-.09,.14,-.14])]))
        R,V=np.meshgrid(alts,[0.,.011,-.011,.04,-.04,.073,-.073,.135,-.135,.21,-.21]);R=R.ravel();V=V.ravel()
        U,B=interval(R[:,None],a[near],V[:,None]+y[k]-y[near],allow[k,near]+3e-12)
        active=B>U+1.e-12; left=(x[k]-x[near] <= (U+B)/2.)
        # Current-side selection to leave external contact order unambiguous.
        xl=np.maximum(np.maximum(-lim,-L/2.+half(R)-x[k]),np.max(np.where(active&~left,B+x[near]-x[k]-l[near],-np.inf),axis=1))
        xu=np.minimum(np.minimum(lim,L/2.-half(R)-x[k]),np.min(np.where(active&left,U+x[near]-x[k]+rgt[near],np.inf),axis=1))
        good=(xu>=xl-4e-12)&(abs(y[k]+V)+half(R)<=L/2.+1e-11)
        for sign,delta in ((1,xu),(-1,xl)):
            rot=abs(wrap(R-a[k]))
            value=(np.hypot(V,delta)+rot*.85)*(.35+np.minimum(.4,mixed[k]))+rot*.12
            value[~good]=-1.
            ix=int(np.argmax(value))
            if value[ix]<.014:continue
            dxk=delta[ix];md=np.zeros(n)
            dz=dxk+x[k]-x[near]; ax=active[ix]
            md[near]=np.where(ax,np.where(left[ix],np.maximum(0,dz-U[ix]),np.minimum(0,dz-B[ix])),0)
            # Positive/negative demands propagate independently along opposite DAG directions.
            hit=(src!=k)&(dst!=k)
            s,t,w=src[hit],dst[hit],weight[hit];p=np.maximum(0,md);m=np.maximum(0,-md)
            for _ in range(64):
                gp=p[s]-w>p[t]+1e-13;gm=m[t]-w>m[s]+1e-13
                if not gp.any() and not gm.any():break
                np.maximum.at(p,t[gp],p[s[gp]]-w[gp]);np.maximum.at(m,s[gm],m[t[gm]]-w[gm])
            if np.max(np.minimum(p,m))>5e-11:continue
            d=p-m;d[k]=dxk;cnt=int((abs(d)>.01).sum())
            if np.max(abs(d[protected]),initial=0)>1e-9 or np.max(abs(d))>lim+2e-9:continue
            z=q.copy();z[:,0]+=d;z[k,1]+=V[ix];z[k,2]=R[ix]
            I,J,P=signed_sat(z)
            if np.max(P-allow[I,J],initial=0)>1e-10:continue
            if (abs(z[:,:2])+half(z[:,2])[:,None] - np.maximum(L/2.,abs(q[:,:2])+half(q[:,2])[:,None])).max()>2.e-10:continue
            rank=value[ix]+.02*min(cnt,6)
            cand.append((rank,z,dict(slot=int(k),turn=float(rot[ix]),cnt=cnt,dx=float(dxk),dy=float(V[ix]),pair_added=float(np.max(P-allow[I,J],initial=0)))))
    return sorted(cand,key=lambda e:-e[0])
def parents(n):
    with np.load(G/'archive'/f'pool{n}.npz') as f:
        for i in (0,len(f['Q'])-1):
            yield f'pool{i}',f['Q'][i],np.array([],int)
    with np.load(G/'bridge'/f'prep{n}.npz') as f:
        yield 'original',f['original'],np.arange(n-13,n)
    with np.load(G/'bridge'/f'ab{n}.npz') as f:
        for arm in ['A','B']:
            i=np.where(f['arm']==arm)[0]
            s=i[f['deficit'][i].argmin()]
            yield f'{arm}{s}',f['q'][s],np.arange(n-13,n)
def solve(n,ref,book):
    z0=time.monotonic();inc=center(ref)[1];T=inc-.00060;out=[];records=[]
    for tag,q,protect in parents(n):
        q,L=center(q)
        control=relax(q,T,135);o0,e0=grade(control,T)
        g0=graph(q)
        for op in (0,1):
            u=q.copy();ops=[]
            for k in range(2):
                turn=(op+k)%2;x=flip(u) if turn else u
                options=movements(x,L,protect,k); 
                if not options:continue
                _,c,d=options[0]
                u=flip(c) if turn else c;ops.append(dict(axis=turn,**d))
            if not ops:continue
            peak0,eInit=grade(u,L)
            z=relax(u,T,135);o,e=grade(z,T)
            jump=np.linalg.norm(q[:,:2]-z[:,:2],axis=1)
            changes=len(g0^graph(z));d4p=d4(z,q)[0];d4i=d4(z,ref)[0]
            retd=float(np.max(abs(wrap(z[protect,2]-q[protect,2])),initial=0))
            m=cKDTree(z[jump>.018,:2]).query(z[:,:2])[0]<1.65 if np.any(jump>.018) else jump>.01
            rec=dict(n=n,parent=tag,book=book.name,op=op,steps=ops,initial_peak=peak0,initial_energy=eInit,rotation_drift=retd,inc=inc,T=T,peak=o,energy=e,control_peak=o0,control_energy=e0,ratio=e/max(e0,1e-30),d4_src=d4p,d4_inc=d4i,edges=changes)
            if peak0<2e-10:
                restored=u.copy();restored[:,:2]*=1.+peak0+5e-13
                val=judge((n,_serialize(restored)))[1]
                rec['pre_raw']=val;rec['pre_deficit']=float(val)-inc if val else None
                if val and float(val)<inc:
                    (H/f'candidate{n}-{tag}-{op}.csv').write_text(_serialize(restored))
            out.append((rec,z,m,u));records.append(rec)
    out.sort(key=lambda x:(x[0]['d4_src']<.04,x[0]['rotation_drift']>.06,x[0]['energy']))
    if out:
        A,Q,M,U=zip(*out);dest=H/f'children{n}.npz';tmp=H/f'tmp{n}.npz'
        np.savez(tmp,Q=Q,L=np.full(len(Q),T),masks=M,tags=np.array([f"{a['parent']}-{a['op']}" for a in A]),parents=U)
        os.replace(tmp,dest)
    with (H/'results.jsonl').open('a') as f:
        for row in records:f.write(json.dumps(row)+'\n')
    print(n,'count',len(out),'raw',sum(r.get('pre_raw') is not None for r in records),'better',sum(r['ratio']<1 for r in records),'novel',sum(r['d4_src']>.04 for r in records),'seconds',round(time.monotonic()-z0,2),'best',out[0][0] if out else None,flush=True)
if __name__=='__main__':
    book,get=r.incumbent()
    for n in list(map(int,sys.argv[1:])) or [401,636,499,449,989]:solve(n,get(n),book)
    assert 'gpu_runtime' not in sys.modules

