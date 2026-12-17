import os,sys
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
ROOT=r"d:\Square\Squares"
sys.path[:0]=[rf"{ROOT}\.public-merge-inputs",ROOT,rf"{ROOT}\.cert-runtime",rf"{ROOT}\.optimization-deps",rf"{ROOT}\scratch_astra\gen_7\nonlocal",rf"{ROOT}\scratch_astra\gen_2\kkt"]
from pathlib import Path
import time,json,hashlib,math
import numpy as np
from scipy.optimize import minimize,linear_sum_assignment
from scipy.spatial import cKDTree,Voronoi
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from rook import case,source,wrap,grade,viol,relax,half_extent,_joint_obj_grad
from run import best
import soc
HERE=Path(__file__).resolve().parent
base=best()
def satedges(p):
    i,j=cKDTree(p[:,:2]).query_pairs(1.44,output_type="ndarray").T
    a,b=p[i,2],p[j,2]; x,y=(p[j,:2]-p[i,:2]).T
    d=np.maximum.reduce([abs(x*np.cos(c)+y*np.sin(c)) for c in (a,b,a+np.pi/2,b+np.pi/2)])
    gap=d-.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
    return i,j,gap
def graph(p,L):
    i,j,g=satedges(p)
    q=np.arctan2(p[j,1]-p[i,1],p[j,0]-p[i,0]);a=abs(wrap(p[i,2]-q));b=abs(wrap(p[j,2]-q))
    ok=(g<.095)&(np.linalg.norm(p[i,:2]-p[j,:2],axis=1)<1.35)
    w=1+1.15*(a+b)+2*abs(wrap(p[j,2]-p[i,2]))+3*np.maximum(0,g)
    return csr_matrix((w[ok],(i[ok],j[ok])),shape=(len(p),len(p)))
def signatures(a,b):
    # Nearest-neighbor D4 lower bound excludes relabeling; get actual bijection for edge counts.
    tree=cKDTree(a[:,:2]);bestdist=1e9;g=None
    for swap in (False,True):
        for x in (1,-1):
            for y in (1,-1):
                z=b.copy();z[:,:2]=b[:,[1,0] if swap else [0,1]]*[x,y]
                z[:,2]*=x*y*(-1 if swap else 1)
                d,k=tree.query(z[:,:2]);d=float(d.max())
                if d<bestdist:bestdist=d;g=z;ix=k
    if len(np.unique(ix))!=len(a):
        dist=cdist(g[:,:2],a[:,:2])
        _,ix=linear_sum_assignment(dist)
    q=g[ix.argsort()]
    i,j,gap=satedges(a);h,k,v=satedges(q)
    old={(u,t) for u,t in zip(i[gap<.002],j[gap<.002])}
    new={(u,t) for u,t in zip(h[v<.002],k[v<.002])}
    old_far={(u,t) for u,t in zip(i[gap<.055],j[gap<.055])}
    new_far={(u,t) for u,t in zip(h[v<.055],k[v<.055])}
    return dict(d4=bestdist,edge_change=len(old-new_far)+len(new-old_far),tilt_change=int((abs(wrap(q[:,2]-a[:,2]))>.13).sum()))
def high(p,L,tree):
    _,rec=source(p,L,False)
    try:
        q=p.copy();q[:,:2]+=L*.5
        _,cs,_,_,_,lam,*_=soc.dual(q,L)
        w=np.maximum(lam[:len(cs[0])],0.)
        load=np.bincount(np.r_[cs[0],cs[1]],np.tile(w,2),minlength=len(p))
        ids=[rec['ia']];seeds=[]
        for i in np.argsort(-load):
            if load[i]<=0:break
            if min(np.linalg.norm(p[ids,:2]-p[i,:2],axis=1))<2:continue
            ids.append(int(i))
            if len(ids)>=6:break
    except RuntimeError:ids=[rec['ia']];load=np.zeros(len(p))
    return ids,load
def pockets(p,L,tree):
    v=Voronoi(p[:,:2]).vertices
    v=np.clip(v,.5-L/2,L/2-.5)
    dis,_=tree.query(v);v=v[dis.argsort()[::-1][:220]]
    u=np.unique(np.round(np.abs(p[:,2]),2));m=np.median(np.abs(p[:,2])[np.abs(p[:,2])>.09]) if max(u)>.09 else np.arctan(.5)
    ang=np.array([0.,m,-m,np.pi/4])
    T=np.c_[np.repeat(v,len(ang),axis=0),np.tile(ang,len(v))]
    nb=p[tree.query(T[:,:2],k=12)[1]]
    for h in (.08,.04,.02):
        Q=T[:,None,:]+h*np.array([[0.,0.,0.],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]])
        grd=grade(Q.reshape(-1,3),np.repeat(nb,5,axis=0),L).reshape(len(T),5)
        T=Q[np.arange(len(T)),grd.argmin(1)]
    vals=grade(T,nb,L)
    return T,vals
def candidates(p,L,tree,starts):
    G=graph(p,L); P,W=pockets(p,L,tree); allc=[]
    for i in starts:
        dist,pr=dijkstra(G,directed=False,indices=i,return_predecessors=True)
        D=np.linalg.norm(P[:,:2]-p[i,:2],axis=1)
        sel=np.where((D>3.)&(D<8.45))[0]
        seen=[]
        for k in sel[np.argsort(W[sel])]:
            b=P[k]
            if any(np.linalg.norm(b[:2]-x[:2])<.5 for x in seen):continue
            if len(seen)>=4:break
            for j in tree.query(b[:2],k=4)[1]:
                if not np.isfinite(dist[j]):continue
                ix=[int(j)]
                while ix[-1]!=i and len(ix)<=8:ix.append(int(pr[ix[-1]]))
                if len(ix)>8 or len(ix)<3 or ix[-1]!=i:continue
                ix=np.array(ix[::-1],int)
                seen.append(b);allc.append((float(W[k]),ix,b));break
    return sorted(allc,key=lambda c:c[0])
def move(p,ix,b,kind):
    q=p.copy()
    if kind==0:
        # Physical conveyor: every square translates toward the final *new* void in one pulse.
        X=np.vstack([p[ix[1:]],b]);u=np.linspace(.47,.78,len(ix))[:,None]
        q[ix,:2]+=u*(X[:,:2]-p[ix,:2])
        q[ix,2]+=(.20+u[:,0]*.35)*wrap(X[:,2]-p[ix,2])
    elif kind==1:
        # Opposite direction: one defect teleported, the other 2..7 move toward vacated sites.
        q[ix[0]]=b;u=np.linspace(.68,.90,len(ix)-1)
        q[ix[1:],:2]+=u[:,None]*(p[ix[:-1],:2]-p[ix[1:],:2])
        q[ix[1:],2]+=u*wrap(p[ix[:-1],2]-p[ix[1:],2])
    else:
        X=np.vstack([p[ix[1:]],b])
        q[ix,:2]+=.68*(X[:,:2]-p[ix,:2])
        ia=np.argmax(abs(wrap(p[ix,2]-X[:,2])))
        q[ix[ia],2]=0. if abs(q[ix[ia],2])>.12 else .46
    return q
def flow(q,L,ix):
    # Temporarily resist complete collapse of the deliberately changed pose, then release.
    y0=q[ix,:].copy()
    def loss(y):
        e,g=_joint_obj_grad(np.r_[y,L],100.)
        u=y.reshape(-1,3)[ix]-y0;u[:,2]=wrap(u[:,2]);u[:,2]*=.6
        gr=g[:-1].reshape(-1,3);gr[ix]+=u*np.array([2.,2.,1.2])
        return e-L+np.sum(u*u),gr.ravel()
    r=minimize(loss,q.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':36,'ftol':1e-14})
    z,E=relax(r.x.reshape(-1,3),L,66)
    return z,E
def go(db,ref,n,cap=6):
    p,inc=case(db,n);L=min(inc-.00053,max(inc-.0016,ref+.001))
    if inc-ref<.00052:return
    tree=cKDTree(p[:,:2]); starts,load=high(p,inc,tree); C=candidates(p,L,tree,starts)
    if not C:return
    ranked=[]
    for w,ix,b in C:
        for kind in range(3):
            q=move(p,ix,b,kind)
            t=q[ix];nb=cKDTree(q[:,:2]).query(t[:,:2],k=14)[1][:,1:]
            sc=float(grade(t,q[nb],L).sum())
            ranked.append((sc,w,ix,b,kind,q))
    ranking=sorted(ranked,key=lambda t:t[0]);zlist=[];seen=set()
    for sc,w,ix,b,kind,q in ranking:
        group=(int(ix[0]),kind)
        if group in seen:continue
        seen.add(group)
        z,E=flow(q,L,ix)
        sig=signatures(p,z)
        if sig['d4']<.07 or (not sig['edge_change'] and not sig['tilt_change']):continue
        peak=viol(z,L)
        score=peak+.15*np.sqrt(E)
        mask=cKDTree(z[ix,:2]).query(z[:,:2])[0]<2.25
        i,j,g=satedges(z);mask[np.r_[i[g<-.0001],j[g<-.0001]]]=True
        rec=dict(n=n,kind=kind,src=int(ix[0]),lam=float(load[ix[0]]),dist=float(np.linalg.norm(b[:2]-p[ix[0],:2])),path=ix.tolist(),target=b.tolist(),pre=viol(q,L),post=peak,ss=E,score=score,L=L,inc=inc,**sig)
        zlist.append((score,z,mask,rec))
        if len(zlist)>=cap:break
    if not zlist:return
    zlist.sort(key=lambda r:r[0])
    fp=HERE/f'chain{n}.npz';tmp=HERE/f'building{n}.npz'
    arr=np.stack([z for _,z,_,_ in zlist]);m=np.stack([v for _,_,v,_ in zlist]).astype('uint8')
    np.savez(tmp,Q=arr,L=np.full(len(arr),L),incumbent=inc,mask=m,masks=m)
    tmp.replace(fp)
    with (HERE/'trials.jsonl').open('a') as f:
        for a,_,_,r in zlist:f.write(json.dumps(r)+'\n')
    print('CHAIN',n,len(arr),zlist[0][-1],flush=True)
def main():
    t=time.monotonic()
    db=np.loadtxt(base,delimiter=',',skiprows=1,usecols=(3,4,5))
    ref=json.loads((Path(ROOT)/'.public-merge-inputs/leader_ref.json').read_text())
    ranking=sorted(((case(db,int(n))[1]-r)/math.sqrt(int(n)),int(n)) for n,r in ref.items() if int(n)>=3)[::-1][:60]
    print(base,ranking[:10],flush=True)
    ks=list(map(int,sys.argv[1:])) if len(sys.argv)>1 else [n for _,n in ranking]
    for n in ks:
        if (HERE/'STOP').exists():break
        go(db,ref[str(n)],n)
    print('DONE',time.monotonic()-t,flush=True)
if __name__=='__main__':main()