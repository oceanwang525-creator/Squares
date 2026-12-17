import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_7\anchor']
from anchored import *
from scipy.optimize import minimize
from long_ipm import _joint_obj_grad
def pair_violation(q):
    i,j=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
    c,s=np.cos(q[:,2]),np.sin(q[:,2]); dx,dy=(q[i,:2]-q[j,:2]).T
    rad=.5*(1+abs(c[i]*c[j]+s[i]*s[j])+abs(c[i]*s[j]-s[i]*c[j]))
    ov=np.maximum(0,rad-np.maximum.reduce([abs(dx*c[k]+dy*s[k]) for k in (i,j)]+[abs(dy*c[k]-dx*s[k]) for k in (i,j)]))
    return np.bincount(np.r_[i,j],np.tile(ov*ov,2),minlength=len(q))
def put_one(q,L,id):
    old=q[id]; near=np.linalg.norm(q[:,:2]-old[:2],axis=1)<3.9;near[id]=False
    p=q[near]
    c=(p[:,None,:2]+geometry(p)[1])[:,[0,1,3,2]]
    ys=np.round(np.unique(np.r_[c[:,:,1].ravel()+.5,c[:,:,1].ravel()-.5,old[1],np.arange(old[1]-1.45,old[1]+1.45,.075)]),5)
    ys=np.unique(ys[(abs(ys-old[1])<=1.45)&(ys>=.5)&(ys<=L-.5)])
    pts=[]
    for y in ys:
        iv=forbidden(c,y,box=False)
        iv=iv[(iv[:,0]<old[0]+1.5)&(iv[:,1]>old[0]-1.5)]
        xs=np.r_[iv.ravel(),old[0],.5,L-.5]
        xs=xs[(abs(xs-old[0])<=1.45)&(xs>=.5)&(xs<=L-.5)]
        z=np.sort(xs);xs=np.r_[z,.5*(z[1:]+z[:-1])]
        if len(xs):pts.append(np.stack([xs,np.full(len(xs),y)],1))
    if not pts:return 0
    pts=np.concatenate(pts)
    dx,dy=(pts[:,None]-p[None,:,:2]).transpose(2,0,1);co,si=np.cos(p[:,2]),np.sin(p[:,2])
    pen=np.maximum(0.,.5*(1+abs(co)+abs(si))-np.maximum.reduce([abs(dx),abs(dy),abs(dx*co+dy*si),abs(dy*co-dx*si)]))
    cost=(pen**2).sum(1);k=np.argmin(cost)
    if cost[k]<pair_violation(q)[id]-1e-6:
        q[id]=[*pts[k],0.]
        return 1
    return 0
def saw(p,L):
    q=p.copy(); n=0
    for rd in range(3):
        pv=pair_violation(q)
        nj=n
        for j in np.argsort(-pv)[:5]:
            if pv[j]<.002:break
            n+=put_one(q,L,j)
        if nj==n:break
    return q,n
def relax(p,L,it=150):
    q=p.copy();q[:,:2]-=.5*L
    def fg(x):
        f,g=_joint_obj_grad(np.r_[x,L],1000.)
        return f-L,g[:-1]
    r=minimize(fg,q.ravel(),method='L-BFGS-B',jac=True,options=dict(maxiter=it,ftol=1e-14,gtol=1e-9,maxls=25))
    q=r.x.reshape(-1,3);h=half_extent(q[:,2])[:,None]
    q[:,:2]=np.clip(q[:,:2],h-.5*L,.5*L-h)+.5*L
    return q
for name in ('seed804','seed499','DK303','LBND499','DK341','DK602'):
    path=H/(name+'.npz')
    if not path.exists():continue
    f=np.load(path);q0,q=f['P'][:2];L=f['L'][1];m=f['masks'][1]
    r,swaps=saw(q,L)
    B=[(q0,L,m,'old'),(q,L,m,'anchor'),(r,L,m,'saw')]
    for p,l,mk,t in B.copy():
        B.append((relax(p,L,240),L,mk,'fixed_'+t))
    save(dict(n=len(q),swaps=swaps),B,'saw'+name)

