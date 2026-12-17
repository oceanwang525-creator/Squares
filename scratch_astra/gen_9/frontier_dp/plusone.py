import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
D=Path(ROOT)/'scratch_astra/gen_9'
sys.path.append(str(D/'rect'))
from step import ovpairs,relax
from family_bricks import sat_max_overlap,sat_total_penalty,half_extent
import math,numpy as np

import json
H=D/'frontier_dp'
def profile(g,c,r,L):
    x,y,a=g.T;co=np.cos(a);si=np.sin(a);m=(1+abs(co)+abs(si))/2
    xl=max(.5,c[0]-r-1.3);xh=min(L-.5,c[0]+r+1.3)
    yl=max(.5,c[1]-r-1.3);yh=min(L-.5,c[1]+r+1.3)
    yy=np.r_[y+m,y-m,.5,L-.5,c[1]]
    ys=np.unique(np.round(np.r_[(yy[:,None]%1+np.arange(int(yl),int(yh)+1)).ravel(),np.arange(yl,yh,.025)],12))
    ys=ys[(ys>=yl-1e-12)&(ys<=yh+1e-12)]
    rows=[];dp=np.zeros(len(ys)+1,int);jump=np.searchsorted(ys,ys-1+3e-12,'right')
    for k,h in enumerate(ys):
        b=abs(h-y)<m-3e-12;dy=h-y[b];u=co[b];v=si[b];w=m[b]
        low=-w;high=w
        for aa,bb in ((u,v),(-v,u)):
            t=abs(aa)>1e-12
            mid=-dy[t]*bb[t]/aa[t];rad=w[t]/abs(aa[t])
            low[t]=np.maximum(low[t],mid-rad);high[t]=np.minimum(high[t],mid+rad)
        sites=[];z=xl
        for l,j in sorted(zip(low+x[b],high+x[b])):
            if j<=z+3e-12 or l>=j-3e-12:continue
            while z<=min(l,xh)+3e-12:sites.append([z,h,0]);z+=1
            z=max(z,j)
            if z>xh+3e-12:break
        while z<=xh+3e-12:sites.append([z,h,0]);z+=1
        rows.append(sites);dp[k+1]=max(dp[k],dp[jump[k]]+len(sites))
    q=[];k=len(ys)
    while k>0:
        if dp[k]>dp[k-1]:q.extend(rows[k-1]);k=jump[k-1]
        else:k-=1
    return np.array(q).reshape(-1,3),len(ys)
for tag in ['DK641','seed804']:
    f=np.load(D.parent/'gen_7/anchor'/(tag+'.npz'));s=np.load(D/'rect'/('step_'+tag+'.npz'))
    L=float(s['L'][0]);p=f['P'][1].copy()
    p[:,:2]+=np.round((f['P'][2,:,:2]-f['P'][1,:,:2])/(f['L'][2]-f['L'][1]))*(L-f['L'][1])
    n=len(p);i,j=np.unravel_index(np.triu(ovpairs(p,p),1).argmax(),(n,n));center=(p[i,:2]+p[j,:2])*.5
    for flip in [0,1]:
        q=p.copy();c=center.copy()
        if flip:q[:,:2]=q[:,1::-1];q[:,2]*=-1;c=c[::-1]
        d=abs(q[:,:2]-c)
        for r in [1,2,3,4]:
            drop=(np.floor(d[:,0]+.07)+np.floor(d[:,1]+.07)<=r)&(abs(q[:,2])<.04)
            guard=q[(~drop)&(d<r+3.1).all(1)]
            new,ny=profile(guard,c,r,L);res=np.vstack((q[~drop],new))
            if flip:res[:,:2]=res[:,1::-1];res[:,2]*=-1
            row=dict(n=n,L=L,flip=flip,r=r,removed=int(drop.sum()),added=len(new),deficit=n-len(res),y=ny,peak=float(sat_max_overlap(res)))
            print(row)
            with (H/'plusone.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
            if len(res)>=n:np.savez(H/f'plus{n}_{flip}_{r}.npz',P=res[None,:n],L=[L])
