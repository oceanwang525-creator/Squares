import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
R=Path(ROOT)
H=R/'scratch_astra/gen_9/rect'
sys.path.append(str(H))
import json,math,numpy as np
from family_bricks import rect_bbox,half_extent,sat_max_overlap,sat_total_penalty
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from long_ipm import _joint_obj_grad
from scipy.optimize import LinearConstraint,Bounds,milp
from scipy.sparse import coo_matrix
from run import best,load_incumbents
from fixed_project import fixed_project
from itertools import product
import warnings
def ovpairs(a,b):
    # full SAT for local candidates
    dx,dy=(a[:,None,:2]-b[None,:,:2]).transpose(2,0,1)
    u=a[:,None,2];v=b[None,:,2]
    sep=(1+abs(np.cos(u-v))+abs(np.sin(u-v)))/2
    dist=np.maximum.reduce([abs(dx*np.cos(t)+dy*np.sin(t)) for t in (u,v)]+[abs(dy*np.cos(t)-dx*np.sin(t)) for t in (u,v)])
    return sep-dist
def local_patch(q,L,r):
    i,j=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
    t=q[i,2];v=q[j,2]
    dx,dy=(q[i,:2]-q[j,:2]).T
    ov=(1+abs(np.cos(t-v))+abs(np.sin(t-v)))/2-np.maximum.reduce([abs(dx*np.cos(a)+dy*np.sin(a)) for a in (t,v)]+[abs(dy*np.cos(a)-dx*np.sin(a)) for a in (t,v)])
    if max(ov)<1e-5:return
    cy=(q[i[ov>=.01],:2].mean(0)+q[j[ov>=.01],:2].mean(0))*.5
    if not np.isfinite(cy).all():return
    # 1/2/3-step cut profile about central kiss, incl defects even if out-of-band
    delta=abs(q[:,:2]-cy)
    drop=np.floor(delta[:,0]+.12)+np.floor(delta[:,1]+.12)<=r
    drop[i[ov>.04]]=True;drop[j[ov>.04]]=True
    local=q[drop];rem=q[~drop]
    guard=rem[(abs(rem[:,:2]-cy)<r+3.8).all(1)]
    need=len(local)
    if len(guard)==0 or len(local)>40:return
    # AA tooth slots from stepped profile shoulders or interpolation; retain tilted donors as alternatives
    xs=np.arange(-r-1,r+1.001,.125)+cy[0];ys=np.arange(-r-1,r+1.001,.125)+cy[1]
    x,y=np.meshgrid(xs,ys)
    grid=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    valid=(np.floor(abs(grid[:,0]-cy[0])+.125)+np.floor(abs(grid[:,1]-cy[1])+.125)<=r)
    valid&=np.min(np.c_[grid[:,:2]-.5,L-grid[:,:2]-.5],1)>=0
    pick=grid[valid]
    risk=ovpairs(pick,guard).max(1)
    pick=pick[risk<.14]
    # Keep best in spatial bins but allow full alternating seam
    if len(pick)>200:
        ids=np.argsort(risk[risk<.14]);pick=pick[ids[:200]]
    tilt=local[abs(local[:,2])>.15]
    alt=np.concatenate([local,pick,tilt])
    if len(tilt):alt[-len(tilt):,2]=-tilt[:,2]
    risk=ovpairs(alt,guard).max(1).clip(min=0)
    M=ovpairs(alt,alt); old0=sat_total_penalty(q)
    out=[]
    for tol in (.000001,.045,.092,.145,.20):
        ii,jj=np.nonzero(np.triu(M>tol,1));m=len(ii)
        i0=np.arange(len(alt))
        mat=coo_matrix((np.ones(2*m+len(alt)),(np.r_[np.arange(m),np.arange(m),np.full(len(alt),m)],np.r_[ii,jj,i0])),shape=(m+1,len(alt)))
        # fixed cardinality and maximal simultaneous replacement
        cost=np.where(i0<need,.001,0.)+risk**2
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');res=milp(cost,integrality=1,bounds=Bounds(np.zeros(len(alt)),(risk<=tol).astype(float)),constraints=LinearConstraint(mat,np.r_[np.zeros(m),need],np.r_[np.ones(m),need]),options={'threads':1,'time_limit':.065})
        if res.x is None:continue
        chosen=np.where(res.x>.5)[0]
        if len(chosen)!=need or max(chosen)<need:continue
        qq=np.r_[rem,alt[chosen]]
        out.append((sat_total_penalty(qq),qq,tol,(chosen>=need).sum()))
        if len(out)>=2:break
    if out:return min(out,key=lambda r:r[0])
def relax(p,L,it=120):
    p=p.copy();p[:,:2]-=L*.5
    def fg(x):
        f,g=_joint_obj_grad(np.r_[x,L],1200.)
        return f-L,g[:-1]
    result=minimize(fg,p.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':it,'ftol':1e-14,'gtol':1e-9})
    q=result.x.reshape(-1,3);h=half_extent(q[:,2])[:,None]
    q[:,:2]=np.clip(q[:,:2]+L*.5,h,L-h)
    return q
if __name__=='__main__':
    source=best();_,Ls,_=load_incumbents(source)
    anch=R/'scratch_astra/gen_7/anchor'
    with (H/'step.jsonl').open('w') as f:
        for name in ['seed804','seed499','DK303','DK341','DK602','DK853','DK636','DK641','LBND303','LBND499','LBND341','LBND602','LBND853']:
            path=anch/(name+'.npz')
            if not path.exists():continue
            d=np.load(path);p=d['P'][1].copy();L=Ls[len(p)]-.0006
            p[:,:2]*=L/d['L'][1]
            picks=[]
            for r in (1,2,3):
                result=local_patch(p,L,r)
                if result is None:continue
                s,q,t,nsel=result
                x=relax(q,L)
                score=sat_total_penalty(x)
                item=dict(name=name,n=len(q),L=L,r=r,replaced=int(nsel),original=sat_total_penalty(p),after=s,after_fixed=score,peak=sat_max_overlap(x),tol=t)
                picks.append(x)
                print(item,flush=True);print(json.dumps(item),file=f,flush=True)
            if picks:
                mask=[]
                for q in picks:
                    xy=q[:,:2]
                    i,j=cKDTree(xy).query_pairs(1.4,output_type='ndarray').T
                    co=q[i,2];si=q[j,2];dx,dy=(xy[i]-xy[j]).T
                    ov=(1+abs(np.cos(co-si))+abs(np.sin(co-si)))/2-np.maximum.reduce([abs(dx*np.cos(a)+dy*np.sin(a)) for a in (co,si)]+[abs(dy*np.cos(a)-dx*np.sin(a)) for a in (co,si)])
                    points=xy[np.r_[i[ov>.001],j[ov>.001]]]
                    if len(points)==0:points=xy[[i[np.argmax(ov)]]]
                    mask.append(cKDTree(points).query(xy)[0]<2.2)
                np.savez(H/('step_'+name+'.npz'),P=np.stack(picks),L=np.full(len(picks),L),masks=np.stack(mask).astype(np.uint8))
