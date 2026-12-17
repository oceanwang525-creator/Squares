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
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.optimize import milp,LinearConstraint,Bounds
import warnings,json,time
H=D/'frontier_dp'
def solve(a,L,center,r,rad,mode):
    p=a.copy()
    d=np.abs(p[:,:2]-center)
    # Non-rectangular frontier formed by +/- one stair step per column.
    seam=np.floor(d[:,0]+.07)+np.floor(d[:,1]+.07)<=r
    if mode==1:p[seam & (abs(p[:,2])<.03),2]=0.
    elif mode==2:p[seam & (abs(p[:,2])<.08),2]=0.
    elif mode==3:p[seam & (abs(p[:,2])>.1),2]=0.
    elif mode>=4:
        tail=np.flatnonzero(seam & (abs(p[:,2])>.4))
        if not len(tail):return
        j=tail[np.argmin(d[tail].sum(1))]
        p[j,2]=[0.,-.463647609,.261799388,math.pi/4][mode-4]
    ix=np.flatnonzero(seam)
    shift=np.zeros(len(p));shift[ix]=np.where(abs(p[ix,2])>.1,rad*.50,rad)
    h=half_extent(p[:,2])[:,None];lo=np.maximum(-shift[:,None],h-p[:,:2]);hi=np.minimum(shift[:,None],L-h-p[:,:2])
    lo[np.abs(lo)<1e-10]=0.;hi[np.abs(hi)<1e-10]=0.
    if np.any(hi<lo):return
    upper=list(hi[ix].ravel())+[.26];lower=list(lo[ix].ravel())+[0.]
    oi=np.full(len(p),-2,dtype=int);oi[ix]=2*np.arange(len(ix));z=2*len(ix)
    rows=[];cols=[];vals=[];rhs=[]
    def add(dic,b):
        cols.extend(dic.keys());vals.extend(dic.values());rows.extend([len(rhs)]*len(dic));rhs.append(b)
    pairs=cKDTree(p[:,:2]).query_pairs(1.415+2*1.415*rad,output_type='ndarray')
    pairs=pairs[seam[pairs].any(1)]
    for i,j in pairs:
        u,v=p[i,2],p[j,2];delta=p[i,:2]-p[j,:2]
        sep=(1+abs(math.cos(u-v))+abs(math.sin(u-v)))*.5
        if np.linalg.norm(delta)>1.415+1.415*(shift[i]+shift[j]):continue
        ax=np.array([[np.cos(t),np.sin(t)] for t in (u,v,u+math.pi/2,v+math.pi/2)])
        ax=ax[np.unique(ax.round(10),axis=0,return_index=True)[1]]
        ax=np.r_[ax,-ax];delta0=ax@delta-sep
        pmax=delta0+np.maximum(ax*(hi[i]-lo[j]),ax*(lo[i]-hi[j])).sum(1)
        pmin=delta0+np.minimum(ax*(hi[i]-lo[j]),ax*(lo[i]-hi[j])).sum(1)
        if max(pmin)>-1e-10:continue
        avail=np.flatnonzero(pmax>=-.26)
        if not len(avail):return
        alt={}
        for k in avail:
            dd={z:1.}
            for pos,sign in [(i,1.),(j,-1.)]:
                if oi[pos]>=0:
                    dd[oi[pos]]=sign*ax[k,0];dd[oi[pos]+1]=sign*ax[k,1]
            b=-delta0[k]
            if len(avail)>1:
                m=-pmin[k]+.00000001
                kk=len(upper);dd[kk]=-m;alt[kk]=1.;upper.append(1.);lower.append(0.);b-=m
            add(dd,b)
        if alt:add(alt,1.)
    A=coo_matrix((vals,(rows,cols)),shape=(len(rhs),len(lower))).tocsr()
    obj=np.zeros(len(lower));obj[z]=1.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res=milp(obj,integrality=np.arange(len(lower))>z,bounds=Bounds(lower,upper),constraints=LinearConstraint(A,rhs,np.inf),options={'time_limit':.65,'threads':1,'mip_rel_gap':.005,'mip_feasibility_tolerance':1e-8})
    if res.x is None:return
    q=p.copy();q[ix,:2]+=res.x[:z].reshape(-1,2)
    return q,res,ix
def main(tag):
    f=np.load(D.parent/'gen_7/anchor'/(tag+'.npz'));s=np.load(D/'rect'/('step_'+tag+'.npz'))
    L=float(s['L'][0]);p=f['P'][1].copy()
    p[:,:2]+=np.round((f['P'][2,:,:2]-f['P'][1,:,:2])/(f['L'][2]-f['L'][1]))*(L-f['L'][1])
    n=len(p);i,j=np.unravel_index(np.triu(ovpairs(p,p),1).argmax(),(n,n));center=(p[i,:2]+p[j,:2])*.5
    rows=[];ranked=[]
    for r,w,mode in [(2,.10,1),(3,.12,1),(4,.16,1),(3,.28,4),(2,.28,5),(4,.21,0),(3,.35,1),(2,.61,1),(3,.47,3),(3,.45,4),(3,.53,6),(3,.55,7),(3,.72,0),(4,.7,1),(2,.87,1),(3,.89,3),(4,.93,4),(5,.49,3)]:
        ret=solve(p,L,center,r,w,mode)
        if ret is None:continue
        q,res,ix=ret;peak=float(sat_max_overlap(q));rel=relax(q,L,180);post=float(sat_max_overlap(rel));pen=float(sat_total_penalty(rel))
        center_dist=cKDTree(p[:,:2]).query(rel[:,:2])[0]
        row=dict(n=n,r=r,w=w,mode=mode,K=len(ix),bits=len(res.x)-2*len(ix)-1,L=L,objective=res.fun,solved=bool(res.success),init=peak,peak=post,pen=pen,novel=int((center_dist>.09).sum()),phase=int((np.abs(rel[:,2]-p[:,2])>.09).sum()),baseline=float(min(sat_max_overlap(b) for b in s['P'])))
        print(json.dumps(row),flush=True);rows.append(row)
        with (H/'frontier.jsonl').open('a') as fh:fh.write(json.dumps(row)+'\n')
        mask=np.linalg.norm(rel[:,:2]-center,axis=1)<5.2
        ranked.append((post+pen,rel,mask,row))
        ordered=sorted(ranked,key=lambda t:t[0])[:6]
        np.savez(H/f'frontier{n}.npz',P=np.stack([v[1] for v in ordered]),masks=np.stack([v[2] for v in ordered]),L=np.full(len(ordered),L))
if __name__=='__main__':
    for tag in sys.argv[1:]:main(tag)
