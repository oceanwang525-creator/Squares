import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\enum']
import json,math,time, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix, vstack
from scipy.spatial import cKDTree
from enumerate import gauge,relax
from run import best,load_incumbents
from family_bricks import half_extent
d=Path(__file__).parent
warnings.filterwarnings('ignore',message='Unrecognized options.*')
def sat(a,b):
    x=a[...,0]-b[...,0];y=a[...,1]-b[...,1];t=a[...,2];s=b[...,2];f=.5*(1+np.abs(np.sin(t-s))+np.abs(np.cos(t-s)))
    return f-np.maximum.reduce([np.abs(x*np.cos(k)+y*np.sin(k)) for k in (t,s)]+[np.abs(x*np.sin(k)-y*np.cos(k)) for k in (t,s)])
def wrap(x):return ((x+np.pi/4)%(np.pi/2))-np.pi/4
def bridge(q,L,k):
    # Wall and grain-interface anchor nearest both signs; crossing 3 staggered rows.
    tree=cKDTree(q[:,:2]);nb=tree.query(q[:,:2],k=12)[1];az=wrap(q[nb,2])
    stress=1.6*((az.min(1)<-.08)&(az.max(1)>.08))+np.std(az,axis=1)+.8*(np.abs(q[:,2])<.012)
    i=np.argsort(-stress)[min(k*3,len(q)-1)]
    t=[0.,np.pi/2,-np.pi/4,np.pi/4][k%4]
    axis=np.array([math.cos(t),math.sin(t)])
    diff=q[:,:2]-q[i,:2]
    cost=(diff@axis/2.65)**2+(diff@axis[::-1]*0.)**2+(diff@np.array([-axis[1],axis[0]])/1.3)**2
    cut=np.argsort(cost)[:13];R=q[cut];P=np.delete(q,cut,0)
    # Two complementary phases for each side, two rotations of exact slant infills.
    ang=sorted(set([0.,round(np.arctan(.5),6),-round(np.arctan(.5),6),round(np.arctan(1/3),6),-round(np.arctan(1/3),6),np.pi/4]))
    shifts=np.array([[0,0],[.055,0],[-.055,0],[0,.055],[0,-.055],[.125,0],[-.125,0],[0,.125],[0,-.125]])
    blocks=[]
    for a in ang:
        p=np.tile(R,(len(shifts),1));p[:,2]=a;p[:,:2]+=np.repeat(shifts,len(R),axis=0)
        blocks.append(p)
    # Orthogonal wall-referenced phases. Each picks a unique end displacement.
    for u in (.5,L-.5):
        for v in (.5,L-.5):
            r=R.copy();r[:,:2]=np.rint(R[:,:2]-[u,v])+[u,v];r[:,2]=0.;blocks.append(r)
    C=np.unique(np.round(np.concatenate([R]+blocks),10),axis=0)
    h=half_extent(C[:,2])[:,None]
    w=np.maximum(0.,np.max(np.abs(C[:,:2]-.5*L)+h-.5*L,axis=1))
    D=cKDTree(P[:,:2]);indices=D.query(C[:,:2],k=13)[1]
    overlap=np.maximum(0.,sat(C[:,None],P[indices]))
    wall=w*w+(overlap**2).sum(1);valid=(w<.05)&(overlap.max(1)<.055)
    C=C[valid];wall=wall[valid]
    # Cluster by original slot; candidates cannot duplicate same center.
    dst,idx=cKDTree(R[:,:2]).query(C[:,:2]);tilt=(np.abs(wrap(C[:,2]))>.16)
    change=(np.abs(wrap(C[:,2]-R[idx,2]))>.2)&tilt
    if not change.any(): return None
    a,b=cKDTree(C[:,:2]).query_pairs(1.415,output_type='ndarray').T;out=sat(C[a],C[b])
    # Include exact face-edge separation conflicts. Limit soft reserve to 6.2%.
    hard=(out>.062)&(idx[a]!=idx[b])
    u,v=a[hard],b[hard]
    m=len(C);r=len(u)
    A=coo_matrix((np.ones(2*r),(np.repeat(np.arange(r),2),np.c_[u,v].ravel())),shape=(r,m))
    bins=coo_matrix((np.ones(m),(idx,np.arange(m))),shape=(len(R),m))
    moves=change.astype(float)[None,:]
    A=vstack([A,bins,coo_matrix(moves)]).tocsr()
    lb=np.r_[np.full(r,-np.inf),np.ones(len(R)),1]
    ub=np.r_[np.ones(r+len(R)),3]
    obj=wall+0.030*dst**2+(.00010*np.abs(wrap(C[:,2]-R[idx,2])))
    res=milp(obj,integrality=np.ones(m),bounds=Bounds(0,1),constraints=LinearConstraint(A,lb,ub),options={'threads':1,'time_limit':.25,'mip_rel_gap':0.02})
    if res.x is None:return None
    s=res.x>.5
    if s.sum()!=len(R):return None
    q1=np.r_[P,C[s]];mask=D.query(P[:,:2])[0]
    z=relax(q1,L,165);peak,en,mk=gauge(z,L)
    return dict(n=len(q),slot=k,angle=t,placements=m,conflicts=r,infills=int(change[s].sum()),maxPairAmongAllOptions=float(out.max(initial=0)),peak=peak,energy=en,jump=float(np.abs(wrap(z[-len(R):,2]-R[idx[s],2])).max()),initial=float(gauge(q1,L)[0])),z,mk
def run(ns):
    ref,ls,_=load_incumbents(best())
    for n in ns:
        L=ls[n]-.00075;cases=[]
        for kind in ('chain','motif'):
            fn=d.parent/kind/f'{kind}{n}.npz'
            if not fn.exists(): continue
            z=np.load(fn,allow_pickle=False);q=z[next(t for t in ('q','P','Q') if t in z)][0].copy();q[:,:2]+=L*.5
            prior=gauge(relax(q,L,165),L)
            for k in (0,1,3,5,7,9,13):
                ob=bridge(q,L,k)
                if ob is None:continue
                row,a,m=ob;row['source']=kind; row['baseline']=prior[1];row['relative']=row['energy']/prior[1]
                cases.append((row,a,m))
        cases.sort(key=lambda x:(x[0]['jump']<.09,x[0]['energy']))
        if not cases:print(n,'no bridge',flush=True);continue
        print('RES',n,len(cases),json.dumps(cases[0][0]),flush=True)
        with (d/'bridgeB.jsonl').open('a') as f:
            for entry,p,mask in cases:f.write(json.dumps(entry)+'\n')
        sel=cases[:4];Q=np.stack([z[1] for z in sel]);Q[:,:,:2]-=.5*L
        np.savez(d/f'bridgeB{n}.npz',Q=Q,L=np.full(len(sel),L),masks=np.stack([z[2] for z in sel]),tags=np.array([z[0]['source']+str(z[0]['slot']) for z in sel]))
if __name__=='__main__':run(list(map(int,sys.argv[1:])))
