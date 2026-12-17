import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive']
from pathlib import Path
import json, warnings, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.optimize import milp, LinearConstraint, Bounds, linear_sum_assignment, OptimizeWarning
from scipy.sparse import coo_matrix
from catalog import d4,center,signed_sat
from corner_soc import _clearance,_serialize
from score_union import judge
P=Path(ROOT); H=P/'scratch_astra/gen_10/pareto'
source=P/'.public-merge-inputs/experimental-stepping-stones'
meta=json.loads((source/'CURRENT.json').read_bytes())
Y=source/meta['version']
def aligned(x,p):
    variants=[]
    for swap in (False,True):
        for a in (1,-1):
            for b in (1,-1):
                t=x.copy()
                t[:,:2]=t[:,:2][:,::-1 if swap else 1]*[a,b]
                t[:,2]=t[:,2]*a*b*(-1 if swap else 1)
                delta=cKDTree(p[:,:2]).query(t[:,:2])[0]
                variants.append((float(np.dot(delta,delta)),t))
    t=min(variants,key=lambda z:z[0])[1]
    _,j=linear_sum_assignment(cdist(p[:,:2],t[:,:2],'sqeuclidean'))
    return t[j]
def peak_energy(q):
    p=np.maximum(0.,signed_sat(q)[2])
    return float(p.max(initial=0)),float(np.dot(p,p))
def hybrid(q,p,L):
    n=len(q); dx=np.max(abs(q[:,:2]-p[:,:2]),axis=1)
    da=abs((q[:,2]-p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    struct=np.flatnonzero((dx>.013)|(da>.024)); diff=np.flatnonzero((dx>1e-9)|(da>1e-9))
    if len(struct)<8:return None
    layout=np.stack((q,p)).copy()
    for a in range(2):
        x,s=center(layout[a]);x[:,:2]*=(1-max(s-L,0)/s);layout[a]=x
    layout[1,np.setdiff1d(np.arange(n),diff)]=layout[0,np.setdiff1d(np.arange(n),diff)]
    flat=layout.reshape(-1,3); cen=flat[:,:2]
    pairs=cKDTree(cen).query_pairs(np.sqrt(2.)+1e-8,output_type='ndarray')
    i,k=pairs.T; valid=(i%n!=k%n);i,k=i[valid],k[valid]
    ix=np.full(n,-1,dtype=int);ix[diff]=np.arange(len(diff))
    valid=((ix[i%n]>=0)|(i<n))&((ix[k%n]>=0)|(k<n))
    i,k=i[valid],k[valid]
    di=cen[k]-cen[i];t=np.cos(flat[:,2]);s=np.sin(flat[:,2]);u=np.c_[t,s];v=np.c_[-s,t]
    axes=np.stack([u[i],v[i],u[k],v[k]],axis=1)
    d=np.einsum('mbi,mi->mb',axes,di)
    support=.5*(abs(np.einsum('mbi,mi->mb',axes,u[i]))+abs(np.einsum('mbi,mi->mb',axes,v[i]))+abs(np.einsum('mbi,mi->mb',axes,u[k]))+abs(np.einsum('mbi,mi->mb',axes,v[k])))
    overlap=(support-abs(d)).min(axis=1)
    row=[];col=[];val=[];rhs=[];cost=[0.]*len(diff)
    for a,b,o in zip(i,k,overlap):
        if o<=6e-7:continue
        cs=[(int(ix[h%n]),1 if h>=n else -1) for h in (a,b) if ix[h%n]>=0]
        if len(cs)==0:continue
        vcol=len(cost);cost.append((o*1.e4)**2)
        for c,value in cs:row.append(len(rhs));col.append(c);val.append(value)
        row.append(len(rhs));col.append(vcol);val.append(-1)
        rhs.append(1-sum(value<0 for _,value in cs))
    c=len(cost);lo=np.full(len(rhs)+1,-np.inf);lo[-1]=max(3,int(len(struct)*.20))
    for j in ix[struct]:row.append(len(rhs));col.append(j);val.append(1)
    rhs.append(min(len(struct)-3,int(len(struct)*.80)))
    A=coo_matrix((val,(row,col)),shape=(len(rhs),c)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected:.*')
        res=milp(np.asarray(cost),integrality=np.r_[np.ones(len(diff)),np.zeros(c-len(diff))],bounds=Bounds(np.zeros(c),np.ones(c)),constraints=LinearConstraint(A,lo,rhs),options={'time_limit':1.2,'threads':1})
    if res.x is None:return None
    use=diff[res.x[:len(diff)]>.5]
    out=layout[0].copy();out[use]=layout[1,use]
    return out,layout[0],layout[1],int(np.isin(use,struct).sum()),int(len(struct)),int(res.status)
if __name__=='__main__':
    start=time.monotonic();rows=[]
    for n in (401,636,758,804,989):
        with np.load(Y/f'pool{n}.npz',allow_pickle=False) as z:
            Q=z['Q'];L=z['L'];tags=z['tags'];inc=float(L[0]-z['deficit'][0]);target=inc-.00060
        results=[]
        for j,k in [(0,1),(0,2),(0,3),(1,2)]:
            if k>=len(Q):continue
            p=Q[j];p2=aligned(Q[k],p)
            h=hybrid(p,p2,target)
            if h is None:continue
            v,a,b,count,options,status=h
            pv,ev=peak_energy(v);pa,ea=peak_energy(a);pb,eb=peak_energy(b)
            dv=tuple(d4(v,r)[0] for r in (p,p2))
            try:clean,s=_clearance(v)
            except ValueError:clean=v;s=float('inf')
            raw=judge((n,_serialize(clean)))[1] if float(s)-inc<.0006 else None
            row=dict(n=n,parents=[str(tags[j]),str(tags[k])],donors=count,domain=options,status=status,overlap=[pv,pa,pb],energy=[ev,ea,eb],d4_to_parents=dv,target=target,raw=raw,restored_deficit=float(s)-inc if np.isfinite(s) else None,beats_both_energy=ev<min(ea,eb),beats_both_peak=pv<min(pa,pb))
            rows.append(row);results.append((row,v,clean));print(json.dumps(row),flush=True)
        if results:
            row,q,clean=min(results,key=lambda r:(r[0]['raw'] is None,min(r[0]['d4_to_parents'])<=.04,not r[0]['beats_both_energy'],r[0]['energy'][0]))
            np.savez(H/f'cross{n}.npz',Q=q[None],q=q[None],restored=clean,deficit=[row['restored_deficit']],source=[f"verified-archive-binary-mix-{n}"])
    (H/'report.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    print('FINISHED',len(rows),round(time.monotonic()-start,2),flush=True)



