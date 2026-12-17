import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
import numpy as np
from pathlib import Path
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from score_union import split,judge,transport,header
from decimal import Decimal as D
from io import StringIO
from long_ipm import _alm_prepolish
import soc
import time,math,json
from sqp_ipm_polish import ipm_exact_hessian_polish

SRC=Path(ROOT)/'optimized-22.065078151074303.csv'
OUT=Path(ROOT)/'scratch_astra/gen_6/seam'

def wrapped(a):return (a+np.pi/4)%(np.pi/2)-np.pi/4
def angleclass(a):return np.where(a>.15,1,np.where(a<-.15,-1,0))
def contacts(p,L):
    z,cs,g,J,H,lam,*_=soc.dual(p,L,2e-4)
    loads=np.bincount(np.r_[cs[0],cs[1]],weights=np.tile(np.maximum(lam[:len(cs[0])],0),2),minlength=len(p))
    c=angleclass(p[:,2]); tree=cKDTree(p[:,:2]); dd={i:(cKDTree(p[c==i,:2]).query(p[:,:2])[0] if np.any(c==i) else np.full(len(p),9.)) for i in (-1,0,1)}
    tol=2.7
    v=np.maximum(dd[-1],dd[1])
    ranks={}
    for i in range(len(p)):
        zone=v[i]
        if zone>tol or dd[0][i]>1.6:continue
        rank=np.log(max(1e-4,loads[i])+.02)-.6*zone+.25*(c[i]==0)
        ranks[i]=rank
    if not ranks:
        # One-domain seam only (n853); no opposing tilts are implied.
        for i in range(len(p)):
            if dd[0][i]>1.6 or min(dd[-1][i],dd[1][i])>1.7:continue
            ranks[i]=np.log(max(1e-4,loads[i])+.02)-.5*(dd[0][i]+min(dd[-1][i],dd[1][i]))
    ids=sorted(ranks,key=lambda i:-ranks[i])
    ang={i:float(np.median(p[c==i,2])) for i in (-1,1) if np.any(c==i)}
    return c,tree,loads,ids,ang

def overlap(A,B):
    # broadcast A (...,1,3), B (...,k,3)
    d=A[...,:2]-B[...,:2]
    u,v=A[...,2],B[...,2]
    C,S=np.cos(u),np.sin(u); c,s=np.cos(v),np.sin(v)
    r=(1+abs(np.cos(u-v))+abs(np.sin(u-v)))*.5
    sep=np.maximum.reduce(np.broadcast_arrays(abs(d[...,0]*C+d[...,1]*S),abs(d[...,1]*C-d[...,0]*S),abs(d[...,0]*c+d[...,1]*s),abs(d[...,1]*c-d[...,0]*s)))
    return np.maximum(0.,r-sep)

def objective(A,B,L,Q):
    x=A[...,:2];a=A[...,2]
    r=.5*(abs(np.cos(a))+abs(np.sin(a)))
    wall=np.maximum(0., np.maximum(r[...,None]-x,x+r[...,None]-L))
    xy=x-Q[:2]
    rs=overlap(A[...,None,:],B)
    result=(rs**2).sum(axis=-1)+(wall**2).sum(axis=-1)+.008*(xy**2).sum(axis=-1)
    return result

def best_insert(p,L,tree,idx,removed,a,levels=4):
    A=p[idx]; ids=[i for i in tree.query_ball_point(A[:2],2.3) if i not in removed]; B=p[ids]
    off=np.arange(-.30,.301,.035)
    X,Y=np.meshgrid(off,off)
    pts=np.column_stack((A[0]+X.ravel(),A[1]+Y.ravel(),np.full(X.size,a)))
    E=objective(pts,B,L,A)
    out=[]
    def obj(x):
        return float(objective(np.r_[x,a],B,L,A))
    for j in np.argsort(E)[:38]:
        if out and any(np.linalg.norm(pts[j,:2]-q[:2])<.052 for e,q in out):continue
        opt=minimize(obj,pts[j,:2],method='Powell',bounds=[(A[i]-.34,A[i]+.34) for i in range(2)],options={'maxiter':16,'xtol':2e-6,'ftol':1e-6})
        sol=np.r_[opt.x,a]
        if out and any(np.linalg.norm(sol[:2]-q[:2])<.026 for e,q in out):continue
        out.append((opt.fun,sol))
        if len(out)>=levels:break
    out.append((float(objective(np.r_[A[:2],a],B,L,A)),np.r_[A[:2],a]))
    return sorted(out,key=lambda l:l[0])

def seeds(p,L,n,limit):
    c,tree,loads,ids,ang=contacts(p,L)
    if not ids:return [],[],0
    pos=p[:,:2]
    motifs=[]
    # choose distinct AA and tilted contacts, near each other across the interface
    for i in ids[:18]:
        if not c[i]:
            cand=[j for j in tree.query_ball_point(pos[i],2.) if c[j] and j in ids]
            cand.sort(key=lambda j: (-loads[j],j))
            motifs.append(((i,), (ang[c[cand[0]]] if cand else min(ang.values(),key=lambda a:abs(a),default=.45),)))
            if cand:
                j=cand[0];motifs.append(((i,j),(ang[c[j]],0.)))
        else:
            motifs.append(((i,),(0.,)))
        if len(motifs)>=16:break
    B=[]; direct=[]
    for ii,aa in motifs:
        if time.process_time()>limit:break
        combos=[best_insert(p,L,tree,i,set(ii),a) for i,a in zip(ii,aa)]
        if len(combos)==1:C=[(e,[u]) for e,u in combos[0]]
        else:C=[(e+f+float(overlap(u,v)**2),[u,v]) for e,u in combos[0] for f,v in combos[1]]
        for err,moves in sorted(C,key=lambda a:a[0])[:2]:
            Q=p.copy(); Q[np.array(ii)]=np.stack(moves)
            v=max(0.,soc.sat_max_overlap(Q));B.append((v,err,Q,ii,aa,moves))
        Q=p.copy();Q[np.array(ii),2]=aa
        direct.append((max(0.,soc.sat_max_overlap(Q)),0.,Q,ii,aa,Q[np.array(ii)].copy()))
    return B,direct,len(motifs)

def verify(n,p,b0,b1,tag):
    p,L=soc.check(p)
    s=header+''.join('%d,%d,%d,%s,%s,%s\n'%(n*(n-1)//2+i,n,i,*(repr(float(z)) for z in q)) for i,q in enumerate(p))
    vals=[judge((n,x))[1] for x in (s,transport(s))]
    adv=min(a-D(b) for a,b in zip((b0,b1),vals)) if all(vals) else -D(100)
    fn=None
    if adv>D('1e-9'):
        fn=OUT/f'trial_{n}_{tag}.csv';fn.write_bytes(s.encode('utf8'))
    return adv,vals,fn.name if fn else None

def compute(n,raw,limit):
    block=split(raw)[n-1]; b0,b1=[D(judge((n,b))[1]) for b in (block,transport(block))]
    p=pd.read_csv(StringIO(block))[['x','y','angle']].to_numpy(copy=True)
    p,L=soc.norm(p);oldp=p.copy()
    t0=time.process_time(); limit=min(limit,t0+(18 if n!=853 else 8))
    B,C,count=seeds(p,L,n,min(t0+3.,limit))
    records=[]
    # Match the same motif for direct threshold ablation and alternate insertion order.
    tried=set(); tries=[]
    for item in sorted(B,key=lambda x:(x[0],x[1])):
        if item[3] in tried:continue
        tried.add(item[3]); matched=next(e for e in C if e[3]==item[3] and e[4]==item[4])
        tries.append((item,matched))
        if sum(len(i[0][3])==len(item[3]) for i in tries)>2:tries.pop()
        if len(tries)>=4:break
    print('START',n,'L',L,'motifs',count,'seeds',len(B),'best replacement',[(x[0][3],x[0][0],x[1][0]) for x in tries],flush=True)
    cand=[]
    for yi,(insert,direct) in enumerate(tries):
        if time.process_time()>limit:break
        for arm,item in zip(('reinsert','fixed_center'),(insert,direct)):
            if time.process_time()>limit:break
            v,err,q,ii,aa,move=item
            # Reinsertion serialization changes physical insertion and index pivot ordering; controls get same row order.
            ids=list(ii[::(-1 if yi%2 else 1)]); perm=np.array([i for i in range(n) if i not in ids]+ids)
            qp=q[perm]
            staged=[]
            try:
                p1=_alm_prepolish(qp,L,outer_iters=6,inner_iters=70)
                if p1 is None:raise RuntimeError('ALM failed')
                p1,l1=soc.norm(p1); staged.append(('ALM',l1,float(soc.sat_max_overlap(p1)),p1.copy()))
                if time.process_time()<limit and l1<L+.020 and (arm=='reinsert' or l1<L+.006):
                    b,p2=ipm_exact_hessian_polish(p1,max_iters=22,do_buckling=False)
                    p2,l2=soc.norm(p2); staged.append(('IPM',l2,float(soc.sat_max_overlap(p2)),p2.copy()))
                    while l2<L+1e-3 and time.process_time()<limit-1. and len(staged)<5:
                        p2,l2,trace=soc.soc_step(p2,l2,.003 if len(staged)==2 else .005)
                        if not trace.get('accepted'):break
                        staged.append(('SOC',l2,float(soc.sat_max_overlap(p2)),p2.copy()))
            except (RuntimeError,ValueError) as e:
                print('arm warning',n,arm,str(e)[:100],flush=True)
            inv=np.argsort(perm)
            if not staged:continue
            stage,ls,ov,p2=min(staged,key=lambda x:x[1]);p2=p2[inv]
            tiltchange=np.abs(wrapped(p2[np.array(ii),2]-p[np.array(ii),2]))
            rec=dict(n=n,motif=list(ii),angles=list(aa),nonzero_seed_displacement=float(np.max(abs(np.asarray(move)[:,:2]-p[np.array(ii),:2]))),arm=arm,seed_overlap=v,side=ls,side_gain=L-ls,retained_rotation=tiltchange.tolist(),stages=[list(a[:3]) for a in staged],permutation_tail=ids)
            records.append(rec)
            if ls<L-1e-9:
                gain,scores,path=verify(n,p2,b0,b1,f'{arm}_{yi}_{stage}')
                rec.update(validated_gain=str(gain),dual=scores,artifact=path)
                if path:cand.append((str(gain),path))
            print('RUN',n,arm,ii,'inv',v,'gain',L-ls,'ang',rec['retained_rotation'],'candidate',rec.get('artifact'),flush=True)
    summary=dict(source=SRC.name,incumbent=[str(b0),str(b1)],n=n,arm_records=records,elapsed=time.process_time()-t0,candidates=cand)
    (OUT/f'{n}.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    raw=SRC.read_text(encoding='utf8')
    tend=time.process_time()+47
    for n in [449,602,853]:
        if time.process_time()>=tend-1.:break
        compute(n,raw,tend)

