import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.optimize import linprog
import math,time,json
import soc
from score_union import split,judge,transport,header
from decimal import Decimal as D
from io import StringIO
SRC=Path(ROOT)/'optimized-22.065089639636991.csv'
DIR=Path(ROOT)/'scratch_astra/gen_4/axes'
select0=soc.select
EPS=2e-13

def all_gaps(q):
    pairs=cKDTree(q[:,:2]).query_pairs(1.56,output_type='ndarray')
    i,j=pairs.T
    c,s=np.cos(q[:,2]),np.sin(q[:,2])
    axes=np.stack((np.column_stack((c,s)),np.column_stack((-s,c))),axis=1)
    ux=np.concatenate((axes[i],axes[j]),axis=1)
    diff=q[j,:2]-q[i,:2]
    proj=np.einsum('mka,ma->mk',ux,diff)
    C=(c[i]*c[j]+s[i]*s[j]);S=(s[i]*c[j]-c[i]*s[j]);r=(1+abs(C)+abs(S))/2
    return pairs,abs(proj)-r[:,None],ux*np.where(proj>=0,1.,-1.)[:,:,None],np.where(proj>=0,1.,-1.)

def ties(q):
    pairs,g,orients,sgn=all_gaps(q)
    max_ix=g.argmax(axis=1)
    row=np.arange(len(g))
    eligible=(g[row,max_ix]<3e-5)&(g[row,max_ix]>-2e-9)
    alts=g.copy();alts[row,max_ix]=-1
    close=np.einsum('mka,ma->mk',orients,orients[row,max_ix])
    # Ignore parallel, same-owner duplication (only overlapping choices near ties remain).
    alts[close<.99]=-1
    alt_ix=alts.argmax(axis=1)
    eligible&=(g[row,max_ix]-g[row,alt_ix]<2e-5)
    return pairs,g,max_ix,alt_ix,np.flatnonzero(eligible),orients

def data(n,raw):
    block=split(raw)[n-1]
    p=pd.read_csv(StringIO(block))[['x','y','angle']].to_numpy(copy=True)
    return p, D(judge((n,block))[1]), D(judge((n,transport(block)))[1])

def pg(a):
    dx,dy=a[1,:2]-a[0,:2]
    c,s=np.cos(a[:,2]),np.sin(a[:,2])
    c0,s0=np.cos(a[1,2]-a[0,2]),np.sin(a[1,2]-a[0,2])
    r=(1+abs(c0)+abs(s0))/2
    return np.column_stack((abs(dx*c+dy*s),abs(dy*c-dx*s))).ravel()-r

def prequal(q,alt_count):
    pairs,g,w,a,rows,axes=ties(q)
    diff=g[rows,w[rows]]-g[rows,a[rows]]
    difvec=np.linalg.norm(axes[rows,w[rows]]-axes[rows,a[rows]],axis=1)
    rows=rows[(difvec>1e-4)&(g[rows,w[rows]]<5e-7)]
    
    q,L=soc.norm(q)
    z,cs,gg,J,H,lam,_,_,d=soc.dual(q,L,.00014)
    support={}
    for i,j,m in zip(cs[0],cs[1],np.maximum(lam,0.)):
        key=(min(int(i),int(j)),max(int(i),int(j)));support[key]=support.get(key,0.)+float(m)
    rows=sorted(rows,key=lambda k: (-support.get(tuple(pairs[k]),0.), (g[k,w[k]]-g[k,a[k]])/(1e-4+float(np.linalg.norm(axes[k,w[k]]-axes[k,a[k]]))), abs(g[k,w[k]]), k))
    out=q.copy();target={};seen=set();records=[]
    for k in rows:
        ix=tuple(map(int,pairs[k]))
        if set(ix)&seen:continue
        original=q[list(ix)].copy()
        W,A=int(w[k]),int(a[k])
        u=original.ravel()
        def gd(x):d=pg(x.reshape(2,3));return np.array([d[A]-d[W],.5*(d[A]+d[W])])
        h=1e-7;grad=np.column_stack([(gd(u+h*v)-gd(u-h*v))/(2*h) for v in np.eye(6)])
        g0,v0=grad
        g0=g0-v0*(v0@g0)/max(1e-22,v0@v0)
        factor=(float(g[k,W]-g[k,A])+2e-8)/max(1e-18,g0@g0)
        step=factor*g0
        if float(np.max(np.abs(step)))>9e-5:continue
        for f in (1.01,1.1,1.4,2.):
            trial=(u+step*f).reshape(2,3)
            d=pg(trial)
            if int(d.argmax())!=A or d[A]-d[W]<5e-13 or d[A]<-3e-5:continue
            ox=out.copy();ox[list(ix)]=trial
            if soc.sat_max_overlap(ox)>8e-5:continue
            out=ox;target[ix]=A;seen|=set(ix)
            records.append(dict(pair=list(ix), orig=W, alternative=A, old_gap=float(g[k,W]), old_sep=float(g[k,W]-g[k,A]), new_gap=float(d[A]), new_lead=float(d[A]-d[W]), motion=float(np.max(abs(trial-original)))))
            break
        if len(target)>=alt_count:break
    return out,target,records

def selector(target,counter):
    def wrapped(p,*args,**kwargs):
        cs=select0(p,*args,**kwargs)
        if not target:return cs
        uw,uo,ua,us,uk=cs[:5]
        arr=np.column_stack((np.minimum(uw,uo),np.maximum(uw,uo)))
        ps,g,axes,sgn=all_gaps(p)
        look={tuple(b):i for i,b in enumerate(ps.tolist()) if tuple(b) in target}
        pieces=[[] for _ in range(5)]
        keep=np.ones(len(uw),dtype=bool)
        for (i,j),a in target.items():
            h=look.get((i,j))
            if h is None or g[h,a] < g[h].max()-2e-6 or g[h,a]>=.009:continue
            owned_i=a<2
            ww,oo=(i,j) if owned_i else (j,i)
            av=a%2;sign=sgn[h,a] if owned_i else -sgn[h,a]
            for f,items in zip(pieces,([ww]*4,[oo]*4,[av]*4,[sign]*4,[0,1,2,3])):f.extend(items)
            keep &= (arr[:,0]!=i)|(arr[:,1]!=j)
            counter[0]+=1
        return tuple(np.r_[el[keep],np.asarray(pt,dtype=el.dtype)] for el,pt in zip(cs[:5],pieces))+cs[5:]
    return wrapped

def d4(p,rev):
    if not rev:return p.copy()
    q=p.copy()
    q[:,0]=-q[:,0];q[:,2]=-q[:,2]
    return q

def restore(p,L,limit):
    for _ in range(4):
        o=soc.sat_max_overlap(p)
        if o<=1e-12 or time.process_time()>limit:break
        try:*_,ds=soc.dual(p,L,max(5.e-8,4.*o))
        except RuntimeError:break
        p,L=soc.norm(p+ds[:-3].reshape(-1,3))
    return soc.check(p)

def serialize(q):
    n=len(q)
    return header+''.join('%d,%d,%d,%s,%s,%s\n'%(n*(n-1)//2+i,n,i,*(repr(float(x)) for x in P)) for i,P in enumerate(q))
def one(q0,b0,b1,n,arm,rev,deadline):
    t=time.process_time();limit=min(t+7.,deadline); p,L=soc.norm(d4(q0,rev))
    start_p=p.copy();best=p.copy();bestL=L;target={};records=[];calls=[0];trace=[]
    r=.00018
    if arm=='switch':
        p,target,records=prequal(p, 1 if not rev else 3)
        soc.select=selector(target,calls)
        p,L=restore(p,L,limit)
        if L<bestL:bestL,best=L,p.copy()
    try:
        for step in range(14):
            if time.process_time()>=limit:break
            # Switch contact after two accepted continuation evaluations, then drop the prior/reselect all axes.
            if arm=='switch' and step==4:soc.select=select0
            q,Lq,row=soc.soc_step(p,L,r)
            trace.append(row)
            if row['accepted']:
                p,L=q,Lq;r=min(.009,2.2*r*row['rate'])
                if L<bestL:bestL,best=L,p.copy()
            else:r*=.16
            if r<1e-8:break
    except RuntimeError as ex:trace.append(dict(error=str(ex)))
    finally:soc.select=select0
    opt_elapsed=time.process_time()-t
    best,bL=soc.check(d4(best,rev))
    s=serialize(best)
    vals=[judge((n,text))[1] for text in (s,transport(s))]
    adv=[str(a-D(b)) for a,b in zip((b0,b1),vals)] if all(vals) else []
    gain=min(map(D,adv)) if adv else -D(100)
    f=None
    if gain>D('1e-9'):
        f=DIR/f'trial_{n}_load_{arm}_{int(rev)}.csv';f.write_bytes(s.encode())
    item=dict(n=n,arm=arm,reverse=rev,cpu_s=opt_elapsed,baseline=[str(b0),str(b1)],dual=vals,adv=adv,confirmed_switches=records,switch_uses=calls[0],trace=trace,artifact=f.name if f else None)
    (DIR/f'{n}_load_{arm}_{int(rev)}.json').write_text(json.dumps(item,indent=2))
    print('RESULT',n,arm,rev,'cpu',opt_elapsed,'switches',len(records),calls[0],'gain',str(gain),'steps',len(trace),flush=True)
    return item

if __name__=='__main__':
    raw=SRC.read_text(encoding='utf8')
    deadline=time.process_time()+38
    for n in (602,491,804):
        q,b0,b1=data(n,raw)
        for rev in (False,True):
            for arm in ('switch',):
                if time.process_time()>=deadline:break
                one(q,b0,b1,n,arm,rev,deadline)

