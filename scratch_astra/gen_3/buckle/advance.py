import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
import soc
import numpy as np, scipy.linalg as la
from pathlib import Path
import json,time
soc.SRC=Path(ROOT)/'optimized-22.065090033194635.csv'
soc.OUT=Path(ROOT)/'scratch_astra/gen_3/buckle'

def mode(p,L,rad=2e-4,loadcut=2e-7,stick=2e-8):
 n=len(p);z,cs,g,J,H,lam,obj,err,d=soc.dual(p,L,rad)
 # Discard near-zero dual noise; maintain loaded faces (including both corner constraints).
 mu=np.maximum(lam,0.)
 mu[mu<=loadcut]=0.
 _,_,Hs=soc.ev(z,n,cs,0.,0.,False,lam=mu)
 A=J[(mu>0)|(g<stick),:-3].tocsc()
 occupied=np.flatnonzero(np.diff(A.indptr)>0)
 B=A[:,occupied].toarray()
 Q,R,pv=la.qr(B.T,mode='full',pivoting=True,check_finite=False)
 rank=int((abs(np.diag(R))>2.e-10).sum());N=Q[:,rank:]
 if not N.shape[1]:return None
 Hv=Hs[occupied][:,occupied]@N
 K=N.T@Hv
 vals,V=la.eigh(.5*(K+K.T),subset_by_index=(0,min(4,len(K)-1)),check_finite=False)
 v=np.zeros(3*n);v[occupied]=N@V[:,0]
 eig=float(vals[0]);Jv=J[:,:-3]@v
 stats=dict(n=n,rad=rad,support=int((mu>0).sum()),ndof=len(occupied),rank=rank,rank_defect=N.shape[1],mu_max=float(mu.max()),dual_res=err,lam_max_slack=float(np.max(g[mu>0])),eigen=eig,
            mode_residual=float(la.norm(N.T@(Hs[occupied][:,occupied]@v[occupied])-eig*V[:,0])),
            Jv=float(np.max(abs(A@v))),all_J_neg=float(np.min(Jv[g<1e-7])),all_J_pos=float(np.max(Jv[g<1e-7])),lin_step=float(obj),stick=stick,mode_l1=float(abs(v).sum()),mode_nn=int((abs(v)>1e-4).sum()))
 return v,stats,(g,J,d,H)

from score_union import judge, transport, header
from scipy.optimize import linprog
def closedarm(p0,L0,n,budget,tag):
    p=p0.copy();L=L0;steps=[];rad=.0002;t=time.process_time()
    k=0
    while time.process_time()-t<budget and k<18:
        if tag=='eigen' and k==0:
            try:
                p,L,event=buckle(p,L,t+budget)
            except RuntimeError as e:
                event=dict(error=str(e))
            steps.append(event)
            # Do not charge a no-op trigger to SOC later: the full search starts at same radius for both.
        else:
            try:p,L,j=soc.soc_step(p,L,rad)
            except RuntimeError as e:steps.append(dict(why=str(e)));break
            steps.append(j)
            if not j['accepted']:rad*=.1
            else:rad=min(.009,rad*2.2*j['rate'])
            if rad<2e-7:break
        k+=1
    elapsed=time.process_time()-t
    q,Lq=soc.check(p)
    buf=header+''.join('%d,%d,%d,%s,%s,%s\n'%(n*(n-1)//2+i,n,i,repr(float(x)),repr(float(y)),repr(float(a))) for i,(x,y,a) in enumerate(q))
    pair=[judge((n,b))[1] for b in (buf,transport(buf))]
    gain=L0-max(float(x) for x in pair) if all(pair) else None
    f=None
    if gain is not None and gain>1e-9:
        f=soc.OUT/f'trial_{n}_{tag}.csv'
        f.write_bytes(buf.encode())
    result=dict(n=n,arm=tag,cpu_s=elapsed,budget_s=budget,L0=L0,L=Lq,trial=pair,side_gain=gain,steps=steps,artifact=f.name if f else None)
    (soc.OUT/f'{n}_{tag}.json').write_text(json.dumps(result,indent=2))
    print('RESULT',n,tag,'steps',len(steps),'cpu',elapsed,'gain',gain,'modeonly',steps[0].get('mode_gain',None),flush=True)

def buckle(p,L,limit):
    # QR of loaded + ALL tight corner rows. Fix ox=oy=dL=0 in tangent mode.
    start=time.process_time();n=len(p)
    loose=mode(p,L,stick=5e-9)
    chosen=mode(p,L,rad=RAD,stick=STICK)
    info=dict(loose=loose[1],strict=chosen[1],trials=[])
    v,diag,(g,J,d,H)=chosen
    print('MODE',n,'strict',diag['eigen'],'residual',diag['Jv'],flush=True)
    if diag['eigen']>-1.e-10:
        info['mode_gain']=0.;return p,L,info
    # Sign choose least one-sided violation across other tight contacts.
    A=J[:,:-3];Jv=A@v
    ray=np.array([np.min(np.maximum(0.,g[a*Jv<-1e-7])/abs(Jv[a*Jv<-1e-7]),initial=.012) for a in (-1,1)])
    info['linear_feas_radius']=ray.tolist()
    best=(p,L)
    for i in np.argsort(-ray):
        if time.process_time()>=limit:break
        a=2*int(i)-1.
        # Adaptive forcing on softest mode, safeguard against tiny inactive gaps via restoration LP.
        amp=a*min(.009,max(AMP,float(ray[i])*.9))
        pp=p.copy()+amp*v.reshape(n,3)
        q,t=soc.norm(pp)
        ov=float(soc.sat_max_overlap(q))
        row=dict(amp=amp,initial_ov=ov,pred=-.5*diag['eigen']*amp**2)
        for j in range(5):
            if time.process_time()>=limit:break
            o=max(0.,float(soc.sat_max_overlap(q)))
            # Rebuild SAT axes, solve nonlinear correction on all coordinates, never freeze any square.
            r=max(1e-7,1.6*o)
            if j and o<5e-14:break
            try:*_,ds=soc.dual(q,t,r)
            except RuntimeError:break
            q,t=soc.norm(q+ds[:-3].reshape(n,3))
        q,t=soc.check(q)
        final=float(soc.sat_max_overlap(q))
        row.update(final_ov=final,mode_gain=L-t,remaining=float(v@((q-p).ravel())))
        info['trials'].append(row)
        if t<best[1]-1e-12 and final<0.:best=(q,t)
    info['mode_gain']=L-best[1];info['cpu_s']=time.process_time()-start
    return *best,info

if __name__=='__main__':
 import pandas as pd
 for n,arm in ((449,'eigen'),(530,'soc')):
    incumbent=soc.OUT/f'trial_{n}_{arm}.csv'
    p,L=soc.norm(pd.read_csv(incumbent)[['x','y','angle']].to_numpy())
    t0=time.process_time();L0=L;steps=[]
    for i,(STICK,RAD,AMP) in enumerate([(8e-7,.0001,.001),(1e-8,.0005,.0008),(1e-5,.0004,.002),(1e-9,.00005,.0003)]):
        if time.process_time()-t0>11:break
        try:
            q,l,info=buckle(p,L,t0+11)
            steps.append(info);print('step',i,L-l,l,flush=True)
            if l<L:p,L=q,l
        except RuntimeError:continue
    if L<L0-1e-9:soc.save(p,L0,'advance')
    (soc.OUT/f'{n}_extra.json').write_text(json.dumps(steps,indent=2))

