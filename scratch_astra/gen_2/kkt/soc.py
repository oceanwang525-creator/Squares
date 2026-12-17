import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import time,json,math,warnings
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.linalg import eigh,svd
from sqp_ipm_polish import _select_active_constraints as select,_eval_g_J_H as ev,ipm_exact_hessian_polish as ipm,_exact_feasible_measure as clean
from family_bricks import rect_bbox,sat_max_overlap
warnings.filterwarnings('ignore',message='Unrecognized options')
warnings.filterwarnings('ignore',message="The 'float_precision' argument is deprecated.*")
SRC=sorted(Path(ROOT).glob('optimized-*.csv'))[0]
OUT=Path(ROOT)/'scratch_astra/gen_2/kkt'
def read(ns):
    f=pd.read_csv(SRC,float_precision='round_trip');f=f[f.n.isin(ns)]
    return {int(n):g[['x','y','angle']].to_numpy().copy() for n,g in f.groupby('n')}
def norm(p):
    q,w,h=rect_bbox(p)
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q,max(w,h)
def dual(p,L,rad=2e-4):
    n=len(p);z=np.r_[p.ravel(),0.,0.,L]
    cs=select(p,0.,0.,L,gap_cut=.01)
    g,J,_=ev(z,n,cs,0.,0.,False)
    rhs=np.zeros(len(z));rhs[-1]=1.
    opt=linprog(rhs,-J,g/rad,bounds=(-1.,1.),method='highs-ds',
                options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not opt.success: raise RuntimeError(opt.message)
    lam=-opt.ineqlin.marginals
    _,_,H=ev(z,n,cs,0.,0.,False,lam=lam)
    return z,cs,g,J.tocsr(),H.tocsr(),lam,opt.fun*rad,float(max(abs(rhs-J.T@lam))),opt.x*rad
def check(p):
    q,L=norm(p);o=max(0.,sat_max_overlap(q))
    q[:,:2]*=(1.+4e-14)/(1.-o)
    return norm(q)
def soc_step(p,L,r):
    n=len(p)
    z,cs,g,J,H,lam,obj,err,d=dual(p,L,r)
    pred=-obj-.5*d@(H@d)
    if pred<1.e-12:return p,L,{'r':r,'pred':float(pred),'dual_norm':err,'accepted':False}
    for rate in (1.,.375,.125):
        q,Lq=norm(p+rate*d[:-3].reshape(n,3))
        first=sat_max_overlap(q)
        for _ in range(4):
            o=max(0.,sat_max_overlap(q))
            # Adaptive restoration trust based on the actual nonlinearity, not the primal radius.
            if o<5.e-14:break
            rr=max(8.e-9,4.*o)
            try: *_,ds=dual(q,Lq,rr)
            except RuntimeError:break
            q,Lq=norm(q+ds[:-3].reshape(n,3))
        q,Lq=check(q)
        if Lq<L-1.e-12 and sat_max_overlap(q)<0.:
            return q,Lq,dict(r=r,pred=float(pred),gain=L-Lq,dual_norm=err,rate=rate,pre_ov=first,accepted=True)
    return p,L,dict(r=r,pred=float(pred),dual_norm=err,accepted=False)
def save(p,L0,tag):
    from score_union import header,judge,transport
    n=len(p)
    q,L=check(p)
    s=header+''.join('%d,%d,%d,%s,%s,%s\n'%(n*(n-1)//2+i,n,i,repr(float(x)),repr(float(y)),repr(float(a))) for i,(x,y,a) in enumerate(q))
    scores=[judge((n,x))[1] for x in (s,transport(s))]
    gain=L0-max(float(x) for x in scores) if all(scores) else None
    print('LOCAL',n,tag,scores,'advantage',gain,flush=True)
    if gain is not None and gain>1.e-9:
        fn=OUT/('trial_%d_%s.csv'%(n,tag))
        fn.write_bytes(s.encode())
        print('SAVED',fn.name,flush=True)
        return fn.name
    return None
def run(ns):
    f=read(ns)
    print(SRC)
    for n in ns:
        t=time.monotonic();rec=[]
        p,L=norm(f[n]); L0=L
        rad=.0002
        for it in range(12):
            try:p,L,b=soc_step(p,L,rad)
            except RuntimeError as ex:
                print(n,ex);break
            rec.append(b);print(n,it,'delta',L0-L,b,flush=True)
            if b['accepted'] and L0-L>1.e-9 and (it==0 or it==4): save(p,L0,'s%02d'%it)
            if b['accepted']:
                rad=min(.009,rad*2.2*b['rate'])
                if b['gain']<4.e-11:break
            else:rad*=.1
            if rad<2.e-7:break
        if L0-L>1e-9:save(p,L0,'best')
        (OUT/('trace_%d.json'%n)).write_text(json.dumps(dict(n=n,L0=L0,L=L,src=SRC.name,elapsed=time.monotonic()-t,steps=rec),indent=2))
if __name__=='__main__':run([int(s) for s in sys.argv[1:]])

