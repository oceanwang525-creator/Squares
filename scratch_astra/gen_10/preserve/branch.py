import os,sys
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive',rf'{ROOT}\scratch_astra\gen_10\bridge']
from pathlib import Path
import json,time,warnings
import numpy as np
from scipy.optimize import linprog,linear_sum_assignment,OptimizeWarning
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from decimal import Decimal
from audit import graph,center,signed_sat,judge,split,transport
from prep import incumbent,metrics,wrap
from catalog import d4
from corner_soc import _serialize,_clearance,_select_active_constraints as active,_eval_g_J_H as evalg,_box,_certify
from family_bricks import half_extent,sat_max_overlap
from run import _init_v16_lp
import corner_soc
from functools import lru_cache
_init_v16_lp()
corner_soc.MARGIN=Decimal(0)
D=Path(ROOT)/'scratch_astra/gen_10/preserve';B=D.parent/'bridge';R=D.parent/'rookchildren'
def getq(n):
    with np.load((B/f'post-ab{n}{"A" if n==401 else "B"}.npz') if n!=636 else R/'rook2_636.npz') as z:
        q=z['q'][0].copy()
    return _box(q)[0]
def align(q,p):
    q=center(q)[0];p=center(p)[0]
    delta,dist,j,op=d4(q,p)
    s,a,b=[(s,a,b) for s in (1,-1) for a in (1,-1) for b in (1,-1)][op]
    z=q[:,:2][:,::s]*[a,b]
    if len(np.unique(j))<len(q):_,j=linear_sum_assignment(cdist(z,p[:,:2]))
    ref=p[j].copy();ref[:,:2]=(ref[:,:2]*[a,b])[:,::s];ref[:,2]=wrap(s*a*b*ref[:,2])
    return ref
def solve(q,rad=.001,mode='free',tilt=None,force=None,sw=None):
    n=len(q)
    q,L=_box(q)
    z=np.r_[q.ravel(),0.,0.,L]
    cutoff=max(8*rad,1e-9)
    a=active(q,0.,0.,L,gap_cut=cutoff)
    if sw:a=altset(q,a,sw)
    g,J,_=evalg(z,n,a,0.,0.,False)
    mask=g<cutoff
    cost=np.zeros(len(z));cost[-1]=1
    b=np.tile(np.array([-1.,1.]),(len(z),1))
    if mode=='fixed':b[2:3*n:3]=0
    if tilt is not None:
        b[3*tilt+2]=0
    if force is not None:
        j,f=force;b[3*j+2]=f
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options',OptimizeWarning)
        sol=linprog(cost,-J.tocsr()[mask],g[mask]/rad,bounds=b,method='highs-ipm',options={'threads':1,'time_limit':1.7,'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9,'ipm_optimality_tolerance':1.e-9})
    if not sol.success:return None
    lam=np.zeros(len(g));lam[mask]=-sol.ineqlin.marginals
    w,o=a[:2];m=len(w)
    stress=np.bincount(np.r_[w,o],weights=np.tile(lam[:m],2),minlength=n)
    return sol.x[:-3].reshape(n,3)*rad,(L+sol.fun*rad),stress,lam,a

def altset(q,a,pairs):
    w,o,axis,sg,k,*wall=a
    keep=np.ones(len(w),bool)
    W=[];O=[];X=[];S=[];K=[]
    for i,j,f in pairs:
        keep &= ~(((w==i)&(o==j))|((o==i)&(w==j)))
        if f>=2:i,j=j,i
        phi=q[i,2]+np.pi/2*(f%2)
        sign=np.sign((q[j,:2]-q[i,:2])@np.array([np.cos(phi),np.sin(phi)]))
        W.extend([i]*4);O.extend([j]*4);X.extend([f%2]*4);S.extend([sign]*4);K.extend(range(4))
    return tuple(np.r_[v[keep],np.array(t,dtype=v.dtype)] for v,t in zip(a[:5],(W,O,X,S,K)))+tuple(wall)
def switches(q,out):
    dp,pred,stress,lam,a=out
    w,o=a[:2];lam=lam[:len(w)]
    ids=np.flatnonzero(lam>.0002)
    i=w[ids];j=o[ids];ang=np.c_[q[i,2],q[i,2]+np.pi/2,q[j,2],q[j,2]+np.pi/2];dx,dy=(q[j,:2]-q[i,:2]).T
    z=abs(dx[:,None]*np.cos(ang)+dy[:,None]*np.sin(ang))
    al=z.argmax(1);da=abs(wrap(q[i,2]-q[j,2]))
    avoid=np.where((da<.01)[:,None],np.arange(4)%2==(al%2)[:,None],np.arange(4)==al[:,None])
    alt=np.where(avoid,-np.inf,z);gap=z.max(1)-alt.max(1)
    ranks=np.argsort((gap+.0002)/(lam[ids]**.66))
    found=set();pairs=[]
    for k in ranks:
        t=(int(i[k]),int(j[k]),int(alt[k].argmax()))
        if gap[k]>.008 or t in found:continue
        found.add(t);pairs.append(t)
    return pairs
def branch(n):
    book,get=incumbent()
    seed=getq(n);p=get(n);inc=center(p)[1]
    q=seed if n==582 else np.load(D/f'final_{n}_{"free" if n==401 else "anchor"}.npz')['q'][0].copy()
    q,L=_box(q);ref=align(seed,p)
    slot=int(abs(wrap(seed[:,2]-ref[:,2])).argmax())
    tilt=np.array([slot])
    begin=time.monotonic()
    rad=.003
    z=solve(q,rad,tilt=tilt)
    if z is None:z=solve(q,rad,tilt=tilt)
    if z is None: print('control LP could not finish',n);return
    choices=switches(q,z);pred=z[1]
    gs=graph(seed);g0=graph(ref);dif=gs^g0
    record=dict(n=n,baseline=book.name,source_gap=L-inc,control_pred=pred-inc,slot=slot,choices=len(choices),branches=[])
    best=L;bestq=None
    print('START',n,'parent',L-inc,'control',pred-inc,'N',len(choices),flush=True)
    groups=[choices[i:i+1] for i in range(min(len(choices),14))]+[choices[:k] for k in (2,3,6,10) if len(choices)>=k]+[choices[i:i+2] for i in (2,4,6,8) if len(choices)>=i+2]
    for j,axes in enumerate(groups):
        if (D/'STOP.txt').exists() or time.monotonic()-begin>28.:break
        out=solve(q,rad,tilt=tilt,sw=axes)
        row=dict(j=j,axes=axes);record['branches'].append(row)
        if out is None:row['fail']=True;continue
        dp,est=out[:2];row.update(pred=est-inc,delta_to_control=est-pred)
        if est>=pred-1.e-9:continue
        v=_box(q+dp)[0]
        for it in range(5):
            ov=max(0.,sat_max_overlap(v))
            if ov<3e-14:break
            r=max(2.e-8,7*ov)
            fix=solve(v,r,tilt=tilt)
            if fix is None:break
            v=_box(v+fix[0])[0]
        v,l=_clearance(v)
        row['post']=l-inc
        if l<best:
            best=l;bestq=v;record['winner_j']=j
    if bestq is not None:
        g=graph(bestq);raw=_serialize(bestq);rawL=judge((n,raw))[1]
        record.update(raw=rawL,slot_theta=float(bestq[slot,2]),inherited=len((g^g0)&dif),total=len(dif),new_edges=len((g^g0)-dif),d4=d4(center(bestq)[0],p)[0])
        np.savez(D/f'branch_{n}.npz',q=bestq[None],deficit=[best-inc],tags=np.array([f'branch{n}']))
        if rawL is not None:
            (D/f'branch_{n}.csv').write_bytes(raw.encode('utf-8'))
            if best<inc:
                text=book.read_text();pr=_certify((split(text),split(transport(text))),n,bestq)
                if pr:record['proof']=pr[1]
    record.update(final=best-inc,seconds=time.monotonic()-begin,trials=len(record['branches']),improved=sum('post' in x for x in record['branches']))
    print(json.dumps({k:v for k,v in record.items() if k!='branches'}),flush=True)
    (D/f'branch_{n}.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':
    for n in map(int,sys.argv[1:]):branch(n)

