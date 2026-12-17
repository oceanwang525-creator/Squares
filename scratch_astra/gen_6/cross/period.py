import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps', rf'{ROOT}\scratch_astra\gen_2\profile']
from pathlib import Path
import numpy as np, math, time, csv, argparse, json
from scipy.spatial import cKDTree
from scipy.optimize import minimize
import sawtooth as s
from merge_contact_opt import contacts,extent,geometry
from long_ipm import _alm_prepolish,_joint_obj_grad
from sqp_ipm_polish import ipm_exact_hessian_polish
from score_union import judge,transport
def rot(a):return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
def data():
 valid=[]
 for p in Path(ROOT).glob('optimized-*.csv'):
    j=p.with_suffix('.json')
    if j.exists() and json.loads(j.read_text(encoding='utf-8')).get('valid')==[1000,1000]:valid.append(p)
 f=min(valid,key=lambda f:float(f.stem[10:]))
 db=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))
 return f.name,db
def case(db,n):
 q=db[n*(n-1)//2:n*(n+1)//2].copy()
 q[:,2]=s.wrap(q[:,2]); L=extent(q); c=q[:,None,:2]+geometry(q)[1]
 q[:,:2]-=.5*(c.min((0,1))+c.max((0,1)))
 return float(L),q

from itertools import product
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent
def metrics(q,L,group=None):
 i,j=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
 pen=s.pair_sat(q,i,j)
 r=s.radius(q[:,2])[:,None]
 wall=np.maximum(0.,abs(q[:,:2])+r-L/2)
 if group is None:return float(pen.max(initial=0)),float(wall.max(initial=0)),float(pen@pen),float((wall**2).sum())
 I=(group[i]!=group[j])
 return (float(pen.max(initial=0)),float(wall.max(initial=0)),float(pen[I]@pen[I]),
         float(pen[~I]@pen[~I]),float((wall**2).sum()),int(np.count_nonzero(pen>.06)))
def rank(m):
 return .82*np.sqrt(m[3]) + .30*np.sqrt(m[2]) + .43*np.sqrt(m[4])+.008*m[5]+.03*max(m[:2])
def transformed(P,k,t,axis,c,other,L0,L,new_pitch):
 """Reconnect translated shoulders across one oblique missing period.
 Tangent re-registration matches opposite adjacent crystallographic cells,
 without changing pitch or angle inside either shoulder.
 """
 U=rot(t);uv=P[:,:2]@U
 order=np.mean(np.exp(2j*np.pi*uv),0);phase=np.angle(order[k])/(2*np.pi)
 r=np.rint(uv[:,k]-phase).astype(int)
 cut=r==c;good=~cut
 left=(r<c); right=r>c
 plus=np.searchsorted(np.unique(r),c);assert plus>0
 coord=1-k
 # Model a sawtooth interleaving: nearest two different terminal-period
 # sites are not interchangeable. Compare monotone sorted registrations.
 fl=left&(r==c-1);fr=right&(r==c+1)
 lvals=np.sort(uv[fl,coord]);rvals=np.sort(uv[fr,coord])
 offsets=np.concatenate([rvals[i:i+min(len(rvals)-i,len(lvals))]-lvals[:min(len(rvals)-i,len(lvals))] for i in range(min(len(rvals),3))])
 off=np.median(offsets[np.argsort(abs(offsets))[:min(len(offsets),5)]]) if len(offsets) else 0.
 basis=U[:,k]*np.sign(U[axis,k]);tangent=U[:,coord]
 # Accounting for the cut length projected onto the x/y extent.
 shift=np.sign(r-c)[:,None]*np.sign(U[axis,k])*(-.5*basis*(1.+new_pitch)-.5*tangent*off)
 q=P.copy();q[:,:2]+=shift
 # Orthogonal cut is external to this grain: its entire mass sits on one shoulder.
 q[:,1-axis]-=np.sign(np.median(P[:,1-axis])-other)*(L0-L)/2
 return cut,q
def propose(Q,L0,L,ng=20):
 n=len(Q);G=s.grains(Q)
 ls=np.zeros(n,np.int32)
 for k,(ii,_) in enumerate(G,1):ls[ii]=k
 if len(G)!=2:return []
 # Largest projected reciprocal axes give the horizontal and vertical cuts.
 opt=[]
 for ids,t in G:
    Gp=Q[ids];u=Gp[:,:2]@rot(t);m=np.exp(2j*np.pi*u).mean(0);k=int(np.argmax(abs(m)));a=int(np.argmax(abs(rot(t)[:,k])))
    rr=np.rint(u[:,k]-np.angle(m[k])/(2*np.pi)).astype(int)
    options=[]
    for iv in np.unique(rr)[1:-1]:
        ps=Gp[rr==iv, a]; sc=float(ps.mean())
        if len(ps)<3:continue
        options.append((a,int(iv),sc,ids,t,k))
    opt.append(options)
 if opt[0][0][0]==opt[1][0][0]:return []
 D=L0-L
 B=[];cases=0;best_loss={}
 for f,g in product(*opt):
     fa,fi,fc,fx,ft,fk=f;ga,gi,gc,gx,gt,gk=g
     cuts=np.zeros(2);cuts[fa]=fc;cuts[ga]=gc
     # Independent cut-aligned lattice mouths, preserving internal lane pitch.
     for pitch in (-.025,.025,.065):
        fr,F=transformed(Q[fx],fk,ft,fa,fi,gc,L0,L,pitch)
        gr,H=transformed(Q[gx],gk,gt,ga,gi,fc,L0,L,pitch)
        for ax,ay in [(0.,0.),(-.33,.27),(.33,-.27),(-.3,-.3),(.3,.3)]:
            cc=cuts+np.array([ax,ay])
            # AA cells can bridge opposite periodic shoulder offsets.
            dz=np.sign(Q[:,:2]-cc)*(-D/2)
            dead=(abs(Q[:,:2]-cc)<D/2).any(1)
            dead[fx]=fr;dead[gx]=gr
            count=n-int(dead.sum())
            if abs(count-ng)>2:continue
            p=Q.copy();p[:,:2]+=dz;p[fx]=F;p[gx]=H
            a=p[~dead];lab=ls[~dead];cases+=1
            B.append((a,lab,count,f'{fa}:{fi}/{ga}:{gi}p{pitch:+.3f}a{ax:+.2f}b{ay:+.2f}'))
 print('profiles',len(opt[0]),len(opt[1]),'near full',cases, 'counts', {i:sum(q[2]==i for q in B) for i in range(ng-2,ng+3)},flush=True)
 return B

def centrebound(Q,L):
 q=Q.copy()
 r=s.radius(q[:,2])[:,None]; mn=(q[:,:2]-r).min(0);mx=(q[:,:2]+r).max(0)
 q[:,:2]-=(mn+mx)/2
 return q

def recouple(a,lab,L):
 q=centrebound(a,L)
 # Simultaneously recompress both seam overlaps by grain block translations.
 # Load bearing internal SAT separations are invariant until full angle ALM.
 I,J=cKDTree(q[:,:2]).query_pairs(1.83,output_type='ndarray').T
 good=(lab[I]!=lab[J]);I,J=I[good],J[good]
 def apply(y):
    z=q.copy();z[:,:2]+=np.r_[np.zeros(2),y].reshape(3,2)[lab]
    return z
 def obj(y):
    z=apply(y)
    pen=s.pair_sat(z,I,J)
    w=np.maximum(0.,abs(z[:,:2])+s.radius(z[:,2])[:,None]-L/2)
    return 40.*(pen@pen+1.4*(w*w).sum())+.001*(y@y)
 x=minimize(obj,np.zeros(4),method='L-BFGS-B',bounds=[(-.15,.15)]*4,options={'maxiter':26,'ftol':1e-12}).x
 return apply(x)

def resize(a,lab,n,L):
 if len(a)==n:return a,lab
 if len(a)>n:
    ids=np.arange(len(a));i,j=cKDTree(a[:,:2]).query_pairs(1.415,output_type='ndarray').T
    pen=s.pair_sat(a,i,j)
    r=s.radius(a[:,2])[:,None];w=np.maximum(0,abs(a[:,:2])+r-L/2)
    score=np.bincount(i,pen**2,minlength=len(a))+np.bincount(j,pen**2,minlength=len(a))+(w*w).sum(1)
    valid=lab==0
    rm=np.argsort(-np.where(valid,score,-1))[:len(a)-n]
    keep=~np.isin(ids,rm)
    return a[keep],lab[keep]
 q=a.copy();l=lab.copy()
 while len(q)<n:
    r=np.linspace(-L/2+.51,L/2-.51,round(L)*7)
    S=np.column_stack((np.repeat(r,len(r)),np.tile(r,len(r))))
    D,J=cKDTree(q[:,:2]).query(S,k=8)
    # Placing AA candidate in exact largest serrated-face cavity.
    near=q[J];b=near[:,:,2]
    dx,dy=np.moveaxis(S[:,None,:]-near[:,:,:2],2,0)
    R=.5+s.radius(b);c,h=np.cos(b),np.sin(b)
    gap=np.maximum.reduce([abs(dx),abs(dy),abs(c*dx+h*dy),abs(c*dy-h*dx)])-R
    cost=np.maximum(0.,-gap)
    order=np.argsort(np.sum(cost**2,axis=1)+.004*cost.max(1))
    k=int(order[0]); q=np.vstack((q,[*S[k],0.]));l=np.r_[l,0]
 return q,l
def safe(q):
 q=centrebound(q,0)
 gap=float(contacts(q)[4].min(initial=0.))
 raw=float(extent(q))
 q[:,:2]*=(1.+3.e-13)/(1.+gap)
 return float(extent(q)),raw,gap,q
def export(n,tag,q):
 raw='id,n,square_id,x,y,angle\n'+''.join(f'{n*(n-1)//2+k},{n},{k},{x!r},{y!r},{a!r}\n' for k,(x,y,a) in enumerate(q.tolist()))
 print("DUAL",n,tag,judge((n,raw)),judge((n,transport(raw))),flush=True)
 (HERE/f'potential{n}-{tag}.csv').write_text(raw,encoding='utf-8',newline='\n')
def main():
 st=time.monotonic();snap,db=data()
 for n,d in [(804,861),(303,339)]:
    inc,I=case(db,n);L0,Q=case(db,d);L=L0-1.
    print(snap,n,d,'inc',inc,'target',L,flush=True)
    B=propose(Q,L0,L,n)
    scored=[]
    for p,lab,count,tag in B:
        if count!=n:continue
        m=metrics(p,L,lab);scored.append((rank(m),p,lab,tag,m))
    full=len(scored)
    if full==0:
        for p,lab,count,tag in B:
            if count>n: # capped CPU expansion; single overfull drop is a backup only.
                p,lab=resize(p,lab,n,L);m=metrics(p,L,lab);scored.append((rank(m),p,lab,tag+'drop',m))
    pre=[];used=set()
    for x in sorted(scored,key=lambda t:t[0]):
        k=x[3].split('p')[0]
        if k in used:continue
        used.add(k);pre.append(x)
        if len(pre)>=16:break
    post=[]
    for _,p,lab,tag,m in pre:
        q=recouple(p,lab,L)
        z=metrics(q,L,lab)
        post.append((rank(z),q,tag,z,m))
    post.sort(key=lambda x:x[0])
    if not post: continue
    seeds=np.stack([x[1] for x in post])
    tags=np.array([x[2] for x in post])
    np.savez(HERE/f'period{n}.npz',q=seeds,L=L,tags=tags,inc=inc,donor=d)
    print('RANKED',n,'full',full,'distinct',len(post),'best',[(x[2],np.round(x[3],5).tolist())for x in post[:4]],'sec',round(time.monotonic()-st,2),flush=True)
    diag=[]
    for k,(_,q,tag,z,m) in enumerate(post):
        def func(x):
            e,g=_joint_obj_grad(np.r_[x,L],1.)
            return e-L,g[:-1]
        opt=minimize(func,q.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':68,'maxcor':10,'ftol':1e-13})
        q0=opt.x.reshape(-1,3);q1=_alm_prepolish(q0,L,outer_iters=13,inner_iters=140)
        _,q2=ipm_exact_hessian_polish(q1,max_iters=32,do_buckling=True)
        vals=[safe(t) for t in [q0,q1,q2]]
        best=min(vals,key=lambda x:x[0])
        print('CPU',n,k,tag,'fixed/ALM/IPM',[round(x[0]-inc,9) for x in vals],'time',round(time.monotonic()-st,2),flush=True)
        diag.append(dict(tag=tag,before=m,after=z,deltas=[x[0]-inc for x in vals]))
        if best[0]<inc-1e-9:export(n,str(k),best[-1])
        if (n==804 and k>=7) or (time.monotonic()-st)>85:break
    (HERE/f'period{n}.json').write_text(json.dumps(dict(inc=inc,L=L,d=d,full=full,stages=diag),indent=2),encoding='utf-8')
    if time.monotonic()-st>85:break
if __name__=='__main__':main()
