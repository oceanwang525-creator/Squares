import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import numpy as np, pandas as pd,time,math
df=pd.read_csv(ROOT+'/optimized-22.065097071689993.csv')
def group(n):
 q=df[df.n==n][['x','y','angle']].values.copy()
 q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
 r=.5*(np.cos(q[:,2])+np.abs(np.sin(q[:,2])))
 lo=np.min(q[:,:2]-r[:,None],0); hi=np.max(q[:,:2]+r[:,None],0);L=max(hi-lo)
 q[:,:2]-=.5*(hi+lo-L)
 return q,L

from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.ndimage import label
from merge_contact_opt import contacts,extent,step
from score_union import judge,transport
import warnings
warnings.filterwarnings('ignore')
def dd(q,mask):
 return cKDTree(q[mask,:2]).query(q[:,:2])[0]
def mkzip(p,size=14):
 a=p[:,2]; c=np.select([a>.15,a<-.15],[1,-1],0)
 ds=[dd(p,c==i) for i in [1,-1]]
 # choose slots whose four nearest unlike-tilt contacts form local "zipper";
 # if domains split, retain contacts near both tips and form a contiguous AA chain.
 rank=np.maximum(*ds)+.40*np.abs(ds[0]-ds[1])
 order=np.where(c==0)[0]
 order=order[np.argsort(rank[order])]
 Q=order[:size]
 tgt=p[Q,:2]
 mask=dd(p,np.isin(np.arange(len(p)), Q))<3.05
 W=p[Q,:2]-np.mean(tgt,0)
 _,_,vt=np.linalg.svd(W,full_matrices=False)
 tangent=vt[0];normal=tangent[::-1]*[-1,1]
 xy=p[:,:2]
 h=normal@(xy.T-tgt.mean(0)[:,None])
 if h[c==1].mean()<h[c==-1].mean(): normal*=-1;h*=-1
 near=np.exp(-.8*np.maximum(dd(p, np.isin(np.arange(len(p)),Q))-1,0))
 # sign-aware shoulder participation and local tangent coordinate for paired hinges.
 s=(xy-tgt.mean(0))@tangent
 bend=np.clip(s/(np.std(s[Q])+1e-6),-1.,1.)
 sel=np.isin(np.arange(len(p)),Q)
 return c,tangent,normal,ds,sel,mask,near,bend
def solve(p,seed,L0,Q,mask,R=.16,forced=None,lim=.45,adaptive=False):
 n=len(p);a=seed[:,2];u=np.c_[np.cos(a),np.sin(a)];v=u[:,::-1]*[-1,1]
 r=(abs(u).sum(1))/2
 trust=np.where(Q,R,np.where(mask,.80*R,.036))
 i,j=cKDTree(p[:,:2]).query_pairs(np.sqrt(2)*(1+2*R)+1e-7,output_type='ndarray').T
 opt=np.stack([u[i],v[i],u[j],v[j]],axis=1)
 ps=np.einsum('mka,ma->mk',opt,seed[j,:2]-seed[i,:2])
 ns=opt*np.where(ps>=0,1,-1)[:,:,None]
 px=np.einsum('mka,ma->mk',ns,p[j,:2]-p[i,:2])
 da=a[j]-a[i]; req=.5*(1+abs(np.sin(da))+abs(np.cos(da)))
 gap=px-req[:,None]-1e-10
 # Candidate directions chosen by true exact orientation / displacement support.
 allowance=np.sum(abs(ns),2)*(trust[i,None]+trust[j,None])
 near=gap+allowance
 likely=abs(ps)-req[:,None]
 temp=np.sort(likely,axis=1)
 mix=(Q[i]|Q[j])&(np.abs(p[i,2]-p[j,2])>.14)
 # Only genuinely competing separators at a mixed hinge are given binary slots.
 # Score b is signed gap at the alternative branch, while a-b penalizes ambiguity.
 msum=temp[:,-2]-.30*(temp[:,-1]-temp[:,-2])
 order=np.argsort(-np.where(mix,msum,-np.inf))
 keep=np.zeros(len(i),dtype=bool)
 keep[order[:8]]=True
 keep&=mix
 count=0;rr=[];cc=[];vv=[];rhs=[];ks=[]
 bins=0
 for k,(ii,jj) in enumerate(zip(i,j)):
  if gap[k].max()>(allowance[k].max()+.001):continue
  ids=np.argsort(-likely[k])
  ids2=[]
  for h in ids:
   if near[k,h]<0:continue
   if any(ns[k,h]@ns[k,h0]>1-1e-8 for h0 in ids2):continue
   if ids2 and (not (Q[ii] or Q[jj]) or gap[k,h] < -.110 or (adaptive and not keep[k])):continue
   ids2.append(h)
   if len(ids2)==2:break
  if not ids2:return None,2,0
  for v0,h in enumerate(ids2):
   co=[2*ii,2*ii+1,2*jj,2*jj+1]
   nv=np.array([*ns[k,h], *(-ns[k,h])])
   b=gap[k,h]
   if len(ids2)>1:
    M=max(near[k,h]+1e-8,1e-6)
    if v0==0:nv=np.r_[nv,M]; b+=M
    else:nv=np.r_[nv,-M]
    co.append(2*n+1+bins)
   cc.extend(co);rr.extend([count]*len(co));vv.extend(nv);rhs.append(b);count+=1
  if len(ids2)>1:bins+=1
 lo=(p[:,:2]-r[:,None]).min(0)
 for d in [0,1]:
  hi=L0+lo[d]
  for sg in [-1,1]:
   can=(p[:,d]-r-lo[d]) if sg<0 else (hi-p[:,d]-r)
   ids=np.flatnonzero(can<trust+.15)
   cc.extend(np.column_stack([2*ids+d,np.full(len(ids),2*n)]).ravel())
   vv.extend(np.tile([sg,-int(sg>0)],len(ids)))
   rr.extend(np.repeat(count+np.arange(len(ids)),2))
   rhs.extend(can[ids]-1e-10);count+=len(ids)
 if forced is not None:
  direction,amount=forced
  if len(direction.shape)==1:direction=np.broadcast_to(direction,p[:,:2].shape)
  ids=np.where(Q)[0]
  cc.extend(np.column_stack([2*ids,2*ids+1]).ravel());vv.extend(-direction[ids].ravel()/len(ids))
  rr.extend([count]*(2*len(ids)));rhs.append(-amount);count+=1
 A=coo_matrix((vv,(rr,cc)),shape=(count,2*n+1+bins)).tocsc()
 c=np.zeros(2*n+1+bins);c[2*n]=1
 low=np.r_[np.repeat(-trust,2),-.10,np.zeros(bins)]
 high=np.r_[np.repeat(trust,2),.20,np.ones(bins)]
 r=milp(c,integrality=np.r_[np.zeros(2*n+1),np.ones(bins)],bounds=Bounds(low,high),constraints=LinearConstraint(A,ub=rhs),options={'threads':1,'time_limit':lim,'mip_rel_gap':1e-8,'mip_feasibility_tolerance':2e-9})
 if r.x is None:return None,r.status,bins
 q=seed.copy();q[:,:2]=p[:,:2]+r.x[:2*n].reshape(n,2)
 if abs(r.fun-abs(r.fun))>3:print('invalid')
 g=contacts(q)[4].min(initial=0)
 if g< -5e-6:return None,6,bins
 q[:,:2]*=(1+2e-12)/(1+g)
 return q,r.status,bins
def fmt(q,n):
 return 'id,n,square_id,x,y,angle\n'+''.join(f'{n*(n-1)//2+k},{n},{k},{x!r},{y!r},{a!r}\n' for k,(x,y,a) in enumerate(q.tolist()))
def cert(q,n,inc):
 s=fmt(q,n); raw=judge((n,s))[1]; trans=judge((n,transport(s)))[1]
 org=fmt(inc,n); x=judge((n,org))[1]; y=judge((n,transport(org)))[1]
 print('CERT',n,raw,trans,'vs',x,y)
 if raw is not None and trans is not None and max(raw,trans)<max(x,y):
  import gzip,base64
  print('CANDIDATE',n,base64.b64encode(gzip.compress(s.encode())).decode())
 return raw,trans

from collections import Counter
def test(n,start,limit):
 p,L0=group(n);inc=df[df.n==n][['x','y','angle']].values.copy()
 c,t,m,ds,Q,mask,near,bend=mkzip(p,12)
 U=np.zeros((len(p),2))
 for s in [1,-1]:
  ang=np.median(p[c==s,2]); vv=np.array([np.cos(ang),np.sin(ang)])
  if vv@t<0:vv*=-1
  U[c==s]=vv
 slots=np.flatnonzero(Q)
 slots=slots[np.argsort(p[slots,:2]@t)]
 stagger=np.zeros(len(p));stagger[slots]=(-1.)**np.arange(len(slots))
 signs=np.tanh((ds[1]-ds[0])/.75)
 schedule=[(0,0,0,0,False),
           (0.08,0,0,.018,False),(-0.08,0,0,-.018,False),
           (0.08,.07,0,0,True),(-0.08,-.07,0,0,True),
           (.04,.028,.0015,.028,True),(-.04,-.028,-.0015,-.028,True),
           (0,.035,-.003,.015,False),(0,-.035,.003,-.015,False),
           (.12,-.05,.009,.035,True),(-.12,.05,-.009,-.035,True),
           (.11,.06,.003,.031,False),(-.11,-.06,-.003,-.031,False)]
 stats={False:Counter(),True:Counter()}; mcount={False:[],True:[]}; seconds=Counter();pool={False:[],True:[]}
 for k,(phi,psi,th,dslot,fold) in enumerate(schedule):
  if time.monotonic()-start>limit:break
  q=p.copy()
  S=bend if fold else signs
  q[:,:2]+=near[:,None]*(phi*((c*1.)[:,None]*U+Q[:,None]*S[:,None]*t)+psi*((c-Q*S)[:,None]*m))
  q[:,:2]+=(stagger*dslot)[:,None]*t
  q[:,2]+=th*(S*Q+.15*c*near)
  for adaptive in [k%2==1,k%2==0]:
   t0=time.monotonic()
   res,s,bs=solve(p,q,L0,Q,mask,adaptive=adaptive,lim=.42)
   seconds[adaptive]+=time.monotonic()-t0
   stats[adaptive][s]+=1;mcount[adaptive].append(bs)
   if res is not None:
    w=extent(res)
    pool[adaptive].append((w,k,res))
    if w<L0-1e-9:
     print('gain',n,adaptive,k,L0-w)
     cert(res,n,inc)
 for adaptive in [False,True]:
  arr=sorted(pool[adaptive])
  best=arr[0][0] if arr else math.inf
  if arr and time.monotonic()-start<limit+3:
   q=arr[0][2]
   for trust in [.005,.001]:
    q=step(q,trust)
   w=extent(q)
   best=min(best,w)
   if w<L0-1e-9:
    print('gain_polished',n,adaptive,arr[0][1],L0-w)
    cert(q,n,inc)
  print('AB',n,'adaptive',adaptive,'stats',dict(stats[adaptive]),'exact_feasible',len(arr),'median_max_binary', np.median(mcount[adaptive]),max(mcount[adaptive],default=0),'best_over_inc',best-L0,'seconds',seconds[adaptive])
start=time.monotonic()
for n,budget in [(449,17),(602,37)]:
 test(n,start,budget)
print('TOTAL',time.monotonic()-start)

