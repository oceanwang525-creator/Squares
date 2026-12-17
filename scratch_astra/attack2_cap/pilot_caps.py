import os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from merge_contact_opt import geometry, extent, contacts, np
from itertools import islice
def get(n):
 with open('optimized-22.065097071689993.csv') as f:
  p=np.array([[float(v) for v in row.split(',')[3:]] for row in islice(f,1+n*(n-1)//2,1+n*(n+1)//2)])
 p[:,:2]-=(p[:,None,:2]+geometry(p)[1]).min((0,1))
 p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
 return p
a=get(730)
L=23.521139304206628
b=a[abs(a[:,2])>.1].copy()
b[:,0]-=1
def crop(a):
 r=(abs(np.cos(a[:,2]))+abs(np.sin(a[:,2])))/2
 return a[(a[:,:2].min(axis=1)>=r-1e-10)&(a[:,:2].max(axis=1)<=L-r+1e-10)]

from scipy.spatial import cKDTree
from itertools import combinations
def gap(p,q):
 d=p[:,:2]-q[:,:2]
 r=.5*(1+abs(np.cos(p[:,2]-q[:,2]))+abs(np.sin(p[:,2]-q[:,2])))
 def f(a):
  c=np.cos(a);s=np.sin(a)
  return np.maximum(abs(d[:,0]*c+d[:,1]*s),abs(d[:,0]*s-d[:,1]*c))
 return np.maximum(f(p[:,2]),f(q[:,2]))-r
def run(p,k,lo,hi,w=.05):
 xx=np.arange(lo,hi,w)
 yy=.5+np.arange(0.,3.5001,w)
 tt=[0,-.2,-.376,.135,.26,.325,.3761,.43,.476]
 if k:yy=L-yy
 g=np.stack(np.meshgrid(xx,yy,tt),axis=-1).reshape(-1,3)
 r=.5*(abs(np.sin(g[:,2]))+abs(np.cos(g[:,2])))
 g=g[(g[:,:2].min(1)>=r-1e-12)&(g[:,:2].max(1)<=L-r+1e-12)]
 coo=cKDTree(g[:,:2]).sparse_distance_matrix(cKDTree(p[:,:2]),1.415,output_type='coo_matrix');i,j=coo.row,coo.col
 v=gap(g[i],p[j])<-1e-10
 i=i[v];j=j[v]
 count=np.bincount(i,minlength=len(g))

 ix=np.flatnonzero(count<=4)
 order=np.argsort(i)
 mat=np.full((len(g),4),-1,dtype=int)
 ids,starts=np.unique(i[order],return_index=True)
 for k0 in range(4):
  ok=count[ids]>k0
  mat[ids[ok],k0]=j[order[starts[ok]+k0]]
 groups={}
 for ii in ix:groups.setdefault(tuple(sorted(set(mat[ii]) - {-1})),[]).append(ii)
 print('cap',k,'candidates',len(g),'by blockers',np.bincount(count)[:5],len(groups))
 def solve(arr,n):
  if len(arr)<n:return
  if n==1:return [arr[0]]
  # each coordinate bin has width .7, diameter <1 => at most one pose
  span=np.ptp(arr[:,:2],axis=0)
  if np.prod(1+np.floor(span/.7))<n:return
  j=np.argmax(span);xs=arr[:,j]
  if n==2:
   if np.linalg.norm(span)<1.:return
   od=np.argsort(xs)
   arr=arr[od]
   for a in range(len(arr)-1):
    ok=np.flatnonzero(gap(arr[a:a+1],arr[a+1:])>=-1e-10)
    if len(ok):return [arr[a],arr[a+1+ok[0]]]
   return
  bins=np.floor((arr[:,:2]-arr[:,:2].min(0))/.70).astype(int)
  ids=bins[:,0]*20+bins[:,1]
  u,c=np.unique(ids,return_counts=True)
  if len(u)<n:return
  ix=ids==u[c.argmin()]
  remain=arr[~ix]
  if len(u)>n:
   got=solve(remain,n)
   if got:return got
  for v in arr[ix]:
   rr=remain[gap(v[None,:],remain)>=-1e-10]
   got=solve(rr,n-1)
   if got:return [v]+got
 import time
 start=time.perf_counter()
 done=0
 for ig in sorted(groups,key=len):
  if time.perf_counter()-start>14:break
  sub=[]
  for ll in range(len(ig)+1):
   for g0 in combinations(ig,ll):sub+=groups.get(g0,[])
  add=solve(g[sub],len(ig)+1)
  done+=1
  if add:
   out=np.vstack((np.delete(p,list(ig),0),add))
   if contacts(out)[4].min()>-1e-9:
    print('replace',ig,add,len(out));return out
 print('searched',done,len(groups),round(time.perf_counter()-start,2))
 return p
p=crop(a-[1,0,0])
for k,lo,hi in ((1,.5,12.5),(0,3.5,16.5)):
 p=run(p,k,lo,hi,.05)
print(len(p),extent(p),contacts(p)[4].min())

if len(p)==530:
 from score_union import judge,transport,header
 from decimal import Decimal as D
 def textblock(q):
  return header+''.join(f'{140185+i},530,{i},{x!r},{y!r},{t!r}\n' for i,(x,y,t) in enumerate(q.tolist()))
 p[:,:2]*=(1+3e-12)/(1+min(0.,contacts(p)[4].min()))
 raw=textblock(p)
 s=[judge((530,v))[1] for v in (raw,transport(raw))]
 print('official',s)
 if all(v is not None for v in s) and max(map(D,s))<D('23.5231393032'):
  with open(os.path.join(ROOT,'scratch_astra','attack2_cap','trial530.csv'),'x',encoding='utf-8',newline='') as out:out.write(raw)

