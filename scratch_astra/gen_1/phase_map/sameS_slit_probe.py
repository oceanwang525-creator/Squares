import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import numpy as np, math
from pathlib import Path
data=np.loadtxt(Path(ROOT)/'optimized-22.065097071689993.csv',delimiter=',',skiprows=1,usecols=(3,4,5))
def cut_options(p,d,target):
 r=(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))*.5
 a=p[:,d]-r;b=p[:,d]+r
 C=b.max()-a.min()-target-1.e-10
 if C<=0:return [(0,0.,0)]
 e=5.e-12
 t=np.clip(np.r_[b+e,a-C-e,a.min(),b.max()-C],a.min(),b.max()-C)
 pms={}
 for z in t:
  rm=(b>z+1e-11)&(a<z+C-1e-11)
  m=int.from_bytes(np.packbits(rm,bitorder='little').tobytes(),'little')
  pms[m]=min(z,pms.get(m,z))
 return sorted([(m.bit_count(),z,m) for m,z in pms.items()]),C
def run(n,target):
 p=data[n*(n-1)//2:n*(n+1)//2].copy()
 L0=np.max((p[:,:2]+(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))[:,None]/2).max(0)-(p[:,:2]-(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))[:,None]/2).min(0))
 a=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
 t=int.from_bytes(np.packbits(abs(a)>.035,bitorder='little').tobytes(),'little')
 X,Cx=cut_options(p,0,target);Y,Cy=cut_options(p,1,target)
 B=(n,n); R=(n,n); arg=None; art=None
 for dx,x,ix in X:
  if dx>B[0]:break
  for dy,y,iy in Y:
   if dy>B[0]:break
   k=ix|iy
   loss=k.bit_count();dt=(k&t).bit_count()
   if (loss,dt)<B:B=(loss,dt);arg=(x,y)
 for dx,x,ix in X:
  if ix&t:continue
  if dx>=R[0]:break
  for dy,y,iy in Y:
   if iy&t or dy>=R[0]:continue
   loss=(ix|iy).bit_count()
   if (loss,0)<R:R=(loss,0);art=(x,y)
 if arg is not None:
  from merge_contact_opt import contacts,extent
  x,y=arg; rr=(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))*.5
  q=p[~(((p[:,0]+rr>x+1e-11)&(p[:,0]-rr<x+Cx-1e-11))|((p[:,1]+rr>y+1e-11)&(p[:,1]-rr<y+Cy-1e-11)))].copy()
  q[q[:,0]>x,0]-=Cx; q[q[:,1]>y,1]-=Cy
  gap=contacts(q)[4].min(initial=0)
  print('retained',len(q),'extent',extent(q),'minSATgap',gap)
 print(n, 'Lsrc',L0,'Ltar',target,'events',len(X),len(Y),'span_removed',Cx,Cy,'kept',n-B[0],'tiltRemoved',B[1],'arg',arg,'keepEqualTilt',n-R[0], 'argtilt',art)
for n in [861,920]:
 for L in [28.8200752533851,28.8100608]:
  run(n,L)
