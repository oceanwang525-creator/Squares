import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_7\anchor']
from pathlib import Path
from anchored import *
from scipy.optimize import minimize
from long_ipm import _joint_obj_grad
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

sys.path.insert(0,str(Path(__file__).parent))
from enumerate import gauge,relax
import json,sys
here=Path(__file__).parent
def zipper(n,L,i,theta,form):
    M=math.ceil(L); d=M-L
    a,b=np.indices((M,M)); t=a!=b
    x,y=a[t],b[t];N=len(x)
    lower=x>y
    p=np.c_[x+.5-d*lower,y+.5-d*(~lower),np.zeros(N)]
    k=N-n
    if k<0:return
    diag=abs(x-y)==1
    take=np.flatnonzero(diag)
    along=x[take]+y[take]
    if k>0:
        ord=np.argsort(along+(x[take]>y[take])*.1)
        if i%3==1:
            r=np.roll(ord, (i//2)%M)
            remove=take[r[np.floor(np.arange(k)*len(ord)/k).astype(int)]]
        elif i%3==2:
            rng=np.random.default_rng(i);remove=rng.choice(take,k,replace=False)
        else:
            remove=take[ord[np.floor(np.arange(k)*len(ord)/k).astype(int)]]
    else:remove=[]
    val=theta
    if form==0:p[take,2]=val
    if form==1:p[take,2]=val*np.sign(x[take]-y[take])
    if form==2:p[take,2]=val*(-1.)**x[take]
    if form==3:p[take,2]=val*(-1.)**(x[take]+y[take]//2)
    if form==4:p[take,2]=val*(x[take]>y[take])
    if form==5:p[take,2]=val*np.cos(along*.45)
    q=np.delete(p,remove,0)
    return q
def work(n,L):
    M=math.ceil(L); d=M-L
    if M*(M-1)<n:return
    arr=[]
    for i in range(12):
        theta=[math.atan(.5),math.atan(1/3),math.atan(.2),math.pi/4,.12,.035][i%6]
        p=zipper(n,L,i,theta,i%6)
        q=relax(p,L,150)
        a,b,m=gauge(q,L)
        seam=abs(q[:,0]-q[:,1])<3
        arr.append((a,b,i,q,seam,theta))
    arr.sort(key=lambda u:u[1]);arr=arr[:4]
    q=np.stack([row[3] for row in arr]);q[:,:,:2]-=.5*L
    np.savez(here/f'zip{n}.npz',Q=q,L=np.full(len(q),L),masks=np.stack([row[4] for row in arr]).astype(np.uint8),tags=[str(row[2]) for row in arr],energy=[row[1] for row in arr],peak=[row[0] for row in arr])
    print('zip',n,[(round(row[0],6),round(row[1],6),row[2]) for row in arr])
ref=json.loads((D/'leader_ref.json').read_bytes())
for n in [804,499,303,341,853,636,401,530,585,653,449,461,859,375,371,338,751,860,919,981,789,748]:
    work(n,ref[str(n)]+.001)
