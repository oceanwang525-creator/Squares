import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment as assign
from scipy.spatial.distance import cdist
import runner as r
from pathlib import Path
here=Path(ROOT)/'scratch_astra/gen_2/openab'
def edges(u):
    i,j=cKDTree(u[:,:2]).query_pairs(1.416,output_type='ndarray').T
    d=u[i,:2]-u[j,:2];a=u[:,2];h=.5*(1+np.abs(np.cos(a[i]-a[j]))+np.abs(np.sin(a[i]-a[j])))
    gaps=np.maximum.reduce([np.abs(np.cos(a[k])*d[:,0]+np.sin(a[k])*d[:,1]) for k in (i,j)]+[np.abs(-np.sin(a[k])*d[:,0]+np.cos(a[k])*d[:,1]) for k in (i,j)])-h
    return set(zip(i[gaps<1e-7],j[gaps<1e-7]))
_,get=r.incumbent()
for n,k in [(804,24),(853,28)]:
    d=here/f'lane_{n}';seed=np.load(d/'raw.npz')['q'][k];soc=np.load(d/f'soc_{k}.npz')['q'];ref=get(n)
    for tag,y in [('raw',seed),('soc',soc)]:
        y=r.pose(y);i,j=assign(cdist(ref[:,:2],y[:,:2])); y=y[j]
        da=np.abs((ref[:,2]-y[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
        dp=np.linalg.norm(ref[:,:2]-y[:,:2],axis=1)
        x=edges(ref);z=edges(y)
        print(n,tag,'median_r,max_r',np.median(dp),dp.max(),'moved>.1',(dp>.1).sum(),'changed-anisotropic>.1',(da>.1).sum(),'maxda',da.max(),'contacts',len(x),len(z),'intersection',len(x&z),'new',len(z-x),'lost',len(x-z))

