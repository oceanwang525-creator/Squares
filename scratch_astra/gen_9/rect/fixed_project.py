import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
R=Path(ROOT)
H=R/'scratch_astra/gen_9/rect'
sys.path.append(str(H))
import json,math,numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from family_bricks import half_extent,rect_bbox,sat_max_overlap
import warnings
def fixed_project(p,w,h,rad=None,guard=1.12e-13,deadline=None):
    """Angle-exact minmax SAT LP. Unseen pair distance decreases <=sqrt(8)*rad."""
    q,W,H0=rect_bbox(p)
    n=len(q); f=max(W-w,H0-h)
    ov=sat_max_overlap(q)
    if rad is None:rad=max(1e-8, min(.03,2*(n+1)*max(1e-14,ov)))
    if ov>2.9*rad: return None
    ij=cKDTree(q[:,:2]).query_pairs(math.sqrt(2)+2.84*rad+1e-8,output_type='ndarray')
    i,j=ij.T
    t=q[:,2]; u=np.column_stack([np.cos(t),np.sin(t)])
    v=u[:,::-1]*[-1,1]
    axes=np.stack([u[i],v[i],u[j],v[j]],axis=1)
    d=q[j,:2]-q[i,:2]
    pr=np.einsum('mki,mi->mk',axes,d)
    k=np.argmax(abs(pr),axis=1); ii=np.arange(len(k))
    nvec=axes[ii,k]*np.sign(pr[ii,k,None])
    rel=t[i]-t[j]; sep=(1+abs(np.cos(rel))+abs(np.sin(rel)))/2
    gap=abs(pr[ii,k])-sep
    mask=(gap < 2.84*rad+guard+1e-12)
    i,j=i[mask],j[mask];nvec=nvec[mask];gap=gap[mask]
    m=len(gap)
    rows=[np.repeat(np.arange(m),4)]; cols=[np.column_stack((2*i,2*i+1,2*j,2*j+1)).ravel()]; values=[np.column_stack((nvec,-nvec)).ravel()]
    rhs=[(gap-guard)/rad]
    h0=half_extent(t)
    counter=m
    for a,base in enumerate((w,h)):
        for sign in [-1,1]:
            wall=(q[:,a]-h0) if sign==-1 else (base+f-q[:,a]-h0)
            ind=np.where(wall<3*rad+1e-10)[0]
            r=counter+np.arange(len(ind));counter+=len(ind)
            rows.append(r);cols.append(2*ind+a);values.append(np.full(len(ind),sign,dtype=float))
            if sign==1:
                rows.append(r); cols.append(np.full(len(ind),2*n)); values.append(-np.ones(len(ind)))
            rhs.append((wall[ind]-guard)/rad)
    A=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(counter,2*n+1)).tocsr()
    c=np.zeros(2*n+1);c[-1]=1
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options',OptimizeWarning)
        res=linprog(c,A_ub=A,b_ub=np.concatenate(rhs),bounds=(-1,1),method='highs-ds',options={'threads':1,'time_limit':.75,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    if not res.success:return None
    q[:,:2]+=res.x[:-1].reshape(-1,2)*rad
    q,W,H0=rect_bbox(q)
    if sat_max_overlap(q)>-1e-13:return None
    return q,max(W-w,H0-h)
