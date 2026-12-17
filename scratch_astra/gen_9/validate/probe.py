import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\validate']
from audit import *
from corner_soc import _serialize
import warnings
from scipy.sparse import coo_matrix
from scipy.optimize import linprog, OptimizeWarning
from family_bricks import half_extent
def projected(q,r=.06):
    p,T=center(q);n=len(q)
    i,j=cKDTree(p[:,:2]).query_pairs(math.sqrt(2)*(1+2*r)+1e-7,output_type='ndarray').T
    m=len(i); u=p[i,:2]-p[j,:2]
    c,s=np.cos(q[:,2]),np.sin(q[:,2])
    N=np.stack([np.c_[c[i],s[i]],np.c_[-s[i],c[i]],np.c_[c[j],s[j]],np.c_[-s[j],c[j]]],axis=1)
    proj=np.einsum('iaj,ij->ia',N,u)
    k=np.argmax(np.abs(proj),axis=1)
    v=proj[np.arange(m),k]; a=N[np.arange(m),k]*np.where(v>=0,1,-1)[:,None]
    h=.5*(1+abs(c[i]*c[j]+s[i]*s[j])+abs(c[i]*s[j]-s[i]*c[j]))
    rows=[np.repeat(np.arange(m),4)];cols=[np.c_[2*i,2*i+1,2*j,2*j+1].ravel()];vals=[np.c_[-a,a].ravel()];rhs=[abs(v)-h-1.2e-11]
    z=half_extent(p[:,2]);ids=np.arange(n)
    for dim in (0,1):
        for sign in (-1,1):
            rows.append(np.repeat(m+ids,2));m+=n
            cols.append(np.c_[2*ids+dim,np.full(n,2*n)].ravel())
            vals.append(np.c_[np.full(n,sign),np.full(n,-.5)].ravel())
            rhs.append(.5*T-z-sign*p[:,dim]-1.2e-11)
    mat=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(m,2*n+1)).tocsr()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options',OptimizeWarning)
        lp=linprog(np.r_[np.zeros(2*n),1.],mat,np.concatenate(rhs),method='highs-ds',bounds=[(-r,r)]*(2*n)+[(None,None)],options=dict(threads=1,time_limit=2.0,primal_feasibility_tolerance=1e-10,dual_feasibility_tolerance=1e-10))
    if not lp.success:return None,dict(status=lp.status,message=lp.message)
    x=p.copy();x[:,:2]+=lp.x[:-1].reshape(n,2)
    _,_,ov=signed_sat(x)
    return x,dict(status=0,side=center(x)[1],nom=T,excess=lp.fun,max_pen=float(ov.max(initial=0)),blocked_pairs=int((ov>1e-10).sum()))
def main2():
    book=best();raw=split(book.read_bytes().decode('utf8'))
    out=[]
    for n in map(int,sys.argv[1:]):
        q0=np.asarray([[float(r[k]) for k in ['x','y','angle']] for r in csv.DictReader(io.StringIO(raw[n-1]))])
        _,inc=center(q0)
        path=G9/'motif'/f'motif{n}.npz'
        for label,q in list(arrays(path))[:3]:
            row=dict(n=n,arm=label,inc=inc,**novelty(q,q0))
            trial,v=projected(q);row.update(v)
            if trial is not None:
                row['dL_fixed']=inc-v['side']
                if row['dL_fixed']>.0002 and v['max_pen']<=1e-8:
                    row['proof']=full_check((raw,split(transport(book.read_bytes().decode('utf8')))),n,trial)
                    if row['proof'].get('threshold'):
                        (HERE/f'macro_{n}_{label}.csv').write_text(_serialize(trial),encoding='utf8')
            print(json.dumps(row),flush=True);out.append(row)
    (HERE/'axis_projection.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in out),encoding='utf8')
if __name__=='__main__':main2()
