import os,sys
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
ROOT=r"d:\Square\Squares"
sys.path[:0]=[rf"{ROOT}\.public-merge-inputs",ROOT,rf"{ROOT}\.cert-runtime",rf"{ROOT}\.optimization-deps",rf"{ROOT}\scratch_astra\gen_9\chain"]
from macro import *
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from corner_soc import _clearance,_serialize
from score_union import judge,transport
def lift(p,bnd=.12):
    n=len(p);i,j=cKDTree(p[:,:2]).query_pairs(1.415+2.829*bnd,output_type='ndarray').T
    a=p[i,2];b=p[j,2]
    theta=np.column_stack((a,a+np.pi/2,b,b+np.pi/2))
    dx,dy=(p[j,:2]-p[i,:2]).T
    C=np.cos(theta);S=np.sin(theta)
    w=dx[:,None]*C+dy[:,None]*S;k=np.argmax(abs(w),1)
    t=np.arange(len(i));val=w[t,k];sgn=np.where(val>=0,1.,-1.)
    x=C[t,k]*sgn;y=S[t,k]*sgn
    gap=abs(val)-.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
    rr=[np.repeat(t,4)];cc=[np.c_[2*i,2*i+1,2*j,2*j+1].ravel()]
    VV=[np.c_[x,y,-x,-y].ravel()];rhs=[gap-5e-12]
    he=half_extent(p[:,2]);idx=np.arange(n);count=len(i)
    for d in range(2):
        for g in (1,-1):
            rr.append(np.repeat(count+idx,2));cc.append(np.c_[2*idx+d,np.full(n,2*n)].ravel())
            VV.append(np.tile([float(g),-.5],n));rhs.append(-g*p[:,d]-he-2e-12)
            count+=n
    mat=coo_matrix((np.concatenate(VV),(np.concatenate(rr),np.concatenate(cc))),shape=(count,2*n+1)).tocsr()
    cost=np.zeros(2*n+1);cost[-1]=1.
    sol=linprog(cost,mat,np.concatenate(rhs),bounds=[(-bnd,bnd)]*(2*n)+[(np.sqrt(n),None)],method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10,'time_limit':1.})
    if not sol.success:return None,None
    q=p.copy();q[:,:2]+=sol.x[:-1].reshape(n,2)
    return _clearance(q)
def main():
    db=np.loadtxt(base,delimiter=",",skiprows=1,usecols=(3,4,5))
    rows=[json.loads(x) for x in (HERE/'trials.jsonl').read_text().splitlines()]
    picks={}
    for e in sorted(rows,key=lambda z:z['score']):picks.setdefault(e['n'],e)
    for n,rec in list(picks.items())[:16]:
        f=np.load(HERE/f'chain{n}.npz',allow_pickle=False);p,inc=case(db,n)
        h=HERE/f'hot{n}.npz'
        if h.is_file():q=np.load(h,allow_pickle=False)['Q'][0]
        else:q,_=relax(f['Q'][0],inc-.00075,245)
        sg=signatures(p,q)
        if sg['d4']<.07 or not sg['edge_change']:continue
        v,side=lift(q)
        if v is None:continue
        out=dict(n=n,inc=inc,side=side,dL=inc-side,**signatures(p,v))
        if out['dL']>.0002 and out['d4']>.07 and out['edge_change']>0:
            raw=_serialize(v);proof=[judge((n,x))[1] for x in [raw,transport(raw)]]
            if all(x is not None and float(x)<=inc-.0002 for x in proof):
                (HERE/f'lifted_{n}.csv').write_bytes(raw.encode('utf8'));out.update(proof=proof)
        print('LIFT',out,flush=True)
        with (HERE/'lift.jsonl').open('a') as fp:fp.write(json.dumps(out)+'\n')
if __name__=='__main__':main()