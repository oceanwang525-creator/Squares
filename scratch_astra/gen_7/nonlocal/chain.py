import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
import numpy as np,json,time
from scipy.optimize import minimize
from scipy.spatial import cKDTree,Voronoi
from pathlib import Path
from family_bricks import rect_bbox,sat_max_overlap,half_extent
from long_ipm import _joint_obj_grad
import soc
OUT=Path(__file__).parent
BASE=Path(ROOT)/'optimized-22.065064333777370.csv'

sys.path.insert(0,str(OUT))
from rook import *
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

def paths(p,source,tree):
 ii,jj=tree.query_pairs(1.49,output_type='ndarray').T
 u=p[jj,:2]-p[ii,:2]
 v=np.arctan2(u[:,1],u[:,0])
 d=np.linalg.norm(u,axis=1)
 w=1+1.9*abs(wrap(p[ii,2]-v))+1.9*abs(wrap(p[jj,2]-v))+.65*abs(wrap(p[ii,2]-p[jj,2]))
 G=csr_matrix((w,(ii,jj)),shape=(len(p),len(p)))
 return dijkstra(G,directed=False,indices=int(source),return_predecessors=True)
def chain(p,i,B,parent,rate):
 # Transfer the vacancy back toward the insert, varying front phase and local angles.
 j=parent
 q=p.copy()
 idx=np.array(j[1:])
 tgt=np.array(j[:-1])
 q[idx,:2]+=rate*(p[tgt,:2]-p[idx,:2])
 q[idx,2]+=rate*wrap(p[tgt,2]-p[idx,2])
 q[i]=B
 return q
def candidates(p,L,i,tree):
 costs,parents=paths(p,i,tree)
 t,vals=voids(p,L,tree)
 # Additional rook opportunities make the first/last step land on the same local channel.
 nx=tree.query(p[:,:2],k=6)[1][:,1:]
 vec=p[:,None,:2]-p[nx,:2]
 B=np.column_stack(((p[:,None,:2]+vec).reshape(-1,2),np.repeat(p[:,2],5)))
 ds=np.linalg.norm(B[:,:2]-p[i,:2],axis=1)
 good=(ds>3.50)&(ds<11.)&(np.abs(B[:,:2]).max(1)<L/2-.13)
 B=B[good]; near=tree.query(B[:,:2],k=10)[1]
 penalty=grade(B,p[near],L)
 T=np.vstack([B[np.argsort(penalty)[:45]],t])
 ranks=[]
 for b in T:
    if np.linalg.norm(p[i,:2]-b[:2])<3.1:continue
    if any(np.linalg.norm(b-c[3])<.22 for c in ranks):continue
    near=tree.query(b[:2],k=4)[1]
    for j in near:
       if not np.isfinite(costs[j]) or costs[j]>28:continue
       par=[j]
       while par[-1]!=i:par.append(parents[par[-1]])
       par.reverse()
       if len(par)<4:continue
       for r in (.27,.55,.82):
          q=chain(p,i,b,par,r)
          z=q[np.r_[i,par[1:]]]
          km=cKDTree(q[:,:2]).query(z[:,:2],k=12)[1][:,1:]
          sc=grade(z,q[km],L).sum()
          ranks.append((float(sc),par,r,b))
 return sorted(ranks,key=lambda x:x[0])
def main():
 db=np.loadtxt(BASE,delimiter=',',skiprows=1,usecols=(3,4,5))
 rmap={r['n']:r for r in json.loads((OUT/'all.json').read_text())}
 for n in [636,449,539,589,413,409,325]:
    if (Path(ROOT)/'STOP.txt').exists():break
    p,inc=case(db,n);r=rmap[n];L=r['L'];tree=cKDTree(p[:,:2]);i=r['ia']
    if n==325:L=inc-.000002
    cand=candidates(p,L,i,tree)
    out=[];qq=[];done=[]
    for sc,par,t,b in cand:
       if any(np.linalg.norm(b-x)<.25 for x in done):continue
       done.append(b.copy())
       q=chain(p,i,b,par,t);z,E=relax(q,L,132)
       X=p.copy();X[i]=b;Y,E0=relax(X,L,132)
       out.append(dict(n=n,src=i,path=list(map(int,par)),phase=t,target=b.tolist(),distance=float(np.linalg.norm(b[:2]-p[i,:2])),pre=viol(q,L),post=viol(z,L),ss=E,ss_direct=E0,post_direct=viol(Y,L),dist_final=float(np.linalg.norm(z[i,:2]-p[i,:2]))))
       qq.append(z)
       if len(qq)>=6:break
    if not out:continue
    order=np.argsort([q['ss'] for q in out])
    print('rookchain',n,'tested',len(out),'paired wins',sum(q['ss']<q['ss_direct'] for q in out),'best',out[order[0]])
    np.savez(OUT/f'chain{n}.npz',Q=np.stack(qq)[order],L=L,ref=r['ref'],incumbent=inc)
    with (OUT/'chain.jsonl').open('a') as f:
        for row in out:f.write(json.dumps(row)+'\n')
if __name__=='__main__':main()

