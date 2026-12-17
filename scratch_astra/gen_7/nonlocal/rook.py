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
def wrap(a):return (a+np.pi/4)%(np.pi/2)-np.pi/4
def case(db,n):
 p,w,h=rect_bbox(db[n*(n-1)//2:n*(n+1)//2]);p[:,:2]-=[.5*w,.5*h]
 p[:,2]=wrap(p[:,2]);return p,max(w,h)
def grade(t,b,L):
 x=t[:,0,None]-b[:,:,0];y=t[:,1,None]-b[:,:,1]
 a=t[:,2,None];d=b[:,:,2]
 c=np.cos(a);s=np.sin(a);C=np.cos(d);S=np.sin(d)
 m=np.maximum.reduce([abs(x*c+y*s),abs(y*c-x*s),abs(x*C+y*S),abs(y*C-x*S)])
 o=np.maximum(0.,.5*(1+abs(np.cos(a-d))+abs(np.sin(a-d)))-m)
 wall=np.maximum(0.,abs(t[:,:2])+half_extent(t[:,2])[:,None]-L*.5)
 r=np.hstack((wall,o))
 return (r*r).sum(1)+.5*r.max(1)**2
def source(p,L,exact):
 tree=cKDTree(p[:,:2]); ix=tree.query(p[:,:2],k=min(10,len(p)))[1][:,1:]
 dif=abs(wrap(p[:,2,None]-p[ix,2]))
 local=np.sort(dif,axis=1)[:,:3].mean(1)
 d45=abs(np.abs(p[:,2])-np.pi/4)
 score=local+1.7*np.exp(-d45**2/.006)+.12*abs(p[:,2])
 ia=int(np.argmax(score)); ib=ia
 if exact:
    try:
     q=p.copy();q[:,:2]+=L/2
     z,cs,g,J,H,lam,*_=soc.dual(q,L,2.e-4)
     weights=np.maximum(lam[:len(cs[0])],0.)
     loads=np.bincount(np.r_[cs[0],cs[1]],np.tile(weights,2),minlength=len(p))
     ib=int(np.argmax(loads))
    except RuntimeError:pass
 return tree,dict(ia=ia,ib=ib,d45=int((d45<.01).sum()),deg=float(np.degrees(p[ia,2])),local=float(local[ia]))
def voids(p,L,tree):
 # Voronoi centers and their clipped half-unit wall intersections, plus nearest pairs at wall.
 pts=p[:,:2]; r=.5*L-.50
 v=Voronoi(pts).vertices; v=np.clip(v,-r,r)
 z=np.linspace(-r,r,int(4*L+1));u=np.full_like(z,r)
 v=np.vstack([v,np.c_[z,u],np.c_[z,-u],np.c_[u,z],np.c_[-u,z]])
 ds,_=tree.query(v)
 v=v[np.argsort(-ds)[:45]]
 a=np.abs(p[:,2]);a=a[a>.12];a=float(np.median(a)) if len(a) else .46
 ang=np.unique([0.,a,-a,.785398])
 t=np.column_stack([np.repeat(v,len(ang),axis=0),np.tile(ang,len(v))])
 b=p[tree.query(t[:,:2],k=min(12,len(p)))[1]]
 vals=grade(t,b,L)
 t=t[vals.argsort()[:30]];b=b[vals.argsort()[:30]]
 for step in [.10,.055,.026,.012,.006]:
    circ=np.array([[0.,0.,0.],[step,0,0],[0,step,0],[-step,0,0],[0,-step,0]])
    ts=t[:,None,:]+circ
    trial=grade(ts.reshape(-1,3),np.repeat(b,len(circ),axis=0),L).reshape(len(t),len(circ))
    t=ts[np.arange(len(t)),np.argmin(trial,1)]
 vals=grade(t,p[tree.query(t[:,:2],k=min(16,len(p)))[1]],L)
 return t[vals.argsort()],vals[vals.argsort()]
def relax(p,L,it):
 def obj(y):
    E,g=_joint_obj_grad(np.r_[y,L],100.,1e-7)
    return E-L,g[:-1]
 opt=minimize(obj,p.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':it,'maxcor':10,'ftol':1e-15,'gtol':1e-10})
 return opt.x.reshape(-1,3),float(opt.fun/50)
def viol(q,L):return max(float(sat_max_overlap(q)),float((abs(q[:,:2])+half_extent(q[:,2])[:,None]-L/2).max()))
def go(n,db,ref,full):
 p,inc=case(db,n)
 L=inc-min(.00065,max(.00005,(inc-ref)*.1))
 tree,rec=source(p,inc,full)
 rec.update(n=n,inc=inc,ref=ref,L=L)
 t,vals=voids(p,L,tree);records=[];raw=[];done=[]
 for i in dict.fromkeys([rec['ia'],rec['ib']]):
    cnt=0
    for b,v in zip(t,vals):
        ds=float(np.linalg.norm(b[:2]-p[i,:2]))
        if ds<3.05 or any(ix==i and np.linalg.norm(b-x)<.2 for ix,x in done):continue
        done.append((i,b))
        q=p.copy();q[i]=b
        raw.append(q);records.append(dict(i=i,B=b.tolist(),dist=ds,penalty=float(v),pre=viol(q,L)))
        cnt+=1
        if cnt>=(3 if full else 1):break
 if records:
    rec['records']=records
    if full:
        sols=[]
        for k,(a,q) in enumerate(zip(records,raw)):
            r,e=relax(q,L,95)
            a.update(post=viol(r,L),ss=e,dist_final=float(np.linalg.norm(r[a['i'],:2]-p[a['i'],:2])))
            sols.append(r)
        order=np.argsort([a['ss'] for a in records])
        A=np.stack(sols)[order]
        f=OUT/f'rook{n}.npz'
        np.savez(f.with_suffix('.tmp.npz'),Q=A,L=L,ref=ref,incumbent=inc,initial=np.stack(raw)[order])
        f.with_suffix('.tmp.npz').replace(f)
        print(n,rec['d45'],rec['deg'],records[order[0]],flush=True)
 return rec
def main():
 begin=time.monotonic()
 db=np.loadtxt(BASE,delimiter=',',skiprows=1,usecols=(3,4,5))
 ref=json.loads((Path(ROOT)/'.public-merge-inputs/leader_ref.json').read_text())
 nums=[]
 for n in range(3,1001):
    p,L=case(db,n)
    if str(n) in ref and L>ref[str(n)]+1.e-10:nums.append(n)
 print('laggers >1e-10',len(nums))
 direct=[449,636]
 rows={}
 for n in direct:
    rows[n]=go(n,db,ref[str(n)],True)
 for n in nums:
    if n not in rows: rows[n]=go(n,db,ref[str(n)],False)
 (OUT/'scan.json').write_text(json.dumps(list(rows.values()),indent=2))
 good=[r for n,r in rows.items() if n not in direct and 'records' in r]
 good.sort(key=lambda r:r['records'][0]['penalty'])
 print('scan',len(good),time.monotonic()-begin,[(r['n'],round(r['records'][0]['penalty'],6)) for r in good[:10]])
 for row in good[:8]:
    n=row['n']
    rows[n]=go(n,db,ref[str(n)],True)
 (OUT/'all.json').write_text(json.dumps(list(rows.values()),indent=2))
 print('done',time.monotonic()-begin)
if __name__=='__main__':main()

