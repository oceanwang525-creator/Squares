import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps', rf'{ROOT}\scratch_astra\gen_2\profile']
from pathlib import Path
import numpy as np, math, time, csv, argparse, json
from scipy.spatial import cKDTree
import sawtooth as s
from merge_contact_opt import contacts,extent,geometry
from long_ipm import _alm_prepolish
from sqp_ipm_polish import ipm_exact_hessian_polish
from score_union import judge,transport
HERE=Path(__file__).resolve().parent

def center(q):
 q=q.copy();r=s.radius(q[:,2])[:,None]
 q[:,:2]-=.5*((q[:,:2]+r).max(0)+(q[:,:2]-r).min(0))
 return q

def evalp(q):
 q=center(q)
 gap=contacts(q)[4].min(initial=0);L=float(extent(q))
 q[:,:2]*=(1+3e-13)/(1+gap)
 return float(extent(q)),L,float(-gap),q

def persist(tag,q,n):
 raw='id,n,square_id,x,y,angle\n'+''.join(f'{n*(n-1)//2+k},{n},{k},{v[0]!r},{v[1]!r},{v[2]!r}\n' for k,v in enumerate(q.tolist()))
 (HERE/f'{tag}.csv').write_text(raw,encoding='utf-8',newline='\n')
 print("GROUP JUDGE",n,tag,judge((n,raw)),judge((n,transport(raw))),flush=True)

def edit(p,gs,t,L,Li,rng,reflow=True):
 q=p.copy();q[:,:2]=(p[:,:2]-Li/2)*(L/Li)+L/2
 for idx,(ids,ang) in enumerate(gs):
    theta,stretch,phase=t[idx]
    R=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
    A=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    # Lattice projections and tangent center. Compound re-pitching, not tip moves.
    core=p[ids,:2]; c=core.mean(0)
    h=(core-c)@R
    major=int(np.argmax(h.std(0))); minor=1-major
    biaxial=np.eye(2);biaxial[major,major]+=stretch;biaxial[minor,minor]-=stretch*.4
    biaxial[major,minor]=phase
    new=(h@biaxial)@R.T@A
    d=c*(L/Li)+(1-L/Li)*L/2
    q[ids,:2]=new+d
    q[ids,2]=s.wrap(p[ids,2]+theta)
    r=s.radius(q[ids,2])[:,None]
    lo=-np.min(q[ids,:2]-r,axis=0);hi=L-np.max(q[ids,:2]+r,axis=0)
    shift=np.where(lo<=hi,np.clip(0.,lo,hi),.5*(lo+hi))
    q[ids,:2]+=shift
 if reflow:
    _,budget,touched=s.rebuild(p,q,L,Li,rng)
    return q,touched,budget
 return q,0,0.

def params():
 # Deterministically pair coherent and opposing rotations; both rotate in some candidates.
 for i in range(12):
    size=[.30,.55,.83,1.16][i%4]
    sign=[(1,-1),(-1,1),(1,1),(-1,-1),(1,0),(0,1)][i%6]
    yield [(np.deg2rad(size*sg),(-1.)**(i+k)*(.0018+.0005*(i%4)),(-1.)**k*(.002+.002*(i%3))) for k,sg in enumerate(sign)]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=804);a=ap.parse_args()
 n=a.n;st=time.perf_counter()
 valid=[]
 for p in Path(ROOT).glob('optimized-*.csv'):
    j=p.with_suffix('.json')
    if j.exists() and json.loads(j.read_text(encoding='utf-8')).get('valid')==[1000,1000]:
        valid.append(p)
 f=min(valid,key=lambda f:float(f.stem[10:]))
 db=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))
 p=db[n*(n-1)//2:n*(n+1)//2].copy();p[:,2]=s.wrap(p[:,2])
 Li=float(extent(p));p[:,:2]-=(p[:,:2]-s.radius(p[:,2])[:,None]).min(0)
 print(n,'BASELINE',f.name,Li,flush=True)
 rng=np.random.default_rng(804332+n)
 records=[]
 seedrows=[]
 for ax in [0,1]:
    pp=s.swap(p) if ax else p
    G=s.grains(pp)
    print('grains',[(len(i),np.rad2deg(t))for i,t in G],flush=True)
    for k,t in enumerate([[(0.,0.,0.)]*2]+list(params())):
        L=Li-(.0005 if k%2 else .002)
        q,N,b=edit(pp,G,t,L,Li,rng)
        if ax:q=s.swap(q)
        pen=s.penalty(q,L)
        tag=f'a{ax}-k{k}'
        seedrows.append((pen[1],q,L,tag))
        print('SEED',tag,'reflow',N,'soft',b,'max+sumsq',pen,flush=True)
 # Matched no-topology control and raw exact same affine layouts before refill.
 chosen=sorted(seedrows,key=lambda r:r[0])
 order=[next(r for r in seedrows if r[-1]=='a0-k0'),next(r for r in seedrows if r[-1]=='a1-k0')]
 order.extend(x for x in chosen if not x[3].endswith('k0'))
 QS=np.stack([center(r[1]) for r in order])
 np.savez(HERE/f'grain{n}.npz',q=QS,L=Li-.001,tags=np.array([r[-1]for r in order]))
 for i, (_,q,L,tag) in enumerate(order):
    raw=evalp(q)
    q=center(q)
    t=_alm_prepolish(q,L,outer_iters=9,inner_iters=125)
    _,v=ipm_exact_hessian_polish(t,max_iters=38,do_buckling=True)
    safe,ex,over,seed=evalp(v)
    print('RESULT',tag,'raw',raw[:3],'ALM',evalp(t)[:3],'IPM',(safe,ex,over),'dL',safe-Li,'sec',round(time.perf_counter()-st,2),flush=True)
    if safe<Li-1e-9:persist(tag,seed,n)
    records.append(dict(tag=tag,raw=raw[:3],safe=safe,delta=safe-Li))
    if time.perf_counter()-st>48: break
 (HERE/f'diagnostic{n}.json').write_text(json.dumps(dict(baseline=f.name,inc=Li,trials=records),indent=2),encoding='utf-8')

if __name__=='__main__':main()
