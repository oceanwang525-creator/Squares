import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\scratch_astra\coordinator',rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
from time import perf_counter
import csv,io,json,numpy as np
from verify_hotdrop import get_best
from score_union import split,header
from merge_contact_opt import geometry,contacts,extent
here=Path(__file__).resolve().parent
frozen=json.loads((here/'gen1_baseline.json').read_text(encoding='utf8'))
root=Path(ROOT)
blocks=split((root/frozen['data']).read_text(encoding='utf8'))
by_n={x['n']:float(x['L']) for x in frozen['rows']}
def scan(a,b,L):
 # All square vertices inside the window iff the origin lies in the following rectangles.
 low=b-L;high=a
 eps=2e-13
 xs=np.r_[low[:,0],high[:,0]]
 ymin=np.min(low[:,1]);ymax=np.max(high[:,1])
 xa=(xs.min(),xs.max(),min(a[:,0]),max(b[:,0])-L)
 ya=(ymin,ymax,min(a[:,1]),max(b[:,1])-L)
 m0=max(np.count_nonzero(np.all((low<=p+eps)&(high>=p-eps),axis=1)) for x in xa for y in ya for p in (np.array([x,y]),))
 best=(0,None)
 for x in np.unique(low[:,0]):
    active=(low[:,0]<=x+eps)&(high[:,0]>=x-eps)
    base=low[active,1];end=high[active,1]
    if len(base)<max(1,best[0]):continue
    ys=np.sort(base);ends=np.sort(end)
    count=np.searchsorted(ys,ys+eps,side='right')-np.searchsorted(ends,ys-eps,side='left')
    j=int(np.argmax(count))
    if int(count[j])>best[0]:best=(int(count[j]),(float(x),float(ys[j])))
 return m0,best
def run():
 out=[]
 for n in [n for stratum in frozen["selected"].values() for n in stratum]:
    m=int(np.sqrt(n)); donor=min(1000,n+2*m+1); donor={804:861,303:339,401:530,530:730,785:842,903:962}.get(n,donor)
    t=perf_counter()
    rows=list(csv.DictReader(io.StringIO(blocks[donor-1])))
    p=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rows])
    corners=p[:,None,:2]+geometry(p)[1];a,b=corners.min(axis=1),corners.max(axis=1)
    L=by_n[n]-.002
    fixed,(bound,loc)=scan(a,b,L)
    rec=dict(n=n,donor=donor,L=L,anchored=int(fixed),exact_origin_capacity=bound,deficit=n-bound,seconds=round(perf_counter()-t,3))
    if bound>=n:
        q=np.flatnonzero(np.all(((b-L)<=np.array(loc)+2e-13)&(a>=np.array(loc)-2e-13),axis=1))[:n]
        assert len(q)==n
        raw=header+''.join(f"{n*(n-1)//2+i},{n},{i},{rows[k]['x']},{rows[k]['y']},{rows[k]['angle']}\n" for i,k in enumerate(q))
        fn=here/f'candidate-paired30-n{n}-from-{donor}.csv'
        with fn.open('x',newline='\n',encoding='utf8') as f:f.write(raw)
        rec['staged_geometric_candidate']=fn.name
    out.append(rec);print(json.dumps(rec),flush=True)
 with (here/'paired30_crop_xray.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
run()