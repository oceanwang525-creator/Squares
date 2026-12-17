import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1";os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import hashlib,csv,io,itertools,json,time,math
import numpy as np
from pathlib import Path
from decimal import Decimal as D
from family_bricks import half_extent,sat_max_overlap
from corner_soc import _certify
from score_union import split,transport,judge
here=Path(__file__).resolve().parent
root=Path(ROOT)
src=root/'optimized-22.065078151074303.csv'
if not src.exists():
    from run import best
    src=best()
raw=src.read_bytes();meta=json.loads(src.with_suffix('.json').read_bytes());assert hashlib.sha256(raw).hexdigest()==meta['sha256']
book=split(raw.decode()),split(transport(raw.decode()))
p=lambda n:np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(book[0][n-1]))])
def norm(q):
    r=half_extent(q[:,2])
    l=(q[:,:2]-r[:,None]).min(axis=0);u=(q[:,:2]+r[:,None]).max(axis=0)
    return q,u-l
def rotate(q,a):
    s,c=np.sin(a),np.cos(a)
    q=q.copy();q[:,:2]=q[:,:2]@np.array([[c,s],[-s,c]])
    q[:,2]+=a
    return q
def calc(a,b,w,h,required):
    """Exact maximum fully-contained rectangles over every x/y origin for fixed rotation."""
    low=b-np.array([w,h]); high=a
    eps=4.e-12
    best=(0,(0.,0.))
    xyz=np.unique(low[:,0])
    for x in xyz:
        ids=(low[:,0]<=x+eps)&(high[:,0]>=x-eps)
        if np.count_nonzero(ids)<=best[0]:continue
        s=low[ids,1];v=high[ids,1]
        count=np.searchsorted(np.sort(s),s+eps,side='right')-np.searchsorted(np.sort(v),s-eps,side='left')
        j=int(np.argmax(count))
        if int(count[j])>best[0]:
            best=int(count[j]),(float(x),float(s[j]))
        if best[0]>=required:
            # An explicit feasible witness suffices for any winning capacity >= n.
            break
    return best
def geom(q):
    r=half_extent(q[:,2])
    return q[:,:2]-r[:,None],q[:,:2]+r[:,None]
def canonical(q,L,n,kx,ky,o):
    wh=np.array([L-kx,L-ky])
    a,b=geom(q);ids=np.flatnonzero(np.all((b-wh<=np.array(o)+5e-12)&(a>=np.array(o)-5e-12),axis=1))
    x=q[ids].copy();x[:,:2]-=o
    spac=1.0+2e-11
    extra=[]
    for i in range(kx):
        extra.extend((wh[0]+.5+i*spac,.5+j*spac,0.) for j in range(int(L)))
    for j in range(ky):
        extra.extend((.5+i*spac,wh[1]+.5+j*spac,0.) for i in range(int(wh[0])))
    if extra:x=np.vstack([x,np.array(extra)])
    assert len(x)>=n
    if len(x)>n:
        # Delete true extreme-support pieces first; counts remain valid at any order.
        xx=x.copy()
        while len(xx)>n:
            lo,hi=geom(xx)
            ids=np.unique(np.r_[lo.argmin(axis=0),hi.argmax(axis=0)])
            idx=min(ids,key=lambda j:max(norm(np.delete(xx,j,axis=0))[1]))
            xx=np.delete(xx,idx,axis=0)
        x=xx
    for inflate in (4e-13,2e-12,1e-11,4e-11):
        y=x.copy();y[:,:2]*=1+inflate
        if sat_max_overlap(y)<=1.e-12:
            r=_certify(book,n,y)
            if r is not None:return r
    return None
def angles(q,m):
    aa=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    peak=[]
    for sign in (-1,1):
        v=aa[(sign*aa>.035)&(sign*aa<.73)]
        if len(v)>10:peak.append(-float(np.median(v)))
    if m in (0,1):
        return [0.,-.008,.008,-.022,.022,-.050,.050]+peak+[z+d for z in peak for d in (-.025,.025)]
    return peak
def run():
    start=time.monotonic(); docs=[]; shortlist=[]
    capacities={n:p(n) for n in range(450,1001)}
    sides={n:float(max(norm(z)[1])) for n,z in capacities.items()}
    # Probe adjacent and one/two-shell recipients before adding broad rotations.
    print('SOURCE',src.name,meta['scores'], flush=True)
    for it in range(3):
      for donor in (706,587,937,919):
        d=capacities[donor]
        for tilt in angles(d,it):
          if it==0 and tilt!=0:continue
          if it==1 and tilt==0:continue
          q=rotate(d,tilt);a,b=geom(q)
          if it==0:
            targets=sorted(n for n in range(max(450,donor-128),min(1000,donor+44)+1) if n!=donor)
          else:
            near={x[1] for x in shortlist if x[2]==donor and x[0]<=4}
            targets=sorted(near|{n for n in (donor-1,donor-2,donor-3,donor-(2*math.isqrt(donor)+1),donor+(2*math.isqrt(donor)+1)) if n in capacities})
          for n in targets:
            if time.monotonic()-start>76: return
            L=sides[n]-3.e-6
            for kx,ky in ((0,0),(1,0),(0,1),(1,1),(2,0),(0,2)):
                # A true arbitrary rectangle plus independent orth strips; tilt rotates the core only.
                extra=kx*int(L)+ky*int(L-kx)
                if n-extra>len(q):continue
                got,o=calc(a,b,L-kx,L-ky,n-extra)
                if (deficit:=n-extra-got)<=4:
                    rec=dict(deficit=deficit,n=n,donor=donor,angle=tilt,strip=[kx,ky],origin=o,target=L,crop_count=got,strip_count=extra)
                    shortlist.append((deficit,n,donor));docs.append(rec)
                    if deficit<=1:
                        with (here/'near.jsonl').open('a',encoding='utf8') as fp:fp.write(json.dumps(rec)+'\n')
                    if deficit<=0:
                        result=canonical(q,L,n,kx,ky,o)
                        if result:
                            txt,report=result;tag=hashlib.sha256(txt.encode()).hexdigest()[:12]
                            out=here/f'trial-{donor}-{n}-{tag}.csv'
                            out.write_bytes(txt.encode())
                            print('WIN',out.name,report,flush=True)
                            with (here/'wins.jsonl').open('a',encoding='utf8') as fp:fp.write(json.dumps(report|rec|{'file':out.name})+'\n')
          print('ANGLE_DONE',donor,tilt,len(targets),round(time.monotonic()-start,1),flush=True)
          (here/'shortlist.json').write_text(json.dumps(sorted(docs,key=lambda z:(z['deficit'],z['n'],z['donor']))[:200],indent=2),encoding='utf8')
run()
