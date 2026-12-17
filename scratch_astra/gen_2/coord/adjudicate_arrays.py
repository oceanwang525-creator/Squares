import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\coordinator']
import argparse,csv,hashlib,json,io
from pathlib import Path
from decimal import Decimal as D
import numpy as np
from score_union import split,transport,judge,key,mp,root,header
from family_bricks import sat_max_overlap
from verify_hotdrop import get_best,verify
def serialize(q):
    n=len(q); out=io.StringIO(newline='')
    w=csv.writer(out,lineterminator='\n'); out.write(header)
    w.writerows((n*(n-1)//2+i,n,i,*(repr(float(t)) for t in p)) for i,p in enumerate(q))
    return out.getvalue()
def bbox(q):
    r=(abs(np.sin(q[:,2]))+abs(np.cos(q[:,2])))/2
    return np.min(q[:,:2]-r[:,None],axis=0),np.max(q[:,:2]+r[:,None],axis=0)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('arrays',type=Path);ap.add_argument('--key',default='q');ap.add_argument('--top',type=int,default=16);ap.add_argument('--publish',action='store_true');args=ap.parse_args()
    a=args.arrays.resolve()
    dest=Path(ROOT)/'scratch_astra/gen_2/coord'
    with np.load(a,allow_pickle=False) as z:
        qs=z[args.key].astype(float)
    if qs.ndim==2: qs=qs[None,...]
    if qs.ndim!=3 or qs.shape[2]!=3 or not (1<=qs.shape[1]<=1000): raise ValueError(qs.shape)
    n=qs.shape[1];p,meta=get_best()
    raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==meta['sha256']
    raw=raw.decode('utf8');base=(split(raw)[n-1],split(transport(raw))[n-1]);old=[D(judge((n,b))[1]) for b in base]
    eligible=[]
    for i,q in enumerate(qs):
        if not np.isfinite(q).all(): continue
        lo,hi=bbox(q); span=float(max(hi-lo))
        if span>=float(min(old)):continue
        px=float(sat_max_overlap(q))
        if px>2e-9: continue
        eligible.append((span,px,i,q))
    saved=[]
    for span,px,i,q in sorted(eligible,key=lambda r:r[:3])[:args.top]:
        lo,hi=bbox(q);c=.5*(lo+hi)
        for g in (0.,2e-13,2e-12,1e-11,1e-10,8e-10):
            u=q.copy()
            u[:,:2]=(u[:,:2]-c)*(1+g)+.5*max(hi-lo)
            s=serialize(u)
            val=judge((n,s))[1]
            if not val or D(val)>=old[0]-D('1e-9'): continue
            val2=judge((n,transport(s)))[1]
            if not val2 or D(val2)>=old[1]-D('1e-9'): continue
            f=dest/f'trial-{a.stem}-{n}-{i}-{key(s)[:12]}.csv'
            f.write_text(s,encoding='utf8',newline='\n');saved.append((max(D(val),D(val2)),f))
            break
    print(json.dumps(dict(source=str(a),n=n,batch_size=len(qs),screened=len(eligible),shorter=len(saved),old=[str(x) for x in old])))
    if saved: verify(min(saved,key=lambda x:x[0])[1],args.publish)
if __name__=='__main__':main()

