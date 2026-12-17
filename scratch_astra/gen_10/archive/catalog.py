import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\validate']
from audit import center,signed_sat,judge,split,G9,best,novelty
from corner_soc import _serialize
from scipy.spatial import cKDTree
import numpy as np
from pathlib import Path
from collections import defaultdict,Counter
from decimal import Decimal as D
import json,time,hashlib,csv,io
H=Path(__file__).resolve().parent
G10=H.parent
S=G9.parent
T=.04
budget=.00060
def atomic(name,b):
    p=H/name; t=p.with_suffix('.tmp'); t.write_bytes(b); os.replace(t,p)
def encode(x):
    return json.dumps(x,allow_nan=False,sort_keys=True)
def d4(p,q):
    # Same max-center nearest-neighbor as production but no sub-.025 early return.
    tree=cKDTree(q[:,:2]);xy=p[:,:2]
    variants=[xy[:,::s]*[a,b] for s in (1,-1) for a in (1,-1) for b in (1,-1)]
    d=[tree.query(v,k=1) for v in variants];i=int(np.argmin([x[0].max() for x in d]))
    dist,idx=d[i]
    if dist.max()<=T:assert len(set(idx))==len(p)
    return float(dist.max()),dist,idx,i
def scan(p):
    with np.load(p,allow_pickle=False) as f:
        key=next((k for k in ('Q','q','P') if k in f),None)
        if not key:return  # metadata-only NPZ is not a geometry seed
        Q=np.array(f[key],dtype=float).reshape(-1,*f[key].shape[-2:])
        lab=next((np.ravel(f[k]) for k in ('source','tags') if k in f),[''])
        ds=f['deficit'].ravel() if 'deficit' in f else None
        for i,u in enumerate(Q):
            yield i,u,str(lab[i%len(lab)]),float(ds[i]) if ds is not None else None
def read():
    book=best();data=book.read_bytes();sha=hashlib.sha256(data).hexdigest()
    meta=json.loads(book.with_suffix('.json').read_bytes())
    assert sha==meta['sha256'] and meta['valid']==[1000,1000]
    raw=split(data.decode('utf8'));incs={};rows=[];by=defaultdict(list);start=time.monotonic()
    paths=sorted(G9.glob('*/*.npz'))
    for s in sys.argv[1:]:
        assert Path(s).name==s and s not in ('.','..','archive')
        paths.extend(sorted(p for p in (G10/s).glob('*.npz') if not p.name.startswith('prep')))
    for path in paths:
        for i,x,src,old in scan(path):
            n=len(x);assert x.shape==(n,3) and np.isfinite(x).all()
            if n not in incs:
                incs[n]=center(np.asarray([[r[k] for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(raw[n-1]))],float))
            p,inc=incs[n]
            x,L=center(x);peak=float(signed_sat(x)[2].max(initial=0))
            row=dict(n=n,tag=f'{path.relative_to(S).as_posix()}:{i}',source=src,inc=inc,side=L,nominal=L-inc,peak=peak,source_deficit=old if old is not None and np.isfinite(old) else None)
            rows.append(row)
            if peak>=.1:row.update(state='outside_clearance');continue
            # Restoring by expansion at fixed angle is conservative, not a proof.
            q=x.copy()
            if peak>0:q[:,:2]*=(1+5e-14)/(1-peak)
            q,L=center(q);deficit=L-inc
            row['restored']=deficit
            if deficit>=budget:
                row.update(state='over_budget')
                if path.parent.name=='orthbridge':row.update(soft_d4=d4(x,p)[0])
                continue
            delta,dist,idx,op=d4(q,p)
            row.update(d4=delta,op=op)
            if delta<=T:row.update(state='incumbent_like');continue
            if len(set(idx))!=n:
                from scipy.spatial.distance import cdist
                from scipy.optimize import linear_sum_assignment
                s,a,b=[(s,a,b) for s in (1,-1) for a in (1,-1) for b in (1,-1)][op]
                cost=cdist(q[:,:2][:,::s]*[a,b],p[:,:2])
                _,idx=linear_sum_assignment(cost);dist=cost[np.arange(n),idx]
            # Core of changed neighborhood, then a local two-unit halo.
            core=dist>=max(.018,min(.065,delta*.33))
            mask=cKDTree(q[core,:2]).query(q[:,:2])[0]<=2.3
            by[n].append((deficit,row,q,mask,L))
    print('screened',len(rows),len(paths),{n:len(v) for n,v in by.items()},flush=True)
    manifest={};total=0
    for n in sorted(by,key=lambda n:(n not in (341,989,602,758,401,636),n)):
        accepted=[]
        old_side=D(judge((n,raw[n-1]))[1])
        for deficit,row,q,mask,L in sorted(by[n],key=lambda x:(x[0],x[1]['peak'],x[1]['tag'])):
            matches=[(d4(q,t[0])[0],t[-1]['tag']) for t in accepted]
            if matches and min(matches)[0]<=T:
                row.update(state='duplicate',distance=min(matches)[0],representative=min(matches)[1]);continue
            side=judge((n,_serialize(q)))[1]
            if side is None:
                q=q.copy()
                q[:,:2]*=1.+1.e-13
                q,L=center(q)
                side=judge((n,_serialize(q)))[1]
            if side is None:
                row.update(state='soft_unverified');continue
            gain=D(side)-old_side
            if gain>=D('.00060'):row.update(state='over_budget_official');continue
            delta=float(d4(q,incs[n][0])[0]);assert delta>T
            row.update(state='raw_only',raw=side,deficit=float(gain),official_deficit=str(gain),d4=delta,**novelty(q,incs[n][0]))
            check=q[::-1].copy();check[:,0]*=-1;check[:,2]*=-1;check[:,:2]+=[2,-3]
            assert d4(center(check)[0],q)[0]<1.e-10
            accepted.append((q,mask,L,row))
        if not accepted:continue
        Q,M,L,A=zip(*accepted);tag=f'pool{n}.npz'
        f=io.BytesIO()
        np.savez(f,Q=Q,masks=M,L=L,deficit=[r['deficit'] for r in A],d4=[r['d4'] for r in A],raw_ok=np.ones(len(Q),bool),tags=[r['tag'] for r in A],source=[r['source'] for r in A],book=book.name,sha256=sha)
        atomic(tag,f.getvalue())
        manifest[tag]=[r['tag'] for r in A];total+=len(A)
        print(tag,len(A),[(r['source'],round(r['deficit']*1e6,3),round(r['d4'],4)) for r in A],flush=True)
    summary=dict(book=book.name,sha256=sha,current=book==best(),files=len(paths),states=dict(Counter(r['state'] for r in rows)),elapsed=time.monotonic()-start,count=total,manifest=manifest)
    atomic('catalog.jsonl',''.join(encode(row)+'\n' for row in rows).encode())
    atomic('manifest.json',encode(summary).encode())
    print({k:v for k,v in summary.items() if k!='manifest'})
if __name__=='__main__':
    if sys.argv[1:]:
        H=H/('refresh-'+time.strftime('%Y%m%d-%H%M%S')); H.mkdir(exist_ok=False)
        print('output',H,flush=True)
    read()
    if sys.argv[1:]:
        sys.path.insert(0,str(G10/'archive'))
        import verify
        verify._serialize=_serialize
        verify.verify(H)


