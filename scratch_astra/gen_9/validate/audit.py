import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from decimal import Decimal as D
import hashlib,json,math,csv,io,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from corner_soc import _serialize
from family_bricks import rect_bbox
from score_union import header,split,transport,judge
from run import best
R=Path(ROOT); HERE=Path(__file__).resolve().parent
G7=R/'scratch_astra/gen_7'; G9=HERE.parent
def center(q):
    x,w,h=rect_bbox(q); x[:,:2]-=.5*np.array([w,h]);return x,max(w,h)
def signed_sat(p):
    # For a unit square, circumdiameter sqrt(2); 1.48 includes all pairs
    # within signed SAT gap 0.015 of a contact (incl. diagonals).
    i,j=cKDTree(p[:,:2]).query_pairs(1.48,output_type='ndarray').T
    dx,dy=(p[i,:2]-p[j,:2]).T
    c,s=np.cos(p[:,2]),np.sin(p[:,2])
    r=.5*(1.+abs(c[i]*c[j]+s[i]*s[j])+abs(c[i]*s[j]-s[i]*c[j]))
    ov=r-np.maximum.reduce([abs(dx*c[k]+dy*s[k]) for k in (i,j)]+[abs(dx*s[k]-dy*c[k]) for k in (i,j)])
    return i,j,ov
def feat(p):
    q=center(p)[0]
    return np.c_[q[:,:2],.25*np.cos(4*q[:,2]),.25*np.sin(4*q[:,2])]
def graph(p):
    i,j,ov=signed_sat(p);use=ov>=-.015
    return set((len(p)*i[use]+j[use]).tolist())
def novelty(q,p):
    z=feat(q);y=feat(p)
    G=graph(p)
    best=(np.inf,None)
    for flip in (1,-1):
        for turn in range(4):
            x=z.copy();x[:,1]*=flip;x[:,3]*=flip
            for _ in range(turn):x[:,:2]=np.c_[-x[:,1],x[:,0]]
            C=cdist(y,x,'sqeuclidean')
            # Early rejection bound is permutation invariant. One-to-one then required.
            if C.min(1).mean()>best[0]+1e-12:continue
            _,cols=linear_sum_assignment(C)
            d=C[np.arange(len(cols)),cols];v=float(d.mean())
            if v<best[0]+1e-12:
                S=graph(q[cols])
                pair=(len(S^G)/max(1,len(S|G)),float(d.max()),len(S^G))
                if v<best[0]-1e-12 or pair<best[1]:
                    best=(v,pair)
    v,(jac,maxd,rewire)=best
    return dict(d4_rms=v**.5,d4_max=maxd**.5,edge_delta=rewire,edge_jaccard_distance=jac,same_pose=maxd<1e-16)
def full_check(base,n,q):
    raw=_serialize(q); a,b=base
    old0,old1=judge((n,a[n-1]))[1],judge((n,b[n-1]))[1]
    chk=judge((n,raw))[1]
    if chk is None:return dict(dual=False,reason='raw invalid')
    alt=a.copy();alt[n-1]=raw
    alt=split(transport(header+''.join(z[len(header):] for z in alt)))
    assert all(x==y for i,(x,y) in enumerate(zip(alt,b),1) if i!=n)
    checks=[chk,judge((n,transport(raw)))[1],judge((n,alt[n-1]))[1]]
    if None in checks:return dict(dual=False,reason='transport invalid')
    gains=[D(old0)-D(checks[0]),D(old1)-max(D(checks[1]),D(checks[2]))]
    return dict(dual=True,old=[old0,old1],after=checks,dL=[str(z) for z in gains],threshold=bool(min(gains)>=D('.0002')))
def arrays(path):
    with np.load(path,allow_pickle=False) as f:
        k=next((k for k in ('q','Q','P') if k in f),None)
        if not k:return
        z=np.asarray(f[k],float)
        if z.ndim==2:z=z[None]
        assert z.ndim==3 and z.shape[2]==3 and np.isfinite(z).all()
        for j,q in enumerate(z):
            tag=str(f['tags'][j]) if 'tags' in f else str(j)
            yield tag,q
def main():
    book=best(); data=book.read_bytes(); meta=json.loads(book.with_suffix('.json').read_bytes())
    assert hashlib.sha256(data).hexdigest()==meta['sha256'] and meta['valid']==[1000,1000]
    raw=split(data.decode('utf8')); base=None
    target=json.loads((G9/'targets.json').read_text())
    top={t['n'] for t in target['top60']}
    test_tag='seed' if len(sys.argv)<2 else 'adhoc'
    paths=list(sorted((G7/'anchor').glob('saw*.npz')))+[G7/'anchor/DK641.npz'] if test_tag=='seed' else [Path(f).resolve() for f in sys.argv[1:]]
    rng=np.random.default_rng(701)
    tested=set(); done=[]
    for path in paths:
        assert path.resolve().is_relative_to(R/'scratch_astra')
        for label,q in arrays(path):
            n=len(q);p=np.asarray([[r[k] for k in ['x','y','angle']] for r in csv.DictReader(io.StringIO(raw[n-1]))],float)
            assert len(p)==n
            if n not in tested:
                u=p[rng.permutation(n)].copy()
                u[:,0]*=-1.;u[:,2]=-u[:,2]+np.pi/2;u[:,:2]+=10.
                ctrl=novelty(u,p)
                assert ctrl['edge_delta']==0 and ctrl['same_pose'],ctrl
                tested.add(n)
            _,inc=center(p);_,L=center(q); i,j,ov=signed_sat(q)
            entry=dict(book=book.name,n=n,file=str(path.relative_to(R/'scratch_astra')),arm=label,top60=n in top,
                       side=L,inc=inc,dL_if_feasible=inc-L,max_pen=float(ov.max(initial=0)),
                       invalid_pairs=int((ov>1e-10).sum()),contact_ss=float((np.maximum(ov,0)**2).sum()),
                       **novelty(q,p))
            if entry['max_pen']>1e-8:
                entry['reason']='SAT collision'
            elif inc-L<.0002-1e-12:
                entry['reason']='below macro threshold'
            elif n not in top:
                entry['reason']='outside Top60'
            else:
                if base is None:base=(raw,split(transport(data.decode('utf8'))))
                entry['proof']=full_check(base,n,q)
                assert book==best() and hashlib.sha256(book.read_bytes()).hexdigest()==meta['sha256']
                entry['release_geometry_gate']=entry['proof'].get('threshold',False) and not entry['same_pose'] and entry['edge_delta']>0
            done.append(entry)
            print('%d %s %s: dL_nom=%.6g pen=%.6g graph_jac=%.4f rms=%.4f reason=%s'%(n,path.stem,label,inc-L,entry['max_pen'],entry['edge_jaccard_distance'],entry['d4_rms'],entry.get('reason',entry.get('proof'))))
    (HERE/(test_tag+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in done),encoding='utf8')
if __name__=='__main__':main()
