import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import numpy as np,math,json,time,ast
from scipy.spatial import cKDTree
from family_bricks import BrickCatalog, d4_brick, sat_max_overlap, sat_total_penalty, rect_bbox, half_extent
from merge_contact_opt import extent,geometry
from typing import Optional,Dict,List,Tuple
R=Path(ROOT); D=R/'.public-merge-inputs'; H=Path(__file__).resolve().parent
def extract(path,names):
    code=ast.parse(path.read_text(encoding='utf-8-sig'))
    defs=[d for d in code.body if isinstance(d,ast.FunctionDef) and d.name in names]
    assert len(defs)==len(names)
    exec(compile(ast.Module(defs,type_ignores=[]),str(path),'exec'),globals())
extract(D/'family_search.py',['_dominant_angle','_greedy_delete_overlaps','assemble_2b_diagkiss','gen_family2_lband'])
extract(R/'scratch_astra'/'gen_1'/'proto_profile'/'two_phase_ab.py',['forbidden','greedy'])
def data():
    src=min((p for p in R.glob('optimized-*.csv') if p.with_suffix('.json').exists() and json.loads(p.with_suffix('.json').read_text()).get('valid')==[1000,1000]),key=lambda p:float(p.stem[10:]))
    ref={int(k):float(v) for k,v in json.loads((D/'leader_ref.json').read_text()).items()}
    xy=np.loadtxt(src,delimiter=',',skiprows=1,usecols=(3,4,5))
    Ls={n:float(extent(xy[n*(n-1)//2:n*(n+1)//2])) for n in range(1,1001)}
    cat=BrickCatalog();assert cat.load()
    return src,ref,Ls,cat
def shape(cat,a):
    w,h,g=a
    b=cat.by_shape[min(w,h),max(w,h),g][0]
    return d4_brick(b,'T') if w>h else b
def metric(q,L):
    r=half_extent(q[:,2])[:,None]
    return [float(sat_total_penalty(q)),float(sat_max_overlap(q)),float(np.maximum(0.,abs(q[:,:2]-.5*L)+r-.5*L).max())]
def align(q,L):
    q,w,h=rect_bbox(q); q[:,:2]+=.5*np.array([L-w,L-h]);return q
def trial(n,a,b,ref,Ls,ct=0):
    m=math.isqrt(n); L0=m+max(a['f'],b['f']);Lmax=Ls[n]-.0003;Lmin=max(ref[n]-.003,L0)
    if Lmin>Lmax:return None
    base=assemble_2b_diagkiss(m,a,b,ct)
    if base is None:return None
    _,q0,mask0,_,tag=base
    B=[(align(q0,Lmax),Lmax,mask0,'control')]
    for k,L in enumerate([Lmax,(Lmin+Lmax)/2,Lmin]):
        _,q,mask,_,_=assemble_2b_diagkiss(m,a,b,ct,L_override=L)
        B.append((q,L,mask,'anchored%d'%k))
    return {'n':n,'tag':tag,'Linc':Ls[n],'Lref':ref[n],'L0':L0,'Llo':Lmin,'Lhi':Lmax},B
def save(meta,B,stem):
    n=meta['n']; P=np.stack([q for q,L,m,t in B]);ls=np.array([L for q,L,m,t in B]); masks=np.stack([m for q,L,m,t in B])
    assert np.all(np.isfinite(P)) and P.shape==(len(ls),n,3) and masks.shape==(len(ls),n)
    audits=[dict(L=L,tag=t,metric=metric(q,L)) for q,L,m,t in B]; meta={**meta,'audits':audits}
    assert max(a['metric'][2] for a in audits)<1e-5
    tmp=H/(stem+'.tmp.npz')
    np.savez(tmp,P=P,L=ls,masks=masks.astype(np.uint8),tags=np.asarray([t for q,L,m,t in B]),metrics=np.asarray([a['metric'] for a in audits]))
    tmp.replace(H/(stem+'.npz'));(H/(stem+'.json')).write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta))
if __name__=='__main__':
    src,ref,Ls,cat=data()
    print(src,len(cat.by_shape),sum(Ls[n]>ref[n]+1e-7 for n in Ls))
    for n,a,b in [(804,(8,20,10),(20,8,10)),(499,(7,16,7),(18,7,8))]:
        meta,B=trial(n,shape(cat,a),shape(cat,b),ref,Ls)
        save(meta,B,'seed%d'%n)

