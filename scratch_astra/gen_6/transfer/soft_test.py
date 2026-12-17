import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import numpy as np,time,json,hashlib,math
from scipy.spatial import cKDTree
here=Path(__file__).resolve().parent
scope={'__file__':str(here/'sweep.py'),'__name__':'sweep_seed'}
s=(here/'sweep.py').read_text().rstrip();assert s.endswith('run()')
exec(compile(s[:-5],str(here/'sweep.py'),'exec'),scope)
p=scope['p']; book=scope['book']; norm=scope['norm']; geom=scope['geom']; _certify=scope['_certify']
from family_bricks import sat_max_overlap
from long_ipm import _alm_prepolish
from sqp_ipm_polish import ipm_exact_hessian_polish
def best_insert(q,L):
    """Screen geometry on a 0.065-spaced xy mesh at five orientation modes."""
    tree=cKDTree(q[:,:2]);sizes=[]; p0=np.linspace(.5,L-.5,math.ceil(L/.065));xx,yy=np.meshgrid(p0,p0)
    xy=np.column_stack((xx.ravel(),yy.ravel()))
    for chunk in np.array_split(xy,20):
      di,ii=tree.query(chunk,k=9,workers=1)
      other=q[ii]
      dx=chunk[:,None,0]-other[:,:,0];dy=chunk[:,None,1]-other[:,:,1]
      a=other[:,:,2];ca=np.cos(a);sa=np.sin(a);sep0=np.maximum(np.abs(dx*ca+dy*sa),np.abs(-dx*sa+dy*ca))
      for angle in (0.,-.125,.125,-.245,.245):
        c,s=np.cos(angle),np.sin(angle)
        gap=.5*(1+np.abs(np.cos(angle-a))+np.abs(np.sin(angle-a)))-np.maximum(sep0,np.maximum(np.abs(dx*c+dy*s),np.abs(-dx*s+dy*c)))
        wall=np.maximum(np.maximum(chunk[:,0]-.5*L,.5*L-chunk[:,0]),np.maximum(chunk[:,1]-.5*L,.5*L-chunk[:,1]))+.5*(abs(c)+abs(s))-.5*L
        val=np.maximum(wall,np.max(gap,axis=1))
        score=val+.25*np.sqrt(np.sum(np.maximum(gap,0)**2,axis=1))
        for j in np.argsort(score)[:5]:sizes.append((float(score[j]),float(val[j]),*chunk[j],angle))
    for x in sorted(sizes):
      yield x
def process(rec,deadline):
    n,donor,L=rec['n'],rec['donor'],rec['target']
    q0=scope['rotate'](p(donor),rec['angle']);a,b=geom(q0);kx,ky=rec['strip'];o=np.array(rec['origin'])
    w,h=L-kx,L-ky
    k=np.all((b-np.array([w,h])<=o+5e-12)&(a>=o-5e-12),axis=1)
    q=q0[k].copy();q[:,:2]-=o
    extra=[]
    for i in range(kx):extra.extend((w+.5+i*1.00000000002,.5+j*1.00000000002,0.) for j in range(int(L)))
    for j in range(ky):extra.extend((.5+i*1.00000000002,h+.5+j*1.00000000002,0.) for i in range(int(w)))
    if extra:q=np.vstack([q,extra])
    assert len(q)==n-1,(n,len(q))
    chosen=[]
    for score,ov,x,y,angle in best_insert(q,L):
        if any(math.hypot(x-a,y-b)<.40 for a,b,_ in chosen):continue
        chosen.append((x,y,angle))
        if len(chosen)>5 or time.monotonic()>deadline:break
        start=time.monotonic()
        seed=np.vstack([q,[x,y,angle]])
        out=_alm_prepolish(seed,L,outer_iters=7,inner_iters=80)
        ext=float(max(norm(out)[1]));f,v=ipm_exact_hessian_polish(out,max_iters=17,do_buckling=False)
        rec2={'n':n,'donor':donor,'soft_peak':ov, 'L_target':L,'ALM_extent':ext,'IPM_feasible_extent':float(f),'seconds':time.monotonic()-start,'xytheta':[x,y,angle]}
        if f<L:
            proof=_certify(book,n,v)
            if proof:
                data,cert=proof; path=here/f'soft-{n}-{hashlib.sha256(data.encode()).hexdigest()[:12]}.csv'
                path.write_bytes(data.encode());rec2['candidate']=path.name;rec2['cert']=cert
        print(json.dumps(rec2),flush=True)
        with (here/'soft.jsonl').open('a',encoding='utf8') as fp:fp.write(json.dumps(rec2)+'\n')
def run():
  deadline=time.monotonic()+27.
  items=[json.loads(s) for s in (here/'near.jsonl').read_text().splitlines()]
  for n0 in (877,654,860,918,936):
    if time.monotonic()>deadline:break
    for r in (r for r in items if r['n']==n0 and r['deficit']==1):
      process(r,deadline);break
if __name__=='__main__':run()
