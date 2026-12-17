import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_11\surgery',rf'{ROOT}\scratch_astra\gen_11\mincut']
from abtest import *
from backbone_mincut import _route
class Bound:
    def __init__(self,z):
        q=z['q'];self.stress=z['stress'];self.cut_x=z['cut_x'];self.cut_y=z['cut_y']
        w,o,k,sg,_,wi,_,wt=tuple(z[f'c{i}'] for i in range(8));lp=z['lam'];n=len(q)
        m=len(w);good=lp[:m]>1.e-4
        th=q[w[good],2]+k[good]*np.pi/2
        normal=np.c_[np.cos(th),np.sin(th)]*sg[good,None]
        i=w[good];j=o[good]
        routes=[]
        for t in [0,1]:
            x=normal[:,t];pos=x>1.e-10;keep=abs(x)>1.e-10
            arcs=zip(np.where(pos,i,j)[keep],np.where(pos,j,i)[keep])
            a=wi[(wt==2*t)&(lp[m:]>1.e-4)]
            b=wi[(wt==2*t+1)&(lp[m:]>1.e-4)]
            routes.append(_route(n,arcs,a,b))
        self.routes=routes
        assert not self.survives(self.cut_x)[0] and not self.survives(self.cut_y)[1]
    def survives(self,idx):
        mask=0
        for j in idx:mask|=1<<int(j)
        return tuple(r.reaches(mask) for r in self.routes)
    def disrupts(self,ids):return any(a and not b for a,b in zip(self.survives([]),self.survives(ids)))
if __name__=='__main__':
    tic=time.perf_counter()
    paths=sorted((H.parent/'mincut').glob('*.npz'));rows=[]
    for f in paths:
        if not f.stem.startswith(('post','top','pool')):continue
        with np.load(f,allow_pickle=False) as z:
            if 'cut_x' not in z.files:continue
            q=z['q'];n=len(q);b=Bound(z)
        p,L=center(q)
        st=time.perf_counter()
        trials=propose(q,L-.0006,b,limit=4)
        ms=(time.perf_counter()-st)*1000.
        for v,m,r in trials:
            idx=np.flatnonzero(np.any(np.abs(p-v)>1.e-10,1))
            assert b.disrupts(idx) and not all(b.survives(idx))
            assert r['source_load']>1.e-4 and r['dest_load']<1.e-7 and m.shape==(n,)
            assert np.all(np.isfinite(v)) and len(v)==n
        entry=dict(cut=f.stem,n=n,t_ms=ms,parents=1,seeds=len(trials),cut_x=len(b.cut_x),cut_y=len(b.cut_y))
        rows.append(entry)
    (H/'replay.json').write_text(json.dumps(rows,indent=2))
    for key in ('post','top','pool'):
        r=[a for a in rows if a['cut'].startswith(key)]
        if not r:continue
        print(key,len(r),sum(a['seeds']>0 for a in r),sum(a['seeds'] for a in r),float(np.median([a['t_ms'] for a in r])),flush=True)
    print('elapsed',time.perf_counter()-tic)

