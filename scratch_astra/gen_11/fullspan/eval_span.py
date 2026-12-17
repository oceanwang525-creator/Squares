import os,sys
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive']
import numpy as np
from pathlib import Path
from audit import center,signed_sat
import runner as r
from audit import graph,novelty,judge,_serialize
from catalog import d4
import time,json
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
import fullspan_fault_slip as fs
def main():
    book,get=r.incumbent()
    targets=json.loads((D.parent.parent/'gen_9/targets.json').read_text())['top60']
    docs=[]
    for n in list(map(int,sys.argv[1:])) or [int(t['n']) for t in targets[:20]]:
        q,L=center(get(n));t0=time.monotonic();T=L-.00060
        raw=fs.fullspan_seeds(q,T,21+n)
        t1=time.monotonic()
        c=fs.relax(q,T,135)
        op,oe=fs.quality(c,T)
        out=[]
        for i,(x,m,d) in enumerate(raw):
            hit=np.zeros(n,dtype=bool);hit[d['ids']]=True; axis=d['axis']
            wr=fs._swap(q) if axis else q
            assert np.array_equal(fs._hits(wr,*d['line']),hit)
            assert fs.quality(x[hit],T)[0]<1.e-9 and len(q)==len(x)==n
            z=fs.relax(x,T,135);p,e=fs.quality(z,T)
            changed=abs(fs._wrap(z[hit,2]-q[hit,2]))>.045
            a=dict(n=n,source=book.name,inc=L,target=T,controlPeak=op,controlE=oe,retained=int(changed.sum()),peak=p,energy=e,d4=d4(z,q)[0],edges=len(graph(z)^graph(q)),**d)
            if p<2e-5:
                restored=z.copy()
                restored[:,:2]*=(1+2e-13)/(1-p)
                a['raw']=judge((n,_serialize(restored)))[1]
                a['raw_deficit']=float(a['raw'])-L if a['raw'] else None
                if a['raw'] and float(a['raw'])<L:
                    (D/f'candidate{n}-{i}.csv').write_bytes(_serialize(restored).encode('utf-8'))
            out.append((a,z,m,x));docs.append(a)
        out.sort(key=lambda r:(r[0]['d4']<.04,r[0]['energy']))
        if out:
            A,Q,M,P=zip(*out)
            np.savez(D/f'fault{n}.npz',Q=Q,L=np.full(len(Q),T),masks=M,orig=P,tags=[f'{n}:{a["axis"]}:{a["line"][1]}' for a in A])
        print(n,len(raw),round(t1-t0,3),round(time.monotonic()-t0,2),'ctrl',round(op,7), 'best',[(round(a['peak'],7),round(a['d4'],4),a['retained'],a['orth']) for a,_,_,_ in out],flush=True)
        (D/'results.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in docs))
    print('Finished',len(docs),'proxy',sum(a['peak']<a['controlPeak'] and a['energy']<a['controlE'] for a in docs),'geometry',sum(a['d4']>.04 for a in docs),flush=True)
    assert 'gpu_runtime' not in sys.modules
if __name__=='__main__':main()

