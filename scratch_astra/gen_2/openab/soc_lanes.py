import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_2\kkt']
import soc,runner as r,numpy as np,json,time
from pathlib import Path
from score_union import judge,transport,header
soc.OUT=Path(__file__).resolve().parent
base,get=r.incumbent()
print('Source:',base.name)
for n in [804,853]:
    d=soc.OUT/f'lane_{n}';q=np.load(d/'raw.npz')['q']
    rs=r.batchstats(q);L=float(r.extent(get(n)))
    print(n,'best SA-only',np.min(rs[:24,2])-L,'best direct',np.min(rs[24:,2])-L)
    trace=[];start=time.monotonic()
    for k in np.argsort(rs[:,2])[:3]:
        if time.monotonic()-start>25:break
        p0,s=soc.check(q[k]);rad=.0013;first=s;old=s
        for _ in range(8):
            t0=time.monotonic()
            try: p0,s,row=soc.soc_step(p0,s,rad)
            except RuntimeError as e:
                print('reject',n,k,str(e));break
            row.update(k=int(k),elapsed=time.monotonic()-t0,excess=s-L,step=_)
            trace.append(row)
            print(n,k,_,s-L,'elapsed',row['elapsed'],'accepted',row['accepted'])
            if s<L-1.e-9:
                soc.save(p0,L,f'k{k}_step{_}')
            if row['accepted']:
                rad=min(.008,rad*1.4*row['rate'])
                if row['gain']<1.e-10:break
            else:rad*=.05
            if rad<5e-7 or time.monotonic()-start>25:break
        soc.save(p0,L,f'lane{k}')
        np.savez(d/f'soc_{k}.npz',q=p0,L=L)
    (d/'soc_trace.json').write_text(json.dumps(dict(base=base.name,n=n,refL=L,sa=float(np.min(rs[:24,2])-L),direct=float(np.min(rs[24:,2])-L),trace=trace),indent=2))
