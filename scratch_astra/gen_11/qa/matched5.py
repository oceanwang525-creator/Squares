import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import importlib.util as util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np, time, json, math
from decimal import Decimal as D
import corner_soc,corner_soc_sparse
from corner_soc import _box,_serialize,_certify,sat_max_overlap
from run import best,_init_v16_lp,judge,split,transport
HERE=Path(__file__).resolve().parent
GEN10=HERE.parent.parent/'gen_10'
spec=util.spec_from_file_location('capped_soc',HERE.parent/'soc'/'corner_soc_sparse.py')
v17=util.module_from_spec(spec)
spec.loader.exec_module(v17)
v16=corner_soc_sparse
assert Path(v16.__file__).parent.name=='.public-merge-inputs'
cases=['stonesgpu/post-636-1B','stonesgpu/post-582-0B','stonesgpu/post-401-0B','post/post-wave1-758-3','post/post-wave1-989-old-2']
def one(job):
    path,arm,book,budget,code=job
    q0=np.load(GEN10/(path+'.npz'),allow_pickle=False)['q'][0]; q=q0.copy()
    _init_v16_lp(); corner_soc.MARGIN=D(0)
    n=len(q); pfx=f'{code}-{n}-{arm}'
    raw=judge((n,_serialize(q)))[1]
    assert raw is not None,(n,raw)
    info={}
    kwargs=dict(budget=budget,steps=10,trace=info,cancelled=lambda: (HERE/'STOP_SOC.txt').exists())
    finish=abs(float(_box(q)[1])-float(judge((n,split(book.read_text())[n-1]))[1]))<2e-5; controls=dict(steps=32 if finish else 16,initial_radius=.00035,max_rad=.0012,finish=finish,gain_tol=1e-13 if finish else None,min_rad=1e-8 if finish else None)
    if arm=='B':kwargs.update(controls)
    t=time.monotonic()
    out=(v16 if arm=='A' else v17).run_sparse_soc(q,**kwargs)
    assert np.array_equal(q,q0)
    if arm=='B':assert info['peak_rad']<=.0012
    if out is not None:
        assert out.shape==q.shape and np.isfinite(out).all() and sat_max_overlap(out)<0
    else:out=q
    dt=time.monotonic()-t
    raw2=judge((n,_serialize(out)))[1]
    assert raw2 is not None,(n,arm)
    txt=book.read_text()
    data=split(txt)
    inc=judge((n,data[n-1]))[1]
    item=dict(n=n,path=path,arm=arm,id=pfx,raw0=raw,raw=raw2,inc=inc,deficit=float(D(raw2)-D(inc)),gain=float(D(raw)-D(raw2)),seconds=dt,info=info)
    np.savez(HERE/(pfx+'.npz'),q=out[None],deficit=[item['deficit']],source=['gen11/'+path])
    if D(raw2)<D(inc):
        win=_certify((data,split(transport(txt))),n,out)
        if win:
            (HERE/(pfx+'.csv')).write_bytes(win[0].encode('utf8'))
            item['proof']=win[1]
    (HERE/(pfx+'.json')).write_text(json.dumps(item,indent=2),encoding='utf8')
    return item
def check():
    z=np.asarray([[0.,0.,0.],[2.,0.,0.]])
    for kw in [dict(max_rad=-1.),dict(max_rad=float('nan')),dict(min_rad=.001,max_rad=.0003),dict(finish=3),dict(gain_tol=0.),dict(initial_radius=0.)]:
        try:v17.run_sparse_soc(z,**kw)
        except ValueError:pass
        else:raise AssertionError(kw)
    assert v17.run_sparse_soc(z,cancelled=lambda:True,finish=True,max_rad=.0012) is None
    x=np.asarray([[0.,0.,0.],[1.+1e-12,0.,0.]])
    assert v17._precision_clearance(x)[1]<_box(x)[1]+1e-14
    assert v17._precision_clearance(z)[1]<_box(z)[1]+1e-14
    # Default stage remains bit-equivalent on a cheap deterministic fixture.
    for f in (v16,v17):
        t={};u=f.run_sparse_soc(z.copy(),steps=5,budget=4.,trace=t)
        t.pop('seconds')
        if f is v16:old=u;old_t=t
        else:assert t==old_t and np.array_equal(u,old)
    print('CHECK PASS',flush=True)
if __name__=='__main__':
    _init_v16_lp();check()
    code=sys.argv[1] if len(sys.argv)>1 else 'ab1'
    jobs=[]
    for j,c in enumerate(cases):
        for arm in ('BA' if j%2==0 else 'AB'):
            jobs.append((c,arm,best(),5.,code))
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(one,job) for job in jobs]
        with (HERE/(code+'-summary.jsonl')).open('w') as f:
            for future in as_completed(futures):
                r=future.result()
                f.write(json.dumps(r)+'\n');f.flush()
                print(json.dumps(r),flush=True)
    print('FINISHED',len(jobs),flush=True)


