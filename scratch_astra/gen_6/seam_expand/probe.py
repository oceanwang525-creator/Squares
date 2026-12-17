import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import importlib.util,pathlib,hashlib,json,time
here=pathlib.Path(__file__).resolve().parent
root=pathlib.Path(ROOT)
orig=here.parent/'seam/reinsert.py'
spec=importlib.util.spec_from_file_location('seam_ori',orig)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
mod.SRC=root/'optimized-22.065069244871364.csv';mod.OUT=here
b=mod.SRC.read_bytes()
m=json.loads(mod.SRC.with_suffix('.json').read_bytes())
assert m['valid']==[1000,1000] and hashlib.sha256(b).hexdigest()==m['sha256']
print('PINNED',mod.SRC.name,m['sha256'],'original script',hashlib.sha256(orig.read_bytes()).hexdigest(),flush=True)
raw=b.decode()
from score_union import judge,split,transport,header
from decimal import Decimal as D
base=(split(raw),split(transport(raw)))
for n in (341,499,636,451):
    start=time.process_time()
    try:
        q=mod.compute(n,raw,start+16.0)
        rec={'n':n,'comparison_budget_cpu_s':16.0,'wall_cutoff':'cooperative only',
             'note':'matched perturbation motifs and pose row order; inherited IPM eligibility uses looser threshold for reinsert arm; comparisons do not isolate equal polish',
             'records':len(q['arm_records']), 'source':q['source']}
        for arm in ('reinsert','fixed_center'):
            h=[x for x in q['arm_records'] if x['arm']==arm]
            rec[arm]=dict(best_side_gap=(min(-r['side_gain'] for r in h) if h else None),count=len(h))
        for _,fn in q['candidates']:
            if not fn:continue
            fresh=(here/fn).read_text()
            combo=base[0].copy();combo[n-1]=fresh
            pd_all=split(transport(header+''.join(s[len(header):] for s in combo)))
            assert all(a==b for i,(a,b) in enumerate(zip(pd_all,base[1]),1) if i!=n)
            vals=[judge((n,x))[1] for x in (fresh,transport(fresh),pd_all[n-1])]
            old=[D(judge((n,x[n-1]))[1]) for x in base]
            if any(v is None for v in vals):continue
            d=min(old[0]-D(vals[0]),old[1]-D(vals[1]),old[1]-D(vals[2]))
            if d>D('1e-9'):
                rec.setdefault('full_wins',[]).append(dict(path=fn,n=n,side_gain=str(d),layout_side=vals,score_gain=str(d/D(n).sqrt())))
    except Exception as exc:
        rec={'n':n,'error':repr(exc)}
    rec['cpu_s']=time.process_time()-start
    print('RESULT',json.dumps(rec),flush=True)
    with (here/'summary.jsonl').open('a',encoding='utf8') as fp:fp.write(json.dumps(rec)+'\n')
