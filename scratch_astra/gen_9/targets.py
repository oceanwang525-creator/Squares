import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import json,math
from run import best,load_incumbents
r=Path(ROOT); src=best()
_,L,_=load_incumbents(src)
ref=json.loads((r/'.public-merge-inputs/leader_ref.json').read_bytes())
rank=sorted((dict(n=n,side=x,ref=float(ref[str(n)]),dL=x-float(ref[str(n)]),score=(x-float(ref[str(n)]))/math.sqrt(n)) for n,x in L.items() if str(n) in ref and x>float(ref[str(n)])), key=lambda z:z['score'],reverse=True)
all_gap=sum(x['score'] for x in rank); head=rank[:60]; covered=sum(x['score'] for x in head)
out=dict(baseline=src.name,all_gap=all_gap,top60_gap=covered,fraction=covered/all_gap,top60=head,lead_groups=sum(1 for n,x in L.items() if str(n) in ref and x<=float(ref[str(n)])+1e-10))
path=r/'scratch_astra/gen_9/targets.json';path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(dict(baseline=src.name,fraction=out['fraction'],head=head[:12],lead=out['lead_groups'])),flush=True)
