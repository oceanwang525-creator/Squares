import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\coordinator']
from pathlib import Path
from decimal import Decimal as D
import math,json,csv,hashlib
from verify_hotdrop import get_best
from score_union import split,transport,judge,key,mp,root
p,meta=get_best()
raw=p.read_bytes()
assert hashlib.sha256(raw).hexdigest()==meta['sha256']
old=Path('scratch_astra/gen_1/coord/gen1_baseline.json')
cohort=json.loads(old.read_bytes())
modes=(split(raw.decode()),split(transport(raw.decode())))
h=hashlib.sha256((root/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py').read_bytes()).hexdigest()[:12]+'-'+mp.__version__
cache={}
for f in (root/('merge-metric-'+h+'.jsonl'),root/'.public-merge-inputs'/('checked-'+h+'.jsonl')):
   cache.update(json.loads(s) for s in f.read_text().splitlines() if s.strip())
assert [str(sum(D(cache[key(g)])/D(n).sqrt()-1 for n,g in enumerate(m,1))) for m in modes]==meta['scores']
selected={n for ns in cohort['selected'].values() for n in ns}
layout={}
for n in sorted(selected):
   layout[n]=[[key(m[n-1]),judge((n,m[n-1]))[1]] for m in modes]
   assert all(v==cache[k] for k,v in layout[n])
ref=json.loads((root/'.public-merge-inputs/leader_ref.json').read_bytes())
phase={int(r['n']):r for r in csv.DictReader(open('scratch_astra/gen_1/phase_map/phase_map.csv',newline='',encoding='utf8'))}
def gap(n):
   a=max(D(cache[key(m[n-1])]) for m in modes)
   return float((a-D(str(ref[str(n)])))/D(n).sqrt())
def features(n):
   r=phase[n];return int(r['m']),int(r['S']),float(r['mode_deg']),r['phase'],float(r['L_minus_m'])
doors=[]
explicit={804:861,303:339,401:530,785:842,530:730}
for n in sorted(phase,key=lambda n:-gap(n)):
   if gap(n)<=1e-6: continue
   m,s,a,ph,ell=features(n)
   options=[]
   for d in range(n+1,1001):
      md,sd,ad,phd,ed=features(d)
      if not 1<=md-m<=3: continue
      rank=abs(ed-ell)*2+(md-m-1)*.13+abs(s-sd)/max(8,2*m+1)+(ph!=phd)*.75+abs(ad-a)/20
      options.append((rank,d))
   ds=[d for _,d in sorted(options)[:5]]
   if n in explicit: ds=list(dict.fromkeys([explicit[n]]+ds))[:5]
   doors.append(dict(n=n,gap=gap(n),proposed_donors=ds,limit='Geometry compatibility prior only; neither cut fit nor count is proved.'))
out=dict(data=p.name,sha256=meta['sha256'],scores=meta['scores'],metric=h,cohort_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),selected=cohort['selected'],heldout=cohort['heldout'],dual=layout,donors=doors)
Path('scratch_astra/gen_2/coord/baseline.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
print(p.name,meta['scores'],'fresh dual judges',len(layout)*2,'donor targets',len(doors),'with suggested donors',sum(bool(x['proposed_donors']) for x in doors))

