import os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
ROOT = r'd:\Square\Squares'
sys.path[:0] = [rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE))
from bench import *
import math, re
from family_bricks import BrickCatalog, d4_brick
from fault_dp_engine import FaultDPEngine
from run import best,load_incumbents
import corner_soc
from score_union import split,transport
from decimal import Decimal
src=best()
print('src',src)
gs,Ls,_=load_incumbents(src)
ref={int(n):float(x) for n,x in json.loads((Path(ROOT)/'.public-merge-inputs'/'leader_ref.json').read_text('utf8')).items()}
lag=sorted([n for n in Ls if n in ref and n>=100],key=lambda n:(ref[n]-Ls[n])/math.sqrt(n))[:50]
catalog=BrickCatalog()
assert catalog.load()
def patch(tag):
 for x in (HERE/(tag+'.jsonl')).read_text().splitlines():
  row=json.loads(x)
  key=tuple(row['key'])
  q=np.load(HERE/(row['name']+'.npy'))
  b=make_brick(*key,q,tag=row['name']+'r')
  if b and b['f']<catalog.by_shape[key][0]['f']-1e-11 and sat_max_overlap(q)<0:
   print('SHADOW ONLY',key,b['tag'],catalog.by_shape[key][0]['f'],b['f'])
   catalog.by_shape[key]=[b]+catalog.by_shape[key][:1]
def scan(tag,ns):
 dp=FaultDPEngine(catalog,K_max=1 if len(ns)<5 else 0)
 with (HERE/(tag+'_dp.jsonl')).open('w') as f:
  for n in ns:
   if (Path(ROOT)/'STOP.txt').exists():break
   m=math.isqrt(n)
   inc=Ls[n]
   cap=inc-m+(.001 if n==499 else 2e-7)
   if n==499 and tag!='base':cap=min(cap,.827162+1e-7)
   table,par,atoms=dp.solve_table(m,cap,exclude_wh=(m,m))
   for k in range(dp.K_max+1):
    a,_,tg=dp._reconstruct_node(k,m,m,1,1,cap,par,atoms)
    q,W,H=rect_bbox(a)
    x=dict(n=n,inc=inc,tag=tg,count=len(q),k=k,cap=cap,initial=max(W,H),overlap=sat_max_overlap(q))
    print(json.dumps(x),file=f,flush=True)
    if len(ns)<10: print(x)
    if len(q)==n and x['overlap']<1e-7 and tag not in ('base','scan'):
     q,L=clean(q,0,0)
     if L>inc+.0005:continue
     tr={}
     a2=run_sparse_soc(q,steps=16,budget=8,trace=tr)
     if a2 is not None:q,L=clean(a2,0,0)
     print('FULL',tag,n,k,tg,L-inc,tr)
     if L<inc-1e-13:
      text=src.read_text()
      corner_soc.MARGIN=Decimal('0')
      res=corner_soc._certify((split(text),split(transport(text))),n,q)
      if res:
       raw,info=res
       (HERE/('winner%d_%d.csv'%(n,k))).write_text(raw,encoding='utf8',newline='')
       print('WIN',info)
if __name__=='__main__':
 scan('base',[804,499])
 patch('ab')
 scan('shadow',[804,499])
 scan('scan',lag)

