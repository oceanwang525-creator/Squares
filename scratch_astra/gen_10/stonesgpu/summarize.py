import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_10\bridge',rf'{ROOT}\scratch_astra\gen_10\stonesgpu']
from pathlib import Path
import numpy as np
import time,json
import runner as r
from merge_contact_opt import extent
from prep import metrics,wrap,incumbent,mask
import strict as s
D=Path(ROOT)/"scratch_astra/gen_10/stonesgpu"
R=D.parent
r.GEN=D
s.D=D
from score_union import split,judge
from decimal import Decimal as Dec
results=[json.loads(p.read_text()) for p in D.glob('post-*.json') if p.name[5].isdigit()]
book,get=incumbent();old=split(book.read_text(encoding='utf8'))
denoms={n:Dec(judge((n,old[n-1]))[1]) for n in {r['n'] for r in results}}
A={};B={};wins=[]
for z in results:
    n,j=z['n'],z['j']
    if z['raw'] is not None:
        key=(n,j);z['delta_exact']=str(Dec(z['raw'])-denoms[n]);z['worthy']=z['retained']['d4_inc']>.04 and Dec(z['delta_exact'])<Dec('.00060')
        if Dec(z['delta_exact'])<0:wins.append([n,j,z['arm'],z['delta_exact']])
        (A if z['arm']=='A' else B)[key]=z
rows=[]
for k in sorted(set(A)&set(B)):
    a,b=A[k],B[k]
    print(k,a['src'],a['delta_exact'],b['delta_exact'],a['retained']['kept'],b['retained']['kept'],a['retained']['parent'])
    rows.append(dict(n=k[0],j=k[1],src=a['src'],A=a,B=b,preferB=Dec(b['delta_exact'])<Dec(a['delta_exact'])))
gp=[json.loads(r) for r in (D/'gpu.jsonl').read_text().splitlines()]
summary=dict(book=book.name,posts=len(results),pairs=len(rows),raw_valid=len(A)+len(B),win= wins,betterB=sum(r['preferB'] for r in rows),worthy=sum(r.get('worthy',False) for r in results),expired=sum(bool(r['soc'].get('expired')) for r in results),accepts=sum(r['soc'].get('accepted',0) for r in results),gpu_seconds=sum(r['seconds'] for r in gp),gpu_peak=gp[-1]['peak'])
print(json.dumps(summary),flush=True)
if len(rows)==14:(D/'summary.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))

