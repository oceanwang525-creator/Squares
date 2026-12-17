import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive']
from pathlib import Path
from audit import novelty,center,split
from catalog import d4
import json, csv, io, numpy as np
from decimal import Decimal
from time import monotonic,sleep
HERE=Path(__file__).resolve().parent
raw=split((Path(ROOT)/'optimized-22.065063689631834.csv').read_text())
t=monotonic();rows=[]
for n in [582,636,401,758,989]:
    while not all((HERE/f'ab1-{n}-{a}.json').is_file() for a in 'AB') and monotonic()-t<72:sleep(1)
    a,b=[json.loads((HERE/f'ab1-{n}-{x}.json').read_text()) for x in 'AB']
    q=np.load(HERE/f'ab1-{n}-B.npz')['q'][0]
    y=center(np.asarray([[r[k] for k in ['x','y','angle']] for r in csv.DictReader(io.StringIO(raw[n-1]))],float))[0]
    x=center(q)[0]; d=d4(x,y)[0]
    rec=dict(n=n,D4=d,delta_b_minus_a=str(Decimal(b['raw'])-Decimal(a['raw'])),deficit=b['deficit'],accepted=b['info']['accepted'],peak=b['info']['peak_rad'],expired=b['info']['expired'],**novelty(x,y))
    rows.append(rec); print(json.dumps(rec),flush=True)
(HERE/'ab1-novelty.json').write_text(json.dumps(rows,indent=2))

