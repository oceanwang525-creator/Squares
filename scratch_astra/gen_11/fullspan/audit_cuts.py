import os,sys
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive']
import numpy as np
from pathlib import Path
from audit import center,signed_sat
import runner as r
import json,time
D=Path(__file__).resolve().parent;sys.path[:0]=[str(D),str(D.parent/'mincut')]
from backbone_mincut import analyze
from run import _init_v16_lp
_init_v16_lp()
rows=[json.loads(s) for s in (D/'results.jsonl').read_text().splitlines()]
book,get=r.incumbent()
for n in dict.fromkeys(row['n'] for row in rows):
    a=[z for z in rows if z['n']==n]
    q=get(n)
    b=analyze(q,budget=1.8)
    if b is None:
        print('unavailable',n,flush=True);continue
    for row in a:
        sx,sy=b.survives(row['ids'])
        row.update(axis_coverage=not ([sy,sx][row['axis']]),connected=list(b.connected),x=sx,y=sy,cutX=len(b.cut_x),cutY=len(b.cut_y),stationary=b.stationary,load=float(b.stress[row['ids']].sum()),main_cut=b.disrupts(row['ids']))
    print(n,b.connected,len(b.cut_x), len(b.cut_y),sum(z['main_cut'] for z in a),'/',len(a),[z['axis_coverage'] for z in a],flush=True)
    (D/'cuts.jsonl').write_text(''.join(json.dumps(z)+'\n' for z in rows))
print('Finished',sum(z.get('main_cut',False) for z in rows),len(rows))

