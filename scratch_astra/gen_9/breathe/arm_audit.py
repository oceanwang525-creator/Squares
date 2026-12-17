import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']

from pathlib import Path
import json,csv
from collections import defaultdict
import numpy as np
D=Path(__file__).resolve().parent
def family(tag):
    for prefix,group in [('anchor/saw','g7_saw'), ('cross/','g6_period'), ('fixed/','g7_fixed'), ('anchor/','g7_anchor'), ('soft','g7_soft'), ('nonlocal/rook','g7_rook'), ('nonlocal/chain','g7_chain'), ('enum/zip','g9_zip'), ('enum/enum','g9_enum'), ('motif/','g9_motif'), ('chain/','g9_chain'), ('rect/','g9_rect')]:
        if tag.startswith(prefix):return group
    return tag.split('/')[0]
records=[]
for log in map(json.loads,(D/'gpu.jsonl').read_text().splitlines()):
    path=D/f"{log['tag']}-{log['n']}"
    with np.load(str(path)+'.npz',allow_pickle=False) as a, np.load(str(path)+'-old.npz',allow_pickle=False) as b:
        assert np.array_equal(a['source'],b['source'])
        tags=np.array(log['inputs'])
        assert np.array_equal(np.repeat(tags,2),a['source'])
        for i,tag in enumerate(tags):
            sl=slice(2*i,2*i+2)
            j=int(np.argmin(a['deficit'][sl]))+2*i
            k=int(np.argmin(b['deficit'][sl]))+2*i
            records.append(dict(wave=log['tag'],n=log['n'],family=family(tag),tag=tag,idx=j,idx_control=k,box=float(a['box'][j]),box_control=float(b['box'][k]),seam=int(a['active'][j]),breathing=float(a['deficit'][j]),control=float(b['deficit'][k]),improvement=float(b['deficit'][k]-a['deficit'][j])))
if not records:raise ValueError('no archives found')
with (D/'arms.csv').open('w',newline='',encoding='utf-8') as out:
    w=csv.DictWriter(out,fieldnames=list(records[0].keys()));w.writeheader();w.writerows(records)
summary={}
for f in sorted({r['family'] for r in records})+['all']:
    rr=[x for x in records if f=='all' or x['family']==f]
    a,b=np.array([[r['breathing'],r['control']] for r in rr]).T
    v=dict(slots=len(a),n=len(set(r['n'] for r in rr)),less=int(np.count_nonzero(a<b)),minB=float(a.min()),minC=float(b.min()),median_delta=float(np.median(a-b)),B_source=rr[np.argmin(a)]['tag'],C_source=rr[np.argmin(b)]['tag'])
    summary[f]=v
    print(f,v)
(D/'arm-summary.json').write_text(json.dumps(summary,indent=2))

