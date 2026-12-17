import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
from decimal import Decimal as D
import hashlib,json
import numpy as np
from run import best
from score_union import judge,split,transport,header,key
from corner_soc import _serialize
st=Path(__file__).resolve().parent
s=json.loads((st/'summary.json').read_text())
ns={row['n']:row for row in s['rows']}
p=best()
assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(p.with_suffix('.json').read_text())['sha256']
text=p.read_text(encoding='utf-8')
raw=split(text); ref=split(transport(text))
summary=dict(base=p.name,inputs=key(text),rows={},files={},allowed=[])
for arm in ('A','B'):
    blocks=raw.copy()
    for n in ns:
        with np.load(st/f'paired{n}{arm}.npz',allow_pickle=False) as z:
            blocks[n-1]=_serialize(z['restored'])
    new=header+''.join(block[len(header):] for block in blocks)
    post=transport(new)
    parsed=split(post)
    assert len(parsed)==1000 and all(row==ref[n-1] for n,row in enumerate(parsed,1) if n not in ns)
    summary['files'][arm]={'raw':key(new),'transport':key(post)}
    for n,rec in ns.items():
        raw_score=judge((n,blocks[n-1]))[1]; xform=judge((n,parsed[n-1]))[1]
        assert raw_score is not None and xform is not None and raw_score==rec['arms'][arm]['raw']
        summary['rows'].setdefault(n,{})[arm]=[raw_score,xform]
for n,row in summary['rows'].items():
    delta=[D(b)-D(a) for a,b in zip(row['A'],row['B'])]
    print(n,'B-A raw/transport',*[str(t) for t in delta],flush=True)
    row['delta']=[str(t) for t in delta]
    if ns[n]['allow'] and max(delta)<=0:summary['allowed'].append(n)
assert s['allowed']==summary['allowed']
(st/'paired-dual.json').write_text(json.dumps(summary,indent=2))
print('DUAL_VALID',len(ns)*2,'allowed',summary['allowed'],'unrelated unchanged',1000-len(ns))

