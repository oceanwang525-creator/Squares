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
from postprocess import _init_v16_lp, retained, judge, _serialize, _certify, split, transport
from decimal import Decimal
import corner_soc,corner_soc_sparse
from types import ModuleType
def pilot():
    src=Path(corner_soc_sparse.__file__).read_text(encoding='utf8')
    swaps={"rad=min(.007,rad*":"rad=min(.00035,rad*",
           "1.5 if not is_fallback":"2.0 if not is_fallback",
           "if sol is None and engine == 'ipm' and still_time():":"if sol is None and engine == 'ipm' and still_time() and radius<0.:"}
    for k,v in swaps.items():
        assert src.count(k)==1
        src=src.replace(k,v)
    mod=ModuleType('capped') 
    exec(compile(src,'scratch_capped.py','exec'),mod.__dict__);mod.MARGIN=Decimal('0')
    return mod
def one(tag,arm):
    assert tag in ('758-0A','758-0B','758-1A','758-1B','989-0A','989-0B','989-1A','989-1B')
    base=json.loads((D/f'post-{tag}.json').read_text())
    assert base['soc']['expired'] and base['retained']['d4_inc']>.04 and base['final']<.00060
    with np.load(D/f'post-{tag}.npz') as z:q=z['q'][0]
    book,get=incumbent();n=len(q);p=get(n);inc=float(extent(p))
    with np.load(D/f'in{n}.npz') as z:parent=z['q'][base['j']]
    _init_v16_lp()
    corner_soc.MARGIN=corner_soc_sparse.MARGIN=Decimal('0')
    test=pilot() if arm=='capped' else corner_soc_sparse
    t={};stop=lambda:(D/'STOP_POST.txt').exists()
    v=test.run_sparse_soc(q,steps=36,budget=30.,initial_radius=.00035,engine='ipm',trace=t,cancelled=stop)
    if v is None:v=q
    v=r.pose(v)
    raw=judge((n,_serialize(v)))[1]
    res=dict(tag=tag,arm=arm,old=base['final'],final=float(extent(v))-inc,raw=raw,retained=retained(parent,p,v),soc=t)
    out=D/f'restart-{tag}-{arm}'
    if res['final']<1.e-10:
        text=book.read_text();proof=_certify((split(text),split(transport(text))),n,v)
        if proof:
            out.with_suffix('.csv').write_bytes(proof[0].encode('utf8'));res['proof']=proof[1]
    np.savez(out.with_suffix('.npz'),q=v[None],deficit=[res['final']],source=[base['src']])
    out.with_suffix('.json').write_text(json.dumps(res))
    return res
if __name__=='__main__':
    if len(sys.argv)==1:
        print('Compiled capped SOC variant',pilot().run_sparse_soc.__name__)
    else:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        with ProcessPoolExecutor(max_workers=4) as pool:
            for f in as_completed([pool.submit(one,tag,a) for tag in sys.argv[1:] for a in ('capped','control')]):
                print(json.dumps(f.result()),flush=True)

