import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
from importlib import util
from score_union import transport,split
from run import best
import numpy as np
ROOT=Path(ROOT);d=ROOT/'scratch_astra/gen_11/lp_integration'
for n in (582,989):
    spec=util.spec_from_file_location('staged_corner_soc',d/'corner_soc.py')
    m=util.module_from_spec(spec);spec.loader.exec_module(m)
    b=best().read_text(encoding='utf8')
    q=np.load(d.parent/f'soc/ab1-{n}-B.npz',allow_pickle=False)['q'][0]
    cert=m._certify((split(b),split(transport(b))),n,q,margin=0)
    assert cert and cert[1]['n']==n
    assert m._certify((split(b),split(transport(b))),n,q) is None
    for x in ('-1e-12','NaN'):
        try:m._certify(([],[]),n,q,margin=x)
        except ValueError:pass
        else:raise AssertionError('invalid margin accepted')
    print('v17 opt-in exact cert and legacy positive margin OK',n,flush=True)

