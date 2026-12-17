import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
R=Path(ROOT)
H=R/'scratch_astra/gen_9/rect'
sys.path.append(str(H))
import json,math,numpy as np
old=R/'scratch_astra/gen_7/rect/rect_soc.py'
s=old.read_text(encoding='utf8')
a=s.index('    def _clearance(p):')
b=s.index('    p = np.asarray',a)
s=s[:a]+'''    from fixed_project import fixed_project
    def _clearance(p):
        out=fixed_project(p,w,h)
        if out is None:return p,math.inf
        return out

'''+s[b:]
s=s.replace('for _ in range(4):','for _ in range(8):').replace('ov<5e-14','ov<1e-15')
s=s.replace('    q,side=_clearance(p)\n    return q if','    q=p\n    return q if')
(H/'rect_soc9.py').write_text(s,encoding='utf8')
