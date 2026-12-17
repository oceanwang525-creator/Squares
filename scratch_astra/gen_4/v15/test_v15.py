import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import json,hashlib,importlib.util
from run import best,verified
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
m=json.loads((here/'manifest.json').read_bytes())
for lab in ('corner_soc.py','corner_soc_sparse.py','v15.patch'):
    assert hashlib.sha256((here/lab).read_bytes()).hexdigest()==m[lab]
spec=importlib.util.spec_from_file_location('corner_soc',here/'corner_soc.py')
c=importlib.util.module_from_spec(spec);sys.modules['corner_soc']=c;spec.loader.exec_module(c)
from corner_soc_sparse import run_sparse_soc
q=np.array([[0.,0.,0.],[1.,0.,0.]])
assert run_sparse_soc(q,cancelled=lambda:True) is None
for kw in ({'budget':float('nan')},{'steps':49},{'engine':'x'}):
    try:run_sparse_soc(q,**kw)
    except ValueError:pass
    else:raise AssertionError('invalid option allowed')
p=best();verified(p)
c.run_soc(p,best,['1','4','--steps','1'])
c.run_soc(p,best,['1','4','--steps','1','--solver','ipm','--budget','0.5'])
print('PASS: staged validation only, both foreground CLI paths still default to no writes')

def deadline_proof():
    import corner_soc_sparse as ss
    from types import SimpleNamespace
    from unittest.mock import patch
    start=np.array([[.5,.5,0.],[2.5,.5,0.]])
    def simulated(stopped_at_second_lp):
        now=[0.]
        calls=[]
        def fake_lp(cost,A,b,bounds,method,options):
            limit=options['time_limit']
            calls.append((method,limit))
            x=np.zeros(len(cost))
            if len(calls)==1:
                now[0]+=.049
                x[3]=x[-1]=-1.  # shorten the two-piece toy, no collision
                return SimpleNamespace(success=True,x=x,fun=-1.,
                   ineqlin=SimpleNamespace(marginals=np.zeros(len(b))))
            now[0]+=limit  # Native deadline, with no clock jitter.
            return SimpleNamespace(success=False,x=None)
        tr={}
        with patch.object(ss,'time',SimpleNamespace(monotonic=lambda:now[0])),patch.object(ss,'linprog',fake_lp):
            out=ss.run_sparse_soc(start,budget=.1,steps=8,trace=tr,
              cancelled=lambda:stopped_at_second_lp and len(calls)>=2)
        assert len(calls)==2 and all(x[0]=='highs-ipm' for x in calls),calls
        assert abs(calls[1][1]-.051)<1e-12,calls
        assert tr['accepted']==1 and tr['expired'] and abs(tr['seconds']-.1)<1e-12,tr
        if stopped_at_second_lp:
            assert out is None
        else:
            assert out is not None and c._box(out)[1] < c._box(start)[1] - 3e-4
            assert c.sat_max_overlap(out) < 0.
    simulated(False)
    simulated(True)
    print('PASS: deterministic deadline preserves last feasible accepted result; STOP discards it')
deadline_proof()
