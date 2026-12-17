import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'D:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
from pathlib import Path
import hashlib, json
here=Path(ROOT)/'scratch_astra/gen_2/integration'
root=Path(ROOT)

import csv,io
from decimal import Decimal as D
import importlib.util
from tempfile import TemporaryDirectory
import numpy as np
from score_union import split,transport,judge
def load(name,fn):
    spec=importlib.util.spec_from_file_location(name,here/fn)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod
c=load('corner_soc','corner_soc.py')
m=json.loads((here/'manifest.json').read_text())
for name in ('run.py','corner_soc.py'):
    assert hashlib.sha256((here/name).read_bytes()).hexdigest()==m[name]
for a in [np.full((3,3),np.nan),np.zeros((2,3)),np.zeros((1,2)),np.zeros((0,3))]:
    try:c.corner_soc(a)
    except ValueError:pass
    else:raise AssertionError('invalid input accepted')
assert c.corner_soc(np.array([[0.,0.,0.]])) is None
assert c.corner_soc(np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])) is None
assert c.corner_soc(np.array([[0.,0.,0.],[1.,0.,0.]]),cancelled=lambda:True) is None
assert c.corner_soc(np.array([[0.,0.,0.],[1.,0.,0.]]),steps=1) is None
print('guard tests OK')
path=root/'optimized-22.065090033194635.csv'
raw=path.read_bytes()
assert hashlib.sha256(raw).hexdigest()==json.loads(path.with_suffix('.json').read_bytes())['sha256']
base=split(raw.decode()),split(transport(raw.decode()))
rows=lambda n:np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(base[0][n-1]))])
assert c._certify(base,449,rows(449)) is None
print('equal rejected')
for n in (449,341):
    x=rows(n);orig=x.copy()
    q=c.corner_soc(x)
    assert np.array_equal(x,orig)
    assert q is not None
    w=c._certify(base,n,q)
    assert w is not None,n
    data,report=w
    ref=(here.parent/'kkt'/f'trial_{n}_best.csv').read_text()
    print('n',n,'trial matches research',data==ref,'report',report)
    assert abs(D(judge((n,ref))[1])-D(report['candidate'][0]))<D('1e-11')
    with TemporaryDirectory(dir=here) as td:
        f=c._emit(Path(td),n,data)
        assert f.read_bytes()==data.encode() and c._emit(Path(td),n,data)==f
        assert list(Path(td).iterdir())==[f]
print('emission simulated under scratch only')
# Smoke-test patched CLI in-process without opening the production run.lock.
# No main(), no mutable production commands, --publish intentionally absent.
scope={'__file__':str(root/'run.py'),'__name__':'soc_smoke'}
exec(compile((here/'run.py').read_bytes(),str(here/'run.py'),'exec'),scope)
sys.argv=['run.py','soc','1','4','--steps','1']
scope['run']('soc')
print('v14 integration dry-run OK')
