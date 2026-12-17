import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_10\post']
import json,hashlib
import numpy as np
from pathlib import Path
from decimal import Decimal as Dec
from corner_soc import _serialize
from post import put, D, G9, encode
plan=json.loads((D/'plan.json').read_bytes())
base=Path(plan['book'])
assert hashlib.sha256(base.read_bytes()).hexdigest()==json.loads(base.with_suffix('.json').read_bytes())['sha256']
reports=[]
for j in plan['plan']:
    p=D/('out-'+j['id']+'.json')
    if not p.is_file():continue
    z=json.loads(p.read_bytes())
    assert all(z[k]==j[k] for k in j)
    assert z['base']==base.name
    with np.load(G9/z['file'],allow_pickle=False) as f:
        assert f['deficit'].ravel()[j['k']]==z['deficit']
    with np.load(D/z['npz'],allow_pickle=False) as f:
        q=f['q'][0]
        assert q.shape==(z['n'],3) and _serialize(q).encode('utf8')==(D/z['csv']).read_bytes()
        assert np.isfinite(q).all()
    assert z['raw'] is not None and float(Dec(z['raw'])-Dec(z['old']))==z['final']
    assert z['winner']==(z['final']<0)
    assert z['cfg']==dict(steps=32 if z['n']>=500 else 40,budget=25. if z['n']>=500 else 35.,initial_radius=.00035)
    reports.append(z)
out=[]
def stats(ds):
    return dict(checked=len(ds),raw_winners=[(z['id'],-z['final']) for z in ds if z['winner']],accepted=sum(z['soc']['accepted'] for z in ds),expired=[z['id'] for z in ds if z['soc']['expired']],zero_accepts=[z['id'] for z in ds if z['soc']['accepted']==0],failed_lp=sum(z['soc']['failures'] for z in ds),pre_seconds=sum(z['pre_seconds'] for z in ds),soc_seconds=sum(z['soc']['seconds'] for z in ds),time=sum(z['seconds'] for z in ds),deficit_lt_60e5=sum(z['final']<.0006 for z in ds))
for name,ds in [('arm_champions',[z for z in reports if z['priority']<2]),('adaptive',[z for z in reports if z['board'].startswith('pair')]),('all',reports)]:
    out.append(dict(label=name,**stats(ds)))
print('all selected',len(plan['plan']),'actual',len(reports),'unique',len({z['id'] for z in reports}),flush=True)
print(json.dumps(out),flush=True)
if len(reports)==len(plan['plan']):
    put('integrity.json',encode(out))
else:
    raise SystemExit(2)
