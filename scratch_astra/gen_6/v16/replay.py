import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import argparse,hashlib,json,math,time,io
import pandas as pd,numpy as np
import corner_soc,corner_seam
from score_union import split,transport,judge
assert Path(corner_soc.__file__).resolve().parent==HERE
assert Path(corner_seam.__file__).resolve().parent==HERE
path=Path(ROOT)/'optimized-22.065078151074303.csv'
raw=path.read_bytes()
sidecar=json.loads(path.with_suffix('.json').read_text())
assert hashlib.sha256(raw).hexdigest()==sidecar['sha256'] and sidecar['valid']==[1000,1000]
base=split(raw.decode('utf8')),split(transport(raw.decode('utf8')))
def load(n):
 return pd.read_csv(io.StringIO(base[0][n-1]))[['x','y','angle']].to_numpy(copy=True)
records={}
for n in [449,602,853]:
    p=load(n);w=p.copy();t={};start=time.monotonic()
    q=corner_seam.run_seam(p,steps=4,budget=15.,trace=t)
    assert np.array_equal(p,w)
    cert=corner_soc._certify(base,n,q) if q is not None else None
    if n==449:assert cert is not None and min(map(float,cert[1]['score_gains']))>3e-6, (t,cert)
    if q is not None:assert cert is not None
    records[n]=dict(search=t,win=cert[1] if cert else None,wall=time.monotonic()-start)
    print(n,json.dumps(records[n]),flush=True)
    if cert:
        (HERE/f'replay-{n}.csv').write_bytes(cert[0].encode('utf8'))
def must_reject(p):
 try: corner_seam.run_seam(p)
 except ValueError:return
 raise AssertionError('not rejected')
must_reject(np.zeros((5,2)))
must_reject(np.full((5,3),np.nan))
must_reject(np.zeros((4,3)))
must_reject(np.ones((1001,3)))
must_reject(np.ones((5,3))*1e8)
assert corner_seam.run_seam(load(449),budget=.10,cancelled=lambda:True) is None
t0=time.monotonic();assert corner_seam.run_seam(load(449),budget=.10) is None
assert time.monotonic()-t0<1.5
assert corner_seam.run_seam(load(4)) is None
T=corner_soc._certify(base,449,load(449)); assert T is None
print('TESTS PASS: pinned full transport, malformed, objective, deadline, cancel, immutable, no regression',flush=True)
(HERE/'replay.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
