import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import json,copy,uuid
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from ab_gate import *
ma,modes,sides,selected=files_and_freeze()
dst=here/('smoke-'+uuid.uuid4().hex[:8])
dst.mkdir()
def write(name,obj):
    p=dst/name
    with p.open('x',encoding='utf-8',newline='\n') as f:
        if isinstance(obj,dict): json.dump(obj,f)
        else: f.write(obj)
    return p
a=dict(baseline_manifest_sha256=manifest_hash,treatment='SYNTHETIC smoke A',
       engine_fingerprint='NO SOLVER, SMOKE ONLY',environment_fingerprint='identical smoke',
       budget_fingerprint='identical smoke',
       attempts=[dict(n=n,seed=2205,cpu_s=.125,gpu_s=0,state='no_candidate') for n in sorted(selected)])
b=copy.deepcopy(a);b['treatment']='SYNTHETIC smoke B'; b['attempts'][0].update(state='produced',candidate='tied.csv')
n=b['attempts'][0]['n']
write('tied.csv',modes[0][n-1])
x,xa,ar=audit_run(write('A.json',a),ma,modes,sides,selected)
y,ya,br=audit_run(write('B.json',b),ma,modes,sides,selected)
assert xa==ya and ar['reported_seconds']['cpu_s']==br['reported_seconds']['cpu_s']==3.75
assert ar['unique_final_winners']==br['unique_final_winners']=={}
assert ar['counts']['no_candidate']==30 and br['counts']['no_gain']==1 and br['counts']['no_candidate']==29
print('MATRIX PASS: 30x2 matched smoke attempts, tied no-win, all failures/seconds charged')
for tag,edit,expected in [
   ('incomplete',lambda s:s['attempts'].pop(),'incomplete matrix'),
   ('duplicate',lambda s:s['attempts'].append(s['attempts'][0]),'duplicate (n,seed)'),
   ('bad_seconds',lambda s:s['attempts'][0].update(cpu_s=-0.5),'invalid cpu_s'),
   ('wrong_fingerprint',lambda s:s.update(baseline_manifest_sha256='bad'),'must pin this exact baseline')]:
    ts=copy.deepcopy(a); edit(ts)
    try: audit_run(write(tag+'.json',ts),ma,modes,sides,selected)
    except ValueError as e:
        if expected not in str(e): raise
        print('MATRIX REJECT',tag,str(e))
    else: raise AssertionError(tag)

