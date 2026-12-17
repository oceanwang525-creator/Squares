import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import json,time
p=Path(ROOT); h=Path(__file__).parent;sys.path.insert(0,str(h))
from bridge import run
pair=os.environ['SQUARES_GEN9_RESIDENT'].split('/')
def guard():
    if (p/'STOP.txt').exists() or (h/'STOP').exists():return False
    try:return (p/'app/solver.pid').read_text(encoding='utf-8').split()==pair
    except OSError:return False
t=time.monotonic()
targets=(636,449,758,989,981,703,582,853,585,530,461,637)
did=[]
for n in targets:
    if time.monotonic()-t>150 or not guard():break
    if (h/f'bridge{n}.npz').exists():continue
    run([n]);did.append(n)
print(json.dumps(dict(finished=True,live=guard(),cases=did,seconds=time.monotonic()-t)),flush=True)
