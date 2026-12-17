import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import time
from topo_niche import TopoNiche,_load
t=time.monotonic()
data=Path(ROOT)/'.public-merge-inputs'
bank=TopoNiche(data)
print('loaded',bank.count,bank.groups,bank.error,round(time.monotonic()-t,4))
if bank.error: _load(data)

