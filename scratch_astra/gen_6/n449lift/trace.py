import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt',rf'{ROOT}\scratch_astra\coordinator']
from pathlib import Path
from io import StringIO
import math
import pandas as pd
import soc,numpy as np
from score_union import split
from verify_hotdrop import get_best
from self_learner import build_l_shell_lift
soc.OUT=Path(ROOT)/'scratch_astra/gen_6/n449lift'
base,_=get_best(); raw=split(base.read_text(encoding='utf8'))
def arr(s):return pd.read_csv(StringIO(s))[['x','y','angle']].to_numpy(copy=True)
fn=Path(ROOT)/'scratch_astra/gen_6/seam/trial_449_reinsert_0_SOC.csv'
for geom,name in ((arr(fn.read_text(encoding='utf8')),'new'),(arr(raw[448]),'on_disk')):
  q,L=soc.check(geom)
  stage=0
  while len(q)+2*math.floor(L)+1<=1000:
    stage+=1
    q=build_l_shell_lift(q,L)
    q,L=soc.check(q)
    n=len(q); old=soc.norm(arr(raw[n-1]))[1]
    print(name,stage,n,'advance',old-L,flush=True)
    if L+1e-9<old:soc.save(q,old,f'{name}_lift')

