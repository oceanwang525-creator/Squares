import os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
ROOT = r'd:\Square\Squares'
sys.path[:0] = [rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
from pathlib import Path
from scipy.optimize import linprog, OptimizeWarning
import warnings
with warnings.catch_warnings():
 warnings.filterwarnings('ignore','Unrecognized options', OptimizeWarning)
 assert linprog([1.],bounds=[(0.,1.)],method='highs-ipm',options={'threads':1}).success
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE))
from rect_soc import run_rect_soc
import numpy as np, time, json
from family_bricks import rect_bbox, sat_max_overlap, make_brick
from family_polish import free_slp_polish
from corner_soc_sparse import run_sparse_soc
from corner_soc import _box
base=Path(ROOT)/'.brick_catalog'
ix=json.loads((base/'bricks_index.json').read_text('utf8'))
keys=[(8,21,11),(7,19,9),(8,15,8),(7,14,7)]
def clean(p,w,h):
 q,W,H=rect_bbox(p)
 ov=sat_max_overlap(q)
 if ov>=.01:raise ValueError(ov)
 if ov>=0:
  q[:,:2]*=(1.+4e-14)/(1.-ov)
  q,W,H=rect_bbox(q)
 return q,max(W-w,H-h)
def bench(k,p,name):
 w,h,g=k
 p0,fin=clean(p,w,h)
 best=p0
 bestf=fin
 row=dict(key=list(k),name=name,input_f=fin,orig_f=max(a-b for a,b in zip(rect_bbox(p)[1:],(w,h))),orig_overlap=sat_max_overlap(p),tests=[])
 for test in ('old','ipm','ipm_big','ipm_post'):
  t0=time.perf_counter()
  tr={}
  if test=='old':
   _,q=free_slp_polish(p0.copy(),w_base=float(w),h_base=float(h),iters=20,trust0=.018,use_lp_repair=True)
  else:
   src=best if test=='ipm_post' else p0
   q=run_rect_soc(src.copy(),w,h,steps=24,engine='ipm',budget=5.,trace=tr,initial_radius=.0004 if test=='ipm' else (.004 if test=='ipm_big' else .001))
   if q is None:q=src.copy()
  q,f=clean(q,w,h)
  if f<bestf and sat_max_overlap(q)<0:bestf=f;best=q
  row['tests'].append(dict(test=test,f=f,gain=fin-f,overlap=sat_max_overlap(q),seconds=round(time.perf_counter()-t0,4),trace=tr))
 row['best_f']=bestf
 np.save(HERE/(name+'.npy'),best)
 return row
def run(keys,tag):
 with np.load(base/'bricks_arr.npz') as data,(HERE/(tag+'.jsonl')).open('w') as out:
  for k in keys:
   if (Path(ROOT)/'STOP.txt').exists():break
   for b in ix:
    if (b['w'],b['h'],b['g'])!=k:continue
    row=bench(k,data[b['k']],b['k'])
    print(json.dumps(row),file=out,flush=True)
    print(k,b['k'],'f=%.15f'%b['f'],[(t['test'],round(t['f'],13),t['seconds']) for t in row['tests']],flush=True)
if __name__=='__main__':
 run(keys,'ab')

