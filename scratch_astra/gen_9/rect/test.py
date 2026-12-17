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
import sys,time
from fixed_project import fixed_project
from family_bricks import rect_bbox,sat_max_overlap,BrickCatalog,make_brick
sys.path.append(str(R/'scratch_astra/gen_7/rect'))
from rect_soc import run_rect_soc as old
from rect_soc9 import run_rect_soc as new
from run import best,load_incumbents
from fault_dp_engine import FaultDPEngine
idx=json.loads((R/'.brick_catalog/bricks_index.json').read_text())
keys={(8,21,11),(7,19,9),(7,18,8),(9,22,11),(9,22,12)}
with np.load(R/'.brick_catalog/bricks_arr.npz',allow_pickle=False) as z,(H/'tests.jsonl').open('w') as log:
  for b in sorted((x for x in idx if (x['w'],x['h'],x['g']) in keys),key=lambda x:-x['h']):
    p=z[b['k']]
    w,h=b['w'],b['h']
    pr=fixed_project(p,w,h)
    print('begin',b['k'],b['f'],sat_max_overlap(p),None if pr is None else pr[1])
    if pr is None:continue
    q,f=pr
    best_f=f;best_q=q
    row=dict(key=[w,h,b['g']],k=b['k'],f=b['f'],fproj=f,ov=sat_max_overlap(q))
    for name,method in [('legacy',old),('proj',new)]:
      tr={};a=method(q,w,h,steps=12,trace=tr,budget=3,initial_radius=.0015)
      if a is None:a=q
      _,W,H0=rect_bbox(a);actual=max(W-w,H0-h)
      row[name]={'score':actual,'overlap':sat_max_overlap(a),'accepted':tr['accepted'],'failed':tr['failures']}
      if actual<best_f and sat_max_overlap(a)<-1e-13 and name=='proj':best_f=actual;best_q=a
    print(json.dumps(row),file=log,flush=True);print(row)
    np.save(H/(b['k']+'.npy'),best_q)
cat=BrickCatalog();assert cat.load()
for row in map(json.loads,(H/'tests.jsonl').read_text().splitlines()):
    k=tuple(row['key']);q=np.load(H/(row['k']+'.npy'),allow_pickle=False)
    b=make_brick(*k,q,tag='fixed9')
    if b and b['f']<cat.by_shape[k][0]['f']:cat.by_shape[k]=[b,cat.by_shape[k][0]]
dp=FaultDPEngine(cat,K_max=0)
src=best();print('baseline',src)
g,Ls,_=load_incumbents(src)
ref=json.loads((R/'.public-merge-inputs/leader_ref.json').read_text())
top=sorted([n for n in Ls if str(n) in ref],key=lambda n:(float(ref[str(n)])-Ls[n])/math.sqrt(n))[:60]
with (H/'dp60.jsonl').open('w') as log:
  for n in top:
    m=math.isqrt(n);f=Ls[n]-m-.0005
    T,P,A=dp.solve_table(m,f,exclude_wh=(m,m));q,_,tag=dp._reconstruct_node(0,m,m,1,1,f,P,A)
    ov=sat_max_overlap(q)
    q,W,H0=rect_bbox(q);dv=Ls[n]-max(W,H0)
    row=dict(n=n,missing=n-len(q),overlap=ov,tag=tag,gain=dv)
    print(json.dumps(row),file=log,flush=True)
    if n in (499,804) or len(q)>=n:print('DP',row)
    if len(q)>=n and dv>=.0002 and ov<1e-7:np.save(H/f'dp{n}.npy',q)
