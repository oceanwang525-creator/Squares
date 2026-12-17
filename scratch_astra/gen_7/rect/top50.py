import os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
ROOT = r'd:\Square\Squares'
sys.path[:0] = [rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE))
from bench import *
import math,re
table=[json.loads(x) for x in (HERE/'scan_dp.jsonl').read_text().splitlines()]
primary={}
for b in ix:primary.setdefault((b['w'],b['h'],b['g']),b)
def matches(tg):
 return list(dict.fromkeys((min(int(w),int(h)),max(int(w),int(h)),int(g)) for w,h,g in re.findall(r'(\d+)x(\d+)g(\d+)',tg)))
tasks=[]
for row in table:
 if row['n']!=row['count']:continue
 for key in matches(row['tag']):
  if key in keys or key[0]<3 or key[0]*key[1]+key[2]>330:continue
  x=primary[key]
  delta=row['inc']-math.isqrt(row['n'])-x['f']
  tasks.append((round(abs(delta),10),key,row['n']))
tasks.sort()
seen=set()
with np.load(base/'bricks_arr.npz') as data,(HERE/'top50.jsonl').open('w') as out:
 for d,k,n in tasks:
  if (Path(ROOT)/'STOP.txt').exists():break
  if k in seen:continue
  seen.add(k)
  w,h,g=k
  b=primary[k]
  for z in ix:
   if (z['w'],z['h'],z['g'])!=k or z['f']>b['f']+0.0007:continue
   s=1 if z['k']==b['k'] else 2
   p,fin=clean(data[z['k']],w,h)
   tr={}
   q=run_rect_soc(p,w,h,steps=16,budget=3,trace=tr,initial_radius=.0015)
   if q is None:q=p
   q,f=clean(q,w,h)
   rec=dict(key=k,name=z['k'],n=n,slot=s,initial=fin,baseline=b['f'],best_f=f,win=b['f']-f,ov=sat_max_overlap(q),trace=tr)
   print(json.dumps(rec),file=out,flush=True)
   print(k,n,s,'f',f,'vs best',rec['win'],'accepted',tr['accepted'])
   if rec['win']>0 and rec['ov']<0:np.save(HERE/(z['k']+'.npy'),q)

