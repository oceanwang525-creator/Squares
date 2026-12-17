import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']

import numpy as np
from pathlib import Path
from merge_contact_opt import contacts
import json
HERE=Path(__file__).resolve().parent
b=np.arange(192)
k=b//8
# cyclic map mode = opening + 3*block; one mode in each final-compression slot per 8.
perm=8*k+(b%8+3*k)%8
assert np.array_equal(np.sort(perm),b)
stats={}
def check(q,L):
 i,j,r,normal,gap,offs=contacts(q)
 wall=np.abs(q[:,None,:2]+offs).max()-L/2
 return max(0.,-gap.min(),wall)
for n in (449,602,341,499,853):
 batch=[]
 for arm in ('hinge','control'):
  with np.load(HERE/f'{arm}_{n}.npz',allow_pickle=False) as z:
   d={k: (z[k][perm] if k in ('q','mask','tags','params','metrics','Q') else z[k]) for k in z.files}
  d['src_index']=perm
  mode=d['params'][:,0]
  for axis,cnt in [(b%8,8),(b%6,6),(b//8%6,6)]:
   assert np.all(np.bincount(mode*cnt+axis,minlength=8*cnt)==192//(8*cnt))
  batch.append(d)
 a,c=batch
 assert np.array_equal(a['q'][:,:,:2], c['q'][:,:,:2]) and np.array_equal(a['mask'],c['mask'])
 assert np.array_equal(a['params'],c['params']) and np.array_equal(a['Q'],c['Q'])
 err=max(abs(check(q,float(a['L']))-e[2]) for q,e in zip(a['q'],a['metrics']))
 assert err<2e-12 and np.isfinite(a['q']).all()
 stats[n]={'source':str(a['source']),'sat_delta':float(err),'prepost_med':np.median(a['metrics'],axis=0).tolist(),'worst':a['metrics'].max(0).tolist(),'mask_range':[int(a['mask'].sum(1).min()),int(a['mask'].sum(1).max())]}
 print(n,stats[n])
 for d,arm in zip(batch,('hinge','control')):
  dest=HERE/f'{arm}_latin_{n}.npz';tmp=dest.with_suffix('.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,**d)
  os.replace(tmp,dest)
(HERE/'check.json').write_text(json.dumps(stats,indent=2))

