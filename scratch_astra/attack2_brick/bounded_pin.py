import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
from fault_dp_engine import FaultDPEngine,BrickCatalog,sat_total_penalty,rect_bbox
import numpy as np, math,time
from merge_contact_opt import contacts,extent
t=time.time()
cat=BrickCatalog()
print('catalog',cat.load(),len(cat.by_shape))
eng=FaultDPEngine(cat,K_max=2)
print(len(eng._oriented_bricks),time.time()-t)
cases=[556,762,655,1000,877,605,510]
print("Tight modes:",sum(it["mode"]!=0 for it in eng._oriented_bricks))
print("min fractional side in full catalog",min(min(float(b["fx"]),float(b["fy"])) for bl in cat.by_shape.values() for b in bl if b["g"]>0 and max(b["fx"],b["fy"])<1))
for cap in [.995,.990,.980,.999999]:
 for m in sorted(set(map(math.isqrt,cases))):
  dp,par,refs=eng.solve_table(m,cap,exclude_wh=(m,m))
  d=dp[0]
  x,y=np.indices((m-1,m-1))+1
  ov=d[x+1,y,1,1]+d[m-x,m-y,1,1]
  # Four arms wind clockwise around a center of size (a+cap) by (b+cap).
  # Include zero-integer-width centers; each of the four arms has positive dimensions.
  wi,wj=np.triu_indices(m-1); hi,hj=wi.copy(),wj.copy()
  w1=(wj+1)[:,None]; w3=(m-1-wi)[:,None]
  h2=(m-1-hi)[None,:]; h4=(hj+1)[None,:]
  a=w1+w3-m; b=h4+h2-m
  arm=d[w1,m-h4,1,0]+d[m-w1,h2,0,1]+d[w3,m-h2,1,0]+d[m-w3,h4,0,1]
  pin=arm+d[a,b,1,1]
  i,j=np.unravel_index(pin.argmax(),pin.shape)
  print(cap,m,'want',[n-m*m for n in cases if math.isqrt(n)==m], 'dp',dp[:,m,m,1,1], 'ov',ov.max(),'pin',pin.max(), 'arms',arm[i,j], 'wh',wi[i]+1,wj[i]+1,hi[j]+1,hj[j]+1,'time',round(time.time()-t,2))
  if cap==.995:
   q,_,tag=eng._reconstruct_node(0,m,m,1,1,cap,par,refs)
   print("near",m,"actual count",len(q),"extent",float(extent(q)),"min_gap",float(contacts(q)[4].min()),"tag",tag[:200])

