import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
H=Path(__file__).resolve().parent
R=Path(ROOT)
import numpy as np, re,json,types,time
from collections import deque
from itertools import combinations
from run import best,load_incumbents
s=types.ModuleType('learner_test')
exec(compile((H/'self_learner.py.new').read_text(encoding='utf8'),'temp','exec'),s.__dict__)
learn=object.__new__(s.SelfLearner)
learn._failed_diff=deque(maxlen=64)
learn.state={'episodes':0}
gs,ls,ts=load_incumbents(best())
poses={}
stats={}
for n in (589,605):
  with np.load(R/'.elite_archive'/f'n_{n}.npz',allow_pickle=False) as z: qs=z['arrs'].copy()
  qpass=[(i,q) for i,q in enumerate(qs) if s._is_diff_topo(s._topo_sig(q),s._topo_sig(gs[n])) and round(s._basin_dist_d4(q,gs[n]),2)=={589:.79,605:1.0}[n]]
  poses[n]=qpass[0][1]
  stats[n]={'archive_same_d4':[i for i,_ in qpass],'false_blocked':0,'mirror_hits':0,'pairs':0}
  for (i,a),(j,b) in combinations(qpass,2):
    d4=.789 if n==589 else .997
    learn._failed_diff.clear()
    learn.note_failed_diff(n,d4,a,-1.e-5,ls[n],ls[n])
    stats[n]['pairs']+=1
    if learn.diff_cooldown(n,d4,b,-1.e-5,ls[n],ls[n]): stats[n]['false_blocked']+=1
    assert not learn.diff_cooldown(n,d4,a,-9.e-6,ls[n],ls[n])
    assert not learn.diff_cooldown(n,d4,a,-1.e-5,ls[n]-1e-9,ls[n])
    assert not learn.diff_cooldown(n,d4,a,-1.e-5,ls[n],ls[n]-1e-10)
    c=a.copy();c[0,2]+=.001
    assert not learn.diff_cooldown(n,d4,c,-1.e-5,ls[n],ls[n])
    for swap in (0,1):
      for sx in (1,-1):
        for sy in (1,-1):
          c=a[::-1].copy()
          if swap:c[:,:2]=c[:,1::-1].copy()
          c[:,:2]=c[:,:2]*(sx,sy)+(2.3,4.4)
          c[:,2]=c[:,2]*sx*sy*(-1 if swap else 1)+np.pi/2
          assert learn.diff_cooldown(n,d4,c,-1.e-5,ls[n],ls[n])
          stats[n]['mirror_hits']+=1
  assert not stats[n]['false_blocked']
learn._failed_diff.clear()
events={}
with (R/'app/solver_live.log').open('rb') as f:
  for x in f:
    if b'gate=1/' not in x:continue
    m=re.search(rb'ep=(\d+) n=\s*(589|605)\b.*? dL=([+-.0-9]+) inc_dL=([+-.0-9]+) d4=([0-9.]+)',x)
    if m:
      ep,n,dl,di,d4=map(float,m.groups());ep,n=int(ep),int(n)
      if ep in (46312,46623,46681,46810,47032):events[ep]=(n,dl,di,d4)
assert len(events)==5,events
replay=[]
for ep,(n,dl,di,d4) in sorted(events.items()):
    learn.state['episodes']=ep
    # Replay assumes the same elite and a completed loss for each gate. Actual
    # live log lacks candidate poses and LP outcome, so this is not a win claim.
    q=poses[n]; inf=ls[n]-dl
    ok,bucket=learn.should_polish_varL(dl,inf,ls[n]-di,d4,ls[n],diff_topo=True)
    assert ok and bucket=='diff_topo'
    block=learn.diff_cooldown(n,d4,q,dl,inf,ls[n])
    replay.append((ep,n,d4,dl,block))
    if not block:learn.note_failed_diff(n,d4,q,dl,inf,ls[n])
assert [e[0] for e in replay if e[-1]]==[46681,46810]
learn.state['episodes']=46623+1024
assert not learn.diff_cooldown(605,.997,poses[605],0.,ls[605],ls[605])
for i in range(80): learn.note_failed_diff(605,.997,poses[605],-1e-5,ls[605],ls[605])
assert len(learn._failed_diff)==64
print(json.dumps({'actual_archive':stats,'logged_proxy_same_geometry_only':replay},indent=2))
