import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\scratch_astra\gen_11\learner',rf'{ROOT}\scratch_astra\gen_11\toponiche',rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import json, numpy as np, hashlib,time,shutil,uuid
from itertools import combinations
import self_learner as s
from run import best,load_incumbents
from d4_cooldown import D4Cooldown,same_geometry
H=Path(__file__).resolve().parent; R=Path(ROOT);D=R/'.public-merge-inputs'
assert Path(s.__file__).resolve()==H/'self_learner.py'
gs,ls,ts=load_incumbents(best())
tmp=H/('fixture-'+uuid.uuid4().hex[:8]);tmp.mkdir()
(tmp/'.elite_archive').mkdir()
e=tmp/'.elite_archive/n_401.npz'
shutil.copyfile(R/'.elite_archive/n_401.npz',e)
elite=e.read_bytes()
shutil.copyfile(R/'.learner_state.json',tmp/'.learner_state.json')
before=json.loads((tmp/'.learner_state.json').read_bytes())
learn=s.SelfLearner(tmp,D)
assert learn.state['episodes']==before['episodes']
print('pool',learn.topo_niche.count,learn.topo_niche.groups,learn.topo_niche.error)
assert learn.topo_niche.count==133 and len(learn.topo_niche.groups)==13
old=learn.load_elites(401)[0][1]
pick=lambda: learn.topo_niche.sample(401,ls[401],inc_arr=gs[401])[0][0]
q=pick()
a=q.copy()
q[:]=0
assert np.array_equal(a,pick())
stats={}
for n in (589,605):
  with np.load(R/'.elite_archive'/f'n_{n}.npz',allow_pickle=False) as z: qs=z['arrs'].copy()
  qpass=[(i,q) for i,q in enumerate(qs) if s._is_diff_topo(s._topo_sig(q),s._topo_sig(gs[n])) and round(s._basin_dist_d4(q,gs[n]),2)=={589:.79,605:1.0}[n]]
  stats[n]={'archive_same_d4':[int(i) for i,_ in qpass],'false_blocked':0,'mirror_hits':0,'pairs':0}
  for (i,a),(j,b) in combinations(qpass,2):
    learn.topology_gate=D4Cooldown()
    learn.remember_topology(n,a,-1.e-5,ls[n],ls[n])
    stats[n]['pairs']+=1
    if not learn.admit_topology(n,b,-1.e-5,ls[n],ls[n]):stats[n]['false_blocked']+=1
    assert learn.admit_topology(n,a,-9.e-6,ls[n],ls[n])
    assert learn.admit_topology(n,a,1.e-15,ls[n],ls[n])
    assert learn.admit_topology(n,a,-1.e-5,ls[n]-1.e-9,ls[n])
    assert learn.admit_topology(n,a,-1.e-5,ls[n],ls[n]-1e-10)
    c=a.copy();c[0,2]+=.001
    assert learn.admit_topology(n,c,-1.e-5,ls[n],ls[n])
    for swap in (0,1):
      for sx in (1,-1):
        for sy in (1,-1):
          c=a[::-1].copy()
          if swap:c[:,:2]=c[:,1::-1].copy()
          c[:,:2]=c[:,:2]*(sx,sy)+(2.3,4.4)
          c[:,2]=c[:,2]*sx*sy*(-1 if swap else 1)+np.pi/2
          assert not learn.admit_topology(n,c,-1.e-5,ls[n],ls[n])
          stats[n]['mirror_hits']+=1
    learn.state['episodes']+=1024
    assert learn.admit_topology(n,a,-1.e-5,ls[n],ls[n])
    assert not learn.admit_topology(n,a[:-1],-1.e-5,ls[n],ls[n])
    c[0,0]=np.nan
    assert not learn.admit_topology(n,c,-1.e-5,ls[n],ls[n])
  assert not stats[n]['false_blocked']
print(stats)
learn.state['episodes']=before['episodes']
learn.rng=np.random.default_rng(123)
assert learn.configure_bridge((100,1001))==()
assert not any(learn.select_episode(ls,ts)[1]==s.BRIDGE_OP for _ in range(4))
groups=learn.configure_bridge((401,636,758,999))
print('configured',groups)
assert 401 in groups and 636 in groups and 999 not in groups
picks=[]
for i in range(36):
    n,op,params,reg=learn.select_episode(ls,ts)
    if op==s.BRIDGE_OP:
        picks.append((i,n))
        assert params=={}
        assert n in groups
        learn.record_gpu_episode(n,op,reg,params,-.0002,ls[n],ls[n]+.0002,.1,1.,False)
        learn.record_lp_result(n,op,reg,params,'diff_topo',0.)
print('picks',picks)
assert [i for i,n in picks]==[0,12,24]
assert learn.telemetry_summary(ls).startswith('[LEARNER-v17')
learn.save(force=True)
assert e.read_bytes()==elite
assert np.array_equal(learn.load_elites(401)[0][1],old)
saved=json.loads((tmp/'.learner_state.json').read_bytes())
assert saved['episodes']==before['episodes']+3
out=dict(stats=stats,pool=learn.topo_niche.count,groups=learn.topo_niche.groups,picks=picks,slot0_untouched=True,snapshot_ep=before['episodes'],fixture=tmp.name)
(H/'test.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print('PASS',json.dumps(out))

