import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
P=Path(ROOT)
D=Path(__file__).resolve().parent
G=D.parent

"""Staging-only, offline CPU integration; no GPU, solver lock, production writes, or merge."""
import types, inspect, json, hashlib
import concurrent.futures as fut
import numpy as np
overlay=[str(G/k) for k in ('learner','toponiche','gpu','mincut','surgery','soc','lp_integration','fullspan')]
M=types.ModuleType('run')
M.__file__=str(P/'run.py')
M.overlay=overlay
sys.modules['run']=M
src=(D/'run.py').read_text('utf8')
src=src.replace('sys.path[:0]=[str(DATA)','sys.path[:0]=overlay+[str(DATA)').replace('OUTPUT.mkdir(exist_ok=True)','')
exec(compile(src,M.__file__,'exec'),M.__dict__)
M._pin_bridge_highs()
import self_learner, backbone_bridge, corner_soc, corner_soc_sparse, long_ipm
for m in (self_learner,backbone_bridge,corner_soc,corner_soc_sparse,long_ipm):
    assert Path(m.__file__).resolve().is_relative_to(G),m.__file__
assert 'stage4_v17' in inspect.signature(M.polish_seed).parameters
assert 'margin' in inspect.signature(corner_soc._certify).parameters
assert 'max_rad' in inspect.signature(corner_soc_sparse.run_sparse_soc).parameters
p=M.best()
gs,Ls,ts=M.load_incumbents(p)
L=self_learner.SelfLearner(D,M.DATA)
bank=L.topo_niche
print('BASE',p.name,'bank',bank.count,'groups',bank.groups,'error',bank.error,flush=True)
assert bank.count>=133 and bank.error is None
ns=tuple(map(int,sys.argv[1:])) or (582,636,401,758,989)
assert L.configure_bridge(ns)==ns
assert L.select_episode(Ls,ts)[:2]==(ns[0],M.BRIDGE_OP)
with fut.ThreadPoolExecutor(max_workers=1) as pool:
    for n in ns:
        original=gs[n].copy()
        data=pool.submit(M._prepare_bridge,bank,n,gs[n],Ls[n],0).result(timeout=12)
        assert 0<len(data)<=6 and np.array_equal(gs[n],original)
        a,m,t=backbone_bridge._pack(n,Ls[n],data,lambda q:q.copy())
        assert len(a)==len(data) and 0<m[0].sum()<n
        print('PACK',n,len(data),t,flush=True)
        q=data[0][0]
        assert L.admit_topology(n,q,-.0003,.002,Ls[n])
        L.remember_topology(n,q,-.0003,.002,Ls[n])
        assert not L.admit_topology(n,q[::-1],-.0003,.002,Ls[n])
        assert L.admit_topology(n,q,-.0003,.001,Ls[n]) and L.admit_topology(n,q,.0003,.002,Ls[n])
        assert L.admit_topology(n,q,-.0003,.002,Ls[n]-1.e-9)
        if len(data)>2:assert any('kkt:' in e for e in t)
        assert np.array_equal(bank.sample(n,Ls[n],limit=1,inc_arr=gs[n])[0][0],q)
assert M.V17_SOC_GROUPS=={582,636,989}
calls=[]
def intercept(job,*,stage4,stage4_v17):
    calls.append((len(job[1]),stage4_v17))
    return job[0],len(job[1]),None,0.
real=M.polish_seed
M.polish_seed=intercept
for n in (582,636,401,758,989):M.solve_v16((M.BRIDGE_OP,gs[n],Ls[n],.01))
M.polish_seed=real
assert calls==[(582,True),(636,True),(401,False),(758,False),(989,True)],calls
print('OK CPU PREFETCH + REAL BANK/D4 + GPU PACK + STAGE4 ROUTING',calls,flush=True)

print('POST-MERGE SIMULATION')
for source in ('qa/qa5-582-B.csv','harvest/tight-pool582-0-150.csv'):
    for file in (G/source,G/'qa/qa5-989-B.csv'):
        a,b,c=M.load_incumbents(file)
        gs.update(a);Ls.update(b);ts.update(c)
    groups=M._configure_bridge(L,gs,Ls)
    assert groups and groups[0]==758
    assert L.select_episode(Ls,ts)[:2]==(758,M.BRIDGE_OP)
    print('SIM',source,groups,flush=True)
for n in groups:
    data=M._prepare_bridge(bank,n,gs[n],Ls[n])
    a,m,t=backbone_bridge._pack(n,Ls[n],data,lambda q:q.copy())
    assert 0<len(a)==len(data)<=6
    print('READY',n,len(a),t)
print('OK LIVE-ONLY GROUPS; scheduler sha256',hashlib.sha256((D/'run.py').read_bytes()).hexdigest(),flush=True)

