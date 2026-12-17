import os,sys,hashlib,json,ast
from pathlib import Path
from decimal import Decimal as D
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
R=Path(r'd:\Square\Squares')
W=R/'scratch_astra/gen_11'
A=Path(sys.argv[1]).resolve(); C=Path(sys.argv[2]).resolve()
assert A.is_relative_to(W.resolve()) and C.is_relative_to(W.resolve())
def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ''
g=json.loads(A.read_bytes())
assert g['allowed'] and g['GPU_peak'][0]<72 and g['GPU_peak'][1]<8192
gpu_groups=sorted(set(g['allowed']))
passed=[]
for r in g['rows']:
    if r['n'] not in gpu_groups:continue
    a,b=r['arms']['A'],r['arms']['B']
    assert r['allow'] and a['mode']=='legacy' and b['mode']=='trust'
    assert a['seed']==b['seed'] and a['sa_steps']==b['sa_steps'] and a['bhpt']==b['bhpt']==24 and a['fp64']==b['fp64']==[2500,8000]
    assert a['raw'] is not None and b['raw'] is not None and D(b['raw'])<=D(a['raw']) and b['proxy']<=a['proxy']
    assert r['identical_seeds'] and b['sa_box_violations']==0
    passed.append(r['n'])
assert sorted(passed)==gpu_groups
paired=A.with_name('paired-dual.json')
pd=json.loads(paired.read_bytes())
for n in gpu_groups:
    row=pd['rows'][str(n)]
    assert len(row['A'])==len(row['B'])==2 and all(D(b)<=D(a) for a,b in zip(row['A'],row['B']))
pipeline=(W/'pipeline/run.py').read_text(encoding='utf8')
env={}
for item in ast.walk(ast.parse(pipeline)):
    if isinstance(item,ast.Assign):
        for lhs in item.targets:
            if isinstance(lhs,ast.Name) and lhs.id in ('V17_GPU_GROUPS','V17_SOC_GROUPS'):
                if isinstance(item.value,ast.Call) and isinstance(item.value.func,ast.Name) and item.value.func.id in ('frozenset','set','tuple'):
                    env[lhs.id]=ast.literal_eval(item.value.args[0]) if item.value.args else ()
                else:env[lhs.id]=ast.literal_eval(item.value)
assert sorted(env['V17_GPU_GROUPS'])==gpu_groups
soc_guarded=sorted(set(env['V17_SOC_GROUPS']))
assert soc_guarded
ab={}
for row in map(json.loads,C.read_text(encoding='utf8').splitlines()):
    ab.setdefault(row['n'],{})[row['arm']]=row
for n in soc_guarded:
    a,b=ab[n]['A'],ab[n]['B']
    assert a['path']==b['path'] and a['raw0']==b['raw0']
    assert a['seconds']<=6.0 and b['seconds']<=6.0 and b['info']['cap']<=.0015
    assert D(b['raw'])<=D(a['raw'])
targets={
'run.py':'pipeline/run.py',
'.public-merge-inputs/corner_soc.py':'lp_integration/corner_soc.py',
'.public-merge-inputs/corner_soc_sparse.py':'soc/corner_soc_sparse.py',
'.public-merge-inputs/long_ipm.py':'lp_integration/long_ipm.py',
'.public-merge-inputs/backbone_mincut.py':'mincut/backbone_mincut.py',
'.public-merge-inputs/backbone_surgery.py':'surgery/backbone_surgery.py',
'.public-merge-inputs/fullspan_fault_slip.py':'fullspan/fullspan_fault_slip.py',
'.public-merge-inputs/topo_niche.py':'toponiche/topo_niche.py',
'.public-merge-inputs/gpu_engine.py':'gpu/gpu_engine.py',
'.public-merge-inputs/backbone_bridge.py':'gpu/backbone_bridge.py',
'.public-merge-inputs/family_gpu_trust.cu':'gpu/family_gpu_trust.cu',
'.public-merge-inputs/self_learner.py':'learner/self_learner.py',
'.public-merge-inputs/d4_cooldown.py':'learner/d4_cooldown.py',
'app/SquaresApp.ps1':'desktop/staged/SquaresApp.ps1',
'app/create_shortcut.ps1':'desktop/staged/create_shortcut.ps1'
}
f=[]
for dest,src in targets.items():
    p=W/src
    hash0=h(p)
    assert hash0, p
    if p.suffix=='.py':compile(p.read_bytes(),str(p),'exec')
    f.append(dict(dest=dest.replace('/','\\'),src=src.replace('/','\\'),sha256=hash0,old_sha256=h(R/dest)))
cands=[]
for n in (582,989):
    p=W/f'soc/ab1-{n}-B.csv'
    h0=h(p); assert h0
    info=json.loads(p.with_suffix('.json').read_bytes())
    assert D(info['raw'])<D(info['inc']) and all(D(x)>0 for x in info['proof']['score_gains'])
    cands.append(dict(path=str(p),sha256=h0))
out=dict(version='v17',gates=dict(real_gpu_integration=True,fixed_budget_no_regression=True,strict_candidates=cands,
     gpu_groups=gpu_groups,soc_groups=soc_guarded,gpu_report=str(A),gpu_report_sha256=h(A),gpu_dual_report=str(paired),gpu_dual_sha256=h(paired),soc_report=str(C),soc_report_sha256=h(C)),files=f)
tmp=W/'release/manifest.tmp'
tmp.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
os.replace(tmp,W/'release/manifest.json')
print(json.dumps(dict(files=len(f),gpu=gpu_groups,soc=soc_guarded)),flush=True)

