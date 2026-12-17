import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
import runner as r,numpy as np,json,time,ctypes as c,hashlib
from pathlib import Path
from decimal import Decimal as D
from score_union import judge,transport,header,split
here=Path(__file__).resolve().parent
def raw(q):
    n=len(q)
    return header+''.join('%d,%d,%d,%s,%s,%s\n'%(n*(n-1)//2+i,n,i,repr(float(x)),repr(float(y)),repr(float(a))) for i,(x,y,a) in enumerate(q))
groups={}
for j in sorted(here.glob('*/report.json')):
    data=json.loads(j.read_bytes())
    n=data['n'];tag=data['tag']
    L=data['L']
    if not (j.parent/'polished.npz').exists():continue
    q=np.load(j.parent/'polished.npz')['q']
    scores=[]
    for x in q:
        b=raw(x)
        vals=[judge((n,d))[1] for d in (b,transport(b))]
        scores.append(vals)
    score=min((max(D(x) for x in rr) for rr in scores if all(rr)),default=None)
    if score is not None and score < D(str(L)):
        print('NEEDS FULL GATE',tag,score,L)
    record=dict(tag=tag,inc=data['incumbent'],n=n,L=L,worst_min=str(score),official_scores=scores,excess=None if score is None else float(score)-L,stage_s=sum(data['stage_s']),event_s=data['cuda_s'],wall_s=data['wall_s'],peak=data['guard_peak'])
    groups[tag]=record
    print(tag,record['excess'],'official eligible',sum(bool(all(v)) for v in scores))
    (j.parent/'judge.json').write_text(json.dumps(record,indent=2))
ab=[]
for tag,rec in list(groups.items()):
    if not tag.endswith('_repeat'):continue
    a=tag;b=tag.replace('repeat','block')
    if b not in groups:continue
    ar,br=[json.loads((here/g/'report.json').read_bytes()) for g in (a,b)]
    assert ar['seed_hash']==br['seed_hash'] and ar['incumbent']==br['incumbent'] and ar['seed']==br['seed'] and ar['S']==br['S']==8
    assert all(ar['method'][k]==br['method'][k] for k in ar['method'] if k!='opening')
    x,y=[np.load(here/u/'raw.npz') for u in [a,b]]
    assert np.array_equal(x['sa_source'],y['sa_source'])
    keep=x['opening']==y['opening']
    assert np.array_equal(x['sa_cost'][keep],y['sa_cost'][keep])
    ab.append(dict(tag=a,n=rec['n'],same_opening=int(keep.sum()),diff_inputs=int((~keep).sum()),diff_outputs=int(np.sum(x['sa_cost']!=y['sa_cost'])),delta_excess=groups[b]['excess']-rec['excess'],sa_mean_delta=br['sa_mean']-ar['sa_mean']))
if ab:
    print(ab)
    for arm in ('repeat','block'):
        z=[v for k,v in groups.items() if k.endswith('_'+arm)]
        print(arm,'total stage,event,wall',*(sum(v[k] for v in z) for k in ['stage_s','event_s','wall_s']))
(here/'summary.json').write_text(json.dumps(dict(arms=groups,ab=ab),indent=2))
