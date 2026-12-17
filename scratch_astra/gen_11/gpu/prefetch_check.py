import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import json
ROOT=Path(ROOT)
G=ROOT/'scratch_astra/gen_11'
sys.path[0:0]=[str(G/d) for d in ['gpu','mincut','surgery','toponiche']]
from bench import DATA,best,load_incumbents,TopoNiche,b,r,dry,key
import long_ipm,numpy as np
exec(compile((G/'pipeline/helper.txt').read_text(encoding='utf-8-sig'),'helper','exec'),globals())
gs,Ls,_=load_incumbents(best())
bank=TopoNiche(DATA)
tests={}
scores={row['n']:row['identical_seeds'] for row in json.loads((G/'gpu/summary.json').read_text())['rows']}
for n in (582,758,989):
    p=r.pose(gs[n]); L=Ls[n]
    pool=_prepare_bridge(bank,n,p,L,phase=0)
    m=sum(not str(t[2].get('tag')).startswith('kkt:') for t in pool)
    assert m>=1 and len(pool)>m
    print(n,len(pool),'parents',m,'kkt',len(pool)-m,'2surgeryABmatch',key(pool[:m+2])==scores[n])
    assert len(b._pack(n,L,pool,r.pose)[0])==len(pool)
    tests[n]=(p,L,pool)
dry(tests)

