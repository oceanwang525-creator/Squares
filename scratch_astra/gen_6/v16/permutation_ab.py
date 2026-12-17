import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
from pathlib import Path
from decimal import Decimal as D
import hashlib,json,csv,time,io,numpy as np,pandas as pd
from score_union import split,transport,judge,header
from long_ipm import _alm_prepolish
from sqp_ipm_polish import ipm_exact_hessian_polish
import soc
HERE=Path(__file__).resolve().parent
n=449
source=Path(ROOT)/'optimized-22.065078151074303.csv'
payload=source.read_bytes();meta=json.loads(source.with_suffix('.json').read_bytes())
assert hashlib.sha256(payload).hexdigest()==meta['sha256'] and meta['valid']==[1000,1000]
raw=payload.decode('utf8'); blocks=split(raw); norm=split(transport(raw))
base=blocks[n-1];L0=[D(judge((n,z))[1]) for z in [base,norm[n-1]]]
p=pd.read_csv(io.StringIO(base))[['x','y','angle']].to_numpy(copy=True)
p,L=soc.norm(p)
z=np.arange(n);rng=np.random.default_rng(449)
P={'identity':z,'tail7':np.r_[z[z!=7],7],'head7':np.r_[7,z[z!=7]],
   'tail182':np.r_[z[z!=182],182],'reverse':z[::-1],'random':rng.permutation(n)}
records=[]
for tag,perm in P.items():
    st=time.monotonic()
    q,S=soc.norm(_alm_prepolish(p[perm],L,outer_iters=6,inner_iters=70))
    _,b=ipm_exact_hessian_polish(q,max_iters=22,do_buckling=False)
    w,E=soc.norm(b);stages=[('ALM',S),('IPM',E)]
    t=[]
    for r in [.003,.005,.005]:
        if E>=L+1e-3:break
        w,E,info=soc.soc_step(w,E,r)
        t.append(info);stages.append(('SOC',E))
        if not info['accepted']:break
    w,E=soc.check(w[np.argsort(perm)])
    new=header+''.join('%d,%d,%d,%s,%s,%s\n'%(n*(n-1)//2+i,n,i,*(repr(float(x))for x in r)) for i,r in enumerate(w))
    cc=[judge((n,v))[1] for v in [new,transport(new)]]
    gain=min(float(x-D(v))for x,v in zip(L0,cc)) if all(cc) else None
    records.append(dict(arm=tag,side=E,gain=gain,dual=cc,trace=t,stages=stages,elapsed=time.monotonic()-st))
    print(tag,E,gain,round(records[-1]['elapsed'],3),flush=True)
    if gain and gain>1e-9:
        trans=blocks.copy();trans[n-1]=new
        full=split(transport(header+''.join(b[len(header):]for b in trans)))
        assert all(q==r for i,(q,r)in enumerate(zip(full,norm))if i!=n-1)
        zz=judge((n,full[n-1]))[1]
        records[-1]['full_transport']=zz
        assert zz is not None and D(zz)<L0[1]-D('1e-9')
        (HERE/f'perm-{tag}.csv').write_bytes(new.encode('utf8'))
(HERE/'permutation_results.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
