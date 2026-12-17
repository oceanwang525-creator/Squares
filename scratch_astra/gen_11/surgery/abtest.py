import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_11\surgery',rf'{ROOT}\scratch_astra\gen_11\mincut',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive',rf'{ROOT}\scratch_astra\gen_2\pipeline']
import numpy as np
import json,time
from pathlib import Path
from scipy.optimize import minimize
from long_ipm import _joint_obj_grad
from audit import center,signed_sat,graph,judge,_serialize
from catalog import d4
from corner_soc import _clearance
from backbone_surgery import propose,_half
from run import _init_v16_lp
from runner import incumbent
from types import SimpleNamespace
_init_v16_lp()
H=Path(__file__).resolve().parent
G=H.parent.parent/'gen_10'
store=Path(ROOT)/'.public-merge-inputs/experimental-stepping-stones'
lib=store/json.loads((store/'CURRENT.json').read_bytes())['version']
book,get=incumbent()
def relax(x,L,steps):
    def loss(v):
        y,g=_joint_obj_grad(np.r_[v,L],1000.)
        return y-L,g[:-1]
    z=minimize(loss,x.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':steps,'gtol':1.e-9,'ftol':1.e-15,'maxls':28})
    return center(z.x.reshape(-1,3))[0]
def grade(x,L):
    ov=np.maximum(0.,signed_sat(x)[2]); w=np.maximum(0.,abs(x[:,:2])+_half(x[:,2])[:,None]-L*.5)
    return float(max(ov.max(initial=0.),w.max(initial=0.))),float(ov@ov+(w*w).sum())
def extract(x,n,mock):
    if mock:
        with np.load(G/'preserve'/f'stress_{n}_anchor.npz') as z:
            q=z['q'];stress=z['stress']
            ids=np.argsort(-stress)[:3]
            return q,SimpleNamespace(stress=stress,cut_x=ids[:1],cut_y=ids[1:],survives=lambda t:(False,False))
    from backbone_mincut import analyze
    return x,analyze(x,budget=4.)
def run(n,tag,p,mock):
    r=get(n);inc=center(r)[1];T=inc-.0006
    p,b=extract(p,n,mock)
    p=center(p)[0]
    if b is None:print(n,tag,'no LP');return []
    st=time.monotonic()
    trials=propose(p,T,b,limit=6,phase=0)
    print('PRE',n,tag,'cut',b.cut_x,b.cut_y,'nonzero',int((b.stress>1e-4).sum()),'seeds',len(trials),'ms',round((time.monotonic()-st)*1000,2),flush=True)
    if not trials:return []
    steps=135
    ctrl=relax(p.copy(),T,steps)
    peak0,E0=grade(ctrl,T)
    g0=graph(p);results=[]
    for k,(u,mask,meta) in enumerate(trials):
        assert not all(meta['survives']) and not np.shares_memory(u,p)
        assert meta['source_load']>1.e-4 and meta['dest_load']<1.e-7
        v=relax(u.copy(),T,steps)
        peak,E=grade(v,T)
        src=int(meta['source'])
        change=graph(v)^g0
        active=lambda a,b: int(sum(max(b.stress[x//n],b.stress[x%n])>1e-4 for x in a))
        row=dict(n=n,tag=tag,k=k,seed=meta,active_changed=active(change,b),contact_changed=len(change),parent_d4=d4(v,p)[0],inc_d4=d4(v,r)[0],initial=grade(u,T),peak=peak,energy=E,control_peak=peak0,control_energy=E0,ratio=E/max(E0,1.e-22),source_displacement=float(np.linalg.norm((v-p)[src,:2])),source_angle=float((v-p)[src,2]),ref=inc,steps=steps)
        if peak<.00010:
            z,L=_clearance(v)
            raw=judge((n,_serialize(z)))[1]
            row.update(raw=raw,restored=float(raw)-inc if raw else None)
        results.append((row,v,mask,u))
    results.sort(key=lambda z:(not z[0]['active_changed'],z[0]['parent_d4']<=.04,z[0]['energy']))
    w=results[0][0]
    print('RESULT',n,tag,'ratio',round(w['ratio'],4),'peak',round(w['peak'],9),'d4p',round(w['parent_d4'],5),'active',w['active_changed'],'raw',w.get('restored'),flush=True)
    return results
if __name__=='__main__':
    mock='fixture' in sys.argv
    ns=[int(s)for s in sys.argv[1:] if s.isdigit()] or [636,401,582,758,989]
    st=time.monotonic();outs=[];kind='fixture' if mock else 'ab2'
    for n in ns:
        if (H/'STOP.txt').exists():break
        with np.load(G/'stonesgpu'/f'post-{n}-{1 if n in (636,758,989) else 0}B.npz') as z:p=z['q'][0]
        results=run(n,'post',p,mock)
        if not mock:
            with np.load(lib/f'pool{n}.npz') as z:
                for k in sorted(set([0,len(z['Q'])-1])):
                    results.extend(run(n,f'pool{k}',z['Q'][k],False))
        if results:
            rows,Q,M,U=zip(*results)
            with (H/f'{kind}{n}.jsonl').open('w') as f:
                for row in rows:f.write(json.dumps(row)+'\n')
            np.savez(H/f'{kind}{n}.npz',Q=Q,masks=M,initial=U,meta=[json.dumps(r) for r in rows],L=np.full(len(Q),rows[0]['ref']-.0006))
            outs.extend(rows)
    summary=dict(base=book.name,total=len(outs),both=sum(r['peak']<r['control_peak'] and r['ratio']<1 for r in outs),novel=sum(r['parent_d4']>.04 and bool(r['active_changed']) for r in outs),seconds=time.monotonic()-st)
    (H/f'{kind}.json').write_text(json.dumps(summary,indent=2))
    print('FINISHED',summary)

