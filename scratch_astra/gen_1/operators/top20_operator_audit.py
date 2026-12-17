import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import json,re,math,time,sys
from collections import defaultdict,Counter
import numpy as np
from score_union import judge, transport, D, pd
from long_ipm import extent
from merge_contact_opt import contacts
from self_learner import SelfLearner, _topo_sig, _is_diff_topo, _basin_dist_d4
root=Path(ROOT)
base=root/'optimized-22.065097071689993.csv'
df=pd.read_csv(base)
pose={int(n):g[['x','y','angle']].to_numpy(copy=True) for n,g in df.groupby('n')}
ls={n:float(extent(q)) for n,q in pose.items()}
ref={int(n):float(g) for n,g in json.loads((root/'.public-merge-inputs'/'leader_ref.json').read_text(encoding='utf-8')).items()}
top=sorted((n for n in ref if n in ls),key=lambda n:(ref[n]-ls[n])/math.sqrt(n))[:20]
s=json.loads((root/'.learner_state.json').read_text(encoding='utf8'))
print('snapshot episode',s['episodes'],'top20',top)

import argparse
ap=argparse.ArgumentParser()
ap.add_argument('stage',choices=['telemetry','archive','family','history'])
cfg=ap.parse_args()

if cfg.stage == 'telemetry':
    p=re.compile(rb'ep=(\d+)\s+n=\s*(\d+)\s+op=(\w+)\s+\(([0-9.]+)s\) dL=([+\-.0-9]+) inc_dL=([+\-.0-9]+) d4=([.0-9]+) gate=(\d+)/(\d+)')
    w=re.compile(rb'>>> WIN n=(\d+) \(([^,]+), ([^)]+)\) dL=([.\d]+) gain=([.\d]+)')
    rows=defaultdict(list);win=defaultdict(Counter);ep=0;latest_top=[]
    with (root/'app'/'solver_live.log').open('rb') as f:
        for line in f:
            if b'ep=' in line and b' gate=' in line:
                m=p.search(line)
                if not m: continue
                e,n,op,sec,dl,inc,d4,gate,provided=m.groups()
                ep=int(e); n=int(n)
                if ep<40000: continue
                rows[ep].append((n,op.decode(),float(sec),float(dl),float(inc),float(d4),int(gate),int(provided)))
            elif b'>>> WIN' in line:
                m=w.search(line)
                if m and ep>=40000:
                    n,op,gate,dl,gain=m.groups()
                    n=int(n);op=op.decode();gate=gate.decode()
                    win[ep][(n,op,gate)]+=1
    ops=['konig_crush','family_brick_melt','sa_epitaxial_crush','elite_bhpt_crush','memetic_konig_bhpt','brick_factory_synth','insert1_niche']
    for lo,label in [(40345,'v13.1 onward'),(46139,'v13.3')]:
        selected=[r for e,rr in rows.items() if e>=lo for r in rr if r[0] in top]
        allw=Counter()
        for e,counts in win.items():
            if e>=lo:allw.update(counts)
        print(label, 'rows', len(selected),'all',sum(len(rr) for e,rr in rows.items() if e>=lo))
        for op in ops:
            r=[i for i in selected if i[1]==op]
            if not r: continue
            dls=[i[3] for i in r]; d4=[i[5] for i in r]
            wop=sum(c for (n,o,k),c in allw.items() if n in top and o==op)
            print(op,'logged',len(r),'sec',round(sum(i[2] for i in r),1),'D4<.03',sum(d<.03 for d in d4),'D4>=.15',sum(d>=.15 for d in d4),'gated eps',sum(bool(i[6]) for i in r),'positives',sum(d>0 for d in dls),'nlp wins',wop,'best',max(dls),'median',float(np.median(dls)))
        print('top win events',[(n,o,k,c) for (n,o,k),c in allw.items() if n in top])
        for n in top:
            r=[i for i in selected if i[0]==n]
            if not r: continue
            rec=s['n_stats'].get(str(n),{})
            print(n,'logged',len(r),'gated',sum(bool(i[6]) for i in r),'best',max(i[3] for i in r),'lifetime',rec.get('trials'),round(rec.get('real_gain',0),9))
    print('state buckets',s['lp_buckets'] if 'lp_buckets' in s else list(s))

if cfg.stage == 'archive':
    from sqp_ipm_polish import ipm_exact_hessian_polish
    from scipy.spatial import cKDTree
    def measure(q):
        g=float(contacts(q)[4].min(initial=0.0))
        return float(extent(q))/(1.0+g),g
    def tilt(q):
        return int(np.sum(np.abs(((q[:,2]+math.pi/4)%(math.pi/2))-math.pi/4)>.01))
    def raw(n,q):
        start=n*(n-1)//2
        return "id,n,square_id,x,y,angle\n"+''.join(f'{start+i},{n},{i},{x!r},{y!r},{a!r}\n' for i,(x,y,a) in enumerate(q.tolist()))
    def certify(n,q):
        q=q.copy(); _,g=measure(q)
        if g<0: q[:,:2]*=(1+3e-12)/(1+g)
        a=raw(n,q)
        return [judge((n,x))[1] for x in (a,transport(a))]
    learner=SelfLearner.__new__(SelfLearner)
    rank=[]
    for n in top:
        p=pose[n]
        f=root/'.elite_archive'/f'n_{n}.npz'
        ov=[]
        if f.exists():
            with np.load(f,allow_pickle=False) as z:
                for i,q in enumerate(z['arrs']):
                    L,g=measure(q)
                    so,sn=_topo_sig(p),_topo_sig(q)
                    ds=_basin_dist_d4(p,q)
                    dx=_is_diff_topo(so,sn)
                    ok,b=learner.should_polish_varL(ls[n]-L,L,ls[n],ds,ls[n],cand_tilts=tilt(q),inc_tilts=tilt(p),diff_topo=dx)
                    ov.append((L-ls[n],i,ds,dx,abs(so[2]-sn[2]),ok,q))
        ov.sort(key=lambda u:u[0])
        rank.append((n,ov))
        print(n,'dL_need_mm',round(1000*(ls[n]-ref[n]),3),'inc_sig',_topo_sig(p),'archive',len(ov),'gateA',sum(k[5] for k in ov),'d4new',sum(i[2]>=.055 for i in ov),'diffOrth',sum(i[3] for i in ov),'missedChirality',sum(not i[3] and i[4]>=10 for i in ov),'top3',[(round(1000*a,4),i,round(d,3),dx,b) for a,i,d,dx,b,ok,q in ov[:3]])
    flat=[i for n,ov in rank for i in ov]
    print('ARCH_TOTAL',len(flat),'novel',sum(i[2]>=.055 for i in flat),'orth_diff',sum(i[3] for i in flat),'missedMinor10',sum(not i[3] and i[4]>=10 for i in flat),'gateA',sum(i[5] for i in flat))
    # Direct SQP ablation: six highest-gap incumbents + real best archive from those n where possible
    for n,ov in rank[:6]+[rank[6],rank[17]]:
        incumbent=certify(n,pose[n])
        print('INC',n,incumbent)
        for i,q in [(-1,pose[n])]+([(ov[0][1],ov[0][-1])] if ov else []):
            t0=time.perf_counter()
            initial,g=measure(q)
            f,p=ipm_exact_hessian_polish(q,max_iters=24,do_buckling=True)
            print('SQP',n,i,'pre',round(1000*(initial-ls[n]),6),'post',round(1000*(f-ls[n]),6),'recovery',round(1000*(initial-f),6),'time',round(time.perf_counter()-t0,4),'dual',certify(n,p))

if cfg.stage == 'family':
    import ast,threading,copy,inspect
    from family_bricks import BrickCatalog,sat_total_penalty
    from types import SimpleNamespace
    catalog=BrickCatalog()
    assert catalog.load()
    print('loaded',len(catalog.by_shape))
    by_g=catalog.oriented_pareto_by_g(include_secondary=True)
    tree=ast.parse((root/'.public-merge-inputs'/'gpu_engine.py').read_text(encoding='utf-8-sig'))
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='GPUEngine')
    method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='prepare_family_candidates')
    exec(compile(ast.Module(body=[method],type_ignores=[]),'<local method only>','exec'))
    session=SimpleNamespace(_dp_lock=threading.Lock(),_fault_dp=None,_fault_dp_ver=-1)
    seed_count=Counter()
    b=range(192)
    A=[i%8 for i in b]
    B=[(i%8+i//24+3*((i//8)%3))%8 for i in b]
    assert Counter(A)==Counter(B)
    for ss in range(8):
        assert len({(B[i],i%6) for i in b if i%8==ss})==24
    for n in top:
        t0=time.perf_counter()
        seeds=prepare_family_candidates(session,n,ls[n],by_g,catalog)
        s=len(seeds)
        seed_count[s]+=1
        if not seeds:
            print(n,'family_fallback','s',round(time.perf_counter()-t0,3))
            continue
        va=[len({A[i] for i in b if i%s==ss}) for ss in range(s)]
        vb=[len({B[i] for i in b if i%s==ss}) for ss in range(s)]
        sl=[(float(extent(a))-ls[n],float(contacts(a)[4].min(initial=0.)),tg,(int(np.count_nonzero(m)),_topo_sig(a))) for a,m,th,tg in seeds]
        print(n,'seeds',s,'unique_open_A/B',va,vb,'seconds',round(time.perf_counter()-t0,3),'best_box',round(min(i[0] for i in sl),5),'best_exactInfl',round(min((ls[n]+i[0])/(1+i[1])-ls[n] for i in sl),5),'tags',[i[2] for i in sl])
    print('SEED_COUNT',seed_count)

if cfg.stage == 'history':
    def old341(f):
        rows=f.read_text(encoding='utf8').splitlines(keepends=True)
        if len(rows)>342:
            a=341*340//2+1
            return rows[0]+''.join(rows[a:a+341])
        return ''.join(rows)
    def j341(raw):
        return tuple(D(judge((341,t))[1]) for t in (raw,transport(raw)))
    old=j341(old341(root/'optimized-22.065253219372138.csv'))
    for f in sorted((root/'.public-merge-inputs').glob('eligible-cycle-learn*-341.csv'),key=lambda p:p.stat().st_mtime_ns):
        sides=j341(old341(f))
        new=tuple(min(x,y) for x,y in zip(old,sides))
        print('HISTORICAL',f.name,'delta modes',*(str(x-y) for x,y in zip(old,sides)),
              'dual>=1e-9',max(sides)<max(old)-D('1e-9'))
        old=new
    print('341 merged latest',j341(old341(base)))
