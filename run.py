from pathlib import Path
import sys,os,json,hashlib,time,secrets,subprocess,shutil,msvcrt,threading,math,traceback
ROOT=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
if __name__=='__main__' and sys.argv[1:2]==['soc']:
    os.environ['SQUARES_WORKERS']='1'
DATA=ROOT/'.public-merge-inputs'
sys.path[:0]=[str(DATA),str(ROOT),str(ROOT/'.cert-runtime'),str(ROOT/'.optimization-deps')]
from score_union import *
from long_ipm import polish_seed,extent
from merge_contact_opt import contacts
import long_ipm,ipm_slow
long_ipm.step=ipm_slow.step
import merge_cycle
from scipy.optimize import linprog
import scipy
import ctypes,concurrent.futures as futures

def parallelism():
    if os.environ.get('SQUARES_WORKERS'):
        return max(1,min(61,int(os.environ['SQUARES_WORKERS'])))
    memory=(ctypes.c_ulonglong*8)()
    memory[0]=ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):return 1
    return max(1,min(61,(os.cpu_count() or 2)*3//4,(memory[2]-1200*1024**2)//(650*1024**2)))

workers=parallelism()

def cpu_batch(args):
    nonce,small,p=args
    path=DATA/f'run-{nonce}.jsonl'
    cmd=[str(ROOT/'runtime/node.exe'),str(DATA/'cpu.cjs'),str(p),str(path),str(nonce)]
    subprocess.run(cmd+(['1','1'] if small else ['16','12']),check=True,cwd=ROOT)
    entries={}
    try:
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row['n'] not in entries or row['cost']<entries[row['n']]['cost']:entries[row['n']]=row
        return [(v['cost'],np.array(v['p']).reshape(-1,3)) for v in entries.values() if v['cost']<.78]
    finally:
        path.unlink(missing_ok=True)

def solve_one(job):
    if (ROOT/'STOP.txt').exists():return None
    return polish_seed(job)

def _init_v16_lp():
    # Windows worker process only: pin the first HiGHS call, before Stage 2.
    ipm_slow.IPM_OPTS=dict(ipm_slow.IPM_OPTS,threads=1)
    ipm_slow.DS_OPTS=dict(ipm_slow.DS_OPTS,threads=1)

# Release canaries: expand only after matched-budget A/B. The read-only niche
# may cover more groups; they do not thereby qualify for a GPU/SOC rollout.
V18_GPU_GROUPS=(499,303,401,341,602,853,636,530,449,585,461,582,758,789,989)
V18_SOC_GROUPS=frozenset((304,449,499,530,582,585,636,703,853,856,989))
V18_FULLSPAN_GROUPS=frozenset()
V17_GPU_GROUPS=V18_GPU_GROUPS
V17_SOC_GROUPS=V18_SOC_GROUPS
V17_FULLSPAN_GROUPS=V18_FULLSPAN_GROUPS
BRIDGE_OP='backbone_bridge_crush'

def _pin_bridge_highs():
    """Pin the process-global HiGHS scheduler BEFORE main/prefetch threads race."""
    import warnings
    from scipy.optimize import OptimizeWarning
    _init_v16_lp()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        result=linprog([1.],bounds=[(2.,3.)],method='highs-ipm',options={'threads':1})
    if not result.success:
        raise RuntimeError('HiGHS initialization: '+result.message)

def _configure_bridge(learner,gs,Ls):
    bank=learner.topo_niche
    # The promoted winner may itself be an archived seed. Prune exhausted
    # groups against the live book, then start the rotating canary at 758.
    eligible=[n for n in V18_GPU_GROUPS if n in gs and
              bank.sample(n,Ls[n],limit=1,inc_arr=gs[n])]
    eligible.sort(key=lambda n:n!=499)
    return learner.configure_bridge(eligible)

def _relax_cut(z,target):
    """Short, fixed-width nonlinear preconditioning as in the paired GPU trial."""
    from scipy.optimize import minimize
    def objective(x):
        value,grad=long_ipm._joint_obj_grad(np.r_[x,target],1000.)
        return value-target,grad[:-1]
    res=minimize(objective,z.ravel(),method='L-BFGS-B',jac=True,
                 options={'maxiter':135,'maxfun':320,'gtol':1e-9,'ftol':1e-15,'maxls':28})
    q=res.x.reshape(z.shape).copy()
    h=.5*(np.abs(np.cos(q[:,2]))+np.abs(np.sin(q[:,2])))[:,None]
    q[:,:2]-=.5*((q[:,:2]-h).min(0)+(q[:,:2]+h).max(0))
    return float(res.fun),q

def _prepare_bridge(bank,n,q,L_cur,phase=0):
    """Single CPU prefetch thread. Parent + children, never mutate gs or archive."""
    stop=(ROOT/'STOP.txt').exists
    seeds=[]
    try:
        if stop():return []
        seeds=bank.sample(n,L_cur,phase=phase,limit=2,inc_arr=q)
        if not seeds:return []
        from backbone_mincut import analyze
        from backbone_surgery import propose
        parent,_,origin=seeds[0]
        b=analyze(parent,budget=1.5,radius=.000015 if n>=700 else .00035,
                  threshold=1e-4,cancelled=stop)
        if stop():return []
        cut='unavailable'
        kkt=0
        if b is not None:
            cut=f'{len(b.cut_x)}/{len(b.cut_y)}'
            # A surviving contact path is not a proof against a mobile field.
            # Keep the unmodified parents even when no safe surgery is found.
            target=L_cur-.00060
            ranked=[]
            for i,(z,mask,meta) in enumerate(propose(parent,target,b,limit=4,phase=phase)):
                if stop():return []
                penalty,z=_relax_cut(z,target)
                if not np.isfinite(penalty) or not np.isfinite(z).all():continue
                info=dict(meta,tag=f"kkt:{i}:"+origin['tag'],parent=origin['tag'])
                ranked.append((penalty,(z,mask,info)))
            ranked.sort(key=lambda item:item[0])
            for _,seed in ranked[:2]:
                seeds.append(seed)
                kkt+=1
        if n in V18_FULLSPAN_GROUPS and not stop():
            from fullspan_fault_slip import fullspan_seed
            item=fullspan_seed(parent,L_cur,seed=phase)
            if item is not None:seeds=seeds[:5]+[item]
        print(f"[prefetch17] n={n} phase={phase} parent={origin['tag']} cut={cut} kkt={kkt} seeds={len(seeds)}",flush=True)
    except Exception as exc:
        print(f'[prefetch17] n={n} retained={len(seeds)} error={exc}',flush=True)
    return [] if stop() else seeds[:6]

def solve_v16(job):
    stop=ROOT/'STOP.txt'
    if stop.exists():return None
    fallback=[]
    canary=len(job[1]) in V18_SOC_GROUPS
    result=polish_seed(job,stage4=fallback,stage4_v17=canary)
    if not fallback:return result
    if stop.exists():return None
    try:
        from corner_soc import _certify
        path=best()
        meta=json.loads(path.with_suffix('.json').read_bytes())
        payload=path.read_bytes()
        if meta.get('valid')!=[1000,1000] or hashlib.sha256(payload).hexdigest()!=meta.get('sha256'):
            raise ValueError('uncertified Stage4 baseline')
        _,n,arr,gain=result
        txt=payload.decode('utf8')
        proof=_certify((split(txt),split(transport(txt))),n,arr,margin=0 if canary else None)
        if stop.exists():return None
        if proof is not None and best()==path:
            # First return slot is private to the async LP pool. Keep four items.
            return ('soc17' if canary else 'soc16',path.name,proof[0],meta['sha256'],fallback[0]),n,arr,gain
    except Exception as exc:
        print('Stage4 certificate skipped',job[0],str(exc),flush=True)
    return fallback[0]

def _publish_v16(tag,n,L_new,L_old,current):
    if (ROOT/'STOP.txt').exists() or not L_new<L_old or tag[1]!=current.name or current!=best():
        return False
    meta=json.loads(current.with_suffix('.json').read_bytes())
    if (meta.get('valid')!=[1000,1000] or meta.get('sha256')!=tag[3]
            or hashlib.sha256(current.read_bytes()).hexdigest()!=tag[3]):return False
    from corner_soc import _emit
    _emit(DATA,n,tag[2],algorithm=tag[0])
    return True

for m in (pd,np,scipy,mp):
    assert Path(m.__file__).resolve().is_relative_to(ROOT),m.__file__

OUTPUT=ROOT/'results'
OUTPUT.mkdir(exist_ok=True)
start='optimized-22.068443400467453.csv'
seed='optimized-22.067486159019166.csv'

def scores(p):return [D(v) for v in json.loads(p.with_suffix('.json').read_text())['scores']]
def best():
    return min((p for p in ROOT.glob('optimized-*.csv') if p.with_suffix('.json').exists() and p.name<=seed),key=lambda p:max(scores(p)))

def verified(p):
    h=hashlib.sha256((ROOT/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py').read_bytes()).hexdigest()[:12]+'-'+mp.__version__
    cache={}
    for f in [ROOT/('merge-metric-'+h+'.jsonl'),DATA/('checked-'+h+'.jsonl')]:
        cache.update(json.loads(line) for line in f.read_text().splitlines() if line.strip())
    meta=json.loads(p.with_suffix('.json').read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256']
    raw=p.read_text(encoding='utf8')
    for mode,expected in zip((raw,transport(raw)),scores(p)):
        groups=split(mode)
        assert len(groups)==1000
        assert sum(D(cache[key(g)])/D(n).sqrt()-1 for n,g in enumerate(groups,1))==expected
        for i in (1,25):
            assert judge((i,groups[i-1]))[1] is not None
    print('Verified 1000 x 2:',p.name,*scores(p),flush=True)

def milestone(p):
    log=OUTPUT/'history.json'
    history=json.loads(log.read_text()) if log.exists() else [start]
    base=ROOT/history[-1]
    if not base.exists() or not base.with_suffix('.json').exists():base=p
    delta=min(a-b for a,b in zip(scores(base),scores(p)))
    target_val=D(os.environ.get('SQUARES_TARGET','22.00'))
    done=max(scores(p))<=target_val
    print('Gain since last milestone:',delta,flush=True)
    if base!=p and (done or delta>=D('.001')):
        verified(p)
        target=OUTPUT/p.name
        if not target.exists():
            with target.open('xb') as f:f.write(p.read_bytes())
        assert target.read_bytes()==p.read_bytes()
        history.append(p.name)
        temp=log.with_suffix('.tmp')
        temp.write_text(json.dumps(history))
        os.replace(temp,log)
        print('Saved:',target,flush=True)
    return done

def write_eligible_csv(n,arr,tag):
    out=DATA/f'eligible-cycle-{tag}-{n}.csv'
    tmp=out.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','n','square_id','x','y','angle'])
        w.writerows([n*(n-1)//2+k,n,k,*row] for k,row in enumerate(arr.tolist()))
    os.replace(tmp,out)
    return out

def count_tilts(arr):
    ang=np.abs(((arr[:,2]+np.pi/4)%(np.pi/2))-np.pi/4)
    return int(np.sum(ang>0.01))

def load_incumbents(p):
    df=pd.read_csv(p)
    gs={};Ls={};tilts={}
    for n,g in df.groupby('n'):
        arr=g[['x','y','angle']].to_numpy().copy()
        n_int=int(n)
        gs[n_int]=arr
        Ls[n_int]=float(extent(arr))
        tilts[n_int]=count_tilts(arr)
    return gs,Ls,tilts

def run_cpu_only(p):
    """Fallback CPU-only synchronous mode."""
    from self_learner import SelfLearner
    learner=SelfLearner(ROOT,DATA)
    gs,Ls,tilts=load_incumbents(p)
    while not (ROOT/'STOP.txt').exists() and not milestone(p):
        try:
            learner.write_cpu_targets(Ls,tilts)
            nonce=secrets.randbits(31)
            with futures.ThreadPoolExecutor(max_workers=workers) as pool:
                raw=[item for batch in pool.map(cpu_batch,[(nonce+i,False,p) for i in range(workers)]) for item in batch]
            by_n={}
            for cost,q in raw:by_n.setdefault(len(q),[]).append((cost,q))
            picked=[]
            for n_val,items in by_n.items():
                items.sort(key=lambda x:x[0])
                picked.append(items[0])
            picked.sort(key=lambda x:x[0])
            jobs=[q for _,q in picked[:64]]
            wrote=0
            if jobs:
                with futures.ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
                    results=list(pool.map(solve_one,[('cpu',q,Ls[len(q)],.024) for q in jobs]))
                for i,res in enumerate(results):
                    if res is None:continue
                    _,n_val,arr,gain=res
                    if arr is None or gain<1e-11 or extent(arr)>=Ls[n_val]-1e-11:continue
                    Ls[n_val]=float(extent(arr));gs[n_val]=arr;tilts[n_val]=count_tilts(arr)
                    write_eligible_csv(n_val,arr,f'cpu{nonce}-{i}')
                    print(n_val,'gain',gain,flush=True)
                    wrote+=1
            if wrote>0:
                merge_cycle.main()
                p=best()
                if milestone(p):break
        except Exception as exc:
            print('CPU cycle error (retrying in 5s):',exc,flush=True)
            traceback.print_exc()
            time.sleep(5)
    return p

def run_async_self_learning(p,use_cpu_search=True):
    """Full asynchronous self-learning GPU-FIRE + CPU-FIRE + Priority LP + L-Shell Cascade + Async Merge."""
    from self_learner import SelfLearner,build_l_shell_lift,_topo_sig,_is_diff_topo
    from gpu_engine import GPUEngine
    from periodic_grow import build_periodic_donor_bank
    from family_bricks import BrickCatalog,extract_subbricks_from_packing
    from brick_sniper import extract_extended_bricks

    learner=SelfLearner(ROOT,DATA)
    bank=learner.topo_niche
    gs,Ls,tilts=load_incumbents(p)
    try:
        _pin_bridge_highs()
        bridge_groups=_configure_bridge(learner,gs,Ls)
    except Exception as exc:
        print('Bridge disabled:',exc,flush=True)
        bridge_groups=learner.configure_bridge(())
    print(f'[niche18] protected={bank.count} groups={len(bank.groups)} bridge={bridge_groups} '
          f'soc={sorted(V18_SOC_GROUPS)} error={bank.error}',flush=True)
    gpu=GPUEngine(DATA/'packing_gpu_fire.cu')
    try:
        rep_g,rep_rm=learner.repair_stale_elites(gs,Ls)
        if rep_g or rep_rm:
            print(f'Elite archive repaired cleanly: {rep_g} groups normalized/re-scored ({rep_rm} stale entries pruned)',flush=True)
    except Exception as exc:
        print('Elite archive repair warning:',exc,flush=True)
    learner.write_cpu_targets(Ls,tilts)
    try:
        t_pg=time.monotonic()
        periodic_bank=build_periodic_donor_bank(gs,Ls,learner.leader_ref,max_per_group=2)
        print(f'Periodic cross-shell crystal bank ready in {time.monotonic()-t_pg:.1f}s ({len(periodic_bank)} groups covered)',flush=True)
    except Exception as exc:
        print('Periodic bank init warning:',exc,flush=True)
        periodic_bank={}

    brick_cat=BrickCatalog()
    brick_by_g={}
    bricks_dirty=[False,[]]
    try:
        t_bc=time.monotonic()
        if not brick_cat.load():
            brick_cat.harvest_all(p,include_zip=False,include_elites=True)
            brick_cat.save()
        brick_by_g=brick_cat.oriented_pareto_by_g(include_secondary=True)
        print(f'Macro-Family Pareto Brick Catalog ready in {time.monotonic()-t_bc:.1f}s ({len(brick_cat.by_shape)} shapes, {sum(len(v) for v in brick_cat.by_shape.values())} bricks)',flush=True)
    except Exception as exc:
        print('Brick catalog init warning:',exc,flush=True)

    state_lock=threading.Lock()
    stop_event=threading.Event()
    current_best=[p]
    pending_merges=[0]
    lp_workers=max(4,min(6,workers//3))
    cpu_workers=max(2,min(16,workers-lp_workers)) if use_cpu_search else 0
    max_inflight=lp_workers*2
    inflight={}  # future -> (n, op, reg, params, bucket, optional D4 failure ticket)

    print(f'Self-Learning Async Engine v18 ready: Guarded 4-Corner CUDA + 53-Group Protected Niches + ACH1 Cross-Shell Bank + Fixed Brick Factory + KKT Backbone Bridge + Exact-Hessian IPM + Stage-4 Sparse SOC-IPM + D4 Cooldown + {lp_workers} LP + {cpu_workers} CPU-FIRE',flush=True)
    print(learner.telemetry_summary(Ls),flush=True)

    lp_pool=futures.ProcessPoolExecutor(max_workers=lp_workers,initializer=_init_v16_lp)
    prefetch_pool=futures.ThreadPoolExecutor(max_workers=1)
    urgent_gen=[0]
    last_brick_save=[time.monotonic()]

    def submit_lp(n_val,q_arr,op,reg,params,bucket_key,trust=0.014,diff=None):
        with state_lock:
            cap=max_inflight+4 if bucket_key=='beat_Ln' else max_inflight
            if len(inflight)>=cap or stop_event.is_set():
                return False
            L_cur=Ls[n_val]
            fut=lp_pool.submit(solve_v16,(op,q_arr,L_cur,trust))
            ticket=(q_arr.copy(),diff[0],diff[1],L_cur) if diff is not None else None
            inflight[fut]=(n_val,op,reg,params,bucket_key,ticket)
            return True

    def drain_lp():
        done_items=[]
        with state_lock:
            done_futs=[f for f in list(inflight) if f.done()]
            for f in done_futs:
                meta=inflight.pop(f)
                done_items.append((f,meta))
        for f,(n_val,op,reg,params,bucket_key,ticket) in done_items:
            try:
                res=f.result()
            except Exception as exc:
                print(f'LP error n={n_val} ({op}):',exc,flush=True)
                continue
            if res is None:continue
            tag16,n_res,arr,gain=res
            soc16=isinstance(tag16,tuple) and len(tag16)==5 and tag16[0] in ('soc16','soc17')
            with state_lock:
                real_gain=0.0
                if arr is not None:
                    new_L=float(extent(arr))
                    if soc16:
                        try:
                            soc16=_publish_v16(tag16,n_res,new_L,Ls[n_res],current_best[0])
                        except Exception as exc:
                            print('Stage4 publish skipped',n_res,str(exc),flush=True)
                            soc16=False
                        if not soc16:
                            _,_,arr,gain=tag16[4]
                            if arr is None or (ROOT/'STOP.txt').exists():
                                learner.record_lp_result(n_res,op,reg,params,bucket_key,real_gain)
                                continue
                            new_L=float(extent(arr))
                    if soc16 and new_L>=Ls[n_res]-5e-7:
                        # A certified micro-win need not reset elites or launch an L-shell cascade.
                        dL=Ls[n_res]-new_L
                        real_gain=dL/math.sqrt(n_res)
                        Ls[n_res]=new_L;gs[n_res]=arr;tilts[n_res]=count_tilts(arr)
                        pending_merges[0]+=1
                        print(f'>>> {tag16[0].upper()} n={n_res} ({op}, {bucket_key}) dL={dL:.3e} gain={real_gain:.3e}',flush=True)
                        learner.record_lp_result(n_res,op,reg,params,bucket_key,real_gain)
                        continue
                    if new_L<Ls[n_res]-5e-7:
                        real_gain=(Ls[n_res]-new_L)/math.sqrt(n_res)
                        dL=Ls[n_res]-new_L
                        old_arr=gs[n_res].copy()
                        Ls[n_res]=new_L;gs[n_res]=arr;tilts[n_res]=count_tilts(arr)
                        tag=f'learn{secrets.randbits(28)}-{op[:6]}'
                        if not soc16:write_eligible_csv(n_res,arr,tag)
                        pending_merges[0]+=1
                        learner.shift_elites_on_win(n_res,old_arr,arr,dL)
                        learner.enqueue_causal(n_res,Ls,tilts,dL=dL)
                        urgent_gen[0]+=1
                        try:
                            new_b=0
                            for b in extract_subbricks_from_packing(arr,f'live{n_res}')+extract_extended_bricks(arr,f'elive{n_res}'):
                                if brick_cat.add(b):
                                    new_b+=1
                            if new_b>0:
                                brick_by_g.clear()
                                brick_by_g.update(brick_cat.oriented_pareto_by_g(include_secondary=True))
                                bricks_dirty[0]=True
                        except Exception:
                            pass
                        print(f'>>> WIN n={n_res} ({op}, {bucket_key}) dL={dL:.6f} gain={real_gain:.9f} new_L={new_L:.7f}',flush=True)

                        # Instant recursive L-shell cascade: n -> n + 2*floor(L) + 1
                        cur_n,cur_arr,cur_L=n_res,arr,new_L
                        while True:
                            k_sh=int(math.floor(cur_L))
                            n_up=cur_n+2*k_sh+1
                            if n_up>1000 or n_up not in Ls:break
                            lifted=build_l_shell_lift(cur_arr,cur_L)
                            g_up=contacts(lifted)[4].min(initial=0.0)
                            if g_up<0.0:
                                lifted[:,:2]*=(1.0+1e-12)/(1.0+g_up)
                            L_up=float(extent(lifted))
                            if L_up<Ls[n_up]-5e-7:
                                cg=(Ls[n_up]-L_up)/math.sqrt(n_up)
                                dL_up=Ls[n_up]-L_up
                                old_up=gs[n_up].copy()
                                Ls[n_up]=L_up;gs[n_up]=lifted;tilts[n_up]=count_tilts(lifted)
                                write_eligible_csv(n_up,lifted,f'cascade{secrets.randbits(24)}')
                                pending_merges[0]+=1
                                learner.shift_elites_on_win(n_up,old_up,lifted,dL_up)
                                learner.enqueue_causal(n_up,Ls,tilts,dL=dL_up)
                                print(f'>>> CASCADE L-SHELL {cur_n}->{n_up} dL={cg*math.sqrt(n_up):.6f} gain={cg:.9f} new_L={L_up:.7f}',flush=True)
                                cur_n,cur_arr,cur_L=n_up,lifted,L_up
                            else:
                                if L_up<Ls[n_up]+0.030:
                                    learner.update_elites(n_up,[(float(L_up-Ls[n_up]),lifted)],inc_arr=gs[n_up])
                                break
                # Negative cache only for completed, non-improving attempts.
                # Busy pools, stale baselines, LP exceptions and wins never poison it.
                if ticket is not None and real_gain==0 and ticket[3]==Ls[n_res] and not stop_event.is_set():
                    learner.remember_topology(n_res,*ticket)
                learner.record_lp_result(n_res,op,reg,params,bucket_key,real_gain)

    def cpu_search_loop():
        while not stop_event.is_set() and not (ROOT/'STOP.txt').exists():
            try:
                with state_lock:
                    src_p=current_best[0]
                nonce=secrets.randbits(31)
                with futures.ThreadPoolExecutor(max_workers=cpu_workers) as cpool:
                    raw=[item for batch in cpool.map(cpu_batch,[(nonce+i,False,src_p) for i in range(cpu_workers)]) for item in batch]
                if stop_event.is_set() or (ROOT/'STOP.txt').exists():break
                by_n={}
                for cost,q in raw:by_n.setdefault(len(q),[]).append((cost,q))
                picked=[]
                for n_val,items in by_n.items():
                    items.sort(key=lambda x:x[0])
                    picked.append(items[0])
                picked.sort(key=lambda x:x[0])
                # v12 LP Starvation Fix: cpu_fire had 0.09% WR (4/4574) — cap at 3 & yield whenever LP workers busy!
                for cost,q in picked[:3]:
                    if stop_event.is_set():break
                    with state_lock:
                        lp_busy=len(inflight)>=max(2,lp_workers-1)
                    if lp_busy:break
                    submit_lp(len(q),q,'cpu_fire','cpu',None,'cpu',trust=0.020)
            except Exception as exc:
                print('CPU search thread warning (retrying in 5s):',exc,flush=True)
                time.sleep(5)

    def merge_loop():
        last_merge=time.monotonic()
        while not stop_event.is_set():
            time.sleep(5)
            if (ROOT/'STOP.txt').exists():
                stop_event.set()
                break
            do_merge=False
            with state_lock:
                if pending_merges[0]>0 and (time.monotonic()-last_merge>=45.0 or pending_merges[0]>=5):
                    do_merge=True
                    pending_merges[0]=0
            if do_merge:
                try:
                    merge_cycle.main()
                    new_p=best()
                    done=milestone(new_p)
                    with state_lock:
                        current_best[0]=new_p
                        learner.write_cpu_targets(Ls,tilts)
                        if bricks_dirty[0]:
                            try:
                                brick_cat.save()
                                bricks_dirty[0]=False
                                last_brick_save[0]=time.monotonic()
                            except Exception:
                                pass
                    last_merge=time.monotonic()
                    if done:
                        stop_event.set()
                        break
                except Exception as exc:
                    print('Merge thread warning:',exc,flush=True)
                    traceback.print_exc()
            else:
                with state_lock:
                    need_bsave=bricks_dirty[0] and (time.monotonic()-last_brick_save[0]>=600.0)
                    if need_bsave:
                        try:
                            brick_cat.save()
                            bricks_dirty[0]=False
                            last_brick_save[0]=time.monotonic()
                        except Exception:
                            pass

    threads=[]
    if cpu_workers>0:
        t_cpu=threading.Thread(target=cpu_search_loop,name='cpu_search',daemon=True)
        t_cpu.start();threads.append(t_cpu)
    t_merge=threading.Thread(target=merge_loop,name='merge_cert',daemon=True)
    t_merge.start();threads.append(t_merge)

    def build_ep_job_locked(exclude_n=None):
        n_j,op_j,params_j,reg_j=learner.select_episode(Ls,tilts,exclude_n=exclude_n)
        is_konig=op_j in ('konig_crush','memetic_konig_bhpt')
        snap_keys=range(max(50,n_j-5),min(1000,n_j+6)+1) if is_konig else (n_j-1,n_j,n_j+1)
        gs_snap={k:gs[k].copy() for k in snap_keys if k in gs}
        Ls_snap={k:Ls[k] for k in snap_keys if k in Ls}
        elites=learner.load_elites(n_j)
        nbr_elites=[]
        cross_donors=[]
        if is_konig:
            # Proximity-ordered neighbor elites (+1, -1, +2, -2, +3, -3) so nbr_el[:6] uses closest/densest neighbors first!
            for dm in (1,-1,2,-2,3,-3):
                m_el=n_j+dm
                if 50<=m_el<=1000:
                    for _,eq in learner.load_elites(m_el)[:2]:
                        nbr_elites.append(eq)
            # Stratified cross-shell donors interleaved so cross_src[:6] always spans periodic + dk-1 + dk+1 + dk+2!
            k_sh=int(math.floor(Ls[n_j])); S_sh=n_j-k_sh*k_sh
            pb_list=[p_arr.copy() for p_arr in periodic_bank.get(n_j,())[:2]]
            d_m1=[]
            if k_sh-1>=10:
                for dS in (0,-1,1):
                    mc=(k_sh-1)**2+S_sh+dS
                    if mc in gs and (Ls[mc]+1)<Ls[n_j]+0.018:
                        d_m1.append((Ls[mc]+1-Ls[n_j],mc))
                d_m1.sort()
            d_p1=[]
            if k_sh+1<=31:
                for dS in (0,1,-1,2,-2):
                    mc=(k_sh+1)**2+S_sh+dS
                    if mc in gs and (Ls[mc]-1)<Ls[n_j]+0.015:
                        d_p1.append((Ls[mc]-1-Ls[n_j],mc))
                d_p1.sort()
            d_p2=[]
            if k_sh+2<=31:
                for dS in (0,1,-1,2,-2):
                    mc=(k_sh+2)**2+S_sh+dS
                    if mc in gs and (Ls[mc]-2)<Ls[n_j]+0.015:
                        d_p2.append((Ls[mc]-2-Ls[n_j],mc))
                d_p2.sort()
            x_pools=[
                pb_list,
                [build_l_shell_lift(gs[mc],Ls[mc]) for _,mc in d_m1[:2]],
                [gs[mc].copy() for _,mc in d_p1[:2]],
                [gs[mc].copy() for _,mc in d_p2[:2]],
            ]
            for slot in range(2):
                for pl in x_pools:
                    if slot<len(pl):
                        cross_donors.append(pl[slot])
        return (n_j,op_j,params_j,reg_j,gs_snap,Ls_snap,elites,nbr_elites,cross_donors,tilts[n_j],Ls[n_j],urgent_gen[0])

    bridge_phase={}
    def dispatch_bridge(job):
        # Job snapshot comes from build_ep_job_locked; no shared mutable elite.
        n=job[0]
        phase=bridge_phase.get(n,0)
        bridge_phase[n]=phase+1
        return prefetch_pool.submit(_prepare_bridge,bank,n,job[4][n],job[10],phase)

    def launch_prefetch(exclude_n=None):
        with state_lock:
            job=build_ep_job_locked(exclude_n=exclude_n)
            bg_snap=dict(brick_by_g) if job[1]=='family_brick_melt' else None
            use_bf=(job[1]=='brick_factory_synth')
        if job[1]==BRIDGE_OP:
            fut=dispatch_bridge(job)
        elif job[1] in ('konig_crush','memetic_konig_bhpt'):
            fut=prefetch_pool.submit(gpu.prepare_konig_hybrids,job[0],job[4],job[5],job[6],job[7],job[8])
        elif job[1]=='family_brick_melt' and (bg_snap or brick_cat is not None):
            fut=prefetch_pool.submit(gpu.prepare_family_candidates,job[0],job[10],bg_snap,brick_cat)
        elif use_bf:
            fut=prefetch_pool.submit(gpu.prepare_brick_factory,job[0],job[10],brick_cat)
        elif job[1] in ('elite_bhpt_crush','fp64_bhpt_crush'):
            # Pre-populate LP-dual cache asynchronously for BOTH n and DEL1(n+1) -> 0.00s GPU stall!
            prefetch_pool.submit(gpu._get_dual_weights,job[0],job[4][job[0]],job[5][job[0]])
            if (job[0]+1) in job[4] and (job[5][job[0]+1]-job[5][job[0]]<0.032):
                prefetch_pool.submit(gpu._get_dual_weights,job[0]+1,job[4][job[0]+1],job[5][job[0]+1])
            fut=None
        else:
            fut=None
        return (job,fut)

    next_pref=None
    try:
        while not stop_event.is_set() and not (ROOT/'STOP.txt').exists():
            try:
                drain_lp()
                use_pref=None
                if next_pref is not None:
                    p_job,p_fut=next_pref
                    next_pref=None
                    with state_lock:
                        stale=(p_job[11]!=urgent_gen[0]) or (abs(Ls[p_job[0]]-p_job[10])>1e-11)
                    if not stale:
                        use_pref=(p_job,p_fut)

                if use_pref is not None:
                    job,p_fut=use_pref
                    p_res=p_fut.result() if p_fut is not None else None
                    pre_hybrids=p_res if job[1] in ('konig_crush','memetic_konig_bhpt') else None
                    pre_family=p_res if job[1]=='family_brick_melt' else None
                    pre_brick=p_res if job[1]=='brick_factory_synth' else None
                    pre_bridge=p_res if job[1]==BRIDGE_OP else None
                else:
                    with state_lock:
                        job=build_ep_job_locked(exclude_n=None)
                        bg_snap=dict(brick_by_g) if job[1]=='family_brick_melt' else None
                    pre_bridge=dispatch_bridge(job).result() if job[1]==BRIDGE_OP else None
                    pre_hybrids=None
                    pre_family=gpu.prepare_family_candidates(job[0],job[10],bg_snap,brick_cat) if (job[1]=='family_brick_melt' and (bg_snap or brick_cat is not None)) else None
                    pre_brick=gpu.prepare_brick_factory(job[0],job[10],brick_cat) if job[1]=='brick_factory_synth' else None

                n,op,params,reg,gs_snap,Ls_snap,elites,nbr_elites,cross_donors,inc_tilts_n,_,_=job

                if op==BRIDGE_OP and not pre_bridge:
                    # The bank may be exhausted after a later live win. No
                    # dummy GPU attempt, no D4/LP ticket or learner penalty.
                    continue

                # Overlap NEXT episode's CPU Phase-1 with THIS episode's GPU work (defer when brick_factory_synth may mutate brick_cat!)
                if op!='brick_factory_synth' and not stop_event.is_set() and not (ROOT/'STOP.txt').exists():
                    next_pref=launch_prefetch(exclude_n=n)

                best_dL,inc_inf,best_inf,best_dist,top_cands,new_elites,elapsed=gpu.run_episode(
                    n,op,params,gs_snap,Ls_snap,elites,ROOT/'STOP.txt',
                    nbr_elites=nbr_elites,cross_donors=cross_donors,pre_hybrids=pre_hybrids,
                    pre_family=pre_family,pre_brick=pre_brick,brick_cat=brick_cat,
                    brick_by_g=brick_by_g,bricks_dirty=bricks_dirty,pre_bridge=pre_bridge
                )

                passing_cands=[]
                n_binc=0
                n_dtop=0
                with state_lock:
                    if bricks_dirty[1]:
                        for bw,bh,bg,bf in bricks_dirty[1]:
                            # v13 Zero-Flood Routing: rank PURELY by real gap_score (>1e-5), hard-skip cliffs (L%1>=0.995),
                            # queue AT MOST 1 unlocked downstream lagger at the FIFO tail (never LIFO hijack!).
                            down=[]
                            for nd in range(105,1001):
                                md=int(math.isqrt(nd)); Sd=nd-md*md
                                if Sd>=bg and bw+bh<=md+3 and (Ls[nd]-md)>bf+0.001 and (Ls[nd]%1.0)<0.995:
                                    gs_nd=learner.gap_score(nd,Ls[nd])
                                    if gs_nd>1e-5:
                                        down.append((gs_nd,nd))
                            down.sort(reverse=True)
                            for _,nd in down[:1]:
                                item=(nd,'family_brick_melt')
                                if item not in learner.urgent:
                                    learner.urgent.append(item)
                                rec_d=learner._n_rec(nd)
                                rec_d['op_dry']['family_brick_melt']=0
                        bricks_dirty[1].clear()
                    if new_elites:
                        if learner.update_elites(n,new_elites,inc_arr=gs[n]):
                            learner.on_topo_breakthrough(n,Ls,tilts)
                    inc_sig_n=_topo_sig(gs[n])
                    for dL_c,q_cand,inf_c,dist_c,gap_c in top_cands:
                        diff_c=_is_diff_topo(_topo_sig(q_cand),inc_sig_n)
                        ok_c,bk_c=learner.should_polish_varL(dL_c,inf_c,inc_inf,dist_c,Ls[n],reg=reg,cand_tilts=count_tilts(q_cand),inc_tilts=inc_tilts_n,diff_topo=diff_c)
                        if ok_c:
                            if bk_c=='beat_inc':
                                if n_binc>=1:continue
                                n_binc+=1
                            elif bk_c=='diff_topo':
                                if n_dtop>=1:continue
                                if not learner.admit_topology(n,q_cand,dL_c,inf_c,Ls[n]):continue
                                n_dtop+=1
                            passing_cands.append((dL_c,q_cand,inf_c,dist_c,gap_c,bk_c))
                    passed=bool(passing_cands)
                    learner.record_gpu_episode(n,op,reg,params,best_dL,inc_inf,best_inf,best_dist,elapsed,passed)
                    ep=learner.state['episodes']
                    if op==BRIDGE_OP or passed or best_dL>-0.00025 or ep%5==0:
                        print(f'ep={ep} n={n:4d} op={op:20s} ({elapsed:.1f}s) dL={best_dL:+.6f} inc_dL={Ls[n]-inc_inf:+.6f} d4={best_dist:.3f} gate={len(passing_cands)}/{len(top_cands)}',flush=True)
                    if ep%20==0:
                        learner.write_cpu_targets(Ls,tilts)
                        print(learner.telemetry_summary(Ls),flush=True)

                for dL_c,q_cand,inf_c,dist_c,gap_c,bk_c in passing_cands:
                    t_lp=0.009 if gap_c>-1e-5 else 0.013
                    diff=(dL_c,inf_c) if bk_c=='diff_topo' else None
                    submit_lp(n,q_cand,op,reg,params,bk_c,trust=t_lp,diff=diff)
                drain_lp()
            except Exception as exc:
                print('GPU episode error (retrying in 5s):',exc,flush=True)
                traceback.print_exc()
                time.sleep(5)
    finally:
        stop_event.set()
        prefetch_pool.shutdown(wait=True)
        # Drain finished/running LP work gracefully
        lp_pool.shutdown(wait=True)
        drain_lp()
        learner.save(force=True)
        if bricks_dirty[0]:
            try:
                brick_cat.save()
                bricks_dirty[0]=False
            except Exception as exc:
                print('Final brick catalog save warning:',exc,flush=True)
        if pending_merges[0]>0:
            try:
                merge_cycle.main()
                current_best[0]=best()
                milestone(current_best[0])
            except Exception as exc:
                print('Final merge warning:',exc,flush=True)
    return current_best[0]

def run(mode):
    if mode=='soc':
        from corner_soc import run_soc
        p=best()
        verified(p)
        return run_soc(p,best,sys.argv[2:])
    print('Parallel workers:',workers,flush=True)
    p=best()
    verified(p)
    if mode=='test':
        _pin_bridge_highs()
        cpu_batch((secrets.randbits(31),True,p))
        # Verify v23 Hyper-Engine, merge_cycle, scheduler, STOP queue, and CUDA compile/execution
        sys.path.insert(0,str(ROOT/'app'))
        sys.path.insert(0,str(ROOT/'scratch_codex'/'gen_51'))
        import hyper_desktop_engine
        import seam_compiler
        import test_v21_regression
        cpu_only=('--cpu-only' in sys.argv[2:]) or (os.environ.get('SQUARES_TEST_CPU_ONLY')=='1')
        test_v21_regression.run_all(run_live_gpu=not cpu_only)
        import test_v23
        test_v23.run_all()
        print('CPU, Node, and v23 Hyper-Engine + CUDA regression OK',flush=True)
        return
    if mode=='merge':
        merge_cycle.main()
        verified(best())
        milestone(best())
        return
    if milestone(p):
        print('Already reached target! Best:',p.name,flush=True)
        return
    if mode=='v18':
        p=run_async_self_learning(p,use_cpu_search=True)
    elif mode=='cpu':
        try:
            sys.path.insert(0,str(ROOT/'app'))
            from hyper_desktop_engine import run_desktop_cpu
            p=run_desktop_cpu()
        except Exception as exc:
            print('v21 CPU engine fallback to classic CPU:',exc,flush=True)
            traceback.print_exc()
            p=run_cpu_only(p)
    elif mode=='gpu':
        try:
            sys.path.insert(0,str(ROOT/'app'))
            from hyper_desktop_engine import run_desktop_hyper
            p=run_desktop_hyper(mode='gpu')
        except Exception as exc:
            print('v21 GPU Hyper-Engine fallback to v18 GPU:',exc,flush=True)
            traceback.print_exc()
            p=run_async_self_learning(p,use_cpu_search=False)
    else:
        try:
            sys.path.insert(0,str(ROOT/'app'))
            from hyper_desktop_engine import run_desktop_hyper
            p=run_desktop_hyper(mode='both')
        except Exception as exc:
            if os.environ.get('SQUARES_V23_REQUIRED')=='1':
                raise
            print('v23 Hyper-Engine fallback to v18/CPU:',exc,flush=True)
            traceback.print_exc()
            try:
                p=run_async_self_learning(p,use_cpu_search=True)
            except Exception as exc2:
                print('v18 GPU fallback failed, using CPU:',exc2,flush=True)
                p=run_cpu_only(p)
    print('Stopped. Best:',p.name,flush=True)

if __name__=='__main__':
    with (ROOT/'run.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(sys.argv[1])
