import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
P=Path(ROOT)
D=Path(__file__).resolve().parent
G=D.parent

src=(P/'run.py').read_text(encoding='utf8')
def rep(old,new):
    global src
    count=src.count(old)
    if count!=1:raise ValueError((count,old))
    src=src.replace(old,new)
rep("""if __name__=='__main__' and sys.argv[1:2]==['soc']:
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['OMP_NUM_THREADS']='1'""","""os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
if __name__=='__main__' and sys.argv[1:2]==['soc']:""")
helper=(D/'helper.txt').read_text(encoding='utf-8-sig').replace('frozenset((582,636))','frozenset((582,636,989))')
rep('def solve_v16(job):',helper.rstrip()+'\n\ndef solve_v16(job):')
rep('    result=polish_seed(job,stage4=fallback)',"""    canary=len(job[1]) in V17_SOC_GROUPS
    result=polish_seed(job,stage4=fallback,stage4_v17=canary)""")
rep('proof=_certify((split(txt),split(transport(txt))),n,arr)', 'proof=_certify((split(txt),split(transport(txt))),n,arr,margin=0 if canary else None)')
rep("return ('soc16',path.name", "return ('soc17' if canary else 'soc16',path.name")
rep("_emit(DATA,n,tag[2],algorithm='soc16')","_emit(DATA,n,tag[2],algorithm=tag[0])")
rep('tag16[0]=="soc16"', "tag16[0] in ('soc16','soc17')")
rep('>>> SOC16 n={n_res}', '>>> {tag16[0].upper()} n={n_res}')
rep("""    learner=SelfLearner(ROOT,DATA)
    gpu=GPUEngine""","""    learner=SelfLearner(ROOT,DATA)
    bank=learner.topo_niche
    gs,Ls,tilts=load_incumbents(p)
    try:
        _pin_bridge_highs()
        bridge_groups=_configure_bridge(learner,gs,Ls)
    except Exception as exc:
        print('Bridge disabled:',exc,flush=True)
        bridge_groups=learner.configure_bridge(())
    print(f'[niche17] protected={bank.count} groups={len(bank.groups)} bridge={bridge_groups} '
          f'soc={sorted(V17_SOC_GROUPS)} error={bank.error}',flush=True)
    gpu=GPUEngine""")
rep("    gpu=GPUEngine(DATA/'packing_gpu_fire.cu')\n    gs,Ls,tilts=load_incumbents(p)", "    gpu=GPUEngine(DATA/'packing_gpu_fire.cu')")
rep('Async Engine v16 ready: Guarded 4-Corner CUDA + Exact-Hessian IPM + Stage-4 Sparse SOC-IPM + Recency-ROI Scheduler + D4-Centered Elites + Gen-2 Memetic Reset', 'Async Engine v17 ready: Guarded 4-Corner CUDA + KKT Backbone Bridge + Exact-Hessian IPM + Stage-4 Sparse SOC-IPM + Protected Niches + D4 Cooldown')
rep('    inflight={}  # future -> (n, op, reg, params, r64)', '    inflight={}  # future -> (n, op, reg, params, bucket, optional D4 failure ticket)')
rep('    def submit_lp(n_val,q_arr,op,reg,params,bucket_key,trust=0.014):', '    def submit_lp(n_val,q_arr,op,reg,params,bucket_key,trust=0.014,diff=None):')
rep('            inflight[fut]=(n_val,op,reg,params,bucket_key)',"""            ticket=(q_arr.copy(),diff[0],diff[1],L_cur) if diff is not None else None
            inflight[fut]=(n_val,op,reg,params,bucket_key,ticket)""")
rep('        for f,(n_val,op,reg,params,bucket_key) in done_items:', '        for f,(n_val,op,reg,params,bucket_key,ticket) in done_items:')
rep("""                learner.record_lp_result(n_res,op,reg,params,bucket_key,real_gain)

    def cpu_search_loop()""", """                # Negative cache only for completed, non-improving attempts.
                # Busy pools, stale baselines, LP exceptions and wins never poison it.
                if ticket is not None and real_gain==0 and ticket[3]==Ls[n_res] and not stop_event.is_set():
                    learner.remember_topology(n_res,*ticket)
                learner.record_lp_result(n_res,op,reg,params,bucket_key,real_gain)

    def cpu_search_loop()""")
rep("""                                if n_dtop>=1:continue
                                n_dtop+=1""","""                                if n_dtop>=1:continue
                                if not learner.admit_topology(n,q_cand,dL_c,inf_c,Ls[n]):continue
                                n_dtop+=1""")
rep('                    submit_lp(n,q_cand,op,reg,params,bk_c,trust=t_lp)', """                    diff=(dL_c,inf_c) if bk_c=='diff_topo' else None
                    submit_lp(n,q_cand,op,reg,params,bk_c,trust=t_lp,diff=diff)""")
rep('    def launch_prefetch(exclude_n=None):',"""    bridge_phase={}
    def dispatch_bridge(job):
        # Job snapshot comes from build_ep_job_locked; no shared mutable elite.
        n=job[0]
        phase=bridge_phase.get(n,0)
        bridge_phase[n]=phase+1
        return prefetch_pool.submit(_prepare_bridge,bank,n,job[4][n],job[10],phase)

    def launch_prefetch(exclude_n=None):""")
rep("""        if job[1] in ('konig_crush','memetic_konig_bhpt'):
            fut=""", """        if job[1]==BRIDGE_OP:
            fut=dispatch_bridge(job)
        elif job[1] in ('konig_crush','memetic_konig_bhpt'):
            fut=""")
rep("""                    pre_brick=p_res if job[1]=='brick_factory_synth' else None""","""                    pre_brick=p_res if job[1]=='brick_factory_synth' else None
                    pre_bridge=p_res if job[1]==BRIDGE_OP else None""")
rep('                    pre_hybrids=None\n                    pre_family=', """                    pre_bridge=dispatch_bridge(job).result() if job[1]==BRIDGE_OP else None
                    pre_hybrids=None
                    pre_family=""")
rep("                    brick_by_g=brick_by_g,bricks_dirty=bricks_dirty\n", "                    brick_by_g=brick_by_g,bricks_dirty=bricks_dirty,pre_bridge=pre_bridge\n")
rep('                # Overlap NEXT episode',"""                if op==BRIDGE_OP and not pre_bridge:
                    # The bank may be exhausted after a later live win. No
                    # dummy GPU attempt, no D4/LP ticket or learner penalty.
                    continue

                # Overlap NEXT episode""")
rep('if passed or best_dL>-0.00025 or ep%5==0:', 'if op==BRIDGE_OP or passed or best_dL>-0.00025 or ep%5==0:')
rep("        assert linprog([1.],bounds=[(2.,3.)],method='highs-ipm').success","        _pin_bridge_highs()")
compile(src,str(D/'run.py'),'exec')
(D/'run.py').write_text(src,encoding='utf8')
print('Staged v17 scheduler', len(src),flush=True)

