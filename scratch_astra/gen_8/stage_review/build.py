import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import difflib,hashlib,json
R=Path(ROOT); H=Path(__file__).resolve().parent
def once(src,a,b):
    if src.count(a)!=1:raise RuntimeError((a,src.count(a)))
    return src.replace(a,b)
def emit(orig,code):
    p=R/orig
    old=p.read_text(encoding='utf8')
    assert p.read_bytes().startswith(b'from ')
    compile(code,str(p),'exec')
    (H/(p.name+'.new')).write_text(code,encoding='utf8',newline='\n')
    patch=''.join(difflib.unified_diff(old.splitlines(True),code.splitlines(True),'a/'+orig,'b/'+orig))
    (H/(p.name+'.patch')).write_text(patch,encoding='utf8',newline='\n')
    print(p.name,hashlib.sha256(p.read_bytes()).hexdigest(),len(patch))
def make_long(s):
    pre,body=s.split('def polish_seed(job):')
    assert body.count('_inflated(')==6
    body=body.replace('_inflated(','probe(')
    tracker='''    # Track an actually repaired geometry, not best=L (a sentinel, not a result).
    near=None
    near_side=L+.00025
    def probe(q):
        nonlocal near,near_side
        e,g,t=_inflated(q)
        if stage4 is not None and e<near_side and np.isfinite(e) and np.isfinite(t).all():
            near,near_side=t,e
        return e,g,t
'''
    body=once(body,'    saved=None\n','    saved=None\n'+tracker)
    body=once(body,'if q_ipm is not None and f_ipm<best-1e-11:',"if q_ipm is not None and (f_ipm<best-1e-11 or (stage4 is not None and f_ipm<near_side)):")
    extra='''    if stage4 is not None and near is not None and not stop_flag.exists():
        try:
            from corner_soc import _clearance, sat_max_overlap
            from corner_soc_sparse import run_sparse_soc
            q4,L4=_clearance(near.copy())
            if L4<L+.00025 and sat_max_overlap(q4)<=1e-8:
                s4=run_sparse_soc(q4,steps=10,cancelled=stop_flag.exists,budget=5.,engine='ipm')
                if s4 is not None and not stop_flag.exists() and s4.shape==p.shape and np.isfinite(s4).all():
                    ls4=float(extent(s4))
                    if ls4<best and sat_max_overlap(s4)<0.:
                        stage4.append((name,len(p),saved,(L-best)/np.sqrt(len(p))))
                        saved,best=s4,ls4
        except Exception as exc:
            print('Stage4 SOC skipped',len(p),str(exc),flush=True)
'''
    body=once(body,'    return name,len(p),saved,(L-best)/np.sqrt(len(p))',extra+'    return name,len(p),saved,(L-best)/np.sqrt(len(p))')
    return pre+'def polish_seed(job, *, stage4=None):'+body
runner='''
def _init_v16_lp():
    # Windows worker process only: pin the first HiGHS call, before Stage 2.
    ipm_slow.IPM_OPTS=dict(ipm_slow.IPM_OPTS,threads=1)
    ipm_slow.DS_OPTS=dict(ipm_slow.DS_OPTS,threads=1)

def solve_v16(job):
    stop=ROOT/'STOP.txt'
    if stop.exists():return None
    fallback=[]
    result=polish_seed(job,stage4=fallback)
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
        proof=_certify((split(txt),split(transport(txt))),n,arr)
        if stop.exists():return None
        if proof is not None and best()==path:
            # First return slot is private to the async LP pool. Keep four items.
            return ('soc16',path.name,proof[0],meta['sha256'],fallback[0]),n,arr,gain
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
    _emit(DATA,n,tag[2],algorithm='soc16')
    return True
'''
def make_run(s):
    s=once(s,'    return polish_seed(job)\n','    return polish_seed(job)\n'+runner)
    s=once(s,'lp_pool=futures.ProcessPoolExecutor(max_workers=lp_workers)','lp_pool=futures.ProcessPoolExecutor(max_workers=lp_workers,initializer=_init_v16_lp)')
    s=once(s,'lp_pool.submit(solve_one,','lp_pool.submit(solve_v16,')
    s=once(s,'            _,n_res,arr,gain=res','            tag16,n_res,arr,gain=res\n            soc16=isinstance(tag16,tuple) and len(tag16)==5 and tag16[0]==\"soc16\"')
    s=once(s,'                    if new_L<Ls[n_res]-5e-7:', '''                    if soc16:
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
                        print(f'>>> SOC16 n={n_res} ({op}, {bucket_key}) dL={dL:.3e} gain={real_gain:.3e}',flush=True)
                        learner.record_lp_result(n_res,op,reg,params,bucket_key,real_gain)
                        continue
                    if new_L<Ls[n_res]-5e-7:''')
    s=once(s,'                        write_eligible_csv(n_res,arr,tag)','                        if not soc16:write_eligible_csv(n_res,arr,tag)')
    return s
if __name__=='__main__':
    emit('.public-merge-inputs/long_ipm.py',make_long((R/'.public-merge-inputs/long_ipm.py').read_text(encoding='utf8')))
    emit('run.py',make_run((R/'run.py').read_text(encoding='utf8')))
