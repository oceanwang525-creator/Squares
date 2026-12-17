import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline',rf'{ROOT}\scratch_astra\gen_9\validate']
from pathlib import Path
import time,json,hashlib,traceback,subprocess,threading,queue
from decimal import Decimal
import numpy as np
D=Path(__file__).resolve().parent
R=Path(ROOT); G9=D.parents[1]/'gen_9'
def put(name,payload):
    tmp=D/(name+f'.{os.getpid()}.tmp')
    tmp.write_bytes(payload)
    for k in range(30):
        try:
            os.replace(tmp,D/name)
            return
        except PermissionError:
            if k==29:raise
            time.sleep(.05)
def encode(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False).encode('utf8')
def listing(adaptive_all=False, near=False):
    todo=[]; count=0
    for f in sorted([*(G9/'breathe').glob('wave[12]-*.npz'),*(G9/'gpu_adapt').glob('pair[0-9]*.npz')]):
        with np.load(f,allow_pickle=False) as z:
            d=np.array(z['deficit'],ndmin=2)
            tags=z['tags'] if 'tags' in z else z['source']
            assert len(tags)==d.shape[1] and len(z['q'])==d.size
            count+=d.size
            for arm,ds in enumerate(d):
                j=np.nanargmin(ds)
                assert np.isfinite(ds[j])
                k=int(arm*len(ds)+j); n=z['q'].shape[1]
                idx=f.stem+'-'+str(k)
                label=f.stem.removesuffix('-old')
                todo.append(dict(id=idx,file=f.relative_to(G9).as_posix(),board=label,arm=arm if d.shape[0]==2 else int(f.stem.endswith('-old')),k=k,n=n,source=str(tags[j]),deficit=float(ds[j])))
    todo.sort(key=lambda a:a['deficit'])
    seen=set()
    for r in todo:
        r['priority']=int(r['board'] in seen)
        seen.add(r['board'])
    todo.sort(key=lambda a:a['priority'])
    if adaptive_all or near:
        selected={(j['file'],j['k']) for j in todo}
        residual=[]
        for f in sorted([*(G9/'breathe').glob('wave[12]-*.npz'),*(G9/'gpu_adapt').glob('pair[0-9]*.npz')]):
            file=f.relative_to(G9).as_posix()
            with np.load(f,allow_pickle=False) as z:
                d=np.array(z['deficit'],ndmin=2)
                tags=z['tags'] if 'tags' in z else z['source']
                for k,di in enumerate(d.ravel()):
                    if (file,k) in selected or not np.isfinite(di):continue
                    if not ((adaptive_all and f.stem.startswith('pair')) or (near and di<.00060)):continue
                    arm=k//len(tags) if d.shape[0]==2 else int(f.stem.endswith('-old'))
                    residual.append(dict(id=f.stem+'-'+str(k),file=file,board=f.stem.removesuffix('-old'),arm=arm,k=k,n=z['q'].shape[1],source=str(tags[k%len(tags)]),deficit=float(di),priority=2))
        todo.extend(sorted(residual,key=lambda j:j['deficit']))
    return todo,count
def finish():
    return (D/'STOP_POST.txt').exists() or (D/'STOP.txt').exists()
def worker():
    import run,runner as rr
    run._init_v16_lp()
    import long_ipm,corner_soc as cs,corner_soc_sparse as sp
    import audit
    # Process-local redirection: production STOP.txt is a GPU handoff, not a cancellation of this CPU job.
    # In long_ipm, ROOT is used only to resolve its own STOP.txt.
    long_ipm.ROOT=D
    from score_union import split,judge
    assert run.ipm_slow.IPM_OPTS['threads']==1 and run.ipm_slow.DS_OPTS['threads']==1
    # Preserve any strict gain within scratch only. Both modules bind MARGIN separately.
    cs.MARGIN=sp.MARGIN=Decimal('0')
    # Match v16 no-crossover IPM to leave the budget for useful primal steps.
    base_lp=sp.linprog
    def sparse_lp(*args,**kw):
        if kw.get('method')=='highs-ipm':
            kw['options']=dict(kw['options'],run_crossover='off',threads=1)
        return base_lp(*args,**kw)
    sp.linprog=sparse_lp
    fp=Path(json.loads((D/'plan.json').read_text())['book'])
    payload=fp.read_bytes(); metadata=json.loads(fp.with_suffix('.json').read_bytes())
    assert hashlib.sha256(payload).hexdigest()==metadata['sha256'] and metadata['valid']==[1000,1000]
    blocks=split(payload.decode('utf8'))
    def one(job):
        n=job['n']; key=job['id']; k=job['k']; t=time.monotonic()
        with np.load(G9/job['file'],allow_pickle=False) as z:x=rr.pose(z['q'][k])
        p=np.array([s.split(',')[3:] for s in blocks[n-1].splitlines()[1:]],dtype=float)
        assert x.shape==p.shape==(n,3) and np.isfinite(x).all()
        old=judge((n,blocks[n-1]))[1];L=float(old)
        x0,s0=cs._clearance(x)
        cfg=dict(steps=32 if n>=500 else 40,budget=25. if n>=500 else 35.,initial_radius=.00035)
        # Pass the actual feasible seed side, not the incumbent as sentinel:
        # even if still longer than incumbent, a real improvement to x is useful.
        _,_,h,_=long_ipm.polish_seed((key,x,s0+1e-10,.00035))
        if finish():return False
        q,s=x0,s0
        if h is not None and np.isfinite(h).all():
            qh,sh=cs._clearance(h)
            if sh<s:q,s=qh,sh
        pre=time.monotonic()-t; trace={}; stopped=[False]
        def cancel():
            if finish():stopped[0]=True
            return stopped[0]
        v=sp.run_sparse_soc(q,engine='ipm',trace=trace,cancelled=cancel,**cfg)
        if cancel():return False
        if v is None:v=q
        raw=cs._serialize(v)
        val=judge((n,raw))[1]
        rec=dict(**job,base=fp.name,restored=s0-L,pre=s-L,pre_seconds=pre,cfg=cfg,soc=trace,raw=val,old=old,**audit.novelty(v,p))
        rec['final']=float(Decimal(val)-Decimal(old)) if val else None
        rec['winner']=val is not None and Decimal(val)<Decimal(old)
        filename=('candidate-' if rec['winner'] else 'raw-')+key+'.csv'
        put(filename,raw.encode('utf8'));rec['csv']=filename
        name='post-'+key+'.npz'
        import io
        buf=io.BytesIO()
        np.savez(buf,q=v[None],source=np.asarray([job['source']]),tags=np.asarray([job['source']]),deficit=[rec['final'] if val else np.inf],inc=L)
        put(name,buf.getvalue());rec['npz']=name
        rec['seconds']=time.monotonic()-t
        put('out-'+key+'.json',encode(rec))
        print('DONE',key,rec['final'],trace,rec['d4_rms'],rec['edge_delta'],flush=True)
        return True
    for line in sys.stdin:
        item=json.loads(line)
        if finish():break
        print('START',item['id'],flush=True)
        try:
            while not finish():
                if finish() or one(item):break
                print('RETRY INTERRUPTED',item['id'],flush=True)
        except Exception:
            traceback.print_exc()
        print('READY',flush=True)
def summary(plan):
    done=[]
    for j in plan:
        path=D/('out-'+j['id']+'.json')
        if path.exists():done.append(json.loads(path.read_bytes()))
    put('post.jsonl',b''.join(encode(x)+b'\n' for x in done))
    counts=dict(processed=len(done),expected=len(plan),wave_boards=len({j['board'] for j in done if j['board'].startswith('wave')}),adaptive_boards=len({j['board'] for j in done if j['board'].startswith('pair')}),adaptive_lanes=sum(j["board"].startswith("pair") for j in done),raw_valid=sum(bool(j['raw']) for j in done),raw_better=[j['id'] for j in done if j['winner']],accepted=sum(j['soc']['accepted'] for j in done),expired=sum(j['soc']['expired'] for j in done),unchanged=sum(j['soc']['accepted']==0 for j in done),failed_lp=sum(j['soc']['failures'] for j in done),rms_above_04=[j['id'] for j in done if j['raw'] and j['final']<.00060 and j['d4_rms']>.04])
    put('coverage.json',encode(counts))
    return counts
def main():
    import run
    plan,count=listing('--adaptive-all' in sys.argv,'--near' in sys.argv)
    if (D/'plan.json').exists():
        old=json.loads((D/'plan.json').read_bytes())
        assert old['plan'][:48]==plan[:48]
        ids={j['id'] for j in old['plan']}
        plan=old['plan']+[j for j in plan if j['id'] not in ids]
        put('plan.json',encode(dict(book=old['book'],plan=plan,n_inputs=count)))
    else:
        put('plan.json',encode(dict(book=str(run.best()),plan=plan,n_inputs=count)))
    print(count,'inputs',len(plan),'selected lanes',flush=True)
    remaining=queue.Queue()
    for j in plan:
        if not (D/('out-'+j['id']+'.json')).is_file():remaining.put(j)
    lock=threading.Lock()
    def consume(i):
        cmd=[str(R/'runtime/python.exe'),'-I','-B','-X','utf8','-u',str(Path(__file__).resolve()),'worker']
        with subprocess.Popen(cmd,cwd=R,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',creationflags=subprocess.CREATE_NO_WINDOW) as proc:
            try:
                while not finish():
                    try:item=remaining.get_nowait()
                    except queue.Empty:break
                    proc.stdin.write(json.dumps(item)+'\n');proc.stdin.flush()
                    for line in proc.stdout:
                        if line.strip()=='READY':break
                        print(i,line.strip(),flush=True)
                    if proc.poll() is not None:raise RuntimeError('worker exited')
                    with lock:
                        counts=summary(plan)
                        print('COVERAGE',counts,flush=True)
            finally:proc.stdin.close()
    threads=[threading.Thread(target=consume,args=(i,)) for i in range(min(5,remaining.qsize()))]
    for t in threads:t.start()
    for t in threads:t.join()
    results=summary(plan)
    print('FINISHED',results,flush=True)
    if results['processed']!=len(plan):raise SystemExit(2)
if __name__=='__main__':
    worker() if sys.argv[1:]==['worker'] else main()
