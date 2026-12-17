import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'D:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']

from pathlib import Path
import time, json, hashlib, math, argparse, concurrent.futures as cf
import numpy as np
from corner_soc import _box, _clearance, _serialize, sat_max_overlap
from corner_soc_sparse import run_sparse_soc
R = Path(ROOT)
HERE = Path(__file__).resolve().parent

def stop():
    if (HERE/'STOP').exists() or (R/'STOP.txt').exists():
        return True
    expected=os.environ.get('SQUARES_ELITE_V16_PAIR','').split('/')
    try:
        active=(R/'app/solver.pid').read_text(encoding='utf8').split()
        return len(expected)!=4 or active!=expected or active[2:]!=['both','22.05']
    except OSError:
        return True

def digest(data):
    return hashlib.sha256(data).hexdigest()

def produce(job):
    n, idx, fp, L, rank, arr, budget, steps, end, radius = job
    stamp=time.monotonic()
    row=dict(n=n,idx=idx,fp=fp,inc=L,rank=rank)
    if stamp>=end-.15 or stop():return dict(row,status='cancelled')
    try:
        assert arr.shape==(n,3) and np.isfinite(arr).all()
        ov=sat_max_overlap(arr)
        if ov>1e-5: return dict(row,status='unsafe_pen',pen=ov)
        q,start=_clearance(arr)
        row.update(pen=ov,start=start,gap=start-L)
        m={}
        cap=min(budget,end-time.monotonic())
        if cap<.11:return dict(row,status='cancelled')
        a=run_sparse_soc(q,steps=steps,engine='ipm',budget=cap,trace=m,cancelled=stop,initial_radius=radius)
        row.update(m)
        if stop():return dict(row,status='cancelled')
        if a is None:a=q
        _,new = _box(a)
        row.update(side=new,dL=L-new,secs=time.monotonic()-stamp,status='done')
        if new<L or (new<L+1e-5 and start-new>1e-6 and m.get('accepted',0)>=2):
            name=f"{'candidate' if new<L else 'near'}_{n}_{idx}_{fp[:12]}_{digest(a.tobytes())[:8]}.csv"
            raw=_serialize(a).encode('utf-8')
            temp=HERE/(name+'.tmp')
            temp.write_bytes(raw); os.replace(temp,HERE/name)
            row.update(file=name,sha256=digest(raw))
        return row
    except Exception as e:
        return dict(row,status='error',error=repr(e)[:400])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,choices=range(1,17),default=2)
    ap.add_argument('--limit',type=int,default=40)
    ap.add_argument('--wall',type=float,default=90)
    ap.add_argument('--budget',type=float,default=4)
    ap.add_argument('--steps',type=int,default=8)
    ap.add_argument('--radius',type=float,default=.0004)
    ap.add_argument('--gap',type=float,default=.0004)
    ap.add_argument('--source',choices=('archive','inc','both'),default='archive')
    ap.add_argument('--targets',nargs='*',type=int)
    ap.add_argument('--name',default='scan')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    assert args.name.isalnum() and 1<=args.limit<=10000 and 1<=args.wall<=3500 and 1<=args.steps<=48 and .1<=args.budget<=60 and 1e-6<=args.radius<=.02
    if stop():print('cancelled at start');return
    from run import best,load_incumbents
    base=best()
    meta=json.loads(base.with_suffix('.json').read_bytes())
    assert meta['valid']==[1000,1000] and digest(base.read_bytes())==meta['sha256']
    gs,ls,ts=load_incumbents(base)
    leaders=json.loads((R/'.public-merge-inputs/leader_ref.json').read_bytes())
    assert len(gs)==1000
    todo=[]; stats=dict(groups=0,archive=0,archive_near=0,invalid=0)
    f=HERE/(args.name+'.jsonl')
    if f.exists() and not args.resume:raise ValueError('use --resume to reuse log')
    done=set()
    if f.exists():
        for line in f.read_text().splitlines():
            try:t=json.loads(line)
            except ValueError:continue
            if t.get('status')=='done' and t.get('config')==[args.budget,args.steps,args.radius]:
                done.add(t['fp'])
    targets=args.targets or [804,499,636,341,303,585,401,602,461,853,449,587,706,637,859,530,707,919,937,989,997]
    weight={n:i for i,n in enumerate(targets)}
    for n,L in ls.items():
        if args.targets and n not in weight:continue
        if stop():return
        lead=float(leaders.get(str(n),L))
        rgap=(L-lead)/math.sqrt(n)
        path=R/'.elite_archive'/f'n_{n}.npz'
        entries=[]
        if args.source!='inc' and path.is_file():
            stats['groups']+=1
            with np.load(path,allow_pickle=False) as z:
                archive=z['arrs']
                if archive.shape[1:]!=(n,3) or not np.isfinite(archive).all():
                    stats['invalid']+=1;continue
                stats['archive']+=len(archive)
                for j,a in enumerate(archive):
                    _,extent=_box(a)
                    gap=extent-L
                    if gap>args.gap:continue
                    stats['archive_near']+=1
                    entries.append((j,a,gap))
        if args.source!='archive' and L>math.sqrt(n)+1e-9:
            entries.append((-1,gs[n],0.))
        entries.sort(key=lambda t:t[2])
        for band,(idx,a,gap) in enumerate(entries):
            fp=digest(np.ascontiguousarray(a).tobytes())
            if fp in done:continue
            rank=(band,weight.get(n,1000),gap*.2-rgap,n)
            todo.append((n,idx,fp,L,rank,a))
    todo.sort(key=lambda t:t[4])
    stats.update(available=len(todo),base=base.name,base_sha256=meta['sha256'],args=vars(args))
    print(json.dumps(stats),flush=True)
    (HERE/(args.name+'.json')).write_text(json.dumps(stats,indent=2))
    end=time.monotonic()+args.wall
    jobs=iter(todo[:args.limit])
    if not todo:return
    complete=0
    with f.open('a',encoding='utf8') as log, cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending=set()
        while True:
            while len(pending)<args.workers and time.monotonic()<end-.25 and not stop():
                job=next(jobs,None)
                if job is None:break
                pending.add(pool.submit(produce,(*job,args.budget,args.steps,end,args.radius)))
            if not pending:break
            ready,pending=cf.wait(pending,return_when=cf.FIRST_COMPLETED)
            for item in ready:
                row=item.result()
                row.update(config=[args.budget,args.steps,args.radius],base=base.name)
                print(json.dumps(row),file=log,flush=True)
                complete+=1
                if row.get('status')!='done' or row.get('dL',0)>0 or complete%10==0:
                    print(complete,json.dumps(row),flush=True)
    print('finished',complete,'stop',stop())
if __name__=='__main__':main()

