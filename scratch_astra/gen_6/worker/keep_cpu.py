import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['SQUARES_WORKERS']='4'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import argparse,csv,hashlib,itertools,json,msvcrt,subprocess,time
from pathlib import Path
from decimal import Decimal
from datetime import datetime
root=Path(ROOT).resolve()
folder=(root/'scratch_astra/gen_6/worker').resolve()
target=Decimal('22.05')
PY=root/'runtime/python.exe'
STOP=(root/'STOP.txt',root/'app/solver.pid',folder/'STOP')
BASE_SKIP={341,378,449,500,530,539,587,636,685,697,706,707,730,749,793,804,808,810,853,866,911,912,913,915,919,920,921,923,937,970,981,989}
SEEDS=(586,589,590,704,705,708,709,934,935,936,938,939,914,917,918,922,924,695,696,698,699,728,729,731,747,748,750,790,791,792,794,795,864,865,867,958,964)
def stopped():
    return next((p.name for p in STOP if p.exists()),None)
def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')
def best():
    choices=[]
    for j in root.glob('optimized-*.json'):
        try:
            x=json.loads(j.read_bytes())
            s=[Decimal(a) for a in x['scores']]
            p=j.with_suffix('.csv')
            if p.is_file() and len(s)==2 and all(a.is_finite() for a in s) and x.get('valid')==[1000,1000]:
                choices.append((max(s),p.name,s,x['sha256']))
        except (ValueError,KeyError,OSError):pass
    if not choices:raise RuntimeError('No dual-certified incumbent')
    score,name,raw,sha=min(choices)
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:raise RuntimeError('Incumbent SHA mismatch')
    return dict(worst=str(score),csv=name,dual=list(map(str,raw)),sha256=sha)
def write(x):
    t=folder/'state.tmp'
    t.write_text(json.dumps(x,indent=2)+'\n',encoding='utf8')
    t.replace(folder/'state.json')
def listqueue():
    return {p.name for p in (root/'.public-merge-inputs').glob('eligible-cycle-astra-*.csv')}
def jobs():
    f=root/'scratch_astra/gen_1/phase_map/phase_map.csv'
    with f.open(newline='',encoding='utf8') as h:
        rr=list(csv.DictReader(h))
    ranking=sorted(rr,key=lambda x:(float(x['gap'])>1e-6,min(int(x['n_major'])+int(x['n_minor']),250),float(x['gap'])),reverse=True)
    return [n for n in dict.fromkeys([*SEEDS,*(int(r['n']) for r in ranking if int(r['n'])>=500)]) if n not in BASE_SKIP]
def invoke(args, log):
    assert not stopped(),stopped()
    print(now(),'RUN',*args,flush=True)
    return subprocess.run([str(PY),'-I','-B','-X','utf8','-u',str(root/'run.py'),*map(str,args)],cwd=root,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=(110 if args[0]=='soc' else None)).returncode
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--minutes',type=float,default=8.0)
    parser.add_argument('--dry',action='store_true')
    opt=parser.parse_args()
    if not .1<=opt.minutes<=15:raise ValueError('Bad cap')
    groups=jobs()
    if opt.dry:
        print(json.dumps(dict(groups=groups[:30],current=best(),stop=stopped())))
        return
    with (folder/'worker.lock').open('a+b') as lk:
        lk.seek(0);msvcrt.locking(lk.fileno(),msvcrt.LK_NBLCK,1)
        deadline=time.monotonic()+opt.minutes*60
        baseline=best()
        state=dict(pid=os.getpid(),started=now(),active=True,initial=baseline,last=baseline,
                   checked=[],batches=[],reason=None)
        write(state)
        tested=set()
        try:
            for offset in range(0,len(groups),4):
                rest=deadline-time.monotonic()
                reason=stopped() or ('time cap' if rest<45 else None)
                if Decimal(state['last']['worst'])<=target:reason='target'
                if reason:state['reason']=reason;break
                pack=groups[offset:offset+4]
                batch=dict(n=pack,started=now(),phase='search')
                state['batches'].append(batch);write(state)
                before=listqueue()
                with (folder/'solver.log').open('ab',buffering=0) as log:
                    status=invoke(['soc',*pack,'--solver','ipm','--steps',12,'--budget',9,'--publish'],log)
                    batch['new_eligible']=sorted(listqueue()-before)
                    batch['search_exit']=status
                    state['checked'].extend(pack)
                    if status:
                        state['reason']='search exited nonzero'
                        break
                    if not stopped() and batch['new_eligible']:
                        batch['phase']='merge';write(state)
                        if invoke(['merge'],log):raise RuntimeError('merge failed')
                        fresh=best()
                        if any(Decimal(a)>Decimal(b) for a,b in zip(fresh['dual'],state['last']['dual'])):
                            raise RuntimeError('score regressed')
                        if fresh['sha256']!=state['last']['sha256']:
                            if stopped():break
                            if invoke(['test'],log): raise RuntimeError('official test failed')
                            tested.add(fresh['sha256'])
                        state['last']=fresh
                batch['finished']=now();batch['phase']='done';write(state)
            if state['reason'] is None:state['reason']=stopped() or 'list exhausted'
        except Exception as ex:
            state['reason']=str(ex)
            raise
        finally:
            state.update(active=False,ended=now())
            state['tested']=sorted(tested)
            write(state)
            lk.seek(0);msvcrt.locking(lk.fileno(),msvcrt.LK_UNLCK,1)
if __name__=='__main__':main()


