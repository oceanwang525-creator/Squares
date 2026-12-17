import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import hashlib,json,importlib.util
root=Path(ROOT)
here=Path(__file__).parent
p=root/'scratch_astra/gen_4/short/strict_hotdrop.py'
spec=importlib.util.spec_from_file_location('strict_hotdrop_local',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 accepted={}
 queued={h(x) for x in (root/'.public-merge-inputs').glob('eligible-cycle-astra-coordinator-*.csv')}
 failed=set()
 log=here/'audit.jsonl'
 if log.exists():
     failed={json.loads(x)['file'] for x in log.read_text(encoding='utf8').splitlines() if x and not json.loads(x).get('ok')}
 rows=[]
 for line in (here/'initial.jsonl').read_text(encoding='utf8').splitlines():
     try:r=json.loads(line)
     except ValueError:continue
     if r.get('status')=='done' and r.get('file','').startswith('candidate_') and r.get('dL',0)>0:rows.append(r)
 with log.open('a',encoding='utf8') as f:
     for row in sorted(rows,key=lambda r:r['dL'],reverse=True):
         if (root/'STOP.txt').exists() or (root/'app/solver.pid').exists():break
         n=row['n'];name=row['file'];p=here/name
         if n in accepted or name in failed:continue
         if not p.is_file() or h(p)!=row['sha256']:raise ValueError('candidate digest mismatch')
         if row['sha256'] in queued:
             accepted[n]=name
             continue
         try:
             proof=m.verify(p,True)
             rec=dict(ok=True,file=name,proof=proof)
             accepted[n]=name
         except ValueError as e:
             rec=dict(ok=False,file=name,reason=str(e))
         print(json.dumps(rec),flush=True)
         f.write(json.dumps(rec)+'\n');f.flush()
if __name__=='__main__':run()
