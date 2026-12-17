import os, sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import hashlib, json, shutil, time, uuid
from run import best
root=Path(ROOT).resolve()
approved=(root/'scratch_astra/gen_10/archive').resolve()
src=Path(sys.argv[1]).resolve()
assert src!=approved and src.parent==approved and src.name.startswith('refresh-')
def load(name):return json.loads((src/name).read_bytes())
m=load('manifest.json'); proof=load('transport.json'); s=proof['summary']
base=best(); identity=hashlib.sha256(base.read_bytes()).hexdigest()
assert m['book']==s['book']==base.name and m['sha256']==s['sha256']==identity
assert m['count']==s['checked']==s['valid']==sum(map(len,m['manifest'].values()))
assert s['min_pair_d4']>.04 and s['min_inc_d4']>.04
d=(root/'.public-merge-inputs/experimental-stepping-stones').resolve()
assert d.parent==(root/'.public-merge-inputs').resolve() and d.name=='experimental-stepping-stones'
files={*m['manifest'], 'catalog.jsonl','manifest.json','transport.json'}
assert all(Path(n).name==n and not n.startswith('eligible-') for n in files)
d.mkdir(exist_ok=True); version=f'gen10-{src.name.removeprefix("refresh-")}'
final=(d/version).resolve()
assert final.parent==d and not final.exists()
temp=d/f'.stage-{uuid.uuid4().hex}';temp.mkdir()
sums={}
for n in sorted(files):
    p=src/n; target=temp/n
    assert p.is_file() and p.resolve().parent==src
    shutil.copyfile(p,target)
    a,b=(hashlib.sha256(i.read_bytes()).hexdigest() for i in (p,target))
    assert a==b
    sums[n]=a
r=dict(version=version,source_book=base.name,source_sha256=identity,count=m['count'],groups=len(m['manifest']),mode='experimental_only_no_auto_ingest_no_score_change',files=sums)
(temp/'INDEX.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf8')
assert best()==base and hashlib.sha256(base.read_bytes()).hexdigest()==identity
os.replace(temp,final)
for n,h in sums.items():assert hashlib.sha256((final/n).read_bytes()).hexdigest()==h
pending=d/f'.current-{uuid.uuid4().hex}.tmp'
pending.write_text(json.dumps(r,indent=2)+'\n',encoding='utf8')
os.replace(pending,d/'CURRENT.json')
print(json.dumps({k:v for k,v in r.items() if k!='files'}),flush=True)
