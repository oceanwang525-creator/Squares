import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import time
from topo_niche import TopoNiche,_load
t=time.monotonic()
data=Path(ROOT)/'.public-merge-inputs'
bank=TopoNiche(data)
print('loaded',bank.count,bank.groups,bank.error,round(time.monotonic()-t,4))
if bank.error: _load(data)

import io, tempfile, json, hashlib, shutil
import numpy as np
from run import best, load_incumbents
gs,ls,_=load_incumbents(best())
assert bank.count==133
start=time.monotonic()
per={}
for n in bank.groups:
    got=bank.sample(n,ls[n],limit=300,inc_arr=gs[n])
    per[n]=len(got)
    assert len(got)==len({x[2]['tag'] for x in got})
    assert all(x[0].shape==(n,3) and x[1].dtype==np.bool_ and x[2]['deficit']<.00060 for x in got)
    assert bank.sample(n, ls[n]-0.01)==[]
    assert bank.sample(n, np.nan)==[]
    assert len(bank.elites(n,ls[n],limit=300,inc_arr=gs[n]))==len(got)
    if got:
        q,m,meta=got[0]
        flipped=q[::-1].copy()
        flipped[:,0]*=-1;flipped[:,2]*=-1;flipped[:,:2]+=[51.,-38.]
        assert meta['tag'] not in {x[2]['tag'] for x in bank.sample(n,ls[n],limit=300,inc_arr=flipped)}
        q.fill(np.nan);m[:]=False;meta['tag']='mutated'
        again=bank.sample(n,ls[n],limit=1,inc_arr=gs[n])[0]
        assert np.isfinite(again[0]).all() and again[1].any() and again[2]['tag']!='mutated'
print('current admitted',sum(per.values()),per,'seconds',time.monotonic()-start)
assert sum(per.values())==133
home=data/'experimental-stepping-stones'
ref=json.loads((home/'CURRENT.json').read_bytes())
s=home/ref['version']
bad=[]
with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
    root=Path(temp); d=root/'.public-merge-inputs'; src=d/home.name
    def expect_bad(label):
        x=TopoNiche(d)
        print(label,x.error,flush=True)
        assert x.error and not x.groups and x.count==0 and x.sample(401,20.6)==[]
        bad.append(label)
    expect_bad('missing')
    src.mkdir(parents=True)
    dst=src/ref['version']
    shutil.copytree(s,dst)
    head=src/'CURRENT.json'
    head.write_bytes((home/'CURRENT.json').read_bytes())
    book=Path(ROOT)/ref['source_book']
    for f in (book, book.with_suffix('.json')):shutil.copyfile(f,root/f.name)
    assert TopoNiche(d).count==133
    bfile=root/book.name
    with bfile.open('ab') as f:f.write(b'!')
    expect_bad('stale-book')
    shutil.copyfile(book,bfile)
    head.write_bytes(json.dumps(dict(ref,version='../moved')).encode())
    expect_bad('traversal')
    head.write_bytes(b'{"version":"x","version":"y"}')
    expect_bad('ambiguous')
    head.write_bytes((home/'CURRENT.json').read_bytes())
    key='pool401.npz'
    (dst/key).write_bytes(b'fail')
    expect_bad('bad-sha')
    def dirty(name, data):
        meta=json.loads((home/'CURRENT.json').read_bytes())
        meta['files'][name]=hashlib.sha256(data).hexdigest()
        (dst/name).write_bytes(data)
        for f in (head,dst/'INDEX.json'):f.write_bytes(json.dumps(meta).encode())
    proof=json.loads((s/'transport.json').read_bytes())
    proof['results'][0]['valid']=False
    shutil.copyfile(s/key,dst/key)
    dirty('transport.json',json.dumps(proof).encode())
    expect_bad('false-certificate')
    shutil.copyfile(s/'transport.json',dst/'transport.json')
    for label in ('inf','wrong-shape','object','overlap','wrong-tag','empty-mask'):
        with np.load(s/key,allow_pickle=False) as a:z=dict(a)
        if label=='inf':z['Q'][0,4,0]=float("inf")
        elif label=='object':z['source']=np.asarray(z['source'],dtype='O')
        elif label=='wrong-shape':z['Q']=z['Q'][:,:-1]
        elif label=='overlap':z['Q'][0,14]=z['Q'][0,15]
        elif label=='wrong-tag':z['tags'][0]='bad-tag'
        elif label=='empty-mask':z['masks'][0]=False
        f=io.BytesIO();np.savez(f,**z)
        dirty(key,f.getvalue())
        expect_bad(label)
print('PASS',len(bad),'fail-closed cases',flush=True)

