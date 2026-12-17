import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\validate']
from audit import *
from corner_soc import _serialize
book=best();data=book.read_bytes();meta=json.loads(book.with_suffix('.json').read_bytes())
assert hashlib.sha256(data).hexdigest()==meta['sha256'] and meta['valid']==[1000,1000]
raw=split(data.decode('utf8'));base=None
folder=G9/'breathe'
def check(q,p):
    _,L=center(q);_,inc=center(p);i,j,ov=signed_sat(q)
    return dict(excess=L-inc,max_pen=float(ov.max(initial=0)),issues=int((ov>1.e-10).sum()),**novelty(q,p))
def source(src,n):
    part,key=src.split(':',1);prefix=part.split('/')[0]
    folder={'anchor':G7,'fixed':G7,'nonlocal':G7,'cross':R/'scratch_astra/gen_6'}.get(prefix,G9)
    path=folder/(part+'.npz')
    if not path.is_file():return None
    return next((x for tag,x in arrays(path) if tag==key),None)
print(book.name)
rows=[]
for n in map(int,sys.argv[1:]):
    p=np.asarray([[float(r[k]) for k in ['x','y','angle']] for r in csv.DictReader(io.StringIO(raw[n-1]))])
    files=[folder/f'{w}-{n}{s}.npz' for w in ('wave1','wave2') for s in ('','-old')]+list(folder.glob(f'post-wave*-{n}-*.npz'))
    for f in files:
        if not f.is_file():continue
        with np.load(f,allow_pickle=False) as a:
            i=np.argmin(a['deficit']);x=a['q'][i];src=str(a['source'][i]);d=float(a['deficit'][i])
        row=dict(book=book.name,n=n,file=f.name,arm=int(i),src=src,deficit=d,**check(x,p))
        q=source(src,n)
        if q is not None:row['start']=check(q,p)
        row['raw']=judge((n,_serialize(x)))[1]
        if row['raw'] is not None:
            row['official_excess']=str(D(row['raw'])-D(judge((n,raw[n-1]))[1]))
        if row['raw'] is not None and row['excess']<0:
            if base is None:base=(raw,split(transport(data.decode('utf8'))))
            row['proof']=full_check(base,n,x)
        print(f.name,src,'raw',str(row['raw'])[:22],'proxy',round(d,9),'excess',round(row['excess'],10),'max_pen',row['max_pen'],'bad',row['issues'],'edges',row.get('start',{}).get('edge_delta'),row['edge_delta'],'RMS',row.get('start',{}).get('d4_rms'),row['d4_rms'],row.get('official_excess',''),row.get('proof',''),flush=True)
        rows.append(row)
assert book==best() and hashlib.sha256(book.read_bytes()).hexdigest()==meta['sha256']
(HERE/'wave_report.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')

