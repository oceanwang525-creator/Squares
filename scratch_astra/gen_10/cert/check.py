import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
from decimal import Decimal as D
import argparse, csv, hashlib, io, json
import numpy as np
from scipy.spatial import cKDTree
from score_union import header,split,transport,key,mp,judge
from corner_soc import _serialize
from family_bricks import rect_bbox
R=Path(ROOT).resolve()
S=(R/'scratch_astra').resolve()
HERE=Path(__file__).resolve().parent
DATA=R/'.public-merge-inputs'
def need(cond,msg):
    if not cond: raise ValueError(msg)
def digest(b):return hashlib.sha256(b).hexdigest()
def book():
    choices=[]
    for j in R.glob('optimized-*.json'):
        try:
            f=j.with_suffix('.csv')
            m=json.loads(j.read_bytes())
            if m['valid']!=[1000,1000] or not f.exists() or len(m['scores'])!=2:continue
            scores=list(map(D,m['scores']))
            if all(v.is_finite() for v in scores):choices.append((max(scores),f.name,f,m))
        except (ValueError,KeyError,TypeError,OSError): continue
    return min(choices,key=lambda a:a[:2])[2:]
def read_baseline():
    f,m=book()
    payload=f.read_bytes()
    need(digest(payload)==m['sha256'],'reference SHA mismatch')
    txt=payload.decode('utf8')
    blocks=split(txt),split(transport(txt))
    metric=R/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py'
    rev=digest(metric.read_bytes())[:12]+'-'+mp.__version__
    cache={}
    for src in (R/f'merge-metric-{rev}.jsonl',DATA/f'checked-{rev}.jsonl'):
        cache.update(json.loads(line) for line in src.read_text().splitlines() if line.strip())
    sides=[[D(cache[key(b)]) for b in lane] for lane in blocks]
    totals=[sum(x/D(i).sqrt()-1 for i,x in enumerate(lane,1)) for lane in sides]
    need(totals==list(map(D,m['scores'])),'reference score mismatch')
    leader=json.loads((DATA/'leader_ref.json').read_bytes(),parse_float=D)
    gaps={n:(max(pair)-D(leader[str(n)]))/D(n).sqrt() for n,pair in enumerate(zip(*sides),1)}
    rank=sorted((i for i,v in gaps.items() if v>0),key=lambda i:-gaps[i])
    top=rank[:60]
    old=[int(x['n']) for x in json.loads((S/'gen_9/targets.json').read_bytes())['top60']]
    summary=dict(book=f.name,sha256=m['sha256'],scores=totals,top60=top,
                 top60_delta=sorted(set(old)^set(top)),top60_gap=sum(gaps[i] for i in top),
                 gap_to_target=max(totals)-D('22.05'),metric=rev)
    return summary,blocks,sides
def recheck(info):
    f,m=book()
    need(f.name==info['book'] and m['sha256']==info['sha256'] and digest(f.read_bytes())==info['sha256'],'incumbent changed; rerun')
def parse(txt):
    need(txt.startswith(header) and txt.endswith('\n'),'CSV header or newline')
    rows=list(csv.DictReader(io.StringIO(txt)))
    n=len(rows)
    need(0<n<=1000,'single-group size')
    for i,r in enumerate(rows):
        need(None not in r and (r['id'],r['n'],r['square_id'])==(str(n*(n-1)//2+i),str(n),str(i)),'noncanonical CSV row')
    q=np.asarray([[r[k] for k in ('x','y','angle')] for r in rows],float)
    need(np.isfinite(q).all(),'nonfinite geometry')
    return q
def entries(spec):
    bits=spec.split('#')
    path=Path(bits[0]).resolve()
    need(path.is_relative_to(S),'outside scratch_astra')
    if path.suffix=='.csv':
        need(len(bits)==1,'CSV takes no selector')
        yield path.name,path.read_text(encoding='utf8')
    elif path.suffix=='.npz':
        with np.load(path,allow_pickle=False) as z:
            k=bits[1] if len(bits)>1 and bits[1] else next((s for s in ('q','Q','P') if s in z),None)
            need(k in z and len(bits)<=3,'use file.npz#field#index')
            arr=np.asarray(z[k],float)
            need(arr.ndim>=2 and arr.shape[-1]==3 and 1<=arr.shape[-2]<=1000,'bad geometry')
            arr=arr.reshape(-1,*arr.shape[-2:])
            for i in ([int(bits[2])] if len(bits)>2 else range(len(arr))):
                yield f'{path.name}#{k}#{i}',_serialize(arr[i])
    else:raise ValueError('expected .npz or .csv')
def center(q):
    p,w,h=rect_bbox(q)
    return p[:,:2]-np.array([w,h])/2
def d4(q,p):
    a,b=center(q),center(p)
    t=cKDTree(b)
    return min(float(t.query(x*[sx,sy],k=1)[0].max()) for x in (a,a[:,::-1]) for sx in (-1,1) for sy in (-1,1))
def check(base,label,txt,full):
    info,blocks,sides=base
    q=parse(txt); n=len(q);k=n-1
    before=[lane[k] for lane in sides]
    p=parse(blocks[0][k])
    out=dict(input=label,sha256=key(txt),n=n,top60=n in info['top60'],before=before,
             d4=d4(q,p),dual_win=False,macro_gate=False)
    a=judge((n,txt))[1]
    if a is None: return dict(out,status='invalid_raw')
    out.update(raw=D(a),raw_deficit=D(a)-before[0])
    if D(a)>=before[0] and not full:return dict(out,status='no_raw_gain')
    b=judge((n,transport(txt)))[1]
    if b is None:return dict(out,status='invalid_standalone')
    lane=blocks[0].copy();lane[k]=txt
    alt=split(transport(header+''.join(s[len(header):] for s in lane)))
    need(all(s==blocks[1][i] for i,s in enumerate(alt) if i!=k),'unrelated group changed')
    c=judge((n,alt[k]))[1]
    if c is None:return dict(out,status='invalid_full_transport')
    need(before==[D(judge((n,s[k]))[1]) for s in blocks],'fresh old metric mismatch')
    a,b,c=map(D,(a,b,c))
    gains=before[0]-a,before[1]-c
    safe=min(*gains,before[1]-b)
    target=bool(out['top60'] and safe>=D('0.0002'))
    return dict(out,status='win' if safe>0 else 'valid_nonwin',dual_win=safe>0,macro_gate=target,
                standalone=b,full_transport=c,gains=gains,min_dL=safe,score_gains=[v/D(n).sqrt() for v in gains])
def main():
    ap=argparse.ArgumentParser(description='No GPU, no publication. All would-be wins get full book round-trip; --full also checks raw nonwins.')
    ap.add_argument('inputs',nargs='*',help='scratch CSV or NPZ[#field[#index]]')
    ap.add_argument('--full',action='store_true');ap.add_argument('--tag',default='')
    a=ap.parse_args()
    need(not a.tag or a.tag.isalnum(),'alphanumeric tag required')
    base=read_baseline()
    print(json.dumps(base[0],default=str),flush=True)
    rows=[]
    for spec in a.inputs:
        for label,txt in entries(spec):
            row=check(base,label,txt,a.full);rows.append(row)
            print(json.dumps(row,default=str),flush=True)
    recheck(base[0])
    need('gpu_runtime' not in sys.modules,'GPU runtime unexpectedly imported')
    if a.tag:
        dest=HERE/f'{a.tag}.json'
        with dest.open('x',encoding='utf8') as f:json.dump(dict(base=base[0],rows=rows),f,default=str,indent=2)
    print(f"Stable: {len(rows)} checked, {sum(x['dual_win'] for x in rows)} strict wins, {sum(x['macro_gate'] for x in rows)} Top60 macro.",flush=True)
if __name__=='__main__':main()

