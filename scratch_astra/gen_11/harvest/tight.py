import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive',rf'{ROOT}\scratch_astra\gen_4\short']
import json,hashlib,math,csv,io,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from audit import center,signed_sat,novelty
from catalog import d4
from corner_soc import _serialize
from score_union import judge,split,transport,header
from run import best
from decimal import Decimal as D
P=Path(ROOT); H=Path(__file__).resolve().parent
G10=P/'scratch_astra/gen_10'
N=P/'.public-merge-inputs/experimental-stepping-stones'
Y=N/json.loads((N/'CURRENT.json').read_bytes())['version']
def load_raw():
    book=best();payload=book.read_bytes();m=json.loads(book.with_suffix('.json').read_bytes())
    assert m['sha256']==hashlib.sha256(payload).hexdigest() and m['valid']==[1000,1000]
    return book,m,split(payload.decode('utf8'))
def arr(block):
    return np.asarray([[r[k] for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(block))],dtype=float)
def minscale(q):
    i,j=cKDTree(q[:,:2]).query_pairs(1.50,output_type='ndarray').T
    dx,dy=(q[i,:2]-q[j,:2]).T
    c,s=np.cos(q[:,2]),np.sin(q[:,2]);r=.5*(1.+abs(c[i]*c[j]+s[i]*s[j])+abs(c[i]*s[j]-s[i]*c[j]))
    maxsep=np.maximum.reduce([abs(dx*c[k]+dy*s[k]) for k in (i,j)]+[abs(dx*s[k]-dy*c[k]) for k in (i,j)])
    return float((r/maxsep).max())
def tighten(v,pad=1.5e-14):
    q,L=center(v);a=minscale(q)
    assert .99<a<1.01
    z=q.copy();z[:,:2]*=a+pad
    return z,a,float(signed_sat(z)[2].max())
def save(tag,v):
    txt=_serialize(v);n=len(v);val=judge((n,txt))[1]
    if val is None:return None
    tr=judge((n,transport(txt)))[1]
    if tr is None:return None
    (H/f'{tag}.csv').write_bytes(txt.encode())
    np.savez(H/f'{tag}.npz',q=v[None],tags=[tag],source=[tag])
    return val,tr
def main():
    book,m,raw=load_raw(); records=[]; old={}
    paths=[G10/'bridge/post-ab582B.npz',G10/'stonesgpu/post-582-0B.npz',G10/'stonesgpu/post-636-1B.npz',G10/'stonesgpu/post-401-0B.npz',G10/'post/post-wave1-758-3.npz',G10/'post/post-wave1-989-old-2.npz']
    near=[]
    for p in sorted(Y.glob('pool*.npz')):
        with np.load(p,allow_pickle=False) as z:
            for k,deficit in enumerate(z['deficit']):
                if -1e-7<deficit<5e-11:near.append((p,k))
    for path,k in [(f,0) for f in paths]+near:
        with np.load(path,allow_pickle=False) as z:v=z['q' if 'q' in z else 'Q'][k].copy()
        n=len(v)
        if n not in old:old[n]=D(judge((n,raw[n-1]))[1])
        p=center(arr(raw[n-1]))[0]
        v0,L0=center(v)
        for pad in [1.5e-14,8e-15,5e-15]:
            q,scale,pen=tighten(v,pad);_,L=center(q)
            if L>float(old[n])-2e-14 and pad!=1.5e-14:continue
            tag=f'tight-{path.stem}-{k}-{int(pad*1e16)}'
            record=dict(tag=tag,n=n,base=book.name,pad=pad,scale=scale,pen=pen,prior=L0-float(old[n]),pred=L-float(old[n]),distance=d4(q,p)[0])
            if L<float(old[n])-2e-14 and pen<0:
                val=save(tag,q)
                if val:
                    record.update(strict=min(old[n]-D(vv) for vv in val)>0,new=val,old=str(old[n]),dL=str(old[n]-max(map(D,val))))
                    if record['strict']:
                        record.update(novelty(q,p))
            print(json.dumps(record),flush=True); records.append(record)
            (H/'tight.json').write_text(json.dumps(records,indent=2))
    print('FINISHED',len(records))
if __name__=='__main__':main()

