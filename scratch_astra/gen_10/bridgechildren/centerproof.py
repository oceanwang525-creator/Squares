import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_10\bridgechildren']
from lane import *
from audit import _serialize
def main():
    book,get=r.incumbent();ref=get(401)
    with np.load(H/'proved401.npz') as f:v=f['Q']; tags=f['tags']
    rows=json.loads((H/'proved401.json').read_text())
    for j,item in enumerate(tags):
        with np.load(G/'bridge'/f'post-ab401{item[4]}.npz') as f:q=center(f['q'][0])[0]
        x=center(v[j])[0]
        assert rows[j]['tag']==item
        rows[j].update(d4_src=d4(x,q)[0],d4_inc=d4(x,ref)[0],edges=len(graph(x)^graph(q)))
        jp=H/f'deep-{item}.json';npz=H/f'deep-{item}.npz'
        if not jp.is_file():continue
        row=json.loads(jp.read_text())
        with np.load(npz) as f:z=center(f['Q'][0])[0];m=f['masks']
        row.update(**rows[j],after_d4_inc=d4(z,ref)[0],after_d4_src=d4(z,q)[0],after_edges=len(graph(q)^graph(z)))
        print(item,row,flush=True);jp.write_text(json.dumps(row,indent=2))
        np.savez(H/f'next-{item}.npz',Q=z[None],L=[float(row['after_raw'])],tags=[item],masks=m,deficit=[row['after_deficit']])
    (H/'proved401.json').write_text(json.dumps(rows,indent=2))
    p=H/'verify.py';a=p.read_text(encoding='utf-8-sig')
    a=a.replace("as f:q=f['q'][0]","as f:q=center(f['q'][0])[0]").replace("c=v[j].copy();o=", "with np.load(G/'bridge'/f'post-ab401{item[4]}.npz') as f:q=center(f['q'][0])[0]\n        c=v[j].copy();o=").replace("after_d4_inc=d4(z,ref)[0],after_d4_src=d4(z,q)[0]","after_d4_inc=d4(center(z)[0],ref)[0],after_d4_src=d4(center(z)[0],q)[0]").replace('trace={}',"with np.load(G/'bridge/post-ab401A.npz') as f:q=center(f['q'][0])[0]\n        trace={}")
    compile(a,'verify.py','exec');p.write_text(a,encoding='utf8')
if __name__=='__main__':main()

