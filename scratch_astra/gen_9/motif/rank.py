import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\motif']
from motif import *
if __name__=='__main__':
    src,ref,ls,d=read_data()
    rows=list(map(json.loads,(H/'data0.jsonl').read_text().splitlines()))
    cand=[]
    for row in rows:
        n=row['n'];meta=row['seedmeta']
        if not meta:continue
        f=H/f'motif{n}.npz'
        with np.load(f) as npz: r={k:npz[k] for k in npz.files}
        for k,a in enumerate(r['P']):
            L=r['L'][k];b=scale(d[n],ls[n],L)
            dist,j=cKDTree(b[:,:2]).query(a[:,:2])
            dt=abs(wrap(a[:,2]-b[j,2]))
            moved=(dist>.04)|(dt>.027)
            info=meta[k];info['post_graft_changed']=int(sum(moved[:info['graft']]))
            info['post_changed']=int(moved.sum());info['post_changed_large']=int(((dist>.10)|(dt>.06)).sum())
            p,i,jj=saten(a);u=np.argsort(-p)[:min(12,1+len(a)//32)]
            idx=np.unique(np.r_[i[u],jj[u],np.where(moved)[0]])
            near=cKDTree(a[idx,:2]).query(a[:,:2])[0]
            r['masks'][k]=(near<1.36).astype(np.uint8)
            info['active']=int(r['masks'][k].sum())
            cand.append((info['cost1'],n,k,info))
        tmp=H/f'motif{n}.tmp.npz'
        np.savez(tmp,**r);tmp.replace(f)
    cand.sort()
    (H/'rank.json').write_text(json.dumps([dict(j,ix=k) for _,n,k,j in cand],indent=2))
    print('totals',len(rows),len(cand),sum(r['selected']>0 for r in rows),sum(r['tested'] for r in rows))
    for _,n,k,j in [z for z in cand if z[3]['post_changed_large']>=3][:15]:print(n,k,j['donor'],j['graft'],j['post_changed_large'],j['cost1'],j['peak1'],j['active'])
