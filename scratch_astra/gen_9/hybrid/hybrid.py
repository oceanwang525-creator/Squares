import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\chain']
from macro import *
from family_bricks import rect_bbox
from pathlib import Path
from scipy.special import expit
H=Path(__file__).resolve().parent
R=H.parent
def order(x,p,tree):
    a=x.copy()
    q,w,h=rect_bbox(a);q[:,:2]-=[w/2,h/2];q[:,2]=wrap(q[:,2])
    ds,j=tree.query(q[:,:2])
    if len(np.unique(j))!=len(j):
        d=cdist(q[:,:2],p[:,:2]);_,j=linear_sum_assignment(d)
    q=q[np.argsort(j)]
    u=q-p;u[:,2]=wrap(u[:,2])
    return u
def changes(u):return np.linalg.norm(u*np.array([1.,1.,.70]),axis=1)
def screen(db,n):
    fm=R/'motif'/f'motif{n}.npz';fc=R/'chain'/f'chain{n}.npz'
    if not fm.is_file() or not fc.is_file():return []
    p,inc=case(db,n);L=inc-.00060;tree=cKDTree(p[:,:2])
    with np.load(fm,allow_pickle=False) as f: m=[order(a,p,tree) for a in f['P']]
    with np.load(fc,allow_pickle=False) as f: c=[order(a,p,tree) for a in f['Q']]
    trials=[]
    for i,dm in enumerate(m):
        sm=changes(dm);im=np.where(sm>.04)[0]
        if not len(im):continue
        tm=cKDTree(p[im,:2]);dmn=tm.query(p[:,:2])[0]
        for j,dc in enumerate(c):
            sc=changes(dc);ic=np.where(sc>.04)[0]
            if not len(ic):continue
            dcn=cKDTree(p[ic,:2]).query(p[:,:2])[0]
            sep=min(dmn[ic])
            if sep<1.45:continue
            w=expit(2.7*(dcn-dmn))
            # avoid hard splicing through the wells: each donor owns own nontrivial basin
            w[im]=1.;w[ic]=0.
            q=p+w[:,None]*dm+(1.-w[:,None])*dc
            v0=viol(q,L)
            if v0>.08:continue
            trials.append((v0*(1+.1/(sep+.5)),i,j,q,im,ic,sep,dm,dc))
    if not trials:return []
    trials.sort(key=lambda x:x[0]);out=[]
    for _,i,j,q,im,ic,sep,dm,dc in trials[:3]:
        start=viol(q,L);a,E=relax(q,L,125);v=viol(a,L)
        x=a-p;x[:,2]=wrap(x[:,2]);sig=signatures(p,a)
        em=np.max(changes(x)[im]);ec=np.max(changes(x)[ic])
        keep=bool(min(em,ec)>.027 and sig['d4']>.07 and (sig['edge_change'] or sig['tilt_change']))
        ma=cKDTree(a[np.r_[im,ic],:2]).query(a[:,:2])[0]<1.7
        t,u,g=satedges(a);ix=np.argsort(g)[:9];ma[t[ix]]=True;ma[u[ix]]=True
        rec=dict(n=n,graft=i,chain=j,L=L,inc=inc,sep=float(sep),v0=start,peak=v,energy=E,changedM=float(em),changedC=float(ec),active=int(ma.sum()),keep=keep,**sig)
        out.append((v+.07*np.sqrt(max(E,0)),a,ma,rec,dm,dc))
    out.sort(key=lambda t:t[0]);pick=[a for a in out if a[3]['keep']]
    if pick:
        A=np.array([a[1] for a in pick]);masks=np.array([a[2] for a in pick],np.uint8)
        path=H/f'hybrid{n}.npz'
        np.savez(path.with_suffix('.tmp.npz'),Q=A,mask=masks,masks=masks,L=np.full(len(A),L),incumbent=inc)
        path.with_suffix('.tmp.npz').replace(path)
        _,a,_,rec,dm,dc=pick[0]
        one,_=relax(p+dm,L,125);two,_=relax(p+dc,L,125)
        rec.update(motif=viol(one,L),chainMin=viol(two,L))
        print('HYBRID',json.dumps(rec),flush=True)
    with (H/'hybrid.jsonl').open('a') as f:
        for row in out:f.write(json.dumps(row[3])+'\n')
    return out
if __name__=='__main__':
    db=np.loadtxt(base,delimiter=',',skiprows=1,usecols=(3,4,5))
    n0=[989,981,499,636,758,703,582,804,449,341,303,602,641]
    n0.extend([row['n'] for row in json.loads((R/'targets.json').read_text())['top60'] if row['n'] not in n0])
    for n in n0:
        if (H/'STOP').exists():break
        screen(db,n)
    print('DONE')
