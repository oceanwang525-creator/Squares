import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_10\d4children']
from refine import *
def explore(n):
    p,inc=case(db,n);L=inc-.0006
    with np.load(H/f'd4kid{n}.npz',allow_pickle=False) as f:
        a=f['Q'][0];tag=f['tags'][0];mask=f['masks'][0].astype(bool)
    with np.load(A/f'pool{n}.npz',allow_pickle=False) as f:
        gp=f['Q'][list(f['tags']).index(tag)]
    cp,Ep=relax(a,L,155);Vp=viol(cp,L)
    g=align(gp,p);o=align(a,p)
    dbag=[];seen=[];t0=time.monotonic()
    for score,x,rec in sorted(stitch(a,mask),key=lambda x:x[0]):
        if any(d4(x,w)[0]<.02 for w in seen):continue
        seen.append(x)
        for mix in (1.,.73):
            z=a.copy();z[:,:2]+=mix*(x[:,:2]-a[:,:2]);z[:,2]+=mix*wrap(x[:,2]-a[:,2])
            q,E=relax(z,L,155);v=viol(q,L)
            q,_=center(q);child=align(q,p)
            d,dist,_,_=d4(q,a)
            row=dict(n=n,parent=tag,L=L,peak=v,energy=E,mix=mix,p_v=Vp,p_e=Ep,d4_inc=d4(q,p)[0],d4_parent=d,d4_grand=d4(q,gp)[0],count=len(child),parent_count=len(o),gp_count=len(g),inherited=len(child&o),inherited_gp=len(child&g),restructured=len(child^o),**rec)
            if min(row['d4_inc'],row['d4_grand'],d)>.04 and row['inherited']>=max(2,len(o)*.15) and row['restructured']>=3:
                mask2=cKDTree(q[dist>.03,:2]).query(q[:,:2])[0]<1.55
                dbag.append((v+.12*np.sqrt(max(E,0)),q,mask2,row))
        if len(seen)>=6:break
    dbag.sort(key=lambda x:x[0]);picked=[]
    for row in dbag:
        if all(d4(row[1],z[1])[0]>.04 for z in picked):picked.append(row)
    print('G3',n,'pairs',len(seen)*2,'realNovel',len(dbag),'distinct',len(picked),'beatsBoth',sum(r['peak']<Vp and r['energy']<Ep for _,_,_,r in dbag),'seconds',time.monotonic()-t0,'best',json.dumps(picked[0][-1] if picked else {}),flush=True)
    if picked:
        np.savez(H/f'grand{n}.npz',Q=np.stack([row[1] for row in picked]),masks=np.stack([row[2] for row in picked]),L=np.full(len(picked),L),incumbent=inc,tags=[f'd4kid{n}:0' for row in picked])
    (H/f'grand{n}.jsonl').write_text(''.join(json.dumps(r[-1])+'\n' for r in dbag))
if __name__=='__main__':
    db=np.loadtxt(best(),delimiter=',',skiprows=1,usecols=(3,4,5))
    for n in [758,602,341,401,499]:
        if (H/'STOP').exists():break
        explore(n)

