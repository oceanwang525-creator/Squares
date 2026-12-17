import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_9\chain',rf'{ROOT}\scratch_astra\gen_9\validate',rf'{ROOT}\scratch_astra\gen_10\archive']
import numpy as np
from pathlib import Path
import json,time,math,heapq,hashlib
from audit import center,signed_sat,graph,novelty
from macro import case,relax,viol,wrap,half_extent,cKDTree,linear_sum_assignment,cdist
from catalog import d4
H=Path(__file__).resolve().parent
A=H.parent/'archive'
def transform(p,ref):
    v,d,j,op=d4(p,ref)
    s,a,b=[(s,a,b) for s in (1,-1) for a in (1,-1) for b in (1,-1)][op]
    if len(np.unique(j))<len(p):_,j=linear_sum_assignment(cdist(p[:,:2][:,::s]*[a,b],ref[:,:2]))
    return ref[j]
def scan(p,B,score,protect):
    n=len(p);R=.31
    i,j=cKDTree(p[:,:2]).query_pairs(1.43+R,output_type='ndarray').T
    i,j=np.r_[i,j],np.r_[j,i]
    ax=np.c_[p[i,2],p[i,2]+np.pi/2,p[j,2],p[j,2]+np.pi/2]
    dr=p[j,:2]-p[i,:2];c,s=np.cos(ax),np.sin(ax)
    dot=dr[:,0,None]*c+dr[:,1,None]*s
    da=p[i,2]-p[j,2]; span=.5*(1+abs(np.cos(da))+abs(np.sin(da)))
    val,count=np.unique(np.round(wrap(p[:,2]),3),return_counts=True)
    core=[0.]
    for b in val[count.argsort()[::-1]]:
        if min(abs(wrap(b-np.array(core))))>.025:core.append(float(b))
        if len(core)>=3:break
    cands=[];seen=set()
    for angle in core:
      for rot in range(4):
        u=np.array([np.cos(angle+rot*np.pi/2),np.sin(angle+rot*np.pi/2)])
        wall=(B/2-half_extent(p[:,2])[:,None]-np.sign(u)*p[:,:2])/np.maximum(abs(u),1.e-10)
        ray=c*u[0]+s*u[1];near=np.where(abs(ray)<1.e-12,1.e-12,ray)
        for tol in (.000013,.00048):
          h=(span-tol)[:,None]
          t0=(dot-h)/near;t1=(dot+h)/near
          enter=np.minimum(t0,t1).max(1);exit=np.maximum(t0,t1).min(1)
          use=(enter<R)&(exit>np.maximum(0,enter)+1.e-9)
          adj=[[] for _ in range(n)]
          for x,y,g in zip(i[use].tolist(),j[use].tolist(),enter[use].tolist()):adj[x].append((max(g,0.),y))
          lim=wall.min(1)+tol
          for head in range(n):
            if lim[head]<.056:continue
            bound=R;heap=[(0.,head)];reach={}
            while heap:
              d,k=heapq.heappop(heap)
              if d>=bound:break
              if k in reach:continue
              if len(reach)==8:
                bound=min(bound,d);break
              reach[k]=d;bound=min(bound,lim[k]+d)
              if bound<.056:break
              for e,z in adj[k]:
                if z not in reach and e+d<bound:heapq.heappush(heap,(d+e,z))
            if bound<.056 or len(reach)<3:continue
            ix=np.array(list(reach));dx=np.maximum(0.,bound*.997-np.array(list(reach.values())))
            if np.sum(dx>=.024)<3:continue
            key=(tuple(sorted(ix)),rot,angle)
            if key in seen:continue
            seen.add(key)
            merit=(np.dot(score[ix],dx)+.045*dx.sum()+.05*bound)/(1+.55*protect[ix].sum()+tol*900.)
            cands.append((float(merit),ix,dx,u,tol))
    return sorted(cands,key=lambda z:-z[0])
def energies(p,L):
    i,j,o=signed_sat(p);w=np.maximum(o,0.)**2
    b=np.maximum(abs(p[:,:2])+half_extent(p[:,2])[:,None]-L/2,0.)
    e=np.bincount(np.r_[i,j],np.tile(w,2),minlength=len(p))+(b*b).sum(1)
    return float(w.sum()+np.sum(b*b)),e
def run(n,ref,inc,p,tag,index):
    p,B=center(p);p[:,2]=wrap(p[:,2])
    target=inc-.00060
    r=transform(p,ref); g0=graph(r);g1=graph(p);dif=g0^g1
    if not dif:return []
    hot=np.unique(np.r_[np.array(list(dif))//n,np.array(list(dif))%n])
    protected=np.zeros(n,bool);protected[hot]=True
    ctrl,_=relax(p.copy(),target,135)
    e0,stress=energies(ctrl,target);v0=viol(ctrl,target)
    score=np.sqrt(stress/max(stress.max(),1e-20))
    score+=.12*np.exp(-cKDTree(p[hot,:2]).query(p[:,:2])[0]/2.5)
    jobs=scan(p,B,score,protected);sol=[];taken=set();ntries=0
    for merit,ix,dx,u,tol in jobs:
        if (H/'STOP.txt').exists():break
        if len(taken.intersection(ix.tolist()))>=len(ix)/2:continue
        taken.update(ix.tolist());ntries+=1
        q=p.copy();q[ix,:2]+=dx[:,None]*u
        initial=viol(q,B)
        z,_=relax(q,target,135)
        z=center(z)[0];data=graph(z)
        save=len((data^g0)&dif)
        delta=len(data^g1);new=len((data^g0)-dif)
        peak=viol(z,target);val,_=energies(z,target)
        dparent=d4(z,p)[0];dinc=d4(z,ref)[0]
        retain=save/len(dif)
        good=dinc>.04 and dparent>.04 and new>0 and retain>=.65
        rec=dict(n=n,tag=tag,index=index,trial=ntries,L=target,inc=inc,original=B,contact=len(dif),kept=save,retention=retain,changed=delta,new=new,dir=u.tolist(),path=ix.tolist(),dx=dx.tolist(),tol=tol,pre=initial,post=peak,energy=val,parent_peak=v0,parent_energy=e0,vsparent=dparent,d4=dinc,keep=good,frontier=len(jobs))
        with (H/'trials.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
        if good:
            mask=cKDTree(z[np.r_[ix,hot],:2]).query(z[:,:2])[0]<1.72
            sol.append((peak+.2*math.sqrt(val),z,mask,rec))
        if ntries>=6:break
    return sol
def main():
    tic=time.monotonic()
    manifest=json.loads((A/'manifest.json').read_text())
    book=Path(ROOT)/manifest['book'];assert hashlib.sha256(book.read_bytes()).hexdigest()==manifest['sha256']
    db=np.loadtxt(book,delimiter=',',skiprows=1,usecols=(3,4,5))
    names=[341,989,758,602,636,401,804,499,303,449,641,981]
    for n in names:
        if (H/'STOP.txt').exists():break
        ref,inc=case(db,n);seedlist=[]
        if n==341:
            with np.load(H.parent/'chain341/chainpair341.npz') as f:
                seedlist.append((f['q'][0],'chain341/chainpair341.npz:0'))
        with np.load(A/f'pool{n}.npz',allow_pickle=False) as f:
            for p,t in zip(f['Q'],f['tags']):
                if len(seedlist)>=2:break
                if seedlist and d4(center(p)[0],center(seedlist[0][0])[0])[0]<=.04:continue
                seedlist.append((p,str(t)))
        results=[]
        for k,(p,t) in enumerate(seedlist):
            if (H/'STOP.txt').exists():break
            results+=run(n,ref,inc,p,t,k)
        keep=[]
        for x in sorted(results,key=lambda x:x[0]):
            if any(d4(x[1],z[1])[0]<=.04 for z in keep):continue
            keep.append(x)
            if len(keep)>=4:break
        if not keep:
            print('EMPTY',n,flush=True);continue
        A1=np.array([x[1] for x in keep]);M=np.array([x[2] for x in keep],np.uint8)
        z=[x[3] for x in keep]
        tmp=H/f'build{n}.npz'
        np.savez(tmp,Q=A1,q=A1,L=np.full(len(keep),inc-.0006),target=inc-.0006,mask=M,masks=M,incumbent=inc,tags=[f"rook2_{n}_{r['index']}_{r['trial']}" for r in z],meta=[json.dumps(r) for r in z])
        tmp.replace(H/f'rook2_{n}.npz')
        print('READY',n,len(keep),'peak',z[0]['post'],'vs control',z[0]['parent_peak'],'E',z[0]['energy']/z[0]['parent_energy'],'d4',z[0]['d4'],'retain',z[0]['retention'],'new',z[0]['new'],'seconds',time.monotonic()-tic,flush=True)
    print('FINISHED',time.monotonic()-tic,flush=True)
if __name__=='__main__':main()

