"""Exact-cardinality donor shell blueprints. Offline CPU only; never publishes a win.

Coordinates in output .npz: q=(n,3) centered on a box of side L, angles in radians.
The target is *aspirational*; peak means true SAT/wall violation, not a valid score.
"""
import os, sys
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0]=[str(ROOT / x) for x in ('.public-merge-inputs','','.cert-runtime','.optimization-deps')]
import numpy as np


import argparse, json, math, warnings, time
from scipy.optimize import milp, Bounds, LinearConstraint, linprog
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, vstack, csr_matrix
from family_bricks import sat_max_overlap, sat_total_penalty
from d4_cooldown import same_geometry

def stop():
    if (ROOT/'STOP_CODEX.txt').exists() or (HERE/'STOP_CODEX.txt').exists():
        raise InterruptedError('STOP_CODEX')

def wrap(a):
    return (a+np.pi/4) % (np.pi/2) - np.pi/4

def half(q):
    return 0.5*(np.abs(np.cos(q[:,2]))+np.abs(np.sin(q[:,2])))

def normalize(q):
    q=np.asarray(q,float).copy()
    q[:,2]=wrap(q[:,2])
    r=half(q)[:,None]
    low=(q[:,:2]-r).min(0)
    high=(q[:,:2]+r).max(0)
    q[:,:2]-=(low+high)/2
    return q, high-low

def peak(q,L):
    return max(float(sat_max_overlap(q)),float((np.abs(q[:,:2])+half(q)[:,None]).max()-L/2),0.)

def energy(q,L):
    w=np.maximum(0.,np.abs(q[:,:2])+half(q)[:,None]-L/2.)
    return float(sat_total_penalty(q)+np.sum(w*w))

def warp(q,L):
    """Minimal independent center contractions that fit the walls exactly."""
    q,_=normalize(q)
    radius=half(q)[:,None]
    ratio=np.min((L/2-radius)/np.maximum(np.abs(q[:,:2]),1e-8),0)
    q[:,:2]*=np.minimum(1.,ratio)
    return q

def periodicity(q):
    """Estimate strongest lattice phase shift, separately by chirality."""
    info={}
    for key,which in (('orth',np.abs(q[:,2])<.045),('positive',q[:,2]>.12),('negative',q[:,2]<-.12)):
        rows=q[which]; pos=rows[:,:2]
        if len(pos)==0: continue
        tree=cKDTree(pos)
        ang=float(np.median(rows[:,2]))
        u=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
        phase=np.abs(np.exp(2j*np.pi*(pos@u)).mean(0))
        shifts=[]
        for dy in range(1,6):
            for dx in range(-2,3):
                dist,j=tree.query(pos+[dx,dy])
                ok=dist<.15
                if ok.sum()<max(3,.12*len(pos)): continue
                actual=np.median(pos[j[ok]]-pos[ok],0)
                shifts.append((int(ok.sum()),round(float(np.median(dist[ok])),5),actual.round(4).tolist()))
        info[key]=dict(n=len(pos),theta_deg=round(math.degrees(ang),4),phase=phase.round(5).tolist(),width_height=np.ptp(pos,axis=0).round(4).tolist(),periods=sorted(shifts,key=lambda x:-x[0]+len(pos)*x[1])[:2])
    info['seam']=len(q)-sum(g['n'] for g in info.values())
    return info

def donor_ids(n,gs,Ls,ref):
    """Rank ±3 shells by S=ceil(sqrt(n))²-n, include all m²+1 special molds."""
    m=math.isqrt(n-1)+1
    s=m*m-n
    dlist={}
    for step in (-3,-2,-1,1,2,3):
        for e in range(-2,3):
            d=(m+step)**2-s+e
            if d!=n and d in gs and math.isqrt(d-1)+1==m+step:
                dlist[d]=(step,e)
    if math.isqrt(n-1)**2+1==n:
        for a in range(17,32):
            d=a*a+1
            if d in gs and d!=n:
                dlist[d]=(a-m+1,2*(m-a-1))
    records=[]
    for d,(step,e) in sorted(dlist.items()):
        h=float(Ls[d]-Ls[n]-step)
        v=float(Ls[d]-ref.get(d,Ls[d]))
        records.append(dict(donor=d,step=step,delta_s=-e,margin=h,lead_gap=v,
            elite=v<=.0001,slab=math.isqrt(d-1)**2+1==d,
            phase=periodicity(normalize(gs[d])[0])))
    return records

def shell_grow(q,n,L):
    """Integer double strip allocation, donor retained intact. k extra rows/columns.
    A row can be one above its floor capacity; pressure is estimated, not ignored.
    This is not intended as a certified packing until non-overlap is checked.
    """
    d=len(q); delta=n-d
    k=math.isqrt(n-1)-math.isqrt(d-1)
    if not 1<=k<=3 or delta<=0: return
    side=max(normalize(q)[1])
    a=int(math.floor(side)); b=int(math.floor(L))
    total0=k*(a+b)
    diff=delta-total0
    if abs(diff)>2*k: return
    # Solve the 2*k bounded count allocation by exact dynamic programming.
    states={0:(0.,[])}
    for t in range(2*k):
        w=L-k if t<k else L
        nxt={}
        for count,(cost,rows) in states.items():
            for r in range(max(1,int(w)-1),int(w)+2):
                if count+r>delta: continue
                violation=max(0.,(r-w)/max(1,r-1))
                val=cost+violation**2*r+1e-10*(w-r)**2
                if count+r not in nxt or val<nxt[count+r][0]:
                    nxt[count+r]=(val,rows+[r])
        states=nxt
    if delta not in states: return
    rows=states[delta][1]
    for sx,sy in [(1,1),(-1,1),(1,-1),(-1,-1)]:
        base=warp(q,L-k)
        base[:,:2]-=np.array([sx,sy])*k*.5
        groups=[base]
        for j,r in enumerate(rows):
            exterior=j>=k
            h=L if exterior else L-k
            xx=np.linspace(.5,h-.5,r)-L*.5
            yy=np.full(r,L*.5-.5-(j%k))
            strip=np.zeros((r,3))
            strip[:,int(not exterior)]=xx*(sx if exterior else sy)
            strip[:,int(exterior)]=yy*(sy if exterior else sx)
            groups.append(strip)
        z=np.vstack(groups)
        assert len(z)==n
        yield z,dict(rows=rows,sign=[sx,sy],k=k)

def shell_crop(q,n,L):
    """Find n overlapping support rectangles under translation of target window.

    At fixed word length and side W, a center x,y accepts tile i precisely on a
    Cartesian interval product. All maxima of the covering count are witnessed at
    endpoints. Rather than assume an AABB crop, retain all n blocks with smallest
    true facet support overflow and condition their edge assignments downstream.
    """
    if len(q)<=n: return
    _,wh=normalize(q)
    rad=half(q)
    slack=np.maximum(wh-L,0.)*.5
    features=np.abs(q[:,:2])+rad[:,None]-L*.5
    # Coarse allocation avoids allocating a grid proportional to the board area.
    ss=np.array([(u,v) for u in (-1.,0.,1.) for v in (-1.,0.,1.)])*slack
    def cost(c):
        wall=np.max(np.abs(q[:,:2]-c)+rad[:,None],1)
        ranks=np.argpartition(wall,n-1)[:n]
        extra=np.maximum(0,wall[ranks]-L*.5)
        return float(extra.max()+.002*extra.sum()),ranks
    banks={}
    for c0 in ss:
        c=c0.copy()
        f,idx=cost(c)
        for scale in (.4,.16,.065,.026,.010,.004,.0015):
            opts=[(f,idx,c)]
            for axis in (0,1):
                for s in (-1.,1.):
                    u=c.copy();u[axis]+=s*scale
                    h,ridx=cost(u)
                    opts.append((h,ridx,u))
            f,idx,c=min(opts,key=lambda row:row[0])
            # Recenter on the selected support, preserving all donor coordinates.
            r=rad[idx,None]; pos=q[idx,:2]
            u=((pos+r).max(0)+(pos-r).min(0))*.5
            h,ridx=cost(u)
            if h<=f+1e-12: f,idx,c=h,ridx,u
        key=np.sort(idx).tobytes()
        if key in banks and f>=banks[key][0]: continue
        banks[key]=(f,idx,c)
    for value,ids,c in sorted(banks.values(),key=lambda row:row[0])[:3]:
        q1=q[ids].copy()
        loc=q1[:,:2]-c
        counts=np.bincount((loc[:,0]>0).astype(int)+2*(loc[:,1]>0),minlength=4)
        yield q1,dict(corner_counts=counts.tolist(),center=c.round(5).tolist(),overflow=value)

def control(q,n,L):
    d=len(q)
    if d>n:
        # Naive fixed-corner rank cut with matched exact n and target box.
        _,wh=normalize(q)
        rank=np.max(q[:,:2]+wh*.5+half(q)[:,None],1)
        return warp(q[np.argsort(rank,kind='stable')[:n]],L)
    # Naive full border, attached to the donor length then globally rescaled.
    z=q.copy()
    for _ in range(3):
        if len(z)>=n: break
        z,wh=normalize(z); w=max(wh)
        a=int(w); k1=min(a,n-len(z)); k2=min(a+1,n-len(z)-k1)
        nn=np.zeros((k1+k2,3))
        nn[:k1,0]=w*.5+.5; nn[:k1,1]=np.arange(k1)+.5-w*.5
        nn[k1:,1]=w*.5+.5; nn[k1:,0]=np.arange(k2)+.5-w*.5
        z=np.vstack((z,nn))
    if len(z)!=n:return None
    return warp(z,L)

def sat(q,cut=1.416):
    """Vectorized SAT with explicit winning normals and residual signs."""
    E=cKDTree(q[:,:2]).query_pairs(cut,output_type='ndarray')
    i,j=E.T; u=q[:,2]
    c,s=np.cos(u),np.sin(u)
    a=np.stack((c,s,-s,c),1).reshape(-1,2,2)
    axis=np.concatenate((a[i],a[j]),axis=1)
    p=q[j,:2]-q[i,:2]
    d=np.einsum('ija,ia->ij',axis,p)
    k=np.argmax(np.abs(d),axis=1)
    ids=np.arange(len(k)); dsel=d[ids,k]
    normal=axis[ids,k]*np.where(dsel<0,-1.,1.)[:,None]
    t=u[j]-u[i]
    overlap=.5*(1+np.abs(np.sin(t))+np.abs(np.cos(t)))-np.abs(dsel)
    return i,j,overlap,normal,k

def seam_refill(q0,L):
    """MILP exchange of donor tips with a free, staggered wall seam.

    Non-orthogonal donor tips and staggered wall phases are competing vertices.
    Solve independent set with a HARD cardinality equality; an unsuccessful
    solve returns the original exact-n seed, never an undersized result.
    """
    q,wh=normalize(q0); n=len(q)
    width=max(wh); extra=width-L
    if extra<.005 or extra>1.05: return q,dict(status='skip')
    pressure=(np.abs(q[:,:2])+half(q)[:,None]-L*.5).max(1)
    ids=np.where(pressure>.0001)[0]
    if len(ids)==0:return q,dict(status='clear')
    tree=cKDTree(q[:,:2])
    touch=tree.query_ball_point(q[ids,:2],1.68)
    near=np.unique(np.concatenate(touch)).astype(int)
    if len(near)>245:return q,dict(status='cap',size=len(near))
    fixed=np.ones(n,dtype=bool);fixed[near]=False
    core=q[fixed]; tips=q[near]
    oldpeak=peak(warp(q,L),L); tested=0
    for fraction in (.10,.46,.78):
        stop()
        W=L+extra*fraction
        if (np.abs(core[:,:2])+half(core)[:,None]).max()>W*.5+1e-10: continue
        # Refill from competing bank: old poses, orthogonal, angled, wall-clipped
        # orientations and both phases (including toe at either wall).
        trial=[tips]
        for theta in (None,0.,.5,-.5):
            z=tips.copy()
            if theta==0: z[:,2]=0.
            elif theta is not None:z[:,2]*=theta
            h=half(z)[:,None]
            z[:,:2]=np.clip(z[:,:2],h-W*.5,W*.5-h)
            trial.append(z)
        for axis in (0,1):
            for sign in (-1,1):
                for phase in (-1.,1.):
                    b=np.zeros((int(W),3))
                    b[:,axis]=sign*(W*.5-.5)
                    b[:,1-axis]=phase*(np.arange(int(W))+.5-W*.5)
                    d,_=cKDTree(tips[:,:2]).query(b[:,:2])
                    trial.append(b[d<.95])
        pool=np.vstack(trial)
        _,s=np.unique(np.round(pool,8),axis=0,return_index=True)
        pool=pool[np.sort(s)]
        pool=pool[(np.abs(pool[:,:2])+half(pool)[:,None]).max(1)<=W*.5+1e-10]
        if len(pool)<len(near):continue
        p=np.vstack([pool,core]); N=len(pool)
        i,j,ov,_,_=sat(p)
        of=ov>1e-9
        bad=of & (i<N)&(j>=N)
        bounds=np.ones(N);bounds[i[bad]]=0.
        hard=of & (j<N)
        i,j=i[hard],j[hard]
        m=len(i)
        if bounds.sum()<len(near):continue
        if m>14500:continue
        # Clique conflicts are binary (pair edges); the last row fixes occupancy.
        A=coo_matrix((np.ones(2*m+N),(np.r_[np.arange(m),np.arange(m),np.full(N,m)],np.r_[i,j,np.arange(N)])),shape=(m+1,N)).tocsr()
        want=len(near)
        cost=np.linalg.norm(pool[:,:2],axis=1)*.0001
        cost+=np.minimum(1.,cKDTree(tips).query(pool)[0])
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options')
            sol=milp(cost,integrality=np.ones(N),bounds=Bounds(0.,bounds),
                      constraints=LinearConstraint(A,np.r_[np.zeros(m),want],np.r_[np.ones(m),want]),
                      options={'time_limit':.20,'threads':1,'mip_rel_gap':0.0})
        tested+=1
        if sol.x is None:continue
        choice=pool[sol.x>.5]
        if len(choice)!=want:continue
        z=np.vstack([core,choice])
        if peak(z,W)>1e-8:continue
        if peak(warp(z,L),L)<oldpeak-1e-10:
            return z,dict(status='refilled',size=want,N=N,tests=tested,fraction=fraction)
    return q,dict(status='no_improvement',size=len(near),tests=tested)

def block_fields(q,L):
    # 4 orthogonal quadrants, 2 signed grains and x/y seams. 16 translations,
    # two rigid rotations around grain centroids, two global pitch strains.
    n=len(q);a=q[:,2]
    b=(q[:,0]>0).astype(int)+2*(q[:,1]>0)
    b[a>.12]=4;b[a<-.12]=5
    r=np.abs(q[:,:2])+half(q)[:,None]
    near=(r.max(1)>L*.5-1.03)
    b[near]=6+np.argmax(r[near],axis=1)
    D=np.zeros((n,3,20))
    for k in range(8):
        w=b==k
        D[w,0,2*k]=1.;D[w,1,2*k+1]=1.
        if k in (4,5) and w.any():
            j=16+k-4
            xy=q[w,:2]-q[w,:2].mean(0)
            D[w,0,j]=-xy[:,1]; D[w,1,j]=xy[:,0];D[w,2,j]=1.
    D[:,0,18]=q[:,0]; D[:,1,19]=q[:,1]
    return D,b

def envelope(q,L,rounds=3):
    """20-parameter macro envelope. SAT tangent LP + actual nonlinear merit."""
    q=warp(q,L)
    for it in range(rounds):
        stop()
        old=peak(q,L)
        if old<1e-11: break
        D,_=block_fields(q,L)
        i,j,ov,u,ax=sat(q,1.68)
        diff=q[j,:2]-q[i,:2]
        owner=np.where(ax<2,i,j)
        theta=q[j,2]-q[i,2]
        ds=np.sin(theta);dc=np.cos(theta)
        fac=.5*(np.sign(ds)*dc-np.sign(dc)*ds)
        fac[np.abs(ds)<1.e-12]=0.
        rot=diff[:,0]*(-u[:,1])+diff[:,1]*u[:,0]
        grad=-np.einsum('ia,iak->ik',u,D[j,:2]-D[i,:2])
        grad+=fac[:,None]*(D[j,2]-D[i,2])-rot[:,None]*D[owner,2]
        p=q[:,2];dh=.5*(np.cos(p)*np.sign(np.sin(p))-np.sin(p)*np.sign(np.cos(p)))
        wallG=(np.sign(q[:,:2])[:,:,None]*D[:,:2,:]+dh[:,None,None]*D[:,2:3,:]).reshape(-1,20)
        wallR=(np.abs(q[:,:2])+half(q)[:,None]-L*.5).ravel()
        data=np.vstack([grad,wallG])
        rhs=-np.r_[ov,wallR]
        trust=.015/(1+it)
        scale=max(1.,L*.5)
        bounds=[(-trust,trust)]*16+[(-trust/scale,trust/scale)]*4+[(0,None)]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options')
            res=linprog(np.r_[np.zeros(20),1.],np.c_[data,-np.ones(len(rhs))],rhs,
                  bounds=bounds,method='highs-ds',options={'threads':1,'time_limit':.45})
        if not res.success or res.fun>old-1e-9:break
        d=D@res.x[:20]
        for t in (1.,.6,.25):
            z=q+d*t
            if peak(z,L)<old-1e-9:
                q=z
                break
        else:break
    return q

def elastic(q,L,trust=.055):
    """Unfreeze the entire body. Convex min-max restoration in the selected SAT cone."""
    stop()
    old=peak(q,L)
    if old<1e-10:return q
    n=len(q); i,j,ov,u,_=sat(q,1.416+2.83*trust)
    m=len(i)
    pairs=coo_matrix((np.c_[u,-u,-np.ones(m)].ravel(),(np.arange(m).repeat(5),
            np.c_[2*i,2*i+1,2*j,2*j+1,np.full(m,2*n)].ravel())),shape=(m,2*n+1)).tocsr()
    # Keep walls exact, rather than trade a tile-wall violation for an edge.
    shift=(L*.5-half(q))[:,None]
    b0=np.maximum(-shift-q[:,:2],-trust).ravel()
    b1=np.minimum(shift-q[:,:2],trust).ravel()
    if np.any(b0>b1):return q
    limits=np.column_stack([np.r_[b0,0.],np.r_[b1,old*1.001]])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options')
        res=linprog(np.r_[np.zeros(2*n),1.],pairs,-ov,bounds=limits,method='highs-ds',
                    options=dict(threads=1,time_limit=.65,primal_feasibility_tolerance=1e-9))
    if res.success:
        z=q.copy();z[:,:2]+=res.x[:-1].reshape(n,2)
        if peak(z,L)<old-1e-9:return z
    return q

def save_npz(file,**kwargs):
    temp=file.with_suffix('.partial')
    with temp.open('wb') as f: np.savez_compressed(f,**kwargs)
    os.replace(temp,file)

def rank_pool(gs,Ls,ref,n,L):
    records=donor_ids(n,gs,Ls,ref)
    pool=[]
    for rec in records:
        stop()
        d=rec['donor']
        raw=normalize(gs[d])[0]
        if rec['step']<0:
            if rec['step'] < -3 or (rec['margin']>.105 and not rec['slab']):continue
            source=shell_grow(raw,n,L)
            mode='grow'
        else:
            if rec['step']>3 and not rec['slab']: continue
            source=shell_crop(raw,n,L)
            mode='cut'
        trial=[]
        for q,meta in source:
            if q.shape!=(n,3): raise AssertionError('inexact block count')
            z=warp(q,L); p=peak(z,L)
            val=p+1e-5*min(10.,energy(z,L))
            trial.append((val,q,meta))
        if not trial:continue
        val,q,meta=min(trial,key=lambda row:row[0])
        rec.update(mode=mode,initial=peak(warp(q,L),L),meta=meta)
        pool.append((val,rec,q))
    pool.sort(key=lambda row:row[0])
    return records,pool

def build(gs,Ls,ref,n,limit=3,depth=5,drop=.00075,export=True):
    """Return list of (q,L,seam_mask,details). No learner, solver, GPU, or cert writes."""
    started=time.monotonic(); stop()
    L=float(Ls[n]-drop)
    incumbent=gs[n]
    records,pool=rank_pool(gs,Ls,ref,n,L)
    slab=(math.isqrt(n-1)**2+1==n)
    # Reserve independent trials for strong contractions and growth.
    forced={401:(442,485,530,362),530:(577,626,730,485),804:(861,862,747),303:(339,338)}.get(n,())
    queue=[]
    for d in forced:
        queue.extend([v for v in pool if v[1]['donor']==d])
    for key in ('cut','grow'):
        q=[row for row in pool if row[1]['mode']==key and row[1]['donor'] not in forced]
        if q:queue.append(q[0])
    for row in pool:
        if len(queue)>=depth:break
        if all(r[1]['donor']!=row[1]['donor'] for r in queue):queue.append(row)
    tested=[]
    for _,rec,raw in queue[:depth]:
        stop()
        d=rec['donor']; mode=rec['mode']
        ctrl=control(normalize(gs[d])[0],n,L)
        if ctrl is None:continue
        ctrl_ov=peak(ctrl,L)
        direct=peak(warp(raw,L),L)
        if direct>.085:continue
        if mode=='cut':z,exchange=seam_refill(raw,L)
        else:z,exchange=raw,dict(status='integer_strip_dp')
        q=envelope(z,L)
        blue=peak(q,L)
        q=elastic(q,L)
        p=peak(q,L)
        assert q.shape==(n,3) and np.isfinite(q).all()
        _,blocks=block_fields(q,L)
        mask=blocks>=6
        i,j,ov,_,_=sat(q)
        stress=ov>max(p*.55,1e-7)
        mask[i[stress]]=True; mask[j[stress]]=True
        near_dup=bool(same_geometry(q,incumbent))
        tag=mode+str(abs(rec['step']))
        details=dict(n=n,donor=d,step=rec['step'],delta_s=rec['delta_s'],elite=rec['elite'],
                     tag=tag,L=L,L_inc=float(Ls[n]),peak=p,energy=energy(q,L),control=ctrl_ov,
                     initial=direct,envelope=blue,seam=exchange,blocks=np.bincount(blocks,minlength=8).tolist(),
                     allocation=rec['meta'],d4_duplicate=near_dup,exact_count=len(q),mask_count=int(mask.sum()))
        tested.append((q,L,mask,details))
        print('trial',n,d,mode,'control %.7g initial %.7g envelope %.7g final %.7g'%(ctrl_ov,direct,blue,p),exchange['status'],flush=True)
    tested.sort(key=lambda v:(v[3]['peak'],v[3]['energy']))
    eligible=[v for v in tested if v[3]['peak']<=.025 and not v[3]['d4_duplicate']]
    chosen=[]
    # Protect the highest-value phase transfer, even when easier compressed
    # incumbent-like frames have smaller raw violations.
    if forced and limit>1:
        preferred=next((x for x in eligible if x[3]['donor']==forced[0]),None)
        if preferred is not None:chosen.append(preferred)
    if eligible and len(chosen)<limit and all(x[3]['donor']!=eligible[0][3]['donor'] for x in chosen):
        chosen.append(eligible[0])
    # Both construction directions must be represented where they exist.
    for want in ('cut','grow'):
        if any(row[3]['tag'].startswith(want) for row in chosen):continue
        matches=[row for row in eligible if row[3]['tag'].startswith(want)]
        if matches and len(chosen)<limit:chosen.append(matches[0])
    for row in eligible:
        if len(chosen)>=limit:break
        if all(row[3]['donor']!=r[3]['donor'] and not same_geometry(row[0],r[0]) for r in chosen):
            chosen.append(row)
    chosen.sort(key=lambda row:row[3]['peak'])
    if export:
        for q,side,mask,detail in chosen:
            D,T=detail['donor'],detail['tag']
            name='seed-%d-%d-%s.npz'%(n,D,T)
            detail['file']=name
            save_npz(HERE/name,q=q,L=side,n=n,donor=D,tag=T,mask=mask,peak=detail['peak'],
                     L_inc=Ls[n],control=detail['control'],meta=json.dumps(detail))
        manifest=dict(target=n,L=L,inc=float(Ls[n]),reference=ref.get(n),phase=periodicity(normalize(gs[n])[0]),
                      donors=records,trials=[x[3] for x in tested],files=[x[3]['file'] for x in chosen],
                      seconds=time.monotonic()-started)
        file=HERE/('blueprint-%d.json'%n)
        temp=file.with_suffix('.partial')
        temp.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        os.replace(temp,file)
    print('target',n,'selected',[(it[3]['donor'],round(it[3]['peak'],8)) for it in chosen],
          'seconds',round(time.monotonic()-started,2),flush=True)
    return chosen

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--targets',type=int,nargs='+',default=[401,530,804,499,303,341,602,853,636,449,585,461])
    ap.add_argument('--limit',type=int,default=3)
    ap.add_argument('--depth',type=int,default=6)
    ap.add_argument('--drop',type=float,default=.00075)
    args=ap.parse_args()
    if not (1<=args.limit<=10 and 1<=args.depth<=30 and 0<args.drop<=.02):ap.error('unsafe search scope')
    if any(not 100<=t<=1000 for t in args.targets):ap.error('target outside 100..1000')
    stop()
    from run import best,load_incumbents
    p=best();gs,Ls,_=load_incumbents(p)
    ref={int(k):float(v) for k,v in json.loads((ROOT/'.public-merge-inputs/leader_ref.json').read_text(encoding='utf-8')).items()}
    print('source',p.name,'mode=CPU_ONLY',flush=True)
    for n in args.targets:
        build(gs,Ls,ref,n,limit=args.limit,depth=args.depth,drop=args.drop)
if __name__=='__main__':
    try:main()
    except InterruptedError as exc:print(str(exc))
