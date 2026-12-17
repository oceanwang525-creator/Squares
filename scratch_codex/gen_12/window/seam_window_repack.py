"""Gen 12 CPU constructor: load-bearing nonrectangular seam windows.

Each removed square defines one color of the discrete slot MIS.  The graph is
restricted (one replacement per color), not an optimality certificate for
continuous packing.  An edge means SAT penetration above a tested cap.  Even
a perfect local MIS may leave immovable exterior walls beyond the compressed
frame.  All results are SOFT starts, never submissions or claimed wins.

Run with repository runtime/python.exe -I -B -X utf8 -u, e.g.
    scratch_codex/gen_12/window/seam_window_repack.py --top 30 --seed 0
Add --sqp-seconds 5 for the optional sibling full-field restoration.
"""
from __future__ import annotations
import os, sys
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = os.environ['NUMEXPR_NUM_THREADS'] = '1'
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/'run.py').is_file() and (p/'.public-merge-inputs').is_dir())
DATA = ROOT/'.public-merge-inputs'
sys.path[:0] = [str(DATA), str(ROOT), str(ROOT/'.cert-runtime'), str(ROOT/'.optimization-deps')]

import argparse, json, math, time, warnings
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize, linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from backbone_mincut import analyze
from family_bricks import half_extent, sat_max_overlap
from d4_cooldown import same_geometry
from long_ipm import _joint_obj_grad


def stopped():
    return (ROOT/'STOP_CODEX.txt').exists() or (HERE/'STOP_CODEX.txt').exists()


def wrap(t):
    return (t + np.pi/4.) % (np.pi/2.) - np.pi/4.


def center(q):
    p = np.array(q, dtype=float, copy=True)
    h = half_extent(p[:,2])[:,None]
    p[:,:2] -= ((p[:,:2]-h).min(0)+(p[:,:2]+h).max(0))/2.
    return p


def sat(a, b):
    """Signed overlap via all four support directions, with broadcasting."""
    dx, dy = a[...,0]-b[...,0], a[...,1]-b[...,1]
    th = a[...,2]-b[...,2]
    w = .5*(1.+np.abs(np.cos(th))+np.abs(np.sin(th)))
    def projection(angle):
        c,s = np.cos(angle),np.sin(angle)
        return np.maximum(abs(dx*c+dy*s), abs(dy*c-dx*s))
    return w - np.maximum(projection(a[...,2]),projection(b[...,2]))


def wall(p, T):
    return np.max(np.abs(p[:,:2]),axis=1)+half_extent(p[:,2])-T/2.


def d4_position(p, r):
    """Symmetric Hausdorff distance minimized over eight D4 transforms."""
    a, b = center(p)[:,:2], center(r)[:,:2]
    ref = cKDTree(b)
    d = np.inf
    for uv in (a, a[:,::-1]):
        for sx, sy in ((1,1),(-1,1),(1,-1),(-1,-1)):
            xy = uv*(sx,sy)
            ad = ref.query(xy)[0].max()
            if ad < d:
                d = min(d, max(ad, cKDTree(xy).query(b)[0].max()))
    return float(d)


def window(p, b, k, seed):
    """Grow a connected, seam-following cavity on the near-contact graph."""
    t = wrap(p[:,2]); xy = p[:,:2]
    i,j = cKDTree(xy).query_pairs(1.47, output_type='ndarray').T
    valid = sat(p[i],p[j]) > -.105
    i,j = i[valid],j[valid]
    mixed = (np.minimum(abs(t[i]),abs(t[j]))<.070) & (np.maximum(abs(t[i]),abs(t[j]))>.145)
    if not mixed.any(): return None
    adj = [set() for _ in p]
    for u,v in zip(i.tolist(),j.tolist()):
        adj[u].add(v); adj[v].add(u)
    cut = np.zeros(len(p), dtype=bool)
    cut[np.r_[b.cut_x,b.cut_y]] = True
    stress = np.maximum(0., b.stress)
    if stress.max()<1e-4: return None
    norm = stress/stress.max()
    a,d = i[mixed],j[mixed]
    active = np.maximum(stress[a],stress[d]) > 1e-4
    a,d = a[active],d[active]
    if not len(a): return None
    rating = (norm[a]+norm[d]+.65*(cut[a]|cut[d])+
              .3*np.minimum(norm[a],norm[d]))
    order = np.argsort(-rating, kind='stable')
    r = order[seed % min(12,len(order))]
    u,v = int(a[r]),int(d[r])
    point = .5*(xy[u]+xy[v])
    normal = xy[u]-xy[v]; normal /= np.linalg.norm(normal)
    tangent = np.array([-normal[1],normal[0]])
    seam = np.zeros(len(p),dtype=bool)
    seam[a]=True; seam[d]=True
    # Concave notches and extending fingers are kept, never replaced by a hull.
    vec = xy-point
    cost = (.76*(vec @ tangent)**2+1.48*(vec @ normal)**2
            -1.3*seam-1.8*cut-.75*norm-.35*(stress<1e-7))
    chosen = {u,v}
    border = (adj[u]|adj[v])-chosen
    while len(chosen)<k and border:
        w = min(border, key=lambda z: (cost[z],z))
        chosen.add(w); border.update(adj[w]); border.difference_update(chosen)
    if len(chosen)!=k: return None
    ids = np.array(sorted(chosen),dtype=int)
    role = ((seam|cut) & (stress>1e-4))[ids]
    imp = (norm+.60*cut+.3*seam)[ids]
    # At least one of the ranked real load-bearing sites must change.
    critical = np.zeros(k,dtype=bool)
    critical[np.argsort(-imp*role,kind='stable')[:min(7,int(role.sum()))]] = True
    if not critical.any(): return None
    return ids,critical,imp, (u,v)


def guided_slots(old, frozen, T, critical, imp, seed, end, cancelled):
    """Augment the grid with coordinated fan moves; MIS can mix fragments.

    A single isolated turn at the seam typically incurs more than 3% SAT
    violation.  Generate candidates by pre-distributing that displacement
    across a small fan while holding all exterior poses unchanged.
    """
    z=old.copy()
    z[:,2]=wrap(z[:,2])
    trial=[]
    for i in np.flatnonzero(critical):
        a=z[i,2]
        angles=[a+.15,a-.15,a+.225,a-.225,0.,np.pi/12,-np.pi/12]
        aa=np.arange(8)*np.pi/4.+a
        slots=np.vstack((np.c_[np.tile(z[i,:2],(len(angles),1)),angles],
                        np.c_[z[i,:2]+.21*np.c_[np.cos(aa),np.sin(aa)],np.full(8,a)]))
        own=np.linalg.norm(slots[:,:2]-z[i,:2],axis=1)
        eligible=(own>.19)|(abs(wrap(slots[:,2]-a))>.14)
        others=np.vstack((np.delete(z,i,axis=0),frozen))
        others=others[np.linalg.norm(others[:,:2]-z[i,:2],axis=1)<1.80]
        if not len(others):continue
        overlap=sat(slots[:,None,:],others[None,:,:])
        contacts=sat(z[i],others)>-.0003
        broken=((overlap<-.003) & contacts).sum(1)
        quality=(np.maximum(0.,overlap)**2).sum(1)+np.maximum(0.,wall(slots,T))**2
        quality/=(.3+imp[i])*(.4+.2*broken)
        for j in np.flatnonzero(eligible & (broken>0)):
            trial.append((float(quality[j]),int(i),int(j),slots[j]))
    used=set()
    out=[]
    for _,i,_,pose in sorted(trial, key=lambda x:x[:3]):
        if cancelled() or time.monotonic()>end-.020 or len(out)>=4: break
        if i in used: continue
        used.add(i)
        candidate=old.copy(); candidate[i]=pose
        relaxed=recover_local(candidate,old,frozen,T,end,cancelled)
        out.append(relaxed)
    return out


def slot_bank(z, frozen, T, seed, extra=()):
    """Registered parent sites, short row glides, half-lane slips and rotated bridges."""
    a = wrap(z[:,2]); xy = z[:,:2]; k = len(z)
    tilts = abs(a[abs(a)>.14])
    theta = float(np.median(tilts))
    phi = [np.pi/12, math.atan(1/3), math.atan(2/5), math.atan(.5)][seed%4]
    poses = [z.copy()]
    def add(pos, ang):
        poses.append(np.column_stack((pos, np.broadcast_to(ang,k))))
    for angle in (0.,theta,-theta,phi,-phi,.5*theta,-.5*theta):
        add(xy,angle)
    for angle in (a, np.zeros(k)):
        c,s = np.cos(angle),np.sin(angle)
        for direction in (np.c_[c,s],np.c_[-s,c]):
            for step in (-.5, .5, -.20,.20,-.085,.085,-.034,.034):
                add(xy+step*direction,angle)
    # Anchor one corner through a bridge flip, rather than translating its AABB.
    for theta2 in (.0, theta,-theta, phi,-phi):
        dc = np.cos(a)-np.cos(theta2); ds = np.sin(a)-np.sin(theta2)
        for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1)):
            add(xy+.5*np.c_[dc*sx-ds*sy,ds*sx+dc*sy], theta2)
    poses.extend(extra)
    slots = np.stack(poses,axis=1)
    per = slots.shape[1]
    slots = slots.reshape(-1,3)
    ext = np.maximum(0.,wall(slots,T))
    if len(frozen):
        m = cKDTree(slots[:,:2]).sparse_distance_matrix(cKDTree(frozen[:,:2]),1.415,output_type='coo_matrix')
        np.maximum.at(ext,m.row,sat(slots[m.row],frozen[m.col]))
    bank = []
    for i in range(k):
        sl = slice(i*per,(i+1)*per)
        cand = slots[sl]
        key = np.c_[cand[:,:2],wrap(cand[:,2])]
        idx = np.sort(np.unique(np.round(key,7),axis=0,return_index=True)[1])
        ok = idx[ext[sl][idx]<=.093]
        if not len(ok): return None
        cand = cand[ok]
        dist = np.linalg.norm(cand[:,:2]-xy[i],axis=1)
        da = np.abs(wrap(cand[:,2]-a[i]))
        large = (dist>.13)|(da>.085)
        moved = (dist>.065)|(da>.060)
        bank.append((cand,ext[sl][ok],large,moved))
    pairs = {}
    # With 1/2 shifts each, any conflicting original centers are <= sqrt(2)+1 apart.
    for i,j in cKDTree(xy).query_pairs(2.416,output_type='ndarray'):
        gaps = sat(bank[i][0][:,None,:],bank[j][0][None,:,:])
        if gaps.max()>0: pairs[(int(i),int(j))] = gaps
    return bank,pairs


def solve_slots(bank,pairs,critical,imp,cap,deadline,cancelled):
    """Arc consistency + exact colored independent set via compressed bicliques."""
    k = len(bank)
    keep = [ext<=cap for _,ext,_,_ in bank]
    changed=True
    while changed:
        changed=False
        for (i,j),ov in pairs.items():
            good = ov<=cap
            for u,v,valid in ((i,j,good),(j,i,good.T)):
                lost = keep[u] & ~np.any(valid & keep[v][None,:],axis=1)
                if np.any(lost):
                    keep[u][lost] = False
                    if not keep[u].any(): return None,'arc-empty'
                    changed=True
    if not any(critical[i] and (row[2]&keep[i]).any() for i,row in enumerate(bank)):
        return None,'no-active-change'
    if sum((row[3]&keep[i]).any() for i,row in enumerate(bank))<2: return None,'no-chain'
    offsets=np.r_[0,np.cumsum([item.sum() for item in keep])]
    m=int(offsets[-1])
    vals=[]; ptr=[0]; lo=[]; hi=[]
    def row(ix,lower=0,upper=1):
        vals.extend(ix)
        ptr.append(len(vals)); lo.append(lower); hi.append(upper)
    ids=[np.arange(offsets[i],offsets[i+1]) for i in range(k)]
    key=[]; move=[]; cost=np.zeros(m)
    for i,(cand,ext,large,moved) in enumerate(bank):
        indices=ids[i]; ok=keep[i]
        row(indices,1,1)
        act=large[ok] & critical[i]
        key.extend(indices[act]); move.extend(indices[moved[ok]])
        # Ordinary poses cost nothing; penalize exterior defects and favor high stress.
        cost[indices]=(np.flatnonzero(ok)!=0)*.6 + .08*moved[ok] + 10*ext[ok]**2/cap - .18*act*imp[i]
    row(key,1,k); row(move,2,k)
    for (i,j),ov in pairs.items():
        bad=ov[np.ix_(keep[i],keep[j])]>cap
        if not bad.any(): continue
        # Each color has mass exactly one. Merge identical forbidden supports.
        groups={}
        for r,mask in enumerate(bad):
            if mask.any(): groups.setdefault(mask.tobytes(),[]).append(r)
        for rs in groups.values():
            row(np.r_[ids[i][rs],ids[j][bad[rs[0]]]])
    mat=csr_matrix((np.ones(len(vals)),vals,ptr),shape=(len(lo),m))
    rem=deadline-time.monotonic()
    if rem<.01 or cancelled():return None,'deadline'
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options')
        res=milp(cost,integrality=np.ones(m),bounds=Bounds(0.,1.),
                 constraints=LinearConstraint(mat,lo,hi),
                 options={'threads':1, 'time_limit':rem, 'mip_rel_gap':0.,'presolve':True})
    if res.status==4: raise RuntimeError(res.message)
    if res.x is None:return None,'milp-'+str(res.status)
    if not np.isfinite(res.x).all(): raise ArithmeticError('nonfinite MILP solution')
    x=np.rint(res.x)
    lhs=mat@x
    if np.max(abs(res.x-x))>1e-5 or np.any(lhs<lo) or np.any(lhs>hi):
        raise ArithmeticError('invalid incumbent')
    chunk=[row[0][ok][np.argmax(x[ix])] for row,ok,ix in zip(bank,keep,ids)]
    return (np.stack(chunk),dict(slots=m,rows=len(lo),status=int(res.status))), 'ok'


def recover_local(z, orig, frozen, T, deadline, cancelled):
    """Limited elastic repair with external poses frozen and branch trust boxes."""
    k=len(z)
    rim=frozen[cKDTree(z[:,:2]).query(frozen[:,:2])[0]<1.70]
    q=np.vstack((z,rim))
    # Preserve at least 65% of each principal discrete move until global SQP.
    disp=np.c_[z[:,:2]-orig[:,:2],wrap(z[:,2]-orig[:,2])]
    box=np.full_like(z,.074)
    moved=np.max(abs(disp),axis=1)>.055
    rr=np.flatnonzero(moved); cc=np.argmax(abs(disp[rr]),axis=1)
    box[rr,cc]=np.minimum(.074,.35*abs(disp[rr,cc]))
    def f(x):
        if cancelled() or time.monotonic()>=deadline: raise TimeoutError
        q[:k]=x.reshape(k,3)
        obj,g=_joint_obj_grad(np.r_[q.ravel(),T],1000.)
        return obj-T,g[:3*k]
    try:
        result=minimize(f,z.ravel(),method='L-BFGS-B',jac=True,
                        bounds=Bounds((z-box).ravel(),(z+box).ravel()),
                        options={'maxiter':90,'maxfun':220,'gtol':1e-8,'ftol':1e-14})
        if np.isfinite(result.x).all():return result.x.reshape(k,3)
    except TimeoutError:pass
    return z


def check(p, T):
    """Independent repository SAT plus explicit rotated corners vs target walls."""
    c,s=np.cos(p[:,2]),np.sin(p[:,2])
    corners=np.stack([p[:,:2]+.5*np.c_[u*c-v*s,u*s+v*c]
                       for u,v in ((1,-1),(1,1),(-1,1),(-1,-1))])
    o=max(0.,float(sat_max_overlap(p)))
    wall_def=max(0.,float(np.max(np.abs(corners)))-.5*T)
    return dict(peak=max(o,wall_def),pair=o,wall=wall_def)


def generate(q, L, seed=0, delta=.00075, budget=3.0, *, k=None, guided=True, cancelled=stopped, diag=None):
    """Return centered (Q, replaced_mask, metadata), or None. Never edit q or the book."""
    start=time.monotonic()
    if not .0005-1e-11<=delta<=.006+1e-11 or not np.isfinite([L,budget]).all() or budget<=0:
        raise ValueError('invalid frame delta, L or budget')
    if cancelled():return None
    # The shared scheduler can ask for up to .006; cap this constructor at .004.
    requested_delta=float(delta)
    delta=min(.004,max(.0005,requested_delta))
    p=center(q); T=float(L-delta); n=len(p)
    if p.shape!=(n,3) or not np.isfinite(p).all() or T<=1:raise ValueError('bad packing')
    if k is None:k=(24,30,20,35,27,18)[(seed+seed//6)%6]
    if not 18<=k<=35 or n<=k:raise ValueError('need 18..35 sites inside a larger group')
    end=start+budget
    # Some near-degenerate large groups rebuild a smaller LP at radius 1e-4.
    rad=.0001 if n>=850 else (.000015 if n>=700 else .00035)
    b=analyze(p,budget=min(2.45,budget*.77),radius=rad,
              threshold=1e-4,cancelled=cancelled)
    if b is None:
        if diag is not None:diag['skip']='no-dual'
        return None
    w=window(p,b,k,seed)
    if w is None:
        if diag is not None:diag['skip']='no-loaded-seam'
        return None
    ids,critical,imp,anchor=w
    mask=np.zeros(n,dtype=bool);mask[ids]=True
    if cancelled() or time.monotonic()>=end:return None
    extra=guided_slots(p[ids],p[~mask],T,critical,imp,seed,end-.25,cancelled) if guided else []
    pack=slot_bank(p[ids],p[~mask],T,seed,extra)
    if pack is None:return None
    attempts=[]
    if diag is not None:diag['attempts']=attempts
    for cap in (.002,.008,.018,.035,.057,.092):
        if cancelled() or time.monotonic()>=end:break
        sol,reason=solve_slots(*pack,critical,imp,cap,end,cancelled)
        attempts.append(reason)
        if sol is None:continue
        z,stats=sol
        # Assignment corrects permutations only; the selected slots remain unchanged.
        old=p[ids]
        ix=linear_sum_assignment(np.linalg.norm(old[:,None,:2]-z[None,:,:2],axis=2))[1]
        z=z[ix]; out=p.copy();out[ids]=z
        pre=check(out,T)
        if pre['peak']>cap+1e-8:raise ArithmeticError('MIS SAT mismatch')
        repaired=recover_local(z,old,p[~mask],T,end,cancelled)
        out[ids]=repaired; post=check(out,T)
        if post['peak']>pre['peak']+1e-10:
            out[ids]=z;post=pre
        if cancelled():return None
        if (out.shape!=(n,3) or not np.isfinite(out).all() or
            not np.array_equal(out[~mask],p[~mask])):raise ArithmeticError('corrupt cavity')
        disp=np.linalg.norm(out[ids,:2]-old[:,:2],axis=1)
        angle=abs(wrap(out[ids,2]-old[:,2]))
        moved=(disp>.04)|(angle>.04)
        changed=ids[moved]
        if not (critical&moved).any() or moved.sum()<2 or same_geometry(p,out):continue
        # Count incident active edges opened by the handoff pose. This is a proxy only.
        i,j=b.edges.T
        opened=(sat(out[i],out[j])<-.0003)&(sat(p[i],p[j])>-.0003)
        info=dict(n=n,k=k,seed=int(seed),soft=True,guided=len(extra),requested_delta=requested_delta,target=T,L_inc=float(L),
                  anchor=anchor,cap=cap,pre_peak=pre['peak'],moved=int(moved.sum()),
                  stressed=int((b.stress[changed]>1e-4).sum()),opened=int(opened.sum()),
                  load_moved=float(b.stress[changed].sum()),half_slots=int((disp>.35).sum()),
                  cut_sizes=[len(b.cut_x),len(b.cut_y)],cuts_hit=int(np.isin(changed,np.r_[b.cut_x,b.cut_y]).sum()),
                  breaks_path=bool(b.disrupts(changed)),d4=d4_position(out,p),max_angle=float(max(angle)),
                  slots_initial=sum(len(item[0]) for item in pack[0]),attempts=attempts,
                  **post,**stats)
        info['seconds']=time.monotonic()-start
        return out,mask,info
    return None


def save(result):
    q,mask,meta=result
    dst=HERE / f"seam-{meta['n']}-{meta['seed']}.npz"
    tmp=dst.with_suffix(f'.{os.getpid()}.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,Q=q,mask=mask,L=meta['target'],L_inc=meta['L_inc'],
                            soft=True,meta=json.dumps(meta))
    os.replace(tmp,dst)
    return dst.name


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--top',type=int,default=10)
    ap.add_argument('--groups',type=int,nargs='+')
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--delta',type=float,default=.00075)
    ap.add_argument('--budget',type=float,default=3.)
    ap.add_argument('--sqp-seconds',type=float,default=0.)
    args=ap.parse_args()
    if stopped():return
    from run import best,load_incumbents,_pin_bridge_highs
    _pin_bridge_highs()
    p=best()
    gs,ls,_=load_incumbents(p)
    ref=json.loads((DATA/'leader_ref.json').read_text())
    groups=args.groups or sorted([n for n in gs if n>35 and ls[n]>float(ref[str(n)])],
                       key=lambda n:(float(ref[str(n)])-ls[n])/math.sqrt(n))[:args.top]
    for n in groups:
        if stopped():break
        rec=dict(book=p.name,n=n,seed=args.seed)
        st=time.monotonic()
        result=generate(gs[n],ls[n],seed=args.seed,delta=args.delta,budget=args.budget,diag=rec)
        if result is None:
            rec.update(skipped=True,seconds=time.monotonic()-st)
        elif not stopped():
            out,mask,meta=result
            rec.update(meta);rec['file']=save(result)
            if args.sqp_seconds>0:
                sys.path.insert(0,str(HERE.parent/'sqp'))
                from infeasible_corner_sqp import solve_infeasible_sqp
                trace={}
                q=solve_infeasible_sqp(out,meta['target'],steps=32,budget=args.sqp_seconds,
                                       trace=trace,cancelled=stopped)
                info=check(q,trace['L'])
                rec['sqp']=dict(info,d4=d4_position(q,gs[n]),status=str(trace.get('status')),
                                L=trace['L'],deficit=trace['L']-ls[n],feasible=trace['feasible'],
                                working_peak=trace['peak'],accepted=trace['accepted'],
                                time=time.monotonic()-st-meta['seconds'])
                if not stopped():
                    np.savez_compressed(HERE/f'restored-{n}-{args.seed}.npz',Q=q,L=trace['L'],target=meta['target'],
                                        L_inc=ls[n],soft=True,mask=mask)
        line=json.dumps(rec,ensure_ascii=True)
        print(line,flush=True)
        with (HERE/'bench.jsonl').open('a',encoding='utf8') as f:f.write(line+'\n')


if __name__=='__main__':main()

