import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from merge_contact_opt import geometry, extent
import json, time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import sawtooth as s

def crosscheck(p,L):
    """Check analytic Minkowski slices against Gen1 clipped polygon edges.
    Use generic y ordinates; at tangencies Gen1's tolerance and SAT's differ.
    """
    path=HERE.parent.parent/'gen_1/proto_profile/two_phase_ab.py'
    # Use just the exact clipping function and no side effects from its CLI.
    import ast
    mod=ast.parse(path.read_text(encoding='utf8'))
    fn=next(f for f in mod.body if isinstance(f,ast.FunctionDef) and f.name=='forbidden')
    env={'np':np}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),env)
    count=0;err=0.
    for q in [p,s.swap(p)]:
        _,off=geometry(q)
        tc=(q[:,None,:2]+off)[:,[0,1,3,2]]
        for y in np.linspace(.500517,L-.500137,64):
            a=env['forbidden'](tc,y)
            b=s.forbidden(q,y)
            assert a.shape==b.shape
            err=max(err,float(abs(a-b).max(initial=0.)))
            count+=len(a)
    return dict(intervals=count,max_abs=err)

def attach(q,gs):
    """Trace individual channels starting on AA-contiguous exits."""
    tree=cKDTree(q[:,:2])
    candidates=[]
    for g,(ids,a) in enumerate(gs):
        belong=np.zeros(len(q),bool);belong[ids]=True
        c,h=np.cos(a),np.sin(a)
        for vec in [np.array([c,h]),np.array([-h,c]),np.array([-c,-h]),np.array([h,-c])]:
            dist,hit=tree.query(q[ids,:2]+vec,1)
            mask=(abs(q[hit,2])<.03)&(dist<.65)
            for k in np.where(mask)[0]:
                r=hit[k]
                line=[ids[k]]
                while len(line)<32:
                    d,j=tree.query(q[line[-1],:2]-vec,1)
                    if d>.4 or not belong[j] or j in line:break
                    line.append(j)
                if len(line)>=3:
                    candidates.append((float(dist[k]),int(r),np.array(line),vec,a,g))
    return candidates

def moves(p,L,cand,op):
    """Endpoint dislocation plus simultaneous crystal-line translation.
    op 0: grow a tilted lane; 1: retract the last cell; 2: shift a
    dislocation between its two opposite tips. Keep every group full.
    """
    dist,r,line,u,a,g=cand
    t=np.arange(-.12,.1201,.02)
    d=np.array([0.,.25,.50,.75,1.])
    eps=np.array([0.,.04,-.04,.08,-.08])
    dt,ds,ds2=np.meshgrid(t,d,eps,indexing='ij')
    dt,ds,ds2=[v.ravel() for v in (dt,ds,ds2)]
    v=np.array([-u[1],u[0]])
    ids=np.r_[line,r] if op!=1 else line
    active=np.zeros(len(p),bool);active[ids]=True
    # Only changed contacts enter this mini-search; score full layout after reflow.
    i,j=cKDTree(p[:,:2]).query_pairs(2.22,output_type='ndarray').T
    affected=(active[i]|active[j]);i=i[affected];j=j[affected]
    labels,inv=np.unique(np.r_[ids,i,j],return_inverse=True)
    remap=np.full(len(p),-1,dtype=int);remap[labels]=np.arange(len(labels))
    ii,jj=remap[i],remap[j];ctrl=remap[ids]
    q=np.repeat(p[None,labels,:],len(dt),axis=0)
    # Shift the full chain, not only an isolated endpoint.
    q[:,remap[line],:2]+=dt[:,None,None]*u
    if op!=1:
        q[:,remap[r],2]=a
        goal=q[:,remap[line[0]],:2]+u
        q[:,remap[r],:2]+=ds[:,None]*(goal-p[r,:2])+ds2[:,None]*v
    if op>0:
        at=remap[line[0] if op==1 else line[-1]]
        q[:,at,2]=0.
        if op==1:q[:,at,:2]+=ds2[:,None]*v
    l=q[:,ii];rgt=q[:,jj]
    dx,dy,da=np.moveaxis(l-rgt,2,0)
    c,h,co,si=np.cos(l[:,:,2]),np.sin(l[:,:,2]),np.cos(rgt[:,:,2]),np.sin(rgt[:,:,2])
    sep=np.maximum.reduce([abs(c*dx+h*dy),abs(c*dy-h*dx),abs(co*dx+si*dy),abs(co*dy-si*dx)])
    ov=np.maximum(.5+s.radius(da)-sep,0.)
    rad=s.radius(q[:,ctrl,2])[:,:,None]
    wall=np.maximum(rad-q[:,ctrl,:2],rad+q[:,ctrl,:2]-L)
    costs=np.sum(ov**2,axis=1)+np.sum(np.maximum(wall,0.)**2,axis=(1,2))
    strict=abs(dt)>=.019
    costs[~strict]=np.inf
    k=int(costs.argmin())
    result=p.copy();result[ids]=q[k,ctrl]
    return float(costs[k]),result,dict(op=op,g=g,channel=len(line),dt=float(dt[k]),tip=int(line[0]),other=int(r))

def direct(q,gs,L,cand,op):
    dist,r,line,u,a,g=cand
    q=q.copy()
    if op!=1:q[r,2]=a
    if op>0:q[line[0 if op==1 else -1],2]=0.
    return s.penalty(q,L)

def build(p,L,seed):
    p=p.copy();p[:,2]=s.wrap(p[:,2])
    p[:,:2]-=(p[:,:2]-s.radius(p[:,2])[:,None]).min(0)
    inc=float(extent(p));gs=s.grains(p)
    report=crosscheck(p,inc)
    cands=attach(p,gs)
    rng=np.random.default_rng(seed+len(p))
    # Preserve nearest exits and sample alternative seams.
    selected=[]
    for g in range(len(gs)):
        choices=sorted([c for c in cands if c[-1]==g],key=lambda c:c[0])
        selected.extend(choices[:5])
        if len(choices)>5:selected.extend([choices[j] for j in rng.choice(np.arange(5,len(choices)),min(len(choices)-5,3),replace=False)])
    raw=[]
    for c in selected:
        for op in [0,1,2]:
            e,q,m=moves(p,inc,c,op)
            m['base']=direct(p,gs,inc,c,op)
            m['new']=s.penalty(q,inc)
            raw.append((e,q,m))
    out=[];z=[]
    for op in [0,1,2]:
        ordered=sorted([tt for tt in raw if tt[-1]['op']==op],key=lambda t:t[0])
        taken=[]
        for cost,q,m in ordered:
            if m['tip'] in taken:continue
            taken.append(m['tip'])
            # Rebuild AA strips at the tighter side and project the grain
            # junction onto separate soft pockets of the exact contour.
            b=q.copy();b[:,:2]*=L/inc
            candidate=[(s.penalty(b,L),b,-1)]
            for k in [0,1]:
                t=s.swap(q) if k else q
                t0=s.swap(b) if k else b.copy()
                s.rebuild(t,t0,L,inc,rng)
                if k:t0=s.swap(t0)
                candidate.append((s.penalty(t0,L),t0,k))
            cand=min(candidate[1:],key=lambda a:a[0][1])
            m['best_reflow']=cand[0];m['reflow_axis']=cand[2]
            result=cand[1].copy();result[:,:2]-=L/2
            tag=f'profile-shift-{len(p)}-{op}-{len(taken)}'
            m['tag']=tag;out.append((tag,result,m));z.append(m)
            if len(taken)>=4:break
    assert out and np.isfinite(np.stack([o[1] for o in out])).all()
    detail=dict(clip_check=report,exit_pairs=len(cands),candidates=len(raw),best=z,
                mean_control=float(np.mean([m['base'][1] for _,_,m in raw])),mean_lane=float(np.mean([m['new'][1] for _,_,m in raw])),
                # Report control vs treatment on all initial pairs, not just retained ones.
                net_better=int(sum(m['new'][1]<m['base'][1] for _,_,m in raw)))
    return np.stack([t[1] for t in out]),np.array([t[0] for t in out]),detail

def main():
    f=min(Path(ROOT).glob('optimized-*.csv'),key=lambda f:float(f.stem[10:]))
    db=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))
    for n in [499,804,303,636,585,449,602,341,853]:
        st=time.perf_counter()
        p=db[n*(n-1)//2:n*(n+1)//2].copy()
        inc=float(extent(p));L=inc-.001
        q,tags,detail=build(p,L,2042)
        detail['source']=f.name;detail['L']=L;detail['inc']=inc
        np.savez(HERE/f'lane{n}.npz',q=q,L=L,tags=tags,inc=inc)
        (HERE/f'lane{n}.json').write_text(json.dumps(detail,indent=2),encoding='utf-8')
        print(n,q.shape,'preclip',detail['clip_check'],'mean',round(detail['mean_control'],6),round(detail['mean_lane'],6),
              'n_better',detail['net_better'],detail['candidates'],'post',np.round(np.quantile([d['best_reflow'][0] for d in detail['best']],[0,.5,1]),5),'elapsed',round(time.perf_counter()-st,2),flush=True)
if __name__=='__main__':main()
