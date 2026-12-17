"""CPU prefetch: release an LP load-bearing cut into a nearby mobile seam.

The graph is a local model; disconnected load paths are not a geometric proof.
All results are untrusted soft starts. The caller must run nonlinear recovery
and the original raw/whole-file transport judges before official publication.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

def _wrap(a):
    return (a + np.pi/4.) % (np.pi/2.) - np.pi/4.

def _half(a):
    return .5*(np.abs(np.cos(a))+np.abs(np.sin(a)))

def _center(q):
    p=q.copy()
    h=_half(p[:,2])[:,None]
    lo=(p[:,:2]-h).min(axis=0)
    hi=(p[:,:2]+h).max(axis=0)
    p[:,:2]-=.5*(lo+hi)
    return p,float((hi-lo).max())

def _edges(p,tree):
    i,j=tree.query_pairs(1.85,output_type='ndarray').T
    i,j=np.r_[i,j],np.r_[j,i]
    a,b=p[i,2],p[j,2]
    axes=np.stack((a,a+np.pi/2,b,b+np.pi/2),axis=1)
    cos,sin=np.cos(axes),np.sin(axes)
    ray=p[j,:2]-p[i,:2]
    proj=cos*ray[:,0,None]+sin*ray[:,1,None]
    width=.5*(1+np.abs(np.cos(a-b))+np.abs(np.sin(a-b)))
    return i,j,cos,sin,proj,width

def _pockets(p,L,edges):
    # First positive collision time with any SAT obstacle along each test direction.
    i,j,c,s,proj,w=edges
    h=_half(p[:,2])
    clearance=np.zeros(len(p));directions=np.zeros((len(p),2))
    # Include the exact oblique grain axes, in addition to 8 fixed rays.
    for angle in (0.,np.pi/4,p[:,2]):
        for k in range(4):
            a=angle+k*np.pi/2
            u=np.broadcast_to(np.cos(a),len(p));v=np.broadcast_to(np.sin(a),len(p))
            rate=c*u[i,None]+s*v[i,None]
            parallel=np.abs(rate)<1.e-11
            rate[parallel]=1.
            # A sliding contact exactly parallel to the ray is not a blocker.
            left=(proj-w[:,None]+2.e-10)/rate
            right=(proj+w[:,None]-2.e-10)/rate
            low=np.where(parallel,-np.inf,np.minimum(left,right)).max(1)
            upper=np.where(parallel,np.inf,np.maximum(left,right)).min(1)
            feasible=(upper>np.maximum(0.,low)+1.e-10)&~np.any(parallel&(np.abs(proj)>=w[:,None]-2.e-10),axis=1)
            travel=np.full(len(p),.38)
            np.minimum.at(travel,i[feasible],np.maximum(low[feasible],0.))
            for axis,d in enumerate((u,v)):
                gap=L/2-h-np.sign(d)*p[:,axis]
                travel=np.minimum(travel,np.where(abs(d)>1.e-10,(gap+2.e-10)/np.maximum(abs(d),1.e-10),np.inf))
            win=(travel>clearance)
            directions[win]=np.c_[u[win],v[win]]
            clearance[win]=travel[win]
    return clearance,directions

def _paths(p,L,b,phase):
    n=len(p)
    cuts=[np.asarray(x,dtype=int).ravel() for x in (b.cut_x,b.cut_y) if len(x)]
    load=np.asarray(b.stress,float)
    if load.shape!=(n,) or not np.isfinite(load).all() or np.max(load)<=1.e-4:
        return []
    cuts=[c[load[c]>1.e-4] for c in cuts]
    cuts=[c for c in cuts if len(c)]
    if not cuts:return []  # No active axis to cut; leave fallback to the caller.
    starts=np.unique(np.concatenate(cuts))
    starts=starts[np.argsort(-load[starts],kind='stable')[:16]]
    tree=cKDTree(p[:,:2]); edges=_edges(p,tree)
    free,arrows=_pockets(p,L,edges)
    endpoints=np.flatnonzero((load<1.e-7)&(free>.012))
    if not len(endpoints):return []
    i,j,c,s,proj,w=edges
    gap=np.abs(proj).max(1)-w
    dx=p[j,:2]-p[i,:2];rot=np.arctan2(dx[:,1],dx[:,0])
    good=(gap<.14)&(np.sum(dx*dx,axis=1)<1.46**2)
    # Prefer the transmitting face and progressively unloading vertices.
    face=np.abs(_wrap(rot-p[i,2]))+np.abs(_wrap(rot-p[j,2]))
    score=1.+.83*face+3.*np.maximum(0.,gap)+1.15*np.maximum(0.,load[j]-load[i])
    graph=csr_matrix((score[good],(i[good],j[good])),shape=(n,n))
    dist,prev=dijkstra(graph,directed=True,indices=starts,return_predecessors=True,limit=14.)
    choices=[]
    for r,start in enumerate(starts):
        score=free[endpoints]/(1.+.3*dist[r,endpoints])
        for e in endpoints[np.argsort(-score,kind='stable')[:8]]:
            if not np.isfinite(dist[r,e]):continue
            seq=[int(e)]
            while seq[-1]!=start and len(seq)<9:
                h=int(prev[r,seq[-1]])
                if h<0:break
                seq.append(h)
            if seq[-1]!=start or not 2<=len(seq)<=8:continue
            path=np.asarray(seq[::-1])
            # Complete the thinnest supporting cut, even when it requires a 2nd/3rd tip.
            cset=min((c for c in cuts if start in c),key=len)
            heads=cset[np.argsort(-load[cset],kind='stable')[:3]]
            heads=np.unique(np.r_[start,heads[:2] if start not in heads else heads])
            co=np.setdiff1d(cset,np.union1d(path,heads))
            if len(co)>15:continue  # dedicated full-span treatment
            moved=np.union1d(path,cset)
            if hasattr(b,'disrupts') and not b.disrupts(moved):continue
            if all(b.survives(moved)):continue
            opening=float(free[e]);u=arrows[e].copy()
            v=(p[e,:2]-p[seq[1],:2]);v/=max(np.linalg.norm(v),1.e-8)
            quality=opening*(.4+float(load[start]))*(1.+.20*np.dot(u,v))/(1.+.18*dist[r,e])
            tangent=1 if np.array_equal(cset,b.cut_x) else 0
            choices.append((float(quality),path,heads,u,opening,co,tangent))
    choices.sort(key=lambda x:(-x[0],int(x[1][0]),int(x[1][-1])))
    if not choices:return []
    seen=set();ordered=[]
    shift=(int(phase)//3)%len(choices)
    for x in choices[shift:]+choices[:shift]:
        key=(int(x[1][0]),int(x[1][-1]))
        if key not in seen:
            seen.add(key);ordered.append(x)
    return ordered

def propose(q,target,backbone,*,limit=4,phase=0):
    """Return (centered pose, seam mask, metadata) triples, or [] for no safe path.

    target is a positive box width. All source/destination indices are zero based;
    no rows are permuted, even when translating multiple blocks in a channel.
    """
    if backbone is None or limit<1:return []
    x=np.asarray(q,dtype=float)
    if x.ndim!=2 or x.shape[1]!=3 or not 1<len(x)<=1000 or not np.isfinite(x).all():
        raise ValueError("expected finite n x 3 input")
    if not np.isfinite(target) or target<=0.:raise ValueError('invalid target')
    p,L=_center(x); b=backbone
    options=_paths(p,L,b,phase)
    result=[]; count=min(len(options),max(1,(limit+1)//2))
    if not count:return []
    for rank in range(min(limit,count*3)):
        _,path,heads,u,room,co,tangent=options[rank%count]
        head,end=int(path[0]),int(path[-1])
        # Transmit a fraction of the terminal clearance back along this path.
        z=p.copy()
        dv=np.diff(p[path,:2],axis=0)
        dv/=np.maximum(1.e-10,np.linalg.norm(dv,axis=1))[:,None]
        kind=(rank//count+int(phase))%3
        amplitude=min(room*.86,[.072,.118,.164][kind])
        z[path[-1],:2]+=amplitude*u
        weights=np.linspace(.018,.082,len(dv))
        if kind==1:weights=np.linspace(.08,.26,len(dv))
        if kind==2:weights=np.linspace(.64,.94,len(dv))
        z[path[:-1],:2]+=dv*(amplitude*weights[:,None])
        # Tilt the loaded arch keys, not a free rattle-only square. Fork into
        # both angular senses or a transition angle when the arch crosses grains.
        da=float(_wrap(p[path[1],2]-p[head,2]))
        side=1. if ((head+end+int(phase))%2)==0 else -1.
        if abs(da)>.025:side=float(np.sign(da))
        turn=(side*min(.0038,.0008+.011*room) if kind==0 else
              -side*min(.105,.024+.28*room) if kind==1 else
              (.48*da if abs(da)>.09 else side*.131))
        for k in heads:
            z[k,2]+=turn*(1. if k==head else .85)
            if k not in path:z[k,:2]+=(.013 if kind==0 else .17)*amplitude*dv[0]
        # If a cut is wider than the 1–3 actively rotating heads, transmit
        # a synchronized transverse offset to the remaining loaded columns.
        if len(co):
            shear=min(.0025,.045*amplitude) if kind==0 else min(.013,.20*amplitude)
            z[co,tangent]+=side*shear
        moved=np.union1d(np.union1d(heads,path),co)
        mask=cKDTree(p[moved,:2]).query(p[:,:2])[0]<1.65
        if mask.all():mask=np.isin(np.arange(len(p)),moved)
        if not mask.any() or mask.all():continue
        meta=dict(path=path.tolist(),cut_tips=heads.tolist(),transverse=co.tolist(),source=head,dest=end,
                  source_load=float(b.stress[head]),dest_load=float(b.stress[end]),
                  room=room,turn=float(turn),amplitude=amplitude,variant=kind,
                  survives=[bool(t) for t in b.survives(moved)],target=float(target))
        result.append((z,mask,meta))
    return result

