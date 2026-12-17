"""KKT contact transport and cardinality cuts for square-tiling search.

Indices are zero-based input row indices; input poses are (x,y,radians).
A cut describes this LP's oriented positive-dual subgraph, NOT a global
rigidity certificate. Nonunique duals and trust-box reactions are possible.
Only freeze-preserving callers can prune by an actual frozen span bound.
"""
from __future__ import annotations
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
if (ROOT/'.public-merge-inputs').is_dir():
    for _d in reversed([ROOT/'.public-merge-inputs',ROOT,ROOT/'.cert-runtime',ROOT/'.optimization-deps']):
        if str(_d) not in sys.path: sys.path.insert(0,str(_d))

import math, operator, time, warnings
from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from corner_soc import _box, _select_active_constraints, _eval_g_J_H
from family_bricks import half_extent, sat_max_overlap


def _bits(ids):
    v=0
    for i in ids: v |= 1 << int(i)
    return v


def _from_bits(mask):
    while mask:
        x=mask & -mask
        yield x.bit_length()-1
        mask ^= x


def _path(adj,src,dst,removed=0):
    """One directed path as a bit set, or zero. Squares only; no walls."""
    start=src & ~removed
    if not start or not (dst & ~removed): return 0
    todo=deque(_from_bits(start)); seen=removed|start
    pred={}
    while todo:
        i=todo.popleft()
        if dst & (1<<i):
            path=(1<<i)
            while i in pred:
                i=pred[i]; path |= 1<<i
            return path
        new=adj[i] & ~seen
        seen |= new
        for j in _from_bits(new):
            pred[j]=i; todo.append(j)
    return 0


@dataclass
class _Route:
    adj: tuple
    source: int
    sink: int
    cut: np.ndarray
    witness: tuple

    def reaches(self,removed):
        if not self.witness: return False
        for path in self.witness:
            if not (path & removed): return True
        todo=self.source & ~removed; seen=todo|removed
        while todo:
            if todo & self.sink: return True
            bit=todo & -todo
            new=self.adj[bit.bit_length()-1] & ~seen
            todo=(todo ^ bit)|new
            seen |= new
        return False


def _route(n, arcs, start, end, priority=None):
    """Split every V into in/out. Vertex costs = 1, arc costs = infinity.

    Optional secondary objective prefers high-priority interior cuts among
    minimum cardinality cuts; all prioritized min cuts stay minimum cardinality.
    """
    adj=[0]*n
    for u,v in arcs:
        adj[int(u)] |= 1 << int(v)
    adj=tuple(adj); src=_bits(start); dst=_bits(end)
    none=np.empty(0,dtype=np.int32)
    path=_path(adj,src,dst)
    if not path: return _Route(adj,src,dst,none,())
    witnesses=[path]; removed=path
    for _ in range(4):
        path=_path(adj,src,dst,removed)
        if not path:break
        witnesses.append(path); removed |= path
    # At n<=1000 every finite cut is < 33 million, including tie-breaks.
    if priority is not None:
        cap=(32*n+1+np.rint(32*(1.-np.clip(priority,0.,1.)))).astype(np.int32)
    else:
        cap=np.ones(n,dtype=np.int32)
    inf=int(cap.sum())+1
    S=2*n; T=S+1
    rows=list(range(n)); cols=list(range(n,2*n)); vals=cap.tolist()
    def add(u,v): rows.append(u);cols.append(v);vals.append(inf)
    for u,mask in enumerate(adj):
        for v in _from_bits(mask): add(n+u,v)
    for u in _from_bits(src): add(S,u)
    for u in _from_bits(dst): add(n+u,T)
    mat=csr_matrix((np.asarray(vals,dtype=np.int32),(rows,cols)),shape=(T+1,T+1))
    flow=maximum_flow(mat,S,T,method='dinic')
    residual=mat-flow.flow
    residual.eliminate_zeros()
    reachable=np.zeros(T+1,dtype=bool)
    reachable[breadth_first_order(residual,S,directed=True,return_predecessors=False)]=True
    cut=np.flatnonzero(reachable[:n]&~reachable[n:2*n]).astype(np.int32)
    if int(cap[cut].sum())!=flow.flow_value or _path(adj,src,dst,_bits(cut)):
        raise ArithmeticError('inconsistent vertex flow certificate')
    if priority is not None:cut=cut[np.argsort(-priority[cut],kind='stable')]
    return _Route(adj,src,dst,cut,tuple(witnesses))


@dataclass
class Backbone:
    stress: np.ndarray
    edges: np.ndarray
    loads: np.ndarray
    wall: np.ndarray
    contacts: tuple
    multipliers: np.ndarray
    gaps: np.ndarray
    routes: tuple
    pose: np.ndarray
    side: float
    stationary: bool
    balance_error: float
    trust_reaction: float
    lp_gain: float
    wall_totals: np.ndarray
    method: str

    @property
    def cut_x(self): return self.routes[0].cut
    @property
    def cut_y(self): return self.routes[1].cut
    @property
    def lam(self): return self.multipliers
    @property
    def connected(self): return tuple(bool(r.witness) for r in self.routes)

    def _removed(self,ids):
        if isinstance(ids,np.ndarray) and ids.dtype==np.bool_:
            if ids.shape!=self.stress.shape: raise ValueError('wrong surgery mask shape')
            ids=np.flatnonzero(ids)
        mask=0
        for i in ids:
            i=operator.index(i)
            if not 0<=i<len(self.stress):raise IndexError(i)
            mask |= 1<<i
        return mask

    def survives(self,ids=()):
        """Exact directed path survival on both projected graphs after deleting ids."""
        mask=self._removed(ids)
        return self.routes[0].reaches(mask), self.routes[1].reaches(mask)

    def disrupts(self,ids):
        x,y=self.survives(ids)
        return bool((self.routes[0].witness and not x) or (self.routes[1].witness and not y))

    def hard_reject(self,ids,*,frozen=False,target=None):
        """Only prune truly immutable spans. Full-field relaxations MUST set frozen=False.

        The wall-spanning path check alone is insufficient, e.g. all force
        vectors change when the angles on an otherwise intact path can rotate.
        """
        if not frozen or target is None or not self.stationary: return False
        if not (math.isfinite(target) and target>0): return False
        removed=self._removed(ids)
        if not all(route.reaches(removed) for route in self.routes):return False
        p=self.pose
        if removed:
            keep=np.ones(len(p),bool);keep[list(_from_bits(removed))]=False;p=p[keep]
        h=half_extent(p[:,2])[:,None]
        span=np.max(p[:,:2]+h,axis=0)-np.min(p[:,:2]-h,axis=0)
        return bool(np.max(span)>target+max(1.,self.side)*2e-13)


def from_lp(p,side,contacts,gaps,J,mask,sol,radius,threshold=1e-4,method='highs-ipm'):
    """Convert an already-solved corner SOC LP; p is in _box coordinates.

    c minimizes dL with -J dx <= gap / radius. Thus lambda = -marginals.
    Last Jacobian column is 1 only on the right/top walls. Without trust-box
    forces lambda_right + lambda_top = 1, NOT sum(all four wall reactions).
    """
    n=len(p);w,o,ax,sgn,_,wi,_,wt=contacts
    m=len(w)
    lam=np.zeros(len(gaps))
    lam[mask]=-np.asarray(sol.ineqlin.marginals,dtype=float)
    if not np.isfinite(lam).all() or lam.min(initial=0)<-1e-7:
        raise ArithmeticError('invalid LP marginals')
    np.maximum(lam,0.,out=lam)
    wall=np.zeros((n,4));np.add.at(wall,(wi,wt),lam[m:])
    stress=wall.sum(axis=1)+np.bincount(np.r_[w,o],weights=np.tile(lam[:m],2),minlength=n)
    wall_totals=wall.sum(axis=0)
    c=np.zeros(3*n+3);c[-1]=1
    reaction=np.asarray(sol.lower.marginals)+np.asarray(sol.upper.marginals)
    residual=c-J.T@lam
    balance=float(np.max(abs(residual-reaction)))
    trust=float(np.max(abs(reaction)))
    stationary=bool(max(trust,balance)<1e-7 and abs(float(sol.fun)*radius)<=1e-8
                    and np.min(gaps,initial=0)>-1e-8)
    # Graph support uses the individual row threshold, preserving all raw
    # corner lambda entries separately for diagnostics and node loads.
    keep=lam[:m]>threshold
    i=w[keep];j=o[keep];mu=lam[:m][keep]
    keys=np.minimum(i,j)*n+np.maximum(i,j)
    codes,inv=np.unique(keys,return_inverse=True)
    edges=np.stack((codes//n,codes%n),axis=1).astype(np.int32)
    loads=np.bincount(inv.ravel(),weights=mu,minlength=len(codes)).astype(float)
    th=p[i,2]+ax[keep]*(np.pi/2)
    normals=np.column_stack((np.cos(th),np.sin(th)))*sgn[keep,None]
    held=lam[m:]>threshold
    routes=[]
    for k in (0,1):
        # The normal points w -> o. A negative projected reaction flips the arc.
        # Ignore only numerical zero components of axial wall loads.
        component=normals[:,k]
        pos=component>1e-10;nonzero=np.abs(component)>1e-10
        arcs=zip(np.where(pos,i,j)[nonzero],np.where(pos,j,i)[nonzero])
        lower=wi[held & (wt==2*k)];upper=wi[held & (wt==2*k+1)]
        priority=.75*stress/max(1e-15,float(stress.max()))+.25*(1.-np.abs(2*p[:,k]/side-1.))
        routes.append(_route(n,arcs,lower,upper,priority))
    return Backbone(stress,edges,loads,wall,contacts,lam,np.asarray(gaps),tuple(routes),
                    np.asarray(p).copy(),float(side),stationary,balance,trust,
                    -float(sol.fun)*radius,wall_totals,method)


def analyze(q, budget=1.50, radius=.00035, threshold=1e-4, cancelled=lambda:False):
    """Bounded CPU-only extraction. Return None on overlap, cancellation or solver unavailability.

    Accepts any consistent translation, preserves input row order, never writes
    files. HiGHS must be pinned to one thread before the process's first LP.
    """
    if not (0<budget<=30 and 0<radius<=.02 and 0<=threshold<1):
        raise ValueError('invalid flow LP settings')
    p=np.asarray(q,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or not 1<=len(p)<=1000 or not np.isfinite(p).all():
        raise ValueError('expected 1..1000 finite (x,y,angle) rows')
    if cancelled() or sat_max_overlap(p)>1e-8:return None
    end=time.monotonic()+budget
    p,side=_box(p);n=len(p)
    z=np.r_[p.ravel(),0.,0.,side]
    cutoff=max(7.25*radius,5e-9)
    contacts=_select_active_constraints(p,0.,0.,side,gap_cut=cutoff)
    g,J,_=_eval_g_J_H(z,n,contacts,0.,0.,False)
    mask=g<cutoff
    c=np.zeros_like(z);c[-1]=1.
    lhs=-J.tocsr()[mask];rhs=g[mask]/radius
    for method,fraction in (('highs-ipm',.72),('highs-ds',1.)):
        remaining=end-time.monotonic()
        if remaining<.025 or cancelled():return None
        opts=dict(threads=1,time_limit=remaining*fraction,
                  primal_feasibility_tolerance=2e-9,dual_feasibility_tolerance=2e-9)
        if method=='highs-ipm':opts['ipm_optimality_tolerance']=1e-9
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore','Unrecognized options',OptimizeWarning)
            sol=linprog(c,lhs,rhs,bounds=(-1.,1.),method=method,options=opts)
        if sol.success and np.isfinite(sol.x).all():
            if cancelled():return None
            return from_lp(p,side,contacts,g,J,mask,sol,radius,threshold,method)
    return None

