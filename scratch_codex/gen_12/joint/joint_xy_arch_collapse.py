"""Gen12: shared XY vertex cut and pressure-to-rattle vacancy transfers.

Inputs are (x, y, radians) for unit squares. propose() is CPU-only; no files
are written on import or by propose(). CLI artifacts are untrusted soft
starts; they are not new scores. A cut is exact on two *fixed* local LP dual
support graphs only. LP dual degeneracy, box reactions and rotating active
sets preclude interpreting graph disconnection as a global packing proof.
"""
from __future__ import annotations
import os
import sys
for _env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'HIGHS_THREADS'):
    os.environ[_env] = '1'
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / '.public-merge-inputs'
sys.path[:0] = list(map(str, (DATA, ROOT, ROOT/'.cert-runtime', ROOT/'.optimization-deps')))
import argparse
import json
import math
import time
import warnings
from itertools import combinations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, linear_sum_assignment, minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from backbone_mincut import _route, _from_bits, _bits, analyze
from backbone_surgery import _wrap, _center, _half, _edges, _pockets


def stopped():
    return (ROOT/'STOP_CODEX.txt').is_file() or (HERE/'STOP_CODEX.txt').is_file()


def _reachable(adj, start):
    """Bitset flood fill. A source can also be a sink."""
    active = seen = start
    while active:
        lsb = active & -active
        nxt = adj[lsb.bit_length()-1] & ~seen
        active = (active ^ lsb) | nxt
        seen |= nxt
    return seen


def _corridor(route):
    """Keep only vertices on directed walks from a lower to an upper wall."""
    rev = [0]*len(route.adj)
    for u, mask in enumerate(route.adj):
        for v in _from_bits(mask):
            rev[v] |= 1 << u
    return _reachable(route.adj, route.source) & _reachable(rev, route.sink)


def joint_cut(routes, priority=None, time_limit=1.0):
    """Shared z_i in {0,1}, independent continuous reachability r^a_i.

    r_i + z_i >= 1 on each source. r_i - r_j <= z_j along every arc
    i->j. r_i = 0 at sinks. A surviving path forces 1 <= 0. Conversely
    indicator functions of actual reachability satisfy this system for
    every disconnecting cut, including common terminals and cyclic graphs.
    The bounded secondary objective is < 1/2, so cardinality comes first.
    MILP timeout falls back to a checked feasible cut, never called optimal.
    """
    if len(routes) != 2 or len(routes[0].adj) != len(routes[1].adj):
        raise ValueError('expected two equally sized routes')
    n = len(routes[0].adj)
    priority = np.zeros(n) if priority is None else np.asarray(priority, float)
    if priority.shape != (n,) or not np.isfinite(priority).all() or not 0 < time_limit <= 30:
        raise ValueError('invalid priority or MILP budget')
    corridors = [_corridor(r) for r in routes]
    keep = list(_from_bits(corridors[0] | corridors[1]))
    k = len(keep)
    fallback = np.union1d(routes[0].cut, routes[1].cut).astype(int)
    lower = max(len(r.cut) for r in routes)
    info = dict(separate=len(fallback), lower=lower, active=k,
                cut_x=len(routes[0].cut), cut_y=len(routes[1].cut))
    if k == 0:
        return fallback, dict(**info, status='no_path', optimal=True, cardinality_proven=True)
    idx = {v:i for i,v in enumerate(keep)}
    obj = 1 + (1-np.clip(priority[keep], 0., 1.))/(2*k+1)
    cols, vals, ptr, ub = [], [], [0], []
    def row(keys, coeff, rhs):
        cols.extend(keys); vals.extend(coeff); ptr.append(len(vals)); ub.append(rhs)
    nv = k
    for route, mask in zip(routes, corridors):
        if not mask:
            continue
        ids = list(_from_bits(mask))
        r = {v:nv+i for i,v in enumerate(ids)}
        nv += len(ids)
        for v in _from_bits(mask & route.source):
            row((r[v],idx[v]), (-1,-1), -1)
        for v in _from_bits(mask & route.sink):
            row((r[v],), (1,), 0)
        for v in ids:
            for w in _from_bits(route.adj[v] & mask):
                row((r[v],r[w],idx[w]), (1,-1,-1), 0)
        row([idx[v] for v in ids], [-1]*len(ids), -len(route.cut))
    row(range(k), [1]*k, len(fallback))
    mat = csr_matrix((np.asarray(vals,float),cols,ptr), shape=(len(ub),nv))
    t = time.monotonic()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options')
        res = milp(np.r_[obj, np.zeros(nv-k)], integrality=np.r_[np.ones(k),np.zeros(nv-k)],
                   bounds=Bounds(0.,1.), constraints=LinearConstraint(mat,-np.inf,np.array(ub)),
                   options=dict(threads=1, time_limit=time_limit, mip_rel_gap=0., presolve=True))
    if int(res.status) == 2:
        raise ArithmeticError('MILP cannot be infeasible: union of separate cuts is feasible')
    cut = fallback
    status = 'fallback_union'
    if res.x is not None and np.isfinite(res.x[:k]).all():
        z = res.x[:k]
        trial = np.asarray(keep)[z > .5]
        if (np.max(np.abs(z-np.round(z))) < 1e-5 and lower <= len(trial) <= len(fallback)
                and not any(r.reaches(_bits(trial)) for r in routes)):
            cut, status = trial, ('optimal' if res.success else 'time_feasible')
    if any(r.reaches(_bits(cut)) for r in routes):
        raise ArithmeticError('load path survives the selected shared cut')
    return cut, dict(**info, status=status, optimal=status=='optimal',
                     cardinality_proven=bool(status=='optimal' or len(cut)==lower),
                     solver_status=int(res.status), milliseconds=round((time.monotonic()-t)*1000,3))


def _vacancies(p,L,b,phase):
    """Find strictly passive mobile terminals; build directed face-neighbor graph."""
    i,j,c,s,proj,w = edges = _edges(p,cKDTree(p[:,:2]))
    free, rays = _pockets(p,L,edges)
    load = np.asarray(b.stress,float)
    opens = np.flatnonzero((load < 1e-7) & (free > .004))
    gap = np.abs(proj).max(1)-w
    dx = p[j,:2]-p[i,:2]
    theta = np.arctan2(dx[:,1],dx[:,0])
    face = abs(_wrap(theta-p[i,2]))+abs(_wrap(theta-p[j,2]))
    use = (gap<.16)&(np.sum(dx*dx,axis=1)<1.49**2)
    weight = 1. + .7*face + 3.*np.maximum(0.,gap) + 1.5*np.maximum(0.,load[j]-load[i])
    direction = np.sum(dx*rays[j],axis=1)/np.maximum(np.linalg.norm(dx,axis=1),1e-10)
    weight += np.minimum(free[j]*8,1)*.42*(1.-direction)
    graph = csr_matrix((weight[use], (i[use],j[use])), shape=(len(p),len(p)))
    access = np.zeros(len(p))
    if len(opens):
        # Reverse graph distances plus mobile-terminal credit for cut tie breaks.
        selected = opens[np.argsort(-free[opens],kind='stable')[:96]]
        costs = dijkstra(graph.T.tocsr(), directed=True, indices=selected)
        access = (np.minimum(free[selected],.12)[:,None]/(.12*(1+.4*costs))).max(axis=0)
    pressure = load/max(float(load.max()),1.e-12)
    interior = 1.-np.max(np.abs(2*p[:,:2]/L),axis=1)
    priority = .42*pressure + .1*interior + .4*access/max(.02,access.max())
    if phase:
        priority += .2*np.random.default_rng(int(phase)%2**32).uniform(-1,1,len(p))
    return opens, free, rays, graph, np.clip(priority,0.,1.)


def _paths(p,cut,graph,opens,free,stress,rays):
    """Assignment prevents spending the same terminal clearance twice."""
    if not len(opens) or not len(cut):
        return []
    dist, pred = dijkstra(graph,directed=True,indices=cut,return_predecessors=True,limit=36.)
    costs = (1 + .32*dist[:,opens]) / np.minimum(.13,free[opens])[None,:]
    costs /= (1 + stress[cut,None])
    rows, cols = linear_sum_assignment(np.where(np.isfinite(costs), costs, 1e7))
    options = []
    for i,j in zip(rows,cols):
        if not np.isfinite(costs[i,j]):
            continue
        path = [int(opens[j])]
        while path[-1] != cut[i]:
            prev = int(pred[i,path[-1]])
            if prev < 0 or len(path) > 25:
                break
            path.append(prev)
        if path[-1] != cut[i] or len(path)<2:
            continue
        path = np.array(path[::-1],int)
        tail = p[path[-1],:2]-p[path[-2],:2]
        alignment = float(np.dot(rays[path[-1]],tail)/np.linalg.norm(tail))
        options.append((float(costs[i,j])/(1+.3*alignment),path))
    return [x[1] for x in sorted(options,key=lambda x:x[0])]


def _stats(p,side):
    """Exact floating-point SAT and box penetration proxy, not a judge."""
    i,j = cKDTree(p[:,:2]).query_pairs(math.sqrt(2.)+1e-6,output_type='ndarray').T
    dx,dy = (p[i,:2]-p[j,:2]).T
    c,s = np.cos(p[:,2]),np.sin(p[:,2])
    sep = np.maximum.reduce([abs(dx*c[k]+dy*s[k]) for k in (i,j)] +
                            [abs(dy*c[k]-dx*s[k]) for k in (i,j)])
    da = p[i,2]-p[j,2]
    ov = np.maximum(0., .5*(1.+abs(np.sin(da))+abs(np.cos(da)))-sep)
    wall = np.maximum(0.,abs(p[:,:2])+_half(p[:,2])[:,None]-.5*side)
    return dict(peak=float(max(ov.max(initial=0.),wall.max(initial=0.))),
                energy=float(ov@ov+(wall*wall).sum()))


def _restore(p,target,steps):
    if not steps:
        return p
    from long_ipm import _joint_obj_grad
    def func(v):
        f,g = _joint_obj_grad(np.r_[v,target],1000.,eps=1.e-9)
        return f-target,g[:-1]
    result = minimize(func,p.ravel(),jac=True,method='L-BFGS-B',
                      options={'maxiter':steps,'ftol':1.e-15,'gtol':1.e-10,'maxls':30})
    return _center(result.x.reshape(-1,3))[0] if np.isfinite(result.x).all() else p


def _opened(z,target,b):
    """Check the OLD graph retaining only edges with SAT gap <= 1e-7.

    An independent diagnostic. Not an LP on the moved board: new contacts
    are not in this graph and the input can still have geometric overlaps.
    """
    i,j = b.edges.T
    dx,dy = (z[i,:2]-z[j,:2]).T
    c,s = np.cos(z[:,2]),np.sin(z[:,2])
    sep = np.maximum.reduce([abs(dx*c[k]+dy*s[k]) for k in (i,j)] +
                            [abs(dy*c[k]-dx*s[k]) for k in (i,j)])
    da = z[i,2]-z[j,2]
    broken = sep-.5*(1+abs(np.sin(da))+abs(np.cos(da))) > 1.e-7
    blocked = [0]*len(z)
    for a,d in zip(i[broken],j[broken]):
        blocked[int(a)] |= 1<<int(d)
        blocked[int(d)] |= 1<<int(a)
    hit = []
    for k,r in enumerate(b.routes):
        lo = _bits(np.flatnonzero(.5*target+z[:,k]-_half(z[:,2]) <= 1e-7))
        hi = _bits(np.flatnonzero(.5*target-z[:,k]-_half(z[:,2]) <= 1e-7))
        adj = [a & ~d for a,d in zip(r.adj,blocked)]
        hit.append(bool(_reachable(adj,r.source & lo) & hi & r.sink))
    return dict(old_load_edges_opened=int(broken.sum()), old_graph_survives=hit)


def _crossings(b, cut, reverse):
    """Physical boundaries of a directed joint cut, not just its vertex ids.

    If a square is a wall terminal, include its terminal face. The search
    starts at either end of each axis; the incident arcs thus differ by
    variant. Removing all returned faces breaks both directed support graphs.
    """
    removed = _bits(cut)
    n = len(b.stress)
    edges,walls = set(),set()
    for d,r in enumerate(b.routes):
        adj, src = r.adj,r.source
        rev = bool((int(reverse)>>d)&1)
        if rev:
            adj = [0]*n
            for u,mask in enumerate(r.adj):
                for v in _from_bits(mask):
                    adj[v] |= 1<<u
            src = r.sink
        # Reachable after cutting the selected vertices.
        alive = _reachable([a & ~removed for a in adj],src & ~removed)
        for i in _from_bits(alive):
            for j in _from_bits(adj[i] & removed):
                edges.add(min(i,j)*n+max(i,j))
        for i in _from_bits(src & removed):
            walls.add((i,d,1 if rev else -1))
    return edges,walls


def _open_lp(z, target, edge_wall=None, clearance=4e-6, budget=.24):
    """Exact selected-axis translation LP, with soft non-cut penetration eta.

    Open selected old load faces by clearance with *no* eta allowance there.
    Minimize max penetration on other contacts, then penalize displacement
    weakly. Absolute angles stay fixed for this projection only. A final SAT
    check compares to the old graph. No point is assumed feasible by fiat.
    """
    from scipy.optimize import linprog
    if stopped():
        return z,dict(status='stopped')
    start = time.monotonic()
    edges,walls = (set(),set()) if edge_wall is None else edge_wall
    n = len(z)
    radius = min(.009,max(.00042,2.4*_stats(z,target)['peak']+clearance))
    # At most 2*sqrt(2)*radius change of signed center separation
    # under independent in-box translations.
    reach = 2.*math.sqrt(2.)*radius + clearance + 2e-10
    i,j = cKDTree(z[:,:2]).query_pairs(math.sqrt(2.)+reach,output_type='ndarray').T
    a,b = z[i,2],z[j,2]
    th = np.column_stack([a,a+np.pi/2,b,b+np.pi/2])
    cs,sn = np.cos(th),np.sin(th)
    dx,dy = (z[j,:2]-z[i,:2]).T
    proj = cs*dx[:,None]+sn*dy[:,None]
    axes = np.argmax(abs(proj),axis=1)
    ix = np.arange(len(i)),axes
    direction = np.where(proj[ix]>=0.,1.,-1.)
    normal = np.column_stack([cs[ix],sn[ix]])*direction[:,None]
    gap = abs(proj[ix])-.5*(1.+abs(np.sin(a-b))+abs(np.cos(a-b)))
    valid = gap<reach
    i,j,gap,normal = i[valid],j[valid],gap[valid],normal[valid]
    cross = np.isin(i*n+j,list(edges)) if edges else np.zeros(len(i),bool)
    eta = 3*n
    rr = [np.repeat(np.arange(len(i)),5)]
    cc = [np.column_stack([2*i,2*i+1,2*j,2*j+1,np.full(len(i),eta)]).ravel()]
    data = [np.column_stack([normal,-normal,-(~cross).astype(float)]).ravel()]
    rhs = [(gap-clearance*cross)/radius]
    total = len(i)
    for d in range(2):
        for sign in (-1,1):
            wallgap = .5*target-_half(z[:,2])-sign*z[:,d]
            ids = np.flatnonzero(wallgap < radius+clearance+2.e-10)
            if not len(ids):
                continue
            selected = np.array([(int(k),d,sign) in walls for k in ids],bool)
            rr.append(np.repeat(total+np.arange(len(ids)),2))
            cc.append(np.column_stack([2*ids+d,np.full(len(ids),eta)]).ravel())
            data.append(np.column_stack([np.full(len(ids),sign),-(~selected).astype(float)]).ravel())
            rhs.append((wallgap[ids]-clearance*selected)/radius)
            total += len(ids)
    all_ids = np.arange(2*n)
    for sign in (-1,1):
        rr.append(np.repeat(total+all_ids,2))
        cc.append(np.column_stack([all_ids,2*n+all_ids//2]).ravel())
        data.append(np.tile([sign,-1.],len(all_ids)))
        rhs.append(np.zeros(2*n))
        total += 2*n
    mat = csr_matrix((np.concatenate(data),(np.concatenate(rr),np.concatenate(cc))),shape=(total,3*n+1))
    obj = np.r_[np.zeros(2*n),np.full(n,1e-3/n),1.]
    bounds = [(-1.,1.)]*(2*n)+[(0.,1.)]*n+[(0.,None)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options')
        res = linprog(obj,mat,np.concatenate(rhs),bounds=bounds,method='highs-ds',
                      options=dict(threads=1,time_limit=budget,primal_feasibility_tolerance=1e-9,
                                   dual_feasibility_tolerance=1e-9))
    meta = dict(edges=len(edges),walls=len(walls),status=int(res.status),
                seconds=round(time.monotonic()-start,5),clearance=clearance,radius=radius)
    if not res.success or not np.isfinite(res.x).all():
        return z,meta
    trial = z.copy()
    trial[:,:2] += radius*res.x[:2*n].reshape(n,2)
    meta.update(eta=float(radius*res.x[-1]))
    if _stats(trial,target)['peak'] > meta['eta']+1e-9:
        raise ArithmeticError('conservative SAT bound violated')
    return trial,meta


def propose(q,L_target,limit=4,phase=0,*,backbone=None,relax_steps=0,lp_seconds=1.5,
            milp_seconds=.85,diagnostics=None,cut_projection=True):
    """Return [(pose, bool seam mask, metadata), ...], in original row order.

    Normalized poses are centered in the trial box; no side effects. Decline
    single-axis graphs, failed LPs, and cases with no mobile passive pocket.
    High latency clients should impose their own external wall budget too.
    """
    x = np.asarray(q,dtype=np.float64)
    if (x.ndim != 2 or x.shape[1] != 3 or not 2<=len(x)<=1000 or not np.isfinite(x).all()
            or not np.isfinite(L_target) or L_target<=0 or not 0<=relax_steps<=300):
        raise ValueError('invalid joint input')
    t = time.monotonic()
    diag = {} if diagnostics is None else diagnostics
    def decline(reason):
        diag.update(reason=reason, seconds=time.monotonic()-t)
        return []
    if stopped() or limit<1:
        return decline('stopped')
    p,L = _center(x)
    b = backbone
    if b is None:
        b = analyze(p, budget=lp_seconds, radius=.000015 if len(p)>=700 else .00035,
                    threshold=1e-4, cancelled=stopped)
    if b is None:
        return decline('dual_unavailable')
    diag.update(connected=list(b.connected), stationary=b.stationary, lp_seconds=time.monotonic()-t)
    if not all(b.connected):
        return decline('not_biaxial')
    if stopped():
        return decline('stopped')
    opens,free,rays,graph,priority = _vacancies(p,L,b,phase)
    cut,info = joint_cut(b.routes,priority,milp_seconds)
    diag.update(milp=info, cut=cut.tolist(), pockets=len(opens))
    assert not any(b.survives(cut))
    options = _paths(p,cut,graph,opens,free,b.stress,rays)
    if not options:
        return decline('no_reachable_passive_pocket')
    # In a signed shear, only total movement near the cut matters, not
    # which labels the displaced unit squares originally occupied.
    out = []
    for rank in range(min(12,limit)):
        if stopped():
            break
        kind = (int(phase)+rank)%4
        spin = (-1 if (int(phase)//4+rank//2)%2 else 1)
        offset = (int(phase)//4+rank//4)%len(options)
        if rank>=4 and len(options)==1:
            spin *= -1
        chosen, used = [], set()
        for path in options[offset:]+options[:offset]:
            if not used.intersection(path):
                chosen.append(path)
                used.update(path)
            if len(chosen) >= (1,2,3,3)[kind]:
                break
        moved = np.union1d(cut,list(used)).astype(int)
        z = p.copy()
        amplitudes = []
        for path in chosen:
            end = path[-1]
            amp = min(.88*free[end],(.055,.080,.108,.145)[kind])
            amplitudes.append(float(amp))
            shift = amp*rays[end]
            z[end,:2] += shift
            for u,v in zip(path[-2::-1],path[:0:-1]):
                leg = p[v,:2]-p[u,:2]
                leg /= np.linalg.norm(leg)
                # Project released room backwards through the chain; a
                # corner turn is a softer transmission than a straight lane.
                carry = max(0.,float(shift@leg))
                floor = min(amp*.12,(.0003,.0012,.0030,.007)[kind])
                shift = leg*(floor + (.40,.65,.85,.94)[kind]*carry)
                z[u,:2] += shift
        # The whole shared cut moves. Only 1..3 vacancy tips are rotated
        # appreciably; the remaining keys get a smaller coherent shear.
        xy = p[cut,:2]
        far = np.where(abs(xy[:,0])<abs(xy[:,1]),0,1)
        drift = (.00012,.00047,.0011,.0025)[kind]
        z[cut,far] += spin*drift*np.where(xy[np.arange(len(cut)),1-far]>=0,1.,-1.)
        for path in chosen:
            head = int(path[0])
            a = float(_wrap(p[path[1],2]-p[head,2]))
            turn = np.sign(a) if abs(a)>.015 else spin
            z[head,2] += turn*(.00035,.0025,.014,.041)[kind]
        near = cKDTree(p[moved,:2]).query(p[:,:2])[0] < 1.62
        if near.all():
            near = np.isin(np.arange(len(p)),moved)
        if not near.any() or near.all():
            continue
        raw = _stats(z,L_target)
        raw.update(_opened(z,L_target,b))
        z = _restore(z,L_target,relax_steps)
        projection = None
        if cut_projection:
            z, projection = _open_lp(z,L_target,_crossings(b,cut,kind))
        post = _stats(z,L_target)
        post.update(_opened(z,L_target,b))
        changed = np.max(abs(z-p),axis=1)>1e-10
        meta = dict(target=float(L_target),source_side=L,phase=int(phase),variant=kind,spin=int(spin),
                    joint_cut=cut.tolist(), cut_info=info, stationary=b.stationary, paths=[v.tolist() for v in chosen],
                    source_load=[float(b.stress[v[0]]) for v in chosen],
                    dest_load=[float(b.stress[v[-1]]) for v in chosen],amplitudes=amplitudes,
                    survives=list(b.survives(cut)),all_keys_moved=bool(changed[cut].all()),
                    raw=raw, post=post, relax_steps=relax_steps,projection=projection)
        if not np.isfinite(z).all() or not meta['all_keys_moved']:
            continue
        out.append((z,near,meta))
    diag.update(seconds=time.monotonic()-t, paths=len(options), seeds=len(out))
    return out


def _selftest():
    """Exhaustively compare to brute force, including cycles and shared terminals."""
    rng = np.random.default_rng(91261)
    examples = 0
    for n in range(1,10):
        for trial in range(8):
            priority = rng.random(n)
            def make():
                arcs = [(i,j) for i in range(n) for j in range(n) if i!=j and rng.random()<.31]
                return _route(n,arcs,np.flatnonzero(rng.random(n)<.42),np.flatnonzero(rng.random(n)<.41))
            routes = make(),make()
            cut,info = joint_cut(routes,priority)
            valid = []
            for k in range(n+1):
                valid = [ids for ids in combinations(range(n),k)
                         if not any(r.reaches(_bits(ids)) for r in routes)]
                if valid:
                    break
            assert len(cut)==k and not any(r.reaches(_bits(cut)) for r in routes)
            assert abs(max(sum(priority[list(ids)]) for ids in valid)-sum(priority[cut]))<1e-6
            examples += 1
    cross = (_route(5,[(0,1),(1,2)],[0],[2]),_route(5,[(3,1),(1,4)],[3],[4]))
    keys,info = joint_cut(cross)
    assert list(keys)==[1] and info['optimal']
    print('joint tests:',examples,'brute-force + shared-center XY cross passed')


def _save(n,rows):
    path = HERE/f'joint-{n}.npz'
    tmp = HERE/f'.joint-{n}-{os.getpid()}.tmp'
    with tmp.open('wb') as f:
        np.savez_compressed(f,Q=np.stack([v for v,_,_ in rows]),
            masks=np.stack([a for _,a,_ in rows]),L=np.array([m['target'] for _,_,m in rows]),
            tags=np.array([f'joint-{n}-{j}' for j in range(len(rows))]),
            meta=np.array([json.dumps(m,separators=(',',':'),allow_nan=False) for _,_,m in rows]))
    with np.load(tmp,allow_pickle=False) as z:
        assert z['Q'].shape==(len(rows),n,3) and z['masks'].shape==(len(rows),n)
        assert np.isfinite(z['Q']).all() and z['masks'].dtype.kind=='b' and z['L'].shape==(len(rows),)
        assert all(not any(json.loads(m)['survives']) for m in z['meta'])
    os.replace(tmp,path)


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--boards',nargs='+',type=int,default=[])
    parser.add_argument('--parents',type=int,default=1)
    parser.add_argument('--limit',type=int,default=4)
    parser.add_argument('--steps',type=int,default=60)
    parser.add_argument('--phase',type=int,default=0)
    parser.add_argument('--gain',type=float,default=.0006)
    args = parser.parse_args()
    if stopped():
        print('STOP_CODEX present, exit')
        return
    if args.test:
        _selftest()
    if not args.boards:
        return
    from run import best, load_incumbents
    from topo_niche import TopoNiche
    book = best()
    q,side,_ = load_incumbents(book)
    bank = TopoNiche(DATA)
    print('source',book.name,'niche',bank.count,bank.error,flush=True)
    for n in args.boards:
        if stopped():
            break
        trials = [('book',q[n])]
        trials += [(m['tag'],v) for v,_,m in bank.sample(n,side[n],phase=args.phase,limit=args.parents,inc_arr=q[n])]
        rows=[]
        for k,(tag,x) in enumerate(trials):
            if stopped():
                break
            T = float(side[n])-args.gain
            diag = dict(stage='cut-lp',n=n,tag=tag,book=book.name,target=T,steps=args.steps)
            batch = propose(x,T,args.limit,args.phase+k,relax_steps=args.steps,diagnostics=diag)
            if batch:
                ctrl = _restore(_center(x)[0],T,args.steps)
                ctrl, ctrl_lp = _open_lp(ctrl,T)
                base = _stats(ctrl,T)
                base.update(lp=ctrl_lp)
                diag.update(control=base, best_peak=min(m['post']['peak'] for _,_,m in batch),
                            best_energy=min(m['post']['energy'] for _,_,m in batch),
                            both_open=sum(not any(m['post']['old_graph_survives']) for _,_,m in batch))
                for z,mask,m in batch:
                    m.update(parent=tag,book=book.name,control=base)
                    rows.append((z,mask,m))
            log = json.dumps(diag,separators=(',',':'),allow_nan=False)
            with (HERE/'joint.jsonl').open('a',encoding='utf-8') as f:
                f.write(log+'\n')
            print(log,flush=True)
        if rows and not stopped():
            _save(n,rows)


if __name__=='__main__':
    _main()

