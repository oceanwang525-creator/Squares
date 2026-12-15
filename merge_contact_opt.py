"""Trust-region linearization of separating-axis and wall contacts."""
import csv
import io
import json
import os
import sys
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
from certify_main_union import ROOT, DL, D, metric, transport, render, pd
sys.path.insert(0, str(ROOT / '.optimization-deps'))
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix


def geometry(p):
    a = p[:, 2]
    u = np.stack([np.cos(a), np.sin(a)], 1)
    v = u[:, ::-1] * [-1, 1]
    offsets = np.stack([u+v, u-v, -u+v, -u-v], 1) / 2
    return np.stack([u, v], 1), offsets


def extent(p):
    _, offsets = geometry(p)
    corners = p[:, None, :2] + offsets
    return np.ptp(corners, axis=(0, 1)).max()


def contacts(p):
    axes, offsets = geometry(p)
    i, j = cKDTree(p[:, :2]).query_pairs(1.60, output_type='ndarray').T
    choices = np.concatenate([axes[i], axes[j]], 1)
    sep = p[j, :2] - p[i, :2]
    proj = (sep[:, None, :] * choices).sum(2)
    pick = np.argmax(abs(proj), axis=1)
    k = np.arange(len(i))
    normal = choices[k,pick] * np.where(proj[k,pick] >= 0, 1, -1)[:,None]
    flip = pick >= 2
    normal[flip] *= -1
    owner, other = np.where(flip,j,i), np.where(flip,i,j)
    rel = (p[other,:2] - p[owner,:2])[:,None,:] + offsets[other]
    gap = (rel * normal[:,None,:]).sum(2) - .5
    return owner, other, rel, normal, gap, offsets


def fixed_angle_repair(p, trust):
    """Minimize side length with fixed orientations and one separating plane per pair."""
    n=len(p)
    axes,offsets=geometry(p)
    i,j=cKDTree(p[:,:2]).query_pairs(np.sqrt(2)*(1+2*trust)+1e-6,output_type='ndarray').T
    options=np.concatenate([axes[i],axes[j]],axis=1)
    proj=np.einsum('mka,ma->mk',options,p[j,:2]-p[i,:2])
    pick=np.argmax(abs(proj),axis=1)
    edges=np.arange(len(i))
    normal=options[edges,pick]*np.sign(proj[edges,pick])[:,None]
    relative=p[i,2]-p[j,2]
    radius=(1+abs(np.sin(relative))+abs(np.cos(relative)))/2
    gap=abs(proj[edges,pick])-radius
    col=np.column_stack([2*i,2*i+1,2*j,2*j+1])
    rr=[np.repeat(edges,4)]
    cc=[col.ravel()]
    vv=[np.column_stack([normal,-normal]).ravel()]
    rhs=[gap-1e-10]
    corners=p[:,None,:2]+offsets
    origin=corners.min((0,1))
    length=extent(p)
    count=len(i)
    for dim in (0,1):
        for sign in (-1,1):
            wall=(corners[:,:,dim].min(1)-origin[dim] if sign<0 else
                  length+origin[dim]-corners[:,:,dim].max(1))
            ids=np.flatnonzero(wall<2*trust+.11)
            cc.append(np.column_stack([2*ids+dim,np.full(len(ids),2*n)]).ravel())
            rr.append(np.repeat(count+np.arange(len(ids)),2))
            vv.append(np.tile([sign,-int(sign>0)],len(ids)))
            rhs.append(wall[ids])
            count+=len(ids)
    mat=coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(count,2*n+1)).tocsr()
    obj=np.zeros(2*n+1)
    obj[-1]=1
    res=linprog(obj,A_ub=mat,b_ub=np.concatenate(rhs),bounds=[(-trust,trust)]*(2*n)+[(-.1,.1)],
                method='highs',options={'primal_feasibility_tolerance':1e-9})
    if not res.success:
        return None
    q=p.copy()
    q[:,:2]+=res.x[:-1].reshape(n,2)
    deficit=contacts(q)[4].min(initial=0)
    q[:,:2]*=(1+1e-12)/(1+deficit)
    return q


def step(p, trust, repair=False):
    n = len(p)
    owner, other, rel, normal, gap, offsets = contacts(p)
    rows, corner = np.where(gap < .12)
    o, t = owner[rows], other[rows]
    a = normal[rows]
    perp = a[:,::-1] * [-1,1]
    d_owner = np.sum(rel[rows,corner]*perp, axis=1)
    d_other = -np.sum(offsets[t,corner]*perp, axis=1)
    cols = np.column_stack([3*o,3*o+1,3*t,3*t+1,3*o+2,3*t+2])
    vals = np.column_stack([a,-a,-d_owner,-d_other])
    rr = [np.repeat(np.arange(len(rows)),6)]
    cc = [cols.ravel()]
    vv = [vals.ravel()]
    rhs = [gap[rows,corner]-1e-11]
    count = len(rows)
    corners = p[:,None,:2]+offsets
    lower = corners.min(axis=(0,1))
    length = extent(p)
    for dim in range(2):
        for sign in (-1,1):
            slack = corners[:,:,dim]-lower[dim]
            if sign == 1:
                slack = length-slack
            ids,c = np.where(slack < .12)
            grad = offsets[ids,c,1-dim] * (1 if dim else -1)
            cols = np.column_stack([3*ids+dim,3*ids+2,np.full(len(ids),3*n)])
            vals = np.column_stack([np.full(len(ids),sign),sign*grad,np.full(len(ids),-int(sign==1))])
            rr.append(np.repeat(count+np.arange(len(ids)),3))
            cc.append(cols.ravel()); vv.append(vals.ravel()); rhs.append(slack[ids,c])
            count += len(ids)
    mat = coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(count,3*n+1)).tocsr()
    obj = np.zeros(3*n+1); obj[-1] = 1
    bounds = [(-trust,trust),(-trust,trust),(-trust/3,trust/3)]*n+[(-.1,.1)]
    res = linprog(obj,A_ub=mat,b_ub=np.concatenate(rhs),bounds=bounds,method='highs',
                  options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not res.success or res.fun >= -1e-8:
        return p
    best = p
    for rate in (1,.5,.2,.05,.01):
        q = p+rate*res.x[:-1].reshape(n,3)
        if repair and rate>=.2:
            fixed=fixed_angle_repair(q,min(.03,trust*2))
            if fixed is not None and extent(fixed)<extent(best)-1e-9:
                best=fixed
        gap = contacts(q)[4].min(initial=0)
        q[:,:2] *= (1+1e-12)/(1+gap)
        if extent(q)<extent(best)-1e-9:
            best = q
    return best


def main():
    path = DL/'merged-22.08700796607.csv'
    lines = path.read_text().splitlines(True)
    gains = {}
    count = 0
    for n, group in pd.read_csv(path).groupby('n'):
        if n<5 or not np.any(np.abs(np.sin(2*group.angle))>1e-6):
            continue
        p = group[['x','y','angle']].to_numpy().copy()
        p[:,:2] -= p[:,:2].mean(0)
        start = extent(p)
        for trust in (.012,.002):
            q = step(p,trust)
            if q is not p:
                p = q
        count += 1
        if count % 50 == 0:
            print('searched', count, 'through', n, flush=True)
        if extent(p)>=start-1e-8:
            continue
        first = 1+n*(n-1)//2
        section = slice(first,first+n)
        old = lines[0]+''.join(lines[section])
        records = list(csv.DictReader(io.StringIO(old)))
        for row,(x,y,a) in zip(records,p.tolist()):
            row.update(x=repr(x),y=repr(y),angle=repr(a))
        new = render(records)
        def scores(data):
            return [metric((n,list(csv.DictReader(io.StringIO(s))))) for s in (data,transport(data))]
        before, after = scores(old), scores(new)
        if all(a and b and D(a)<D(b) for a,b in zip(after,before)):
            gains[n] = [str((D(b)-D(a))/D(int(n)).sqrt()) for a,b in zip(after,before)]
            lines[section] = new.splitlines(True)[1:]
            print('certified group',n,gains[n],flush=True)
            (ROOT/'merge-contact-candidate.csv').write_bytes(''.join(lines).encode())
            (ROOT/'merge-contact-gains.json').write_text(json.dumps(gains,indent=2))
    print('finished',count,'wins',len(gains),flush=True)


if __name__ == '__main__':
    main()
