from polish_dec11 import *
from gpu_runtime import *
import time

def run(p,limit,rng,batches):
    n=len(p)
    offset=geometry(p)[1]
    corners=p[:,None,:2]+offset
    p[:,:2]-=(corners.min((0,1))+corners.max((0,1)))/2
    p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    dist,ids=cKDTree(p[:,:2]).query(p[:,:2],k=17)
    ids=ids[:,1:].astype(np.int32)
    ids[dist[:,1:]>2.05]=-1
    neighbors=np.ascontiguousarray(ids.T)
    pts=np.zeros((batches,n,4),np.float32)
    pts[:,:,:3]=p
    focus=rng.integers(0,n,batches)
    displacement=p[None,:,:2]-p[focus,None,:2]
    radius=rng.uniform(2,28,(batches,1))
    weights=np.exp(-np.sum(displacement**2,axis=-1)/radius)
    weights*=rng.uniform(.008,.24,(batches,1))
    noise=rng.normal(size=(batches,1,3))*.55+rng.normal(size=(batches,n,3))*.38
    pts[1:,:,:3]+=noise[1:]*weights[1:,:,None]
    dt=rng.uniform(.0009,.006,batches)
    dt[:]=.003
    lengths=np.full(batches,limit,np.float32)-dt.astype(np.float32)
    hot=lengths-rng.uniform(0,.055,batches).astype(np.float32)
    hot[0]=lengths[0]
    err=np.zeros((batches,n),np.float32)
    buffers=[]
    try:
        for arr in [pts,np.zeros_like(pts),neighbors,err,hot,lengths]:
            buffers.append(upload(arr))
        dev,vel,near,loss,warm,tight=buffers
        for length,repeats,eps in [(warm,4,.00015),(tight,12,.000025),(tight,4,.000003)]:
            for _ in range(repeats):
                launch(kernel,batches,((n+31)//32)*32,dev,vel,near,length,loss,c.c_int(n),c.c_int(16),c.c_int(96),c.c_float(eps))
        download(dev,pts)
        download(loss,err)
    finally:
        for buf in buffers:check(drv.cuMemFree_v2(buf))
    energies=err.sum(1)
    samples=[]
    for i in energies.argsort()[:8]:
        q=pts[i,:,:3].astype(float)
        if not np.isfinite(q).all():continue
        gap=contacts(q)[4].min(initial=0)
        if gap<-.005:continue
        samples.append((int(i),float(energies[i]/max(1e-16,energies[0])),float(gap),q))
    return samples,float(energies[0])
