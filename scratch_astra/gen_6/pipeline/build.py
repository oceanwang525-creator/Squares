import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\pipeline']
from pathlib import Path
import numpy as np
from runner import incumbent,extent,stats
D=Path(__file__).resolve().parent
p,get=incumbent()
for n in [707,749,913,915,923]:
    ref=get(n);L=extent(ref);X=ref[:,:2];theta=ref[:,2]
    Q=[ref];M=[np.ones(n,dtype=np.uint8)];T=['inc-exact']
    for a in [.00015,.00045,.00125]:
        for s in (-1,1):
            q=ref.copy();q[:,:2]*=1-s*a/L;Q.append(q);M.append(M[0]);T.append(f'iso-{s}-{a}')
    b=np.unique(np.round(theta[np.abs(theta)>.018],decimals=2),return_counts=True)
    aa=b[0][np.argsort(b[1])[::-1]][:2].tolist() if len(b[0]) else []
    angles=[]
    for g in aa+[0.,np.pi/2,-np.pi/4]:
        if not any(abs(g-v)<.08 for v in angles):angles.append(g)
    for i in range(24-len(Q)):
        ang=angles[i%len(angles)]
        u=np.array([np.cos(ang),np.sin(ang)]);v=u[::-1]*[-1,1]
        f=X@u;r=X@v
        group=np.abs(theta-ang)<.06
        if group.sum()<12:group=np.ones(n,bool)
        j=i//len(angles)
        keel=np.quantile(r[group],[.25,.5,.75,.45,.55][j%5])
        tw=[1.6,3.2,4.5,2.4,3.8][j%5]
        w=np.exp(-.5*((r-keel)/tw)**2)
        sgn=(-1)**(i+j)
        a=[0.00028,.00085,.00265,.004,.006][j%5]*sgn
        f0=np.median(f[group]);f=f-f0
        t=(r-keel)/tw
        q=ref.copy()
        mask=np.abs(t)<1.2
        # Smooth finite-width displacement: rigid lane boost + block anisotropic
        # compress/shear with angle increment from the antisymmetric derivative.
        if i%3==0:
            q[:,:2]+=a*(w[:,None]*(u+(.65*f/L)[:,None]*v))
            q[:,2]+=.5*a*(t*w/tw+.65*w/L)
        elif i%3==1:
            q[:,:2]+=a*(w[:,None]*((2*f/L)[:,None]*u-(t[:,None]/3)*v))
            q[:,2]+=a*f/L*t*w/tw
        else:
            q[:,:2]+=a*(np.tanh(t)[:,None]*u+(.35*w)[:,None]*v)
            q[:,2]-=.5*a*(1-np.tanh(t)**2)/tw
        Q.append(q);M.append(mask.astype(np.uint8));T.append(f'block-{i}-a{ang:.4f}-k{keel:.3f}-d{a:.8f}')
    Q=np.array(Q);M=np.array(M);T=np.array(T)
    assert Q.shape==(24,n,3)
    f=D/f'affine{n}.npz'
    with f.open('xb') as fp:np.savez(fp,q=Q,mask=M,tags=T,L=L,source=p.name)
    print(n,p.name,'input max penetration',max(stats(q)[1] for q in Q))
