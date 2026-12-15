import sys
from pathlib import Path
folder=Path(__file__).resolve().parent
sys.path[:0]=[str(folder),str(folder.parent),str(folder.parent/'.cert-runtime'),str(folder.parent/'.optimization-deps')]
import ctypes as c,json,subprocess,time
import numpy as np
import pandas as pd

last=0
def cooling():
    global last
    if time.monotonic()-last<1.5:return
    for _ in range(36):
        t=float(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits','-i','0'],timeout=7,creationflags=subprocess.CREATE_NO_WINDOW).strip())
        if t>=81:raise RuntimeError('thermal shutdown '+str(t))
        if t<(72 if _==0 else 65):
            last=time.monotonic()
            return
        if _==0:print('cool',t,flush=True)
        time.sleep(5)
    raise RuntimeError('cooldown exceeded')
cooling()

from merge_contact_opt import geometry,extent
from gpu_runtime import rtc,drv,ptr,size,check,upload,download,launch

def compile_fire_kernels(path):
    src=path.read_bytes()
    for arch in (b'--gpu-architecture=compute_86',b'--gpu-architecture=compute_52'):
        program=ptr()
        assert rtc.nvrtcCreateProgram(c.byref(program),src,b'fire.cu',0,None,None)==0
        opts=[arch,b'--std=c++14']
        status=rtc.nvrtcCompileProgram(program,len(opts),(c.c_char_p*len(opts))(*opts))
        if status==0:
            count=size()
            assert rtc.nvrtcGetPTXSize(program,c.byref(count))==0
            code=c.create_string_buffer(count.value)
            assert rtc.nvrtcGetPTX(program,code)==0
            rtc.nvrtcDestroyProgram(c.byref(program))
            module=ptr()
            check(drv.cuModuleLoadData(c.byref(module),code))
            fns=[]
            for name in ('relax_fire','relax_fire_f64'):
                fn=ptr()
                check(drv.cuModuleGetFunction(c.byref(fn),module,name.encode()))
                fns.append(fn)
            return fns
        rtc.nvrtcDestroyProgram(c.byref(program))
    raise RuntimeError('Failed to compile packing_gpu_fire.cu')

def chains_fire(k_f32,k_f64,p0,L,rng,nonce,batches=128,rounds=28):
    n=len(p0)
    p=p0.copy()
    corners=p[:,None,:2]+geometry(p)[1]
    p[:,:2]-=(corners.min((0,1))+corners.max((0,1)))/2
    p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    deltas=np.repeat(np.array([0.0012,0.0032,0.0065,0.013],np.float32),batches//4)
    lengths=(L-deltas).astype(np.float32)
    cur=np.zeros((batches,n,4),np.float32)
    cur[:,:,:3]=p
    err=np.zeros((batches,n),np.float32)
    threads=((n+31)//32)*32

    d_pts=upload(cur);d_tight=upload(lengths);d_hot=upload(lengths);d_err=upload(err)
    try:
        cooling()
        launch(k_f32,batches,threads,d_pts,d_tight,d_err,c.c_int(n),c.c_int(2000),c.c_float(0.00015),c.c_float(1.5e-7))
        download(d_pts,cur);download(d_err,err)
        e0=err.sum(1).copy()
        champ=cur.copy();best=e0.copy();prev=e0.copy()

        for r in range(1,rounds+1):
            if r%6==0:cooling()
            pts=champ.copy() if (r%5==0) else cur.copy()
            focus=rng.integers(0,n,batches)
            if r%3==0:
                w_ang=0.001+np.abs(pts[:,:,2]-p[:,2])
                focus=np.argmax(w_ang*rng.random((batches,n)),axis=1)
            dr=pts[:,:,:2]-pts[np.arange(batches),focus,None,:2]
            rad=3.0 if (r%2==0) else (40.0 if (r%7==0) else 15.0)
            scale=0.012+0.30*rng.random((batches,1))**2
            w=scale*np.exp(-np.sum(dr**2,axis=2)/rad)
            noise=rng.random((batches,1,3))-0.5+(rng.random((batches,n,3))-0.5)*[0.4,0.4,1.0]
            pts[:,:,:3]+=noise*w[:,:,None]
            hot=(L-0.01-0.032*rng.random(batches)).astype(np.float32)
            check(drv.cuMemcpyHtoD_v2(d_pts,c.c_void_p(pts.ctypes.data),c.c_size_t(pts.nbytes)))
            check(drv.cuMemcpyHtoD_v2(d_hot,c.c_void_p(hot.ctypes.data),c.c_size_t(hot.nbytes)))
            launch(k_f32,batches,threads,d_pts,d_hot,d_err,c.c_int(n),c.c_int(400),c.c_float(0.00015),c.c_float(1.5e-6))
            launch(k_f32,batches,threads,d_pts,d_tight,d_err,c.c_int(n),c.c_int(1750),c.c_float(0.00015),c.c_float(1.5e-7))
            download(d_pts,pts);download(d_err,err)
            en=err.sum(1)
            win=en<best
            champ[win]=pts[win];best[win]=en[win]
            keep=en<prev-0.065*e0*np.log(np.maximum(1e-12,rng.random(batches)))
            cur[keep]=pts[keep];prev[keep]=en[keep]
    finally:
        for buf in (d_pts,d_tight,d_hot,d_err):check(drv.cuMemFree_v2(buf))

    ratios=best/np.maximum(e0,1e-20)
    tier=batches//4
    picked=[]
    for ti in range(4):
        sub=ratios[ti*tier:(ti+1)*tier]
        kt=8 if ti<3 else 7
        for idx in np.argsort(sub)[:kt]:
            picked.append(ti*tier+int(idx))

    k_scr=1+len(picked)
    pts64=np.zeros((k_scr,n,4),np.float64)
    pts64[0,:,:3]=p
    pts64[1:,:,:3]=champ[picked,:,:3].astype(np.float64)
    ltest64=np.full(k_scr,L-0.0002,np.float64)
    err64=np.zeros((k_scr,n),np.float64)
    d_p64=upload(pts64);d_l64=upload(ltest64);d_e64=upload(err64)
    try:
        launch(k_f64,k_scr,threads,d_p64,d_l64,d_e64,c.c_int(n),c.c_int(2200),c.c_double(0.00006),c.c_double(1e-8))
        download(d_p64,pts64);download(d_e64,err64)
    finally:
        for buf in (d_p64,d_l64,d_e64):check(drv.cuMemFree_v2(buf))

    e64=err64.sum(1)
    base64=float(e64[0])
    order=1+np.argsort(e64[1:])
    best_i=int(order[0])
    r64=float(e64[best_i])/max(base64,1e-30)
    saved=0
    if r64<0.93 or e64[best_i]<1e-10:
        score_tag=round(10000*min(r64,9.9999))
        np.save(folder/f'port{nonce}-{score_tag:05d}-{n}-0.npy',pts64[best_i,:,:3].astype(float))
        saved+=1
        # Also save a second distinct strong hit if available
        if len(order)>1:
            sec_i=int(order[1])
            r64_2=float(e64[sec_i])/max(base64,1e-30)
            if (r64_2<0.85 or e64[sec_i]<1e-10) and np.max(np.abs(pts64[sec_i,:,:2]-pts64[best_i,:,:2]))>0.03:
                score_tag2=round(10000*min(r64_2,9.9999))
                np.save(folder/f'port{nonce}-{score_tag2:05d}-{n}-1.npy',pts64[sec_i,:,:3].astype(float))
                saved+=1
    elif float(ratios.min())<0.62:
        # Deep basin jump at larger delta — emit its FP64-relaxed state for LP to unfold
        bi=int(np.argmin(ratios))
        np.save(folder/f'port{nonce}-{round(10000*float(ratios[bi])):05d}-{n}-2.npy',champ[bi,:,:3].astype(float))
        saved+=1
    return r64,float(ratios.min()),saved

if __name__=='__main__':
    k_f32,k_f64=compile_fire_kernels(folder/'packing_gpu_fire.cu')
    src_path=Path(sys.argv[1])
    nonce=sys.argv[2]
    df=pd.read_csv(src_path)
    rng=np.random.default_rng(int(nonce))

    # Load recent winners from companion .json to prioritize hot n and neighbors n+-2
    hot_set=set()
    meta_path=src_path.with_suffix('.json')
    if meta_path.exists():
        try:
            meta=json.loads(meta_path.read_text())
            for k in meta.get('gains',{}):
                kn=int(k)
                for d in (-2,-1,0,1,2):hot_set.add(kn+d)
        except Exception:pass

    cases=[];weights=[]
    for n,g in df.groupby('n'):
        if n<105:continue
        p=g[['x','y','angle']].to_numpy().copy()
        tilt=int(np.sum(np.abs(np.sin(2*p[:,2]))>0.02))
        if tilt<5:continue
        L=extent(p)
        frac=L%1
        if frac>0.998 or abs(frac-0.70710678)<1e-5:continue
        w=1.0
        if n>=700:w=5.0
        elif n>=500:w=3.2
        elif n>=350:w=1.6
        if tilt>=150:w*=1.6
        if n in hot_set:w*=1.8
        cases.append((n,p,L))
        weights.append(w)

    weights=np.array(weights,dtype=float)
    probs=weights/weights.sum()
    batch_count=min(50,len(cases))
    chosen=rng.choice(len(cases),size=batch_count,replace=False,p=probs)
    t_start=time.monotonic()
    total_hits=0
    for idx in chosen:
        if (folder.parent/'STOP.txt').exists():break
        n,p,L=cases[idx]
        r64,rd,saved=chains_fire(k_f32,k_f64,p,L,rng,nonce,128,28)
        total_hits+=saved
        if saved or r64<1.02:
            print(f'gpu {n} r64={r64:.4f} rd={rd:.4f} saved={saved}',flush=True)
    print(f'gpu batch done: {len(chosen)} cases, {total_hits} screened hits in {time.monotonic()-t_start:.1f}s',flush=True)
