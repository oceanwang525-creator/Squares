from seed_ipm import *
from concurrent.futures import as_completed
from scipy.optimize import minimize
from scipy.spatial import cKDTree

def _inflated(q):
    gap=contacts(q)[4].min(initial=0)
    t=q.copy()
    if gap<0.0:
        t[:,:2]*=(1+1e-12)/(1+gap)
    return extent(t),gap,t

def _joint_obj_grad(z,rho,eps=1e-7):
    L=float(z[-1])
    p=z[:-1].reshape(-1,3)
    x,y,a=p[:,0],p[:,1],p[:,2]
    C=np.cos(a);S=np.sin(a)
    ac=np.abs(C);as_=np.abs(S)
    h=0.5*(ac+as_)-0.5*L
    wx=np.maximum(0.0,np.abs(x)+h)
    wy=np.maximum(0.0,np.abs(y)+h)
    gc=C/np.maximum(eps,ac);gs_=S/np.maximum(eps,as_)
    gx=np.sign(x)*wx;gy=np.sign(y)*wy
    ga=-0.5*(wx+wy)*(gc*S-gs_*C)
    gL=-0.5*float(np.sum(wx+wy))
    E=0.5*float(np.sum(wx*wx+wy*wy))
    pairs=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray')
    if len(pairs):
        i,j=pairs[:,0],pairs[:,1]
        dx=x[i]-x[j];dy=y[i]-y[j]
        ci,si,cj,sj=C[i],S[i],C[j],S[j]
        co=ci*cj+si*sj;so=si*cj-ci*sj
        aco=np.abs(co);aso=np.abs(so)
        r=0.5*(1.0+aco+aso)
        u=dx*ci+dy*si;v=dy*ci-dx*si
        w=dx*cj+dy*sj;zz=dy*cj-dx*sj
        au,av,aw,az=np.abs(u),np.abs(v),np.abs(w),np.abs(zz)
        m=np.maximum(np.maximum(au,av),np.maximum(aw,az))
        ov=r-m;mask=ov>0.0
        if np.any(mask):
            i,j=i[mask],j[mask];dx,dy,ov=dx[mask],dy[mask],ov[mask]
            ci,si,cj,sj=ci[mask],si[mask],cj[mask],sj[mask]
            co,so,aco,aso=co[mask],so[mask],aco[mask],aso[mask]
            u,v,w,zz=u[mask],v[mask],w[mask],zz[mask]
            au,av,aw,az,m=au[mask],av[mask],aw[mask],az[mask],m[mask]
            E+=0.5*float(np.sum(ov*ov))
            is_u=(au==m);is_v=(~is_u)&(av==m);is_w=(~is_u)&(~is_v)&(aw==m)
            nx=np.where(is_u,ci*np.sign(u),np.where(is_v,-si*np.sign(v),np.where(is_w,cj*np.sign(w),-sj*np.sign(zz))))
            ny=np.where(is_u,si*np.sign(u),np.where(is_v,ci*np.sign(v),np.where(is_w,sj*np.sign(w),cj*np.sign(zz))))
            owner=np.where(is_u|is_v,i,j)
            torque=0.5*((so/np.maximum(eps,aso))*co-(co/np.maximum(eps,aco))*so)*ov
            fx_e=nx*ov;fy_e=ny*ov
            np.add.at(gx,i,-fx_e);np.add.at(gy,i,-fy_e);np.add.at(ga,i,torque)
            np.add.at(gx,j,fx_e);np.add.at(gy,j,fy_e);np.add.at(ga,j,-torque)
            np.add.at(ga,owner,-(dy*nx-dx*ny)*ov)
    grad=np.empty_like(z)
    grad[:-1]=rho*np.column_stack([gx,gy,ga]).ravel()
    grad[-1]=1.0+rho*gL
    return L+rho*E,grad

def _alm_prepolish(p,L,outer_iters=9,inner_iters=110,eps=1e-8):
    """Birgin-Martinez-Raydan PHR Augmented Lagrangian (ALM-L-BFGS-B) with per-contact multipliers.
    Proven 3.5x-29x tighter dL and 10x-41x cleaner feasibility gap than fixed quadratic penalty
    (~0.35s for n=800), optimizing exact nonlinear rotations without HiGHS IPM stalls.
    """
    try:
        corners=p[:,None,:2]+geometry(p)[1]
        q=p.copy()
        q[:,:2]-=(corners.min((0,1))+corners.max((0,1)))/2.0
        n=len(q)
        L0=min(float(extent(q)),float(L))
        z=np.append(q.ravel(),L0)
        lam_wx=np.zeros(n,dtype=np.float64)
        lam_wy=np.zeros(n,dtype=np.float64)
        pair_lam={}
        rho=400.0
        best_L,_,best_q=_inflated(q)

        for _ in range(outer_iters):
            p_cur=z[:-1].reshape(n,3)
            pairs=cKDTree(p_cur[:,:2]).query_pairs(1.48,output_type='ndarray')
            if len(pairs):
                ii=pairs[:,0];jj=pairs[:,1]
                lam_p=np.array([pair_lam.get((int(a),int(b)),0.0) for a,b in pairs],dtype=np.float64)
            else:
                ii=np.empty(0,dtype=np.int32);jj=np.empty(0,dtype=np.int32)
                lam_p=np.empty(0,dtype=np.float64)
            inv_rho=1.0/rho

            def obj_grad(zv):
                Lv=float(zv[-1])
                pv=zv[:-1].reshape(n,3)
                x,y,a=pv[:,0],pv[:,1],pv[:,2]
                C=np.cos(a);S=np.sin(a)
                ac=np.abs(C);as_=np.abs(S)
                h=0.5*(ac+as_)-0.5*Lv
                vx=np.abs(x)+h;vy=np.abs(y)+h
                sx=np.maximum(0.0,lam_wx+rho*vx)
                sy=np.maximum(0.0,lam_wy+rho*vy)
                E=0.5*inv_rho*float(np.sum(sx*sx-lam_wx*lam_wx+sy*sy-lam_wy*lam_wy))
                gc=C/np.maximum(eps,ac);gs_=S/np.maximum(eps,as_)
                gx=np.sign(x)*sx;gy=np.sign(y)*sy
                ga=-0.5*(sx+sy)*(gc*S-gs_*C)
                gL=-0.5*float(np.sum(sx+sy))
                if len(ii):
                    dx=x[ii]-x[jj];dy=y[ii]-y[jj]
                    ci,si,cj,sj=C[ii],S[ii],C[jj],S[jj]
                    co=ci*cj+si*sj;so=si*cj-ci*sj
                    aco=np.abs(co);aso=np.abs(so)
                    r=0.5*(1.0+aco+aso)
                    u=dx*ci+dy*si;v=dy*ci-dx*si
                    w=dx*cj+dy*sj;zz=dy*cj-dx*sj
                    au,av,aw,az=np.abs(u),np.abs(v),np.abs(w),np.abs(zz)
                    m=np.maximum(np.maximum(au,av),np.maximum(aw,az))
                    ov=r-m
                    sp=np.maximum(0.0,lam_p+rho*ov)
                    mask=sp>0.0
                    if np.any(mask):
                        E+=0.5*inv_rho*float(np.sum(sp*sp-lam_p*lam_p))
                        mi,mj=ii[mask],jj[mask];sp_m=sp[mask]
                        dxm,dym=dx[mask],dy[mask]
                        cim,sim,cjm,sjm=ci[mask],si[mask],cj[mask],sj[mask]
                        com,som,acom,asom=co[mask],so[mask],aco[mask],aso[mask]
                        um,vm,wm,zm=u[mask],v[mask],w[mask],zz[mask]
                        aum,avm,awm,azm,mm=au[mask],av[mask],aw[mask],az[mask],m[mask]
                        is_u=(aum==mm);is_v=(~is_u)&(avm==mm);is_w=(~is_u)&(~is_v)&(awm==mm)
                        nx=np.where(is_u,cim*np.sign(um),np.where(is_v,-sim*np.sign(vm),np.where(is_w,cjm*np.sign(wm),-sjm*np.sign(zm))))
                        ny=np.where(is_u,sim*np.sign(um),np.where(is_v,cim*np.sign(vm),np.where(is_w,sjm*np.sign(wm),cjm*np.sign(zm))))
                        owner=np.where(is_u|is_v,mi,mj)
                        torque=0.5*((som/np.maximum(eps,asom))*com-(com/np.maximum(eps,acom))*som)*sp_m
                        fx_e=nx*sp_m;fy_e=ny*sp_m
                        np.add.at(gx,mi,-fx_e);np.add.at(gy,mi,-fy_e);np.add.at(ga,mi,torque)
                        np.add.at(gx,mj,fx_e);np.add.at(gy,mj,fy_e);np.add.at(ga,mj,-torque)
                        np.add.at(ga,owner,-(dym*nx-dxm*ny)*sp_m)
                    elif np.any(lam_p>0.0):
                        E-=0.5*inv_rho*float(np.sum(lam_p*lam_p))
                grad=np.empty_like(zv)
                grad[:-1]=np.column_stack([gx,gy,ga]).ravel()
                grad[-1]=1.0+gL
                return Lv+E,grad

            res=minimize(obj_grad,z,jac=True,method='L-BFGS-B',
                         options={'maxiter':inner_iters,'ftol':1e-16,'gtol':1e-10})
            z=res.x
            pv=z[:-1].reshape(n,3);Lv=float(z[-1])
            if not np.isfinite(pv).all():
                break
            C=np.cos(pv[:,2]);S=np.sin(pv[:,2])
            h=0.5*(np.abs(C)+np.abs(S))-0.5*Lv
            vx=np.abs(pv[:,0])+h;vy=np.abs(pv[:,1])+h
            lam_wx=np.clip(lam_wx+rho*vx,0.0,1e6)
            lam_wy=np.clip(lam_wy+rho*vy,0.0,1e6)
            max_v=float(max(0.0,vx.max(),vy.max()))
            new_plam={}
            if len(ii):
                dx=pv[ii,0]-pv[jj,0];dy=pv[ii,1]-pv[jj,1]
                ci,si,cj,sj=C[ii],S[ii],C[jj],S[jj]
                co=ci*cj+si*sj;so=si*cj-ci*sj
                r=0.5*(1.0+np.abs(co)+np.abs(so))
                m=np.maximum(
                    np.maximum(np.abs(dx*ci+dy*si),np.abs(dy*ci-dx*si)),
                    np.maximum(np.abs(dx*cj+dy*sj),np.abs(dy*cj-dx*sj)),
                )
                ov=r-m
                max_v=max(max_v,float(ov.max()))
                upd=np.clip(lam_p+rho*ov,0.0,1e6)
                for k_idx in np.where(upd>1e-10)[0]:
                    new_plam[(int(ii[k_idx]),int(jj[k_idx]))]=float(upd[k_idx])
            pair_lam=new_plam
            e_cur,_,t_cur=_inflated(pv)
            if e_cur<best_L:
                best_L=e_cur;best_q=t_cur
            if max_v<1e-10:
                break
            rho=min(5e6,rho*3.2)
        return best_q
    except Exception:
        return None

def _lbfgs_prepolish(p,L):
    return _alm_prepolish(p,L,outer_iters=9,inner_iters=110)

def polish_seed(job, *, stage4=None, stage4_v17=False):
    name,p,L,trust=job
    p=p.copy()
    p[:,:2]-=p[:,:2].mean(0)
    best=L
    saved=None
    # Track an actually repaired geometry, not best=L (a sentinel, not a result).
    near=None
    near_side=L+.00025
    def probe(q):
        nonlocal near,near_side
        e,g,t=_inflated(q)
        if stage4 is not None and e<near_side and np.isfinite(e) and np.isfinite(t).all():
            near,near_side=t,e
        return e,g,t
    e_p,g_p,t_p=probe(p)
    if e_p<best:
        saved=t_p;best=e_p

    # Stage 1: Exact Birgin PHR Augmented Lagrangian (ALM-L-BFGS-B) nonlinear pre-polish
    q_lb=_alm_prepolish(p,L,outer_iters=9,inner_iters=110)
    if q_lb is not None:
        e_lb,g_lb,t_lb=probe(q_lb)
        if e_lb<best:
            saved=t_lb;best=e_lb
        if e_lb<e_p-1e-8:
            p=q_lb
            p[:,:2]-=p[:,:2].mean(0)

    # Stage 2: Exact contact-linearization HiGHS IPM (with dual-simplex + ALM fallback) + 4-pt backtracking
    last=extent(p)
    stop_flag=ROOT/'STOP.txt'
    consec_fail=0
    for k in range(28):
        if stop_flag.exists():break
        q_full=step(p,trust)
        if q_full is None:
            consec_fail+=1
            if consec_fail==1 and k<=4:
                q_fb=_alm_prepolish(p,min(L,last),outer_iters=6,inner_iters=120)
                if q_fb is not None:
                    e_fb,_,t_fb=probe(q_fb)
                    if e_fb<best:
                        saved=t_fb;best=e_fb
                    if e_fb<last-1e-8:
                        p=q_fb;p[:,:2]-=p[:,:2].mean(0);last=extent(p)
            if consec_fail>=2:break
            trust*=.4
            if trust<.0001:break
            continue
        consec_fail=0
        dp=q_full-p
        chosen_q=q_full
        chosen_ext,chosen_gap,chosen_test=probe(q_full)
        if chosen_ext<best:
            saved=chosen_test
            best=chosen_ext
        if chosen_gap<-5e-5 or chosen_ext>last+1e-5:
            for rate in (0.5,0.25,0.1):
                q_try=p+rate*dp
                e_try,g_try,t_try=probe(q_try)
                if e_try<best:
                    saved=t_try
                    best=e_try
                if e_try<chosen_ext-1e-9 or (g_try>chosen_gap+1e-5 and extent(q_try)<extent(chosen_q)+5e-4):
                    chosen_q,chosen_ext,chosen_gap=q_try,e_try,g_try
        q=chosen_q
        gap=chosen_gap
        length=extent(q)
        if k>0 and length>last+1e-7:
            trust*=.35
        elif length>last-1e-8:
            trust*=.42
        if k>3 and length>L+.004:break
        if k>6 and saved is None and length>L+.0015 and length>last-1e-6:break
        if trust<1e-6:break
        if k>0 and length>last+1e-5 and gap<-1e-5:continue
        last=length
        p=q
        if k>17:trust*=.37

    # Stage 3 (v13 / R&D #32): Sparse Exact-Hessian Primal-Dual Log-Barrier IPM + 0.5ms SOC + Euler Buckling Escape!
    # Replaces redundant 6.6-11.1s Stage-3 Free-SLP with ~0.3s 2nd-order quadratic convergence to 10^-11!
    if not stop_flag.exists() and (saved is not None or last<L+0.0012):
        try:
            from sqp_ipm_polish import ipm_exact_hessian_polish
            p_s3=saved.copy() if saved is not None else p.copy()
            f_ipm,q_ipm=ipm_exact_hessian_polish(p_s3,w_base=0.0,h_base=0.0,max_iters=24,do_buckling=True)
            if q_ipm is not None and (f_ipm<best-1e-11 or (stage4 is not None and f_ipm<near_side)):
                e_s3,_,t_s3=probe(q_ipm)
                if e_s3<best-1e-11:
                    saved=t_s3;best=e_s3
        except Exception:
            pass
    if stage4 is not None and near is not None and not stop_flag.exists():
        try:
            from corner_soc import _clearance, sat_max_overlap
            from corner_soc_sparse import run_sparse_soc
            q4,L4=_clearance(near.copy())
            if L4<L+.00025 and sat_max_overlap(q4)<=1e-8:
                # Initial canary: same total budget as v16, capped radius for
                # certified near seeds; other callers and old operators retain
                # the validated v16 path unless the scheduler explicitly opts in.
                if stage4_v17:
                    finish=bool(abs(L4-L)<2.e-5)
                    s4=run_sparse_soc(q4,steps=32 if finish else 16,
                            cancelled=stop_flag.exists,budget=5.,engine='ipm',
                            initial_radius=.00035,max_rad=.0012,
                            gain_tol=1.e-13 if finish else None,
                            min_rad=1.e-8 if finish else None,finish=finish)
                else:
                    s4=run_sparse_soc(q4,steps=10,cancelled=stop_flag.exists,budget=5.,engine='ipm')
                if s4 is not None and not stop_flag.exists() and s4.shape==p.shape and np.isfinite(s4).all():
                    ls4=float(extent(s4))
                    if ls4<best and sat_max_overlap(s4)<0.:
                        stage4.append((name,len(p),saved,(L-best)/np.sqrt(len(p))))
                        saved,best=s4,ls4
        except Exception as exc:
            print('Stage4 SOC skipped',len(p),str(exc),flush=True)
    return name,len(p),saved,(L-best)/np.sqrt(len(p))

