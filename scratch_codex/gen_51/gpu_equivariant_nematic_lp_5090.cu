// Gen 51 Nuclear Weapon: Batched RTX 5090 C4/C2/C1-Equivariant Nematic-Pinned L_p Superellipse
// Homotopy -> Exact Zero-Bias 4-Axis SAT -> On-Device Defect-Teleport Basin-Hopping L-BFGS!
//
// Compiled via NVRTC (compute_89, strict IEEE, NO --use_fast_math).
// Architecture:
//   - 1 block (128 threads = 4 warps) = 1 full trajectory; B = 512 concurrent trajectories on RTX 5090!
//   - Strided across all n <= 1024 (ZERO 701 register overflow for any n = 1..1000!).
//   - Exact C4 (sym=4: 4x fewer DOF!), C2 (sym=2: 2x fewer DOF!), and Free (sym=1) equivariant
//     expansion & transpose gradient projection directly inside in-kernel L-BFGS (m=5)!
//   - Exact dual-support L_p superellipse (q: 1.82 -> 1.40 -> 1.16) with smooth pi/2-periodic
//     spatial nematic pinning (6 super-champion spatial fields: C4 Diamond, C4 Swiss-Cross,
//     C2 Curved Diagonal, C2 Parabolic Arch, C1 Zero-Seam L-Bend, C1 Asym Dual-L, plus Bimodal)
//     -> switches to EXACT ZERO-BIAS HARD-MIN 4-AXIS SAT (`E==0 iff sat_max_overlap <= 0`)!
//   - On-device GPU Defect-Teleport Basin-Hopping (`n_hops = 40..120`):
//       finds worst jammed defect orbit -> warp-parallel 24x24 void search in fundamental domain ->
//       teleports defect orbit into largest empty void with optimal crystal angle ->
//       runs short L_p melt + Exact SAT L-BFGS -> Metropolis accept!

#define MAX_N 1024
#define MAX_NBR 48
#define LBFGS_M 5

__device__ __forceinline__ unsigned int lp_xorshift32(unsigned int& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float lp_u01(unsigned int& s) {
    return (float)(lp_xorshift32(s) >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float blk_sum(float v, float* s_red, int tid, int nwarps) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = v;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 32) {
        tot = (tid < nwarps) ? s_red[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffff, tot, off);
        if (tid == 0) s_red[0] = tot;
    }
    __syncthreads();
    float res = s_red[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float blk_max(float v, float* s_red, int tid, int nwarps) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = v;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 32) {
        tot = (tid < nwarps) ? s_red[tid] : -1e30f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot = fmaxf(tot, __shfl_down_sync(0xffffffff, tot, off));
        if (tid == 0) s_red[0] = tot;
    }
    __syncthreads();
    float res = s_red[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void hq_deriv(float a, float b, float q, float& h, float& dha, float& dhb) {
    const float eps2 = 1e-10f;
    float sa = sqrtf(a * a + eps2);
    float sb = sqrtf(b * b + eps2);
    float dsa = a / sa;
    float dsb = b / sb;
    float aq = powf(sa, q);
    float bq = powf(sb, q);
    float S = aq + bq;
    h = 0.5f * powf(S, 1.0f / q);
    float fac = h / fmaxf(S, 1e-18f);
    dha = fac * powf(sa, q - 1.0f) * dsa;
    dhb = fac * powf(sb, q - 1.0f) * dsb;
}

__device__ __forceinline__ float spatial_nem_target(
    float x, float y, float H, int nem_mode, float th1, float th2, float param)
{
    float invH = 1.0f / fmaxf(H, 1e-6f);
    float u = x * invH; // [-1, 1]
    float v = y * invH; // [-1, 1]
    if (nem_mode == 1) {
        // C4 Diamond-Core + 4-Corner Orth (n=209, 273, 157, 308!)
        return ((fabsf(u) + fabsf(v)) < param) ? th1 : 0.0f;
    } else if (nem_mode == 2) {
        // C4 Narrow Swiss-Cross
        return (fabsf(u) < param || fabsf(v) < param) ? th1 : 0.0f;
    } else if (nem_mode == 3) {
        // C2 Curved Diagonal Ribbon (n=491 -8.3mm, 261 -7.8mm, 332!)
        return (fabsf(u - v) < param) ? (th1 + th2 * 0.5f * (u + v)) : 0.0f;
    } else if (nem_mode == 4) {
        // C2 Parabolic Curved-Arch Vertical Slab (n=842 -32.3mm, 401, 530!)
        return (fabsf(u - 0.18f * v) < param) ? (th1 + th2 * v * v) : 0.0f;
    } else if (nem_mode == 5) {
        // Monocrystal Zero-Seam 26.6-deg L-Bend (n=234 -18.3mm, 127, 132!)
        int in_tr = (u > -param && v > -param);
        int in_bl = (u < -0.68f && v < -0.68f);
        return (!in_tr && !in_bl) ? th1 : 0.0f;
    } else if (nem_mode == 6) {
        // Asymmetric Dual-Angle L-Frame (n=499 -9.9mm, 378, 748, 602, 853!)
        int in_tr = (u > -param && v > -param);
        if (in_tr) return 0.0f;
        return (u < v) ? th1 : th2;
    }
    return th1; // mode 7 bimodal or mode 0 off
}

// Expand reduced orbit vector z_orb [D] into shared memory s_x, s_y, s_t, s_c, s_s [n]
__device__ void expand_orbits_smem(
    int n, int K, int sym, int has_cen,
    const float* __restrict__ z_orb,
    float* s_x, float* s_y, float* s_t, float* s_c, float* s_s)
{
    int tid = threadIdx.x;
    for (int k = tid; k < K; k += blockDim.x) {
        float x = z_orb[3 * k + 0];
        float y = z_orb[3 * k + 1];
        float t = z_orb[3 * k + 2];
        float si, co;
        sincosf(t, &si, &co);
        s_x[k] = x; s_y[k] = y; s_t[k] = t; s_c[k] = co; s_s[k] = si;
        if (sym == 2) {
            int i1 = K + k;
            s_x[i1] = -x; s_y[i1] = -y; s_t[i1] = t; s_c[i1] = co; s_s[i1] = si;
        } else if (sym == 4) {
            int i1 = K + k, i2 = 2 * K + k, i3 = 3 * K + k;
            float t90 = t + 1.57079633f;
            s_x[i1] = -y; s_y[i1] =  x; s_t[i1] = t90; s_c[i1] = -si; s_s[i1] =  co;
            s_x[i2] = -x; s_y[i2] = -y; s_t[i2] = t;   s_c[i2] =  co; s_s[i2] =  si;
            s_x[i3] =  y; s_y[i3] = -x; s_t[i3] = t90; s_c[i3] = -si; s_s[i3] =  co;
        }
    }
    if (has_cen && tid == 0) {
        int ic = sym * K;
        float tc = z_orb[3 * K];
        float si, co;
        sincosf(tc, &si, &co);
        s_x[ic] = 0.0f; s_y[ic] = 0.0f; s_t[ic] = tc; s_c[ic] = co; s_s[ic] = si;
    }
    __syncthreads();
}

// Rebuild symmetric neighbor lists (d2 < cut_d2) — zero atomics!
__device__ void rebuild_neighbors(
    int n, const float* s_x, const float* s_y,
    short* __restrict__ nbr, unsigned char* __restrict__ ncnt, float cut_d2)
{
    int tid = threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x) {
        float xi = s_x[i], yi = s_y[i];
        short* my_nb = nbr + i * MAX_NBR;
        int cnt = 0;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float dx = xi - s_x[j], dy = yi - s_y[j];
            if (dx * dx + dy * dy < cut_d2) {
                if (cnt < MAX_NBR) my_nb[cnt++] = (short)j;
            }
        }
        ncnt[i] = (unsigned char)cnt;
    }
    __syncthreads();
}

// Evaluate Energy + Exact Equivariant Gradient in z_orb [D] (ZERO atomics!)
// Supports BOTH smooth L_p superellipse (use_sat==0) AND Exact Hard-Min 4-Axis SAT (use_sat==1)!
__device__ void eval_eq_fg(
    int n, int K, int sym, int has_cen, float H,
    const float* __restrict__ z_orb,
    float* __restrict__ g_orb,
    float* s_x, float* s_y, float* s_t, float* s_c, float* s_s,
    float* s_gx, float* s_gy, float* s_gt, float* s_thtgt, float* s_red,
    const short* __restrict__ nbr, const unsigned char* __restrict__ ncnt,
    float q_exp, float beta, float wall_w, float w_nem, int nem_mode, float th1,
    int use_sat,
    float& E_out, float& max_ov_out)
{
    int tid = threadIdx.x;
    int nwarps = (blockDim.x + 31) >> 5;
    expand_orbits_smem(n, K, sym, has_cen, z_orb, s_x, s_y, s_t, s_c, s_s);

    float e_loc = 0.0f;
    float mv_loc = 0.0f;

    for (int i = tid; i < n; i += blockDim.x) {
        float xi = s_x[i], yi = s_y[i], ti = s_t[i], ci = s_c[i], si = s_s[i];
        float gx = 0.0f, gy = 0.0f, gt = 0.0f;

        // 1) Wall confinement in [-H, +H]^2
        float rq, dr_dt;
        if (use_sat) {
            float sc = (ci >= 0.0f) ? 1.0f : -1.0f;
            float ss = (si >= 0.0f) ? 1.0f : -1.0f;
            rq = 0.5f * (fabsf(ci) + fabsf(si));
            dr_dt = 0.5f * (-sc * si + ss * ci);
        } else {
            float dhc, dhs;
            hq_deriv(ci, si, q_exp, rq, dhc, dhs);
            dr_dt = -dhc * si + dhs * ci;
        }
        float vxr = fmaxf(0.0f,  xi + rq - H);
        float vxl = fmaxf(0.0f, -xi + rq - H);
        float vyt = fmaxf(0.0f,  yi + rq - H);
        float vyb = fmaxf(0.0f, -yi + rq - H);
        e_loc += 0.5f * wall_w * (vxr * vxr + vxl * vxl + vyt * vyt + vyb * vyb);
        mv_loc = fmaxf(mv_loc, fmaxf(fmaxf(vxr, vxl), fmaxf(vyt, vyb)));
        gx += wall_w * (vxr - vxl);
        gy += wall_w * (vyt - vyb);
        gt += wall_w * (vxr + vxl + vyt + vyb) * dr_dt;

        // 2) Pairwise interactions (each square i accumulates its own gradient; energy counted 0.5x!)
        int deg = (int)ncnt[i];
        const short* my_nb = nbr + i * MAX_NBR;
        for (int m = 0; m < deg; ++m) {
            int j = (int)my_nb[m];
            float dx = xi - s_x[j];
            float dy = yi - s_y[j];
            float cj = s_c[j], sj = s_s[j];

            float co = ci * cj + si * sj;
            float so = si * cj - ci * sj;

            float p0 =  dx * ci + dy * si;
            float p1 = -dx * si + dy * ci;
            float p2 =  dx * cj + dy * sj;
            float p3 = -dx * sj + dy * cj;

            if (use_sat) {
                float rad4 = 0.5f * (1.0f + fabsf(co) + fabsf(so));
                float o0 = rad4 - fabsf(p0);
                float o1 = rad4 - fabsf(p1);
                float o2 = rad4 - fabsf(p2);
                float o3 = rad4 - fabsf(p3);
                float omin = o0; int km = 0;
                if (o1 < omin) { omin = o1; km = 1; }
                if (o2 < omin) { omin = o2; km = 2; }
                if (o3 < omin) { omin = o3; km = 3; }
                if (omin > 0.0f) {
                    if (i < j) {
                        e_loc += 0.5f * omin * omin;
                        if (omin > mv_loc) mv_loc = omin;
                    }
                    float sco = (co >= 0.0f) ? 1.0f : -1.0f;
                    float sso = (so >= 0.0f) ? 1.0f : -1.0f;
                    float dr_i = 0.5f * (-sco * so + sso * co);
                    if (km == 0) {
                        float sg = (p0 >= 0.0f) ? 1.0f : -1.0f;
                        gx += omin * (-sg * ci);
                        gy += omin * (-sg * si);
                        gt += omin * (dr_i - sg * p1);
                    } else if (km == 1) {
                        float sg = (p1 >= 0.0f) ? 1.0f : -1.0f;
                        gx += omin * ( sg * si);
                        gy += omin * (-sg * ci);
                        gt += omin * (dr_i + sg * p0);
                    } else if (km == 2) {
                        float sg = (p2 >= 0.0f) ? 1.0f : -1.0f;
                        gx += omin * (-sg * cj);
                        gy += omin * (-sg * sj);
                        gt += omin * dr_i;
                    } else {
                        float sg = (p3 >= 0.0f) ? 1.0f : -1.0f;
                        gx += omin * ( sg * sj);
                        gy += omin * (-sg * cj);
                        gt += omin * dr_i;
                    }
                }
            } else {
                // Smooth 5-axis Dual-Support L_p Superellipse!
                float hrel, dco, dso;
                hq_deriv(co, so, q_exp, hrel, dco, dso);
                float rad4 = 0.5f + hrel;
                float dr_i = -dco * so + dso * co;

                const float eps2 = 1e-10f;
                float s0 = sqrtf(p0 * p0 + eps2), ds0 = p0 / s0;
                float s1 = sqrtf(p1 * p1 + eps2), ds1 = p1 / s1;
                float s2 = sqrtf(p2 * p2 + eps2), ds2 = p2 / s2;
                float s3 = sqrtf(p3 * p3 + eps2), ds3 = p3 / s3;
                float o0 = rad4 - s0, o1 = rad4 - s1, o2 = rad4 - s2, o3 = rad4 - s3;

                float dist = sqrtf(dx * dx + dy * dy + 1e-8f);
                float ex = dx / dist, ey = dy / dist;
                float uie =  ex * ci + ey * si, vie = -ex * si + ey * ci;
                float uje =  ex * cj + ey * sj, vje = -ex * sj + ey * cj;
                float hie, dhiu, dhiv, hje, dhju, dhjv;
                hq_deriv(uie, vie, q_exp, hie, dhiu, dhiv);
                hq_deriv(uje, vje, q_exp, hje, dhju, dhjv);
                float o4 = (hie + hje) - dist;

                float omin = fminf(fminf(fminf(o0, o1), fminf(o2, o3)), o4);
                if (omin > -0.06f) {
                    float w0 = expf(-beta * (o0 - omin));
                    float w1 = expf(-beta * (o1 - omin));
                    float w2 = expf(-beta * (o2 - omin));
                    float w3 = expf(-beta * (o3 - omin));
                    float w4 = expf(-beta * (o4 - omin));
                    float wsum = w0 + w1 + w2 + w3 + w4;
                    float ov_s = omin - logf(wsum) / beta;
                    if (ov_s > 0.0f) {
                        if (i < j) {
                            e_loc += 0.5f * ov_s * ov_s;
                            if (ov_s > mv_loc) mv_loc = ov_s;
                        }
                        float invw = ov_s / wsum;
                        float c0 = w0 * invw, c1 = w1 * invw, c2 = w2 * invw, c3 = w3 * invw, c4 = w4 * invw;
                        // Axes 0..3
                        gx += c0 * (-ds0 * ci) + c1 * ( ds1 * si) + c2 * (-ds2 * cj) + c3 * ( ds3 * sj);
                        gy += c0 * (-ds0 * si) + c1 * (-ds1 * ci) + c2 * (-ds2 * sj) + c3 * (-ds3 * cj);
                        gt += c0 * (dr_i - ds0 * p1) + c1 * (dr_i + ds1 * p0) + (c2 + c3) * dr_i;
                        // Axis 4 (radial): d(hie + hje - dist)/d(xi, yi, ti)
                        float gx_e = (dhiu * ci - dhiv * si + dhju * cj - dhjv * sj);
                        float gy_e = (dhiu * si + dhiv * ci + dhju * sj + dhjv * cj);
                        float edot = gx_e * ex + gy_e * ey;
                        float invd = 1.0f / dist;
                        gx += c4 * ((gx_e - edot * ex) * invd - ex);
                        gy += c4 * ((gy_e - edot * ey) * invd - ey);
                        gt += c4 * (dhiu * vie - dhiv * uie);
                    }
                }
            }
        }

        // 3) Smooth pi/2-periodic Spatial Nematic Pinning Potential
        if (w_nem > 0.0f && nem_mode > 0) {
            if (nem_mode == 7) {
                // Bimodal {0, th1}
                float s1 = sinf(2.0f * ti), c1 = cosf(2.0f * ti);
                float s2 = sinf(2.0f * (ti - th1)), c2 = cosf(2.0f * (ti - th1));
                e_loc += 0.5f * w_nem * (s1 * s1) * (s2 * s2);
                gt += w_nem * (2.0f * s1 * c1 * (s2 * s2) + (s1 * s1) * 2.0f * s2 * c2);
            } else {
                float d = 2.0f * (ti - s_thtgt[i]);
                float sd = sinf(d);
                e_loc += 0.5f * w_nem * sd * sd;
                gt += w_nem * sinf(2.0f * d);
            }
        }

        s_gx[i] = gx; s_gy[i] = gy; s_gt[i] = gt;
    }
    __syncthreads();

    // Exact transpose projection onto reduced orbit vector g_orb [D]
    for (int k = tid; k < K; k += blockDim.x) {
        if (sym == 1) {
            g_orb[3 * k + 0] = s_gx[k];
            g_orb[3 * k + 1] = s_gy[k];
            g_orb[3 * k + 2] = s_gt[k];
        } else if (sym == 2) {
            int i1 = K + k;
            g_orb[3 * k + 0] = s_gx[k] - s_gx[i1];
            g_orb[3 * k + 1] = s_gy[k] - s_gy[i1];
            g_orb[3 * k + 2] = s_gt[k] + s_gt[i1];
        } else {
            int i1 = K + k, i2 = 2 * K + k, i3 = 3 * K + k;
            g_orb[3 * k + 0] = s_gx[k] + s_gy[i1] - s_gx[i2] - s_gy[i3];
            g_orb[3 * k + 1] = s_gy[k] - s_gx[i1] - s_gy[i2] + s_gx[i3];
            g_orb[3 * k + 2] = s_gt[k] + s_gt[i1] + s_gt[i2] + s_gt[i3];
        }
    }
    if (has_cen && tid == 0) {
        g_orb[3 * K] = s_gt[sym * K];
    }

    E_out = blk_sum(e_loc, s_red, tid, nwarps);
    max_ov_out = blk_max(mv_loc, s_red, tid, nwarps);
}

// Run M steps of In-Kernel Equivariant L-BFGS (m=5, Armijo backtracking)
__device__ void run_eq_lbfgs(
    int n, int K, int D, int sym, int has_cen, float H,
    float* z, float* z_try, float* g, float* g_try,
    float* dir, float* q_vec, float* s_hist, float* y_hist,
    float* s_x, float* s_y, float* s_t, float* s_c, float* s_s,
    float* s_gx, float* s_gy, float* s_gt, float* s_thtgt, float* s_red,
    float* s_rho, float* s_alpha,
    short* nbr, unsigned char* ncnt,
    float q_exp, float beta, float wall_w, float w_nem, int nem_mode, float th1, float th2, float param,
    int use_sat, int max_iters,
    float& E_cur, float& mv_cur)
{
    int tid = threadIdx.x;
    int nwarps = (blockDim.x + 31) >> 5;

    expand_orbits_smem(n, K, sym, has_cen, z, s_x, s_y, s_t, s_c, s_s);
    rebuild_neighbors(n, s_x, s_y, nbr, ncnt, use_sat ? 2.20f : 2.50f);
    if (w_nem > 0.0f && nem_mode >= 1 && nem_mode <= 6) {
        for (int i = tid; i < n; i += blockDim.x) {
            s_thtgt[i] = spatial_nem_target(s_x[i], s_y[i], H, nem_mode, th1, th2, param);
        }
        __syncthreads();
    }

    eval_eq_fg(n, K, sym, has_cen, H, z, g, s_x, s_y, s_t, s_c, s_s,
               s_gx, s_gy, s_gt, s_thtgt, s_red, nbr, ncnt,
               q_exp, beta, wall_w, w_nem, nem_mode, th1, use_sat, E_cur, mv_cur);

    int hcnt = 0, hpos = 0;
    float gamma_k = 0.05f;

    for (int it = 0; it < max_iters; ++it) {
        if (E_cur < 1e-11f && use_sat) break;
        if (it > 0 && (it % 14) == 0) {
            expand_orbits_smem(n, K, sym, has_cen, z, s_x, s_y, s_t, s_c, s_s);
            rebuild_neighbors(n, s_x, s_y, nbr, ncnt, use_sat ? 2.20f : 2.50f);
            eval_eq_fg(n, K, sym, has_cen, H, z, g, s_x, s_y, s_t, s_c, s_s,
                       s_gx, s_gy, s_gt, s_thtgt, s_red, nbr, ncnt,
                       q_exp, beta, wall_w, w_nem, nem_mode, th1, use_sat, E_cur, mv_cur);
            hcnt = 0;
        }

        // L-BFGS two-loop recursion
        for (int d = tid; d < D; d += blockDim.x) q_vec[d] = g[d];
        __syncthreads();

        for (int m = 0; m < hcnt; ++m) {
            int slot = (hpos - 1 - m + LBFGS_M) % LBFGS_M;
            const float* sh = s_hist + slot * D;
            const float* yh = y_hist + slot * D;
            float dl = 0.0f;
            for (int d = tid; d < D; d += blockDim.x) dl += sh[d] * q_vec[d];
            float a = s_rho[slot] * blk_sum(dl, s_red, tid, nwarps);
            if (tid == 0) s_alpha[slot] = a;
            __syncthreads();
            for (int d = tid; d < D; d += blockDim.x) q_vec[d] -= a * yh[d];
            __syncthreads();
        }
        for (int d = tid; d < D; d += blockDim.x) dir[d] = gamma_k * q_vec[d];
        __syncthreads();

        for (int m = hcnt - 1; m >= 0; --m) {
            int slot = (hpos - 1 - m + LBFGS_M) % LBFGS_M;
            const float* sh = s_hist + slot * D;
            const float* yh = y_hist + slot * D;
            float dl = 0.0f;
            for (int d = tid; d < D; d += blockDim.x) dl += yh[d] * dir[d];
            float b_v = s_rho[slot] * blk_sum(dl, s_red, tid, nwarps);
            float diff = s_alpha[slot] - b_v;
            for (int d = tid; d < D; d += blockDim.x) dir[d] += sh[d] * diff;
            __syncthreads();
        }
        float gd_l = 0.0f, dmax_l = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            float dv = -dir[d];
            dir[d] = dv;
            gd_l += g[d] * dv;
            dmax_l = fmaxf(dmax_l, fabsf(dv));
        }
        float gd = blk_sum(gd_l, s_red, tid, nwarps);
        float dmax = blk_max(dmax_l, s_red, tid, nwarps);
        if (gd >= 0.0f || !isfinite(gd)) {
            hcnt = 0; gd_l = 0.0f; dmax_l = 0.0f;
            for (int d = tid; d < D; d += blockDim.x) {
                float dv = -g[d];
                dir[d] = dv;
                gd_l += g[d] * dv;
                dmax_l = fmaxf(dmax_l, fabsf(dv));
            }
            gd = blk_sum(gd_l, s_red, tid, nwarps);
            dmax = blk_max(dmax_l, s_red, tid, nwarps);
        }
        if (dmax < 1e-8f) break;

        float cap_step = (hcnt == 0) ? 0.15f : 0.25f;
        float step = (dmax > cap_step) ? (cap_step / dmax) : 1.0f;
        float E_try = E_cur, mv_try = mv_cur;
        int acc = 0;
        for (int ls = 0; ls < 12; ++ls) {
            for (int d = tid; d < D; d += blockDim.x) z_try[d] = z[d] + step * dir[d];
            __syncthreads();
            eval_eq_fg(n, K, sym, has_cen, H, z_try, g_try, s_x, s_y, s_t, s_c, s_s,
                       s_gx, s_gy, s_gt, s_thtgt, s_red, nbr, ncnt,
                       q_exp, beta, wall_w, w_nem, nem_mode, th1, use_sat, E_try, mv_try);
            float rhs = use_sat ? E_cur : (E_cur + 1e-4f * step * gd);
            if (isfinite(E_try) && E_try < rhs) {
                acc = 1; break;
            }
            step *= 0.45f;
        }
        if (!acc) {
            if (hcnt > 0) { hcnt = 0; gamma_k = 0.04f; continue; }
            if (use_sat) {
                float gm_l = 0.0f;
                for (int d = tid; d < D; d += blockDim.x) gm_l = fmaxf(gm_l, fabsf(g[d]));
                float gmax = blk_max(gm_l, s_red, tid, nwarps);
                if (gmax < 1e-7f) break;
                float micro = fminf(0.002f / gmax, 0.002f);
                for (int d = tid; d < D; d += blockDim.x) z_try[d] = z[d] - micro * g[d];
                __syncthreads();
                eval_eq_fg(n, K, sym, has_cen, H, z_try, g_try, s_x, s_y, s_t, s_c, s_s,
                           s_gx, s_gy, s_gt, s_thtgt, s_red, nbr, ncnt,
                           q_exp, beta, wall_w, w_nem, nem_mode, th1, use_sat, E_try, mv_try);
                if (isfinite(E_try) && E_try < E_cur) {
                    for (int d = tid; d < D; d += blockDim.x) { z[d] = z_try[d]; g[d] = g_try[d]; }
                    E_cur = E_try; mv_cur = mv_try;
                    __syncthreads();
                    continue;
                }
            }
            break;
        }
        float sy_l = 0.0f, yy_l = 0.0f;
        float* sh = s_hist + hpos * D;
        float* yh = y_hist + hpos * D;
        for (int d = tid; d < D; d += blockDim.x) {
            float sk = z_try[d] - z[d];
            float yk = g_try[d] - g[d];
            sh[d] = sk; yh[d] = yk;
            z[d] = z_try[d]; g[d] = g_try[d];
            sy_l += sk * yk; yy_l += yk * yk;
        }
        float sy = blk_sum(sy_l, s_red, tid, nwarps);
        float yy = blk_sum(yy_l, s_red, tid, nwarps);
        E_cur = E_try; mv_cur = mv_try;
        if (sy > 1e-16f * sqrtf(yy) && yy > 1e-22f && isfinite(sy) && isfinite(yy)) {
            if (tid == 0) s_rho[hpos] = 1.0f / sy;
            hpos = (hpos + 1) % LBFGS_M;
            if (hcnt < LBFGS_M) hcnt++;
            gamma_k = fminf(5.0f, fmaxf(1e-6f, sy / yy));
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128) equivariant_nematic_lp_dtbh(
    int B, int n, int sym, int D,
    float* z_all,        // [B, D] initial -> best orbit coords
    float* z_best_all,   // [B, D]
    float* z_try_all,    // [B, D]
    float* g_all,        // [B, D]
    float* g_try_all,    // [B, D]
    float* dir_all,      // [B, D]
    float* q_all,        // [B, D]
    float* s_hist_all,   // [B, LBFGS_M * D]
    float* y_hist_all,   // [B, LBFGS_M * D]
    short* nbr_all,      // [B, n * MAX_NBR]
    unsigned char* ncnt_all, // [B, n]
    const float* L_goal_arr,
    const int* nem_mode_arr,
    const float* th1_arr,
    const float* th2_arr,
    const float* param_arr,
    const unsigned int* seed_arr,
    int n_hops,
    int skip_melt,
    float* out_pose_all, // [B, n, 3] expanded best full pose!
    float* out_E,
    float* out_ov,
    int* out_nbad)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int nwarps = (blockDim.x + 31) >> 5;
    int K = n / sym;
    int has_cen = n - K * sym;

    float* z      = z_all      + (size_t)b * D;
    float* z_best = z_best_all + (size_t)b * D;
    float* z_try  = z_try_all  + (size_t)b * D;
    float* g      = g_all      + (size_t)b * D;
    float* g_try  = g_try_all  + (size_t)b * D;
    float* dir    = dir_all    + (size_t)b * D;
    float* q_vec  = q_all      + (size_t)b * D;
    float* s_hist = s_hist_all + (size_t)b * LBFGS_M * D;
    float* y_hist = y_hist_all + (size_t)b * LBFGS_M * D;
    short* nbr    = nbr_all    + (size_t)b * n * MAX_NBR;
    unsigned char* ncnt = ncnt_all + (size_t)b * n;

    // ~36 KB shared memory -> 2-3 concurrent blocks/SM on RTX 5090 (100 KB smem/SM)!
    __shared__ float s_x[MAX_N];
    __shared__ float s_y[MAX_N];
    __shared__ float s_t[MAX_N];
    __shared__ float s_c[MAX_N];
    __shared__ float s_s[MAX_N];
    __shared__ float s_gx[MAX_N];
    __shared__ float s_gy[MAX_N];
    __shared__ float s_gt[MAX_N];
    __shared__ float s_thtgt[MAX_N];
    __shared__ float s_red[32];
    __shared__ float s_rho[LBFGS_M];
    __shared__ float s_alpha[LBFGS_M];
    __shared__ float s_void_d[128];
    __shared__ float s_void_x[128];
    __shared__ float s_void_y[128];
    __shared__ int   s_pick_k;
    __shared__ float s_vx, s_vy, s_vt;
    __shared__ int   s_accept;
    __shared__ unsigned int s_rng;

    if (tid == 0) {
        unsigned int sr = seed_arr[b] ^ 0x9e3779b9u;
        s_rng = (sr == 0u) ? 123456789u : sr;
    }
    __syncthreads();

    float L_goal = L_goal_arr[b];
    float H_goal = 0.5f * L_goal;
    int nem_mode = nem_mode_arr[b];
    float th1    = th1_arr[b];
    float th2    = th2_arr[b];
    float param  = param_arr[b];

    float E_cur = 1e9f, mv_cur = 1e9f;

    // PHASE 1: 5-Stage Smooth L_p Superellipse Nematic Melt (circle spread -> superellipse -> exact SAT!)
    if (!skip_melt) {
        const float q_st[5]  = {2.00f, 1.72f, 1.36f, 1.15f, 1.00f};
        const float dL_st[5] = {0.32f, 0.14f, 0.04f, 0.00f, 0.00f};
        const float wn_st[5] = {0.08f, 0.16f, 0.18f, 0.09f, 0.02f};
        const float bt_st[5] = {20.0f, 25.0f, 35.0f, 60.0f, 55.0f};
        const int   it_st[5] = {45,    50,    55,    60,    70   };
        const int   us_st[5] = {0,     0,     0,     0,     1    };
        for (int st = 0; st < 5; ++st) {
            float Hc = 0.5f * (L_goal + dL_st[st]);
            run_eq_lbfgs(n, K, D, sym, has_cen, Hc, z, z_try, g, g_try, dir, q_vec, s_hist, y_hist,
                         s_x, s_y, s_t, s_c, s_s, s_gx, s_gy, s_gt, s_thtgt, s_red, s_rho, s_alpha,
                         nbr, ncnt, q_st[st], bt_st[st], us_st[st] ? 4.5f : 3.5f, wn_st[st],
                         nem_mode, th1, th2, param, us_st[st], it_st[st], E_cur, mv_cur);
        }
    }

    // PHASE 2: Unbiased Exact 4-Axis SAT L-BFGS (w_nem = 0!)
    run_eq_lbfgs(n, K, D, sym, has_cen, H_goal, z, z_try, g, g_try, dir, q_vec, s_hist, y_hist,
                 s_x, s_y, s_t, s_c, s_s, s_gx, s_gy, s_gt, s_thtgt, s_red, s_rho, s_alpha,
                 nbr, ncnt, 1.0f, 55.0f, 4.5f, 0.0f, 0, th1, th2, param, 1, 70, E_cur, mv_cur);

    for (int d = tid; d < D; d += blockDim.x) z_best[d] = z[d];
    float E_best = E_cur, mv_best = mv_cur;
    __syncthreads();

    // PHASE 3: ON-DEVICE GPU DEFECT-TELEPORT BASIN-HOPPING LOOP!
    for (int hop = 0; hop < n_hops; ++hop) {
        if (mv_best < 1e-5f) break;

        // 3a) Compute exact per-square SAT stress in s_gx[i] (reusing s_gx buffer!)
        expand_orbits_smem(n, K, sym, has_cen, z, s_x, s_y, s_t, s_c, s_s);
        rebuild_neighbors(n, s_x, s_y, nbr, ncnt, 2.10f);
        for (int i = tid; i < n; i += blockDim.x) {
            float xi = s_x[i], yi = s_y[i], ci = s_c[i], si = s_s[i];
            float r = 0.5f * (fabsf(ci) + fabsf(si));
            float st = 2.0f * (fmaxf(0.0f, xi + r - H_goal) + fmaxf(0.0f, -xi + r - H_goal)
                             + fmaxf(0.0f, yi + r - H_goal) + fmaxf(0.0f, -yi + r - H_goal));
            int deg = (int)ncnt[i];
            const short* my_nb = nbr + i * MAX_NBR;
            for (int m = 0; m < deg; ++m) {
                int j = (int)my_nb[m];
                float dx = xi - s_x[j], dy = yi - s_y[j];
                float cj = s_c[j], sj = s_s[j];
                float rad4 = 0.5f * (1.0f + fabsf(ci * cj + si * sj) + fabsf(si * cj - ci * sj));
                float sep = fmaxf(fmaxf(fabsf(dx * ci + dy * si), fabsf(-dx * si + dy * ci)),
                                  fmaxf(fabsf(dx * cj + dy * sj), fabsf(-dx * sj + dy * cj)));
                float ov = rad4 - sep;
                if (ov > 0.0f) st += ov;
            }
            s_gx[i] = st;
        }
        __syncthreads();

        // 3b) Pick worst jammed orbit k* (with slight top-4 randomness!)
        if (tid == 0) {
            int top_k[4] = {0, 0, 0, 0};
            float top_v[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
            for (int k = 0; k < K; ++k) {
                float os = s_gx[k];
                for (int r = 1; r < sym; ++r) os += s_gx[r * K + k];
                if (os > top_v[3]) {
                    top_v[3] = os; top_k[3] = k;
                    for (int a = 2; a >= 0; --a) {
                        if (top_v[a + 1] > top_v[a]) {
                            float tv = top_v[a]; top_v[a] = top_v[a + 1]; top_v[a + 1] = tv;
                            int tk = top_k[a]; top_k[a] = top_k[a + 1]; top_k[a + 1] = tk;
                        }
                    }
                }
            }
            int ch = (int)(lp_xorshift32(s_rng) & 3u);
            s_pick_k = (top_v[ch] > 1e-9f) ? top_k[ch] : top_k[0];
        }
        __syncthreads();
        int pk = s_pick_k;

        // 3c) Parallel 24x24 (576 pts) Void Search in fundamental domain!
        float my_bd = -1.0f, my_bx = 0.0f, my_by = 0.0f;
        float lo_x = (sym >= 2) ? 0.12f : (-H_goal + 0.52f);
        float hi_x = H_goal - 0.52f;
        float lo_y = (sym == 4) ? 0.12f : (-H_goal + 0.52f);
        float hi_y = H_goal - 0.52f;
        for (int gp = tid; gp < 576; gp += blockDim.x) {
            int gx_i = gp % 24, gy_i = gp / 24;
            float px = lo_x + (hi_x - lo_x) * ((float)gx_i / 23.0f);
            float py = lo_y + (hi_y - lo_y) * ((float)gy_i / 23.0f);
            float md2 = 1e9f;
            for (int i = 0; i < n; ++i) {
                // Exclude orbit pk!
                if (i < sym * K && (i % K) == pk) continue;
                float dx = px - s_x[i], dy = py - s_y[i];
                float d2 = dx * dx + dy * dy;
                if (d2 < md2) md2 = d2;
            }
            if (md2 > my_bd) { my_bd = md2; my_bx = px; my_by = py; }
        }
        s_void_d[tid] = my_bd; s_void_x[tid] = my_bx; s_void_y[tid] = my_by;
        __syncthreads();

        if (tid == 0) {
            // Pick randomly among top-4 thread winners!
            int bi[4] = {0, 1, 2, 3};
            float bv[4] = {-1.f, -1.f, -1.f, -1.f};
            for (int t = 0; t < blockDim.x; ++t) {
                float v = s_void_d[t];
                if (v > bv[3]) {
                    bv[3] = v; bi[3] = t;
                    for (int a = 2; a >= 0; --a) {
                        if (bv[a + 1] > bv[a]) {
                            float tv = bv[a]; bv[a] = bv[a + 1]; bv[a + 1] = tv;
                            int ti = bi[a]; bi[a] = bi[a + 1]; bi[a + 1] = ti;
                        }
                    }
                }
            }
            int ch = (int)(lp_xorshift32(s_rng) & 3u);
            int win_t = bi[ch];
            s_vx = s_void_x[win_t] + (lp_u01(s_rng) - 0.5f) * 0.14f;
            s_vy = s_void_y[win_t] + (lp_u01(s_rng) - 0.5f) * 0.14f;
            int ac = (int)(lp_xorshift32(s_rng) % 5u);
            if (ac == 0)      s_vt = spatial_nem_target(s_vx, s_vy, H_goal, nem_mode, th1, th2, param);
            else if (ac == 1) s_vt = 0.0f;
            else if (ac == 2) s_vt = th1;
            else if (ac == 3) s_vt = -th1;
            else              s_vt = 0.78539816f;
        }
        __syncthreads();

        // Save current z into s_hist[0] / reuse z_try? Wait: save z in g_try (not needed before L-BFGS) -> NO, use z_best?
        // Save z into s_thtgt? No, D <= 3073! Copy z -> y_hist[0] (size >= D!) temporarily!
        for (int d = tid; d < D; d += blockDim.x) z_try[d] = z[d];
        __syncthreads();
        // Backup z into out_pose_all? No, let's keep backup in s_x/s_y/s_t? No, L-BFGS overwrites s_x!
        // Use z_best if E_cur==E_best? Better: copy z into z_try, run L-BFGS on z? No, L-BFGS overwrites z_try!
        // Simple & exact: run hop from z_best on every 5th hop, else from z; save z into out_pose_all[b*3n..b*3n+D] temporarily!
        float* z_bak = out_pose_all + (size_t)b * (3 * n);
        for (int d = tid; d < D; d += blockDim.x) {
            float v = (hop % 6 == 5) ? z_best[d] : z[d];
            z_bak[d] = v;
            z[d] = v;
        }
        __syncthreads();
        if (tid == 0) {
            z[3 * pk + 0] = s_vx;
            z[3 * pk + 1] = s_vy;
            z[3 * pk + 2] = s_vt;
        }
        __syncthreads();

        // 3d) Short L_p melt (q=1.24, 20 iters) + Exact Hard-Min SAT L-BFGS (50 iters)!
        float E_hop = 1e9f, mv_hop = 1e9f;
        run_eq_lbfgs(n, K, D, sym, has_cen, H_goal, z, z_try, g, g_try, dir, q_vec, s_hist, y_hist,
                     s_x, s_y, s_t, s_c, s_s, s_gx, s_gy, s_gt, s_thtgt, s_red, s_rho, s_alpha,
                     nbr, ncnt, 1.24f, 45.0f, 3.8f, 0.03f, nem_mode, th1, th2, param, 0, 20, E_hop, mv_hop);
        run_eq_lbfgs(n, K, D, sym, has_cen, H_goal, z, z_try, g, g_try, dir, q_vec, s_hist, y_hist,
                     s_x, s_y, s_t, s_c, s_s, s_gx, s_gy, s_gt, s_thtgt, s_red, s_rho, s_alpha,
                     nbr, ncnt, 1.0f, 55.0f, 4.5f, 0.0f, 0, th1, th2, param, 1, 52, E_hop, mv_hop);

        if (tid == 0) {
            int acc = (E_hop < E_cur);
            if (!acc) {
                float T_h = 0.04f * fmaxf(E_best, 1e-6f);
                acc = (lp_u01(s_rng) < expf(-(E_hop - E_cur) / T_h));
            }
            s_accept = acc;
        }
        __syncthreads();

        if (E_hop < E_best || (fabsf(E_hop - E_best) < 1e-9f && mv_hop < mv_best)) {
            E_best = E_hop; mv_best = mv_hop;
            for (int d = tid; d < D; d += blockDim.x) z_best[d] = z[d];
        }
        if (s_accept) {
            E_cur = E_hop; mv_cur = mv_hop;
        } else {
            for (int d = tid; d < D; d += blockDim.x) z[d] = z_bak[d];
        }
        __syncthreads();
    }

    // Write expanded final best pose + exact nbad count!
    expand_orbits_smem(n, K, sym, has_cen, z_best, s_x, s_y, s_t, s_c, s_s);
    rebuild_neighbors(n, s_x, s_y, nbr, ncnt, 2.10f);
    int bad_loc = 0;
    float* op = out_pose_all + (size_t)b * (3 * n);
    for (int i = tid; i < n; i += blockDim.x) {
        float xi = s_x[i], yi = s_y[i], ti = s_t[i], ci = s_c[i], si = s_s[i];
        op[3 * i + 0] = xi;
        op[3 * i + 1] = yi;
        op[3 * i + 2] = ti;
        float r = 0.5f * (fabsf(ci) + fabsf(si));
        float st = fmaxf(fmaxf(xi + r - H_goal, -xi + r - H_goal), fmaxf(yi + r - H_goal, -yi + r - H_goal));
        int deg = (int)ncnt[i];
        const short* my_nb = nbr + i * MAX_NBR;
        for (int m = 0; m < deg; ++m) {
            int j = (int)my_nb[m];
            float dx = xi - s_x[j], dy = yi - s_y[j];
            float cj = s_c[j], sj = s_s[j];
            float rad4 = 0.5f * (1.0f + fabsf(ci * cj + si * sj) + fabsf(si * cj - ci * sj));
            float sep = fmaxf(fmaxf(fabsf(dx * ci + dy * si), fabsf(-dx * si + dy * ci)),
                              fmaxf(fabsf(dx * cj + dy * sj), fabsf(-dx * sj + dy * cj)));
            float ov = rad4 - sep;
            if (ov > st) st = ov;
        }
        if (st > 1e-4f) bad_loc++;
    }
    float bad_tot = blk_sum((float)bad_loc, s_red, tid, nwarps);
    if (tid == 0) {
        out_E[b] = E_best;
        out_ov[b] = mv_best;
        out_nbad[b] = (int)(bad_tot + 0.5f);
    }
}
