// Gen 47 Homotopy Superweapon: Minkowski Rounded-Square Homotopy (r: 0.16 -> 0.08 -> 0.03 -> 0.005 -> 0)
// Batched FP32 L-BFGS (m=6) on RTX 5090 (B=512 concurrent restarts across 170 SMs!).
//
// Physics: A rounded unit square of corner radius r in [0, 0.22] is the Minkowski sum of an inner
// core square [-h, h]^2 (h = 0.5 - r) and a disk of radius r.
// At r = 0.16, sharp corners become smooth arcs -> ZERO rotational corner-locking!
// Squares glide past each other like polished marbles from cold random/archetype starts into
// optimal monocrystalline 26.6 deg L-bends, C4 Swiss-crosses, 26.5 deg diagonal ribbons, and
// 3-orientation curved arches, then anneal r -> 0 and hand off to exact sharp FP64 ALM-LBFGS!

#define MAX_N 1024
#define MAX_NBR 28
#define H_LBFGS_M 6

__device__ __forceinline__ float h_block_sum(float val, float* s_red, int tid, int nwarps) {
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);
    if (lane == 0) s_red[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nwarps) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffff, tot, off);
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float h_block_max(float val, float* s_red, int tid, int nwarps) {
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffff, val, off);
        if (o > val) val = o;
    }
    if (lane == 0) s_red[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float mx = (lane < nwarps) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xffffffff, mx, off);
            if (o > mx) mx = o;
        }
        if (lane == 0) s_red[0] = mx;
    }
    __syncthreads();
    return s_red[0];
}

// Smooth C1 rounded-corner disk (radius r) vs rounded-square core [-h, h]^2 (radius r -> contact 2*r)
// Evaluates pair force on corner k of B (at world offset (px, py) from A's center) against square A (angle cA, sA)
// Returns 0.5 * pen^2 and outputs world gradient wrt (x_B - x_A, y_B - y_A) = dE/d(px, py)
__device__ __forceinline__ float rounded_point_vs_square(
    float px, float py, float cA, float sA,
    float h, float two_r,
    float& gpx, float& gpy)
{
    // Local coordinates of corner disk center in A's frame
    float u =  px * cA + py * sA;
    float v = -px * sA + py * cA;
    float au = fabsf(u), av = fabsf(v);
    float qu = fmaxf(0.0f, au - h);
    float qv = fmaxf(0.0f, av - h);

    if (qu > 0.0f || qv > 0.0f) {
        float d2 = qu * qu + qv * qv;
        if (d2 >= two_r * two_r) { gpx = 0.0f; gpy = 0.0f; return 0.0f; }
        float d = sqrtf(d2 + 1e-12f);
        float pen = two_r - d;
        // d(0.5*pen^2)/du = -pen * (qu/d) * sign(u)
        float invd = -pen / d;
        float gu = (qu > 0.0f) ? (invd * qu * copysignf(1.0f, u)) : 0.0f;
        float gv = (qv > 0.0f) ? (invd * qv * copysignf(1.0f, v)) : 0.0f;
        gpx = gu * cA - gv * sA;
        gpy = gu * sA + gv * cA;
        return 0.5f * pen * pen;
    } else {
        // Inside inner core [-h, h]^2: push toward nearest core face smoothly
        float du = h - au;
        float dv = h - av;
        if (du <= dv) {
            float pen = two_r + du;
            float gu = -pen * copysignf(1.0f, u);
            gpx = gu * cA;
            gpy = gu * sA;
            return 0.5f * pen * pen;
        } else {
            float pen = two_r + dv;
            float gv = -pen * copysignf(1.0f, v);
            gpx = -gv * sA;
            gpy =  gv * cA;
            return 0.5f * pen * pen;
        }
    }
}

__device__ void eval_rounded_obj_grad(
    int n,
    const float* __restrict__ z,       // [3n+3]: x, y, a, ox, oy, L
    float* __restrict__ grad,          // [3n+3]
    float* __restrict__ s_x,
    float* __restrict__ s_y,
    float* __restrict__ s_c,
    float* __restrict__ s_s,
    float* __restrict__ s_red,
    const short* __restrict__ nbr_all, // [n * MAX_NBR]
    const unsigned char* __restrict__ nbr_cnt,
    float r_corner,
    float pen_w,
    float L_weight,
    float nem_w,
    float th_dom,
    int nem_mode,
    float& f_out)
{
    int i = threadIdx.x;
    int nwarps = (blockDim.x + 31) >> 5;

    float ox = z[3 * n];
    float oy = z[3 * n + 1];
    float L  = z[3 * n + 2];
    float H_in = 0.5f * L - r_corner;
    float h = 0.5f - r_corner;
    float two_r = 2.0f * r_corner;

    float xi = 0.0f, yi = 0.0f, ai = 0.0f, ci = 1.0f, si = 0.0f;
    if (i < n) {
        xi = z[i];
        yi = z[n + i];
        ai = z[2 * n + i];
        sincosf(ai, &si, &ci);
        s_x[i] = xi; s_y[i] = yi; s_c[i] = ci; s_s[i] = si;
    }
    __syncthreads();

    float gx = 0.0f, gy = 0.0f, ga = 0.0f;
    float gox_loc = 0.0f, goy_loc = 0.0f, gL_loc = 0.0f;
    float f_loc = 0.0f;

    if (i < n) {
        // 4 corner disk centers of square i at (+-h, +-h) in local frame
        float r0x = h * (ci - si), r0y = h * (si + ci);
        float r1x = h * (-ci - si), r1y = h * (-si + ci);
        float rx[4] = {r0x, r1x, -r0x, -r1x};
        float ry[4] = {r0y, r1y, -r0y, -r1y};

        // 1) Rounded-Square Wall Constraints: corner disk (cx, cy) inside [ox - H_in, ox + H_in]
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float cx = xi + rx[k];
            float cy = yi + ry[k];
            float wxp = fmaxf(0.0f, (cx - ox) - H_in);
            float wxm = fmaxf(0.0f, (ox - cx) - H_in);
            float wyp = fmaxf(0.0f, (cy - oy) - H_in);
            float wym = fmaxf(0.0f, (oy - cy) - H_in);

            f_loc += 0.5f * pen_w * (wxp*wxp + wxm*wxm + wyp*wyp + wym*wym);
            float dcx = pen_w * (wxp - wxm);
            float dcy = pen_w * (wyp - wym);
            gx += dcx;
            gy += dcy;
            ga += -dcx * ry[k] + dcy * rx[k];
            gox_loc -= dcx;
            goy_loc -= dcy;
            gL_loc  -= 0.5f * pen_w * (wxp + wxm + wyp + wym);
        }

        // 2) Optional soft nematic guidance (smooth rational-angle well!)
        if (nem_w > 0.0f && nem_mode > 0) {
            float a = ai - 1.57079633f * floorf((ai + 0.78539816f) * 0.63661977f);
            float best_d = fabsf(a);
            float best_t = 0.0f;
            if (nem_mode == 1) {
                float d1 = fabsf(a - th_dom);
                if (d1 < best_d) { best_d = d1; best_t = th_dom; }
            } else if (nem_mode == 2) {
                float d1 = fabsf(a - th_dom), d2 = fabsf(a + th_dom);
                if (d1 < best_d) { best_d = d1; best_t = th_dom; }
                if (d2 < best_d) { best_d = d2; best_t = -th_dom; }
            } else {
                best_t = th_dom;
                best_d = fabsf(a - th_dom);
            }
            float diff = a - best_t;
            f_loc += 0.5f * nem_w * diff * diff;
            ga += nem_w * diff;
        }

        // 3) Symmetric Rounded-Corner Pairwise Interactions (both i-corners-vs-j AND j-corners-vs-i!)
        // Symmetric summation guarantees exact Newton's 3rd law and C1 smoothness with zero atomics!
        int deg = (int)nbr_cnt[i];
        const short* my_nbr = nbr_all + i * MAX_NBR;
        for (int m = 0; m < deg; ++m) {
            int j = (int)my_nbr[m];
            float xj = s_x[j], yj = s_y[j], cj = s_c[j], sj = s_s[j];
            float ddx = xi - xj, ddy = yi - yj;
            if (ddx * ddx + ddy * ddy > 2.15f) continue;

            // (a) i's 4 rounded corner disks against square j
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float px = (xi + rx[k]) - xj;
                float py = (yi + ry[k]) - yj;
                float gpx, gpy;
                float e = rounded_point_vs_square(px, py, cj, sj, h, two_r, gpx, gpy);
                if (e > 0.0f) {
                    if (i < j) f_loc += 0.5f * pen_w * e;
                    float fx = 0.5f * pen_w * gpx;
                    float fy = 0.5f * pen_w * gpy;
                    gx += fx;
                    gy += fy;
                    ga += -fx * ry[k] + fy * rx[k];
                }
            }

            // (b) j's 4 rounded corner disks against square i (exact reaction on square i!)
            float q0x = h * (cj - sj), q0y = h * (sj + cj);
            float q1x = h * (-cj - sj), q1y = h * (-sj + cj);
            float qx[4] = {q0x, q1x, -q0x, -q1x};
            float qy[4] = {q0y, q1y, -q0y, -q1y};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float px = (xj + qx[k]) - xi;
                float py = (yj + qy[k]) - yi;
                float gpx, gpy;
                float e = rounded_point_vs_square(px, py, ci, si, h, two_r, gpx, gpy);
                if (e > 0.0f) {
                    if (i < j) f_loc += 0.5f * pen_w * e;
                    // Reaction on square i: d(px,py)/d(xi,yi) = -I, and rotating A by +da rotates (px,py) by -da!
                    // d(u,v)/da_i = (v, -u) -> torque on i = -(gpx * (-py) + gpy * px) = gpx * py - gpy * px
                    float fx = -0.5f * pen_w * gpx;
                    float fy = -0.5f * pen_w * gpy;
                    gx += fx;
                    gy += fy;
                    ga += 0.5f * pen_w * (gpx * py - gpy * px);
                }
            }
        }

        grad[i]         = gx;
        grad[n + i]     = gy;
        grad[2 * n + i] = ga;
    }

    float f_tot = h_block_sum(f_loc, s_red, i, nwarps) + L_weight * L;
    float gox   = h_block_sum(gox_loc, s_red, i, nwarps);
    float goy   = h_block_sum(goy_loc, s_red, i, nwarps);
    float gL    = h_block_sum(gL_loc, s_red, i, nwarps) + L_weight;
    if (i == 0) {
        grad[3 * n]     = gox;
        grad[3 * n + 1] = goy;
        grad[3 * n + 2] = gL;
    }
    __syncthreads();
    f_out = f_tot;
}

extern "C" __global__ void rounded_homotopy_lbfgs_f32(
    int B, int n, int D,
    float* z_all, float* z_try_all, float* g_all, float* g_try_all,
    float* dir_all, float* q_all, float* s_hist_all, float* y_hist_all,
    short* nbr_all, unsigned char* nbr_cnt_all,
    const float* r_stages,     // [n_stages] corner radii e.g. {0.16, 0.09, 0.04, 0.012, 0.002}
    const float* pw_stages,    // [n_stages] penalty weights e.g. {60, 180, 600, 2000, 8000}
    const float* nw_stages,    // [n_stages] nematic weights fading to 0
    const float* th_all,       // [B]
    const int*   nm_all,       // [B]
    int n_stages, int steps_per_stage,
    float L_weight,
    float* out_L)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int nwarps = (blockDim.x + 31) >> 5;

    float* z     = z_all + (size_t)b * D;
    float* z_try = z_try_all + (size_t)b * D;
    float* g     = g_all + (size_t)b * D;
    float* g_try = g_try_all + (size_t)b * D;
    float* dir   = dir_all + (size_t)b * D;
    float* q_vec = q_all + (size_t)b * D;
    float* s_hist = s_hist_all + (size_t)b * H_LBFGS_M * D;
    float* y_hist = y_hist_all + (size_t)b * H_LBFGS_M * D;
    short* my_nbr = nbr_all + (size_t)b * n * MAX_NBR;
    unsigned char* my_ncnt = nbr_cnt_all + (size_t)b * n;

    float th_dom = th_all[b];
    int nem_mode = nm_all[b];

    __shared__ float s_x[MAX_N];
    __shared__ float s_y[MAX_N];
    __shared__ float s_c[MAX_N];
    __shared__ float s_s[MAX_N];
    __shared__ float s_red[32];
    __shared__ float s_rho[H_LBFGS_M];
    __shared__ float s_alpha[H_LBFGS_M];

    for (int st = 0; st < n_stages; ++st) {
        float rc = r_stages[st];
        float pw = pw_stages[st];
        float nw = nw_stages[st];
        int hist_cnt = 0, hist_pos = 0;
        float gamma_k = 1.0f / fmaxf(1.0f, pw);
        float f_cur = 0.0f;

        for (int it = 0; it < steps_per_stage; ++it) {
            // Rebuild Verlet neighbor list every 18 L-BFGS steps
            if ((it % 18) == 0) {
                if (tid < n) { s_x[tid] = z[tid]; s_y[tid] = z[n + tid]; }
                __syncthreads();
                if (tid < n) {
                    float xi = s_x[tid], yi = s_y[tid];
                    int cnt = 0;
                    short* dst = my_nbr + tid * MAX_NBR;
                    for (int j = 0; j < n; ++j) {
                        if (j == tid) continue;
                        float dx = xi - s_x[j], dy = yi - s_y[j];
                        if (dx * dx + dy * dy < 3.2f && cnt < MAX_NBR) dst[cnt++] = (short)j;
                    }
                    my_ncnt[tid] = (unsigned char)cnt;
                }
                __syncthreads();
                if (it == 0) {
                    eval_rounded_obj_grad(n, z, g, s_x, s_y, s_c, s_s, s_red, my_nbr, my_ncnt,
                                          rc, pw, L_weight, nw, th_dom, nem_mode, f_cur);
                }
            }

            float g2_loc = 0.0f;
            for (int k = tid; k < D; k += blockDim.x) { float gk = g[k]; g2_loc += gk * gk; q_vec[k] = gk; }
            if (h_block_sum(g2_loc, s_red, tid, nwarps) < 1e-18f) break;

            for (int h = 0; h < hist_cnt; ++h) {
                int idx = (hist_pos - 1 - h + H_LBFGS_M) % H_LBFGS_M;
                const float* sh = s_hist + idx * D;
                const float* yh = y_hist + idx * D;
                float dot = 0.0f;
                for (int k = tid; k < D; k += blockDim.x) dot += sh[k] * q_vec[k];
                float alpha = s_rho[idx] * h_block_sum(dot, s_red, tid, nwarps);
                if (tid == 0) s_alpha[idx] = alpha;
                __syncthreads();
                for (int k = tid; k < D; k += blockDim.x) q_vec[k] -= alpha * yh[k];
                __syncthreads();
            }
            for (int k = tid; k < D; k += blockDim.x) {
                float ds = (k < 2 * n) ? 1.0f : ((k < 3 * n) ? 2.0f : (1.0f / (float)(n > 16 ? n : 16)));
                dir[k] = gamma_k * ds * q_vec[k];
            }
            __syncthreads();
            for (int h = hist_cnt - 1; h >= 0; --h) {
                int idx = (hist_pos - 1 - h + H_LBFGS_M) % H_LBFGS_M;
                const float* sh = s_hist + idx * D;
                const float* yh = y_hist + idx * D;
                float dot = 0.0f;
                for (int k = tid; k < D; k += blockDim.x) dot += yh[k] * dir[k];
                float diff = s_alpha[idx] - s_rho[idx] * h_block_sum(dot, s_red, tid, nwarps);
                for (int k = tid; k < D; k += blockDim.x) dir[k] += sh[k] * diff;
                __syncthreads();
            }

            float gd_loc = 0.0f, dmax_loc = 0.0f;
            for (int k = tid; k < D; k += blockDim.x) {
                float dk = -dir[k];
                dir[k] = dk;
                gd_loc += g[k] * dk;
                float ad = fabsf(dk);
                if (ad > dmax_loc) dmax_loc = ad;
            }
            float gd = h_block_sum(gd_loc, s_red, tid, nwarps);
            float dmax = h_block_max(dmax_loc, s_red, tid, nwarps);
            if (gd >= 0.0f || !isfinite(gd) || dmax <= 0.0f) {
                hist_cnt = 0;
                gd_loc = 0.0f; dmax_loc = 0.0f;
                float sc = 1.0f / fmaxf(1.0f, pw);
                for (int k = tid; k < D; k += blockDim.x) {
                    float dk = -sc * g[k];
                    dir[k] = dk;
                    gd_loc += g[k] * dk;
                    float ad = fabsf(dk);
                    if (ad > dmax_loc) dmax_loc = ad;
                }
                gd = h_block_sum(gd_loc, s_red, tid, nwarps);
                dmax = h_block_max(dmax_loc, s_red, tid, nwarps);
                if (gd >= 0.0f || dmax <= 0.0f) break;
            }

            float step = (dmax > 0.20f) ? (0.20f / dmax) : 1.0f;
            int accepted = 0;
            float f_try = f_cur;
            for (int ls = 0; ls < 10; ++ls) {
                for (int k = tid; k < D; k += blockDim.x) z_try[k] = z[k] + step * dir[k];
                __syncthreads();
                eval_rounded_obj_grad(n, z_try, g_try, s_x, s_y, s_c, s_s, s_red, my_nbr, my_ncnt,
                                      rc, pw, L_weight, nw, th_dom, nem_mode, f_try);
                if (isfinite(f_try) && f_try <= f_cur + 1e-4f * step * gd) {
                    accepted = 1;
                    break;
                }
                step *= 0.45f;
            }
            if (!accepted) {
                if (hist_cnt > 0) { hist_cnt = 0; continue; }
                break;
            }

            float sy_loc = 0.0f, yy_loc = 0.0f;
            float* sh = s_hist + hist_pos * D;
            float* yh = y_hist + hist_pos * D;
            for (int k = tid; k < D; k += blockDim.x) {
                float sk = z_try[k] - z[k];
                float yk = g_try[k] - g[k];
                sh[k] = sk; yh[k] = yk;
                z[k] = z_try[k]; g[k] = g_try[k];
                sy_loc += sk * yk; yy_loc += yk * yk;
            }
            float sy = h_block_sum(sy_loc, s_red, tid, nwarps);
            float yy = h_block_sum(yy_loc, s_red, tid, nwarps);
            f_cur = f_try;
            if (sy > 1e-18f * sqrtf(yy) && yy > 1e-24f && isfinite(sy) && isfinite(yy)) {
                if (tid == 0) s_rho[hist_pos] = 1.0f / sy;
                hist_pos = (hist_pos + 1) % H_LBFGS_M;
                if (hist_cnt < H_LBFGS_M) hist_cnt++;
                gamma_k = fminf(10.0f, fmaxf(1e-8f, sy / yy));
            }
            __syncthreads();
        }
    }
    if (tid == 0) out_L[b] = z[3 * n + 2];
}
