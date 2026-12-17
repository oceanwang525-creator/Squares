// Gen 47 P1: Batched Kink-Free 4-Corner PHR Augmented Lagrangian L-BFGS (FP32 + FP64)
// Designed for RTX 5090 (170 SMs, 100 KB smem/SM, 96 MB L2) via NVRTC (strict IEEE, NO --use_fast_math).
//
// Each block optimizes one packing of n <= 1000 unit squares with variables:
//   z[0..n-1]       = x_i
//   z[n..2n-1]      = y_i
//   z[2n..3n-1]     = a_i (angle in radians)
//   z[3n]           = ox  (box center x)
//   z[3n+1]         = oy  (box center y)
//   z[3n+2]         = L   (square side length; half-side H = 0.5*L)
//
// Zero-atomic exact gradients: each undirected edge e=(i,j) has a frozen SAT owner & face normal
// within each outer ALM iteration, making every constraint g_c(z) >= 0 C^inf-smooth inside L-BFGS!
// Both endpoints read the same edge multiplier lam_e[4] -> exact Newton's 3rd law, bitwise deterministic.

#define MAX_N 1024
#define MAX_DEG 24
#define LBFGS_M 8

// Edge layout (per block, strided by E_max):
//   edge_ij[e]  = (i << 16) | j          (i < j)
//   edge_meta[e]= (owner_is_i << 2) | face_id   (face_id in 0..3: 0:+u, 1:+v, 2:-u, 3:-v of owner)
//   edge_lam[e*4 + k] = multiplier for corner k of non-owner square

template <typename REAL>
__device__ __forceinline__ void corner_offsets(REAL c, REAL s, REAL rx[4], REAL ry[4]) {
    REAL r0x = (REAL)0.5 * (c - s);
    REAL r0y = (REAL)0.5 * (s + c);
    REAL r1x = (REAL)0.5 * (-c - s);
    REAL r1y = (REAL)0.5 * (-s + c);
    rx[0] = r0x;  ry[0] = r0y;
    rx[1] = r1x;  ry[1] = r1y;
    rx[2] = -r0x; ry[2] = -r0y;
    rx[3] = -r1x; ry[3] = -r1y;
}

template <typename REAL>
__device__ __forceinline__ void face_normal(REAL c, REAL s, int face_id, REAL& nx, REAL& ny) {
    // 0: (+c, +s), 1: (-s, +c), 2: (-c, -s), 3: (+s, -c)
    if (face_id == 0)      { nx =  c; ny =  s; }
    else if (face_id == 1) { nx = -s; ny =  c; }
    else if (face_id == 2) { nx = -c; ny = -s; }
    else                   { nx =  s; ny = -c; }
}

template <typename REAL>
__device__ __forceinline__ REAL block_sum(REAL val, REAL* s_red, int tid, int nwarps) {
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, off);
    }
    if (lane == 0) s_red[warp] = val;
    __syncthreads();
    REAL tot = (REAL)0;
    if (warp == 0) {
        tot = (lane < nwarps) ? s_red[lane] : (REAL)0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xffffffff, tot, off);
        }
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();
    return s_red[0];
}

template <typename REAL>
__device__ __forceinline__ REAL block_max(REAL val, REAL* s_red, int tid, int nwarps) {
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        REAL o = __shfl_down_sync(0xffffffff, val, off);
        if (o > val) val = o;
    }
    if (lane == 0) s_red[warp] = val;
    __syncthreads();
    REAL mx = (REAL)0;
    if (warp == 0) {
        mx = (lane < nwarps) ? s_red[lane] : (REAL)0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            REAL o = __shfl_down_sync(0xffffffff, mx, off);
            if (o > mx) mx = o;
        }
        if (lane == 0) s_red[0] = mx;
    }
    __syncthreads();
    return s_red[0];
}

// Compute exact SAT owner + face normal pointing from owner toward non-owner (for i < j)
template <typename REAL>
__device__ __forceinline__ int compute_sat_meta(
    REAL xi, REAL yi, REAL ci, REAL si,
    REAL xj, REAL yj, REAL cj, REAL sj,
    REAL& sat_gap_out)
{
    REAL dx = xj - xi;
    REAL dy = yj - yi;
    // Projections of (j - i) onto i's axes and (i - j) onto j's axes
    REAL ui =  dx * ci + dy * si;
    REAL vi = -dx * si + dy * ci;
    REAL uj = -(dx * cj + dy * sj);
    REAL vj = -(-dx * sj + dy * cj);

    REAL aui = fabs(ui), avi = fabs(vi);
    REAL auj = fabs(uj), avj = fabs(vj);
    REAL mi = (aui >= avi) ? aui : avi;
    REAL mj = (auj >= avj) ? auj : avj;

    REAL ac = fabs(ci * cj + si * sj);
    REAL as = fabs(si * cj - ci * sj);
    REAL ext = (REAL)0.5 * ((REAL)1.0 + ac + as);
    REAL sep = (mi >= mj) ? mi : mj;
    sat_gap_out = sep - ext;

    int owner_is_i = (mi >= mj) ? 1 : 0;
    int face_id;
    if (owner_is_i) {
        if (aui >= avi) face_id = (ui >= (REAL)0) ? 0 : 2;
        else            face_id = (vi >= (REAL)0) ? 1 : 3;
    } else {
        if (auj >= avj) face_id = (uj >= (REAL)0) ? 0 : 2;
        else            face_id = (vj >= (REAL)0) ? 1 : 3;
    }
    return (owner_is_i << 2) | face_id;
}

template <typename REAL>
__device__ void eval_alm_obj_grad(
    int n,
    const REAL* __restrict__ z,         // [3n+3]
    REAL* __restrict__ grad,            // [3n+3]
    REAL* __restrict__ s_x,             // [n]
    REAL* __restrict__ s_y,             // [n]
    REAL* __restrict__ s_c,             // [n]
    REAL* __restrict__ s_s,             // [n]
    REAL* __restrict__ s_red,           // [32]
    const int* __restrict__ adj_edge,   // [n * MAX_DEG]
    const unsigned char* __restrict__ adj_cnt, // [n]
    const int* __restrict__ edge_ij,    // [E_max]
    const unsigned char* __restrict__ edge_meta, // [E_max]
    const REAL* __restrict__ edge_lam,  // [E_max * 4]
    const REAL* __restrict__ wall_lam,  // [n * 16]
    REAL rho,
    REAL L_weight,
    REAL& f_out,
    REAL& max_viol_out,
    int update_multipliers,
    REAL* __restrict__ edge_lam_wr,
    REAL* __restrict__ wall_lam_wr)
{
    int tid = threadIdx.x;
    int nwarps = (blockDim.x + 31) >> 5;

    REAL ox = z[3 * n];
    REAL oy = z[3 * n + 1];
    REAL L  = z[3 * n + 2];
    REAL H  = (REAL)0.5 * L;
    REAL inv_2rho = (REAL)0.5 / rho;

    for (int i = tid; i < n; i += blockDim.x) {
        REAL xi = z[i];
        REAL yi = z[n + i];
        REAL ai = z[2 * n + i];
        REAL ci = cos(ai);
        REAL si = sin(ai);
        s_x[i] = xi;
        s_y[i] = yi;
        s_c[i] = ci;
        s_s[i] = si;
    }
    __syncthreads();

    REAL gox_loc = (REAL)0, goy_loc = (REAL)0, gL_loc = (REAL)0;
    REAL f_loc = (REAL)0;
    REAL mv_loc = (REAL)0;

    for (int i = tid; i < n; i += blockDim.x) {
        REAL xi = s_x[i], yi = s_y[i], ci = s_c[i], si = s_s[i];
        REAL gx = (REAL)0, gy = (REAL)0, ga = (REAL)0;
        REAL rx[4], ry[4];
        corner_offsets(ci, si, rx, ry);

        // 1) 16 Exact 4-Corner Wall Constraints per square
        const REAL* wl = wall_lam + i * 16;
        REAL* wl_wr = update_multipliers ? (wall_lam_wr + i * 16) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            REAL cx = xi + rx[k];
            REAL cy = yi + ry[k];
            REAL g0 = (ox + H) - cx; // right wall
            REAL g1 = cx - (ox - H); // left wall
            REAL g2 = (oy + H) - cy; // top wall
            REAL g3 = cy - (oy - H); // bottom wall

            if (-g0 > mv_loc) mv_loc = -g0;
            if (-g1 > mv_loc) mv_loc = -g1;
            if (-g2 > mv_loc) mv_loc = -g2;
            if (-g3 > mv_loc) mv_loc = -g3;

            int base = k * 4;
            REAL l0 = wl[base + 0], l1 = wl[base + 1], l2 = wl[base + 2], l3 = wl[base + 3];
            REAL w0 = l0 - rho * g0; if (w0 < (REAL)0) w0 = (REAL)0;
            REAL w1 = l1 - rho * g1; if (w1 < (REAL)0) w1 = (REAL)0;
            REAL w2 = l2 - rho * g2; if (w2 < (REAL)0) w2 = (REAL)0;
            REAL w3 = l3 - rho * g3; if (w3 < (REAL)0) w3 = (REAL)0;

            f_loc += inv_2rho * ((w0*w0 - l0*l0) + (w1*w1 - l1*l1) + (w2*w2 - l2*l2) + (w3*w3 - l3*l3));

            // grad phi = -w * grad g
            gx += w0 - w1;
            gy += w2 - w3;
            ga += (w1 - w0) * ry[k] + (w2 - w3) * rx[k];
            gox_loc += w1 - w0;
            goy_loc += w3 - w2;
            gL_loc  += -(REAL)0.5 * (w0 + w1 + w2 + w3);

            if (update_multipliers) {
                wl_wr[base + 0] = w0;
                wl_wr[base + 1] = w1;
                wl_wr[base + 2] = w2;
                wl_wr[base + 3] = w3;
            }
        }

        // 2) Incident Pairwise SAT-Owner 4-Corner Constraints (zero atomics!)
        int deg = (int)adj_cnt[i];
        const int* my_adj = adj_edge + i * MAX_DEG;
        for (int m = 0; m < deg; ++m) {
            int e = my_adj[m];
            int ij = edge_ij[e];
            int ei = ij >> 16;
            int ej = ij & 0xffff;
            int j = (ei == i) ? ej : ei;
            int i_is_lo = (ei == i) ? 1 : 0;

            unsigned char meta = edge_meta[e];
            int owner_is_lo = (meta >> 2) & 1;
            int face_id = meta & 3;
            int i_is_owner = (i_is_lo == owner_is_lo) ? 1 : 0;

            REAL xj = s_x[j], yj = s_y[j], cj = s_c[j], sj = s_s[j];
            const REAL* el = edge_lam + e * 4;
            REAL* el_wr = (update_multipliers && i_is_lo) ? (edge_lam_wr + e * 4) : nullptr;

            if (i_is_owner) {
                REAL nx, ny;
                face_normal(ci, si, face_id, nx, ny);
                REAL qx[4], qy[4];
                corner_offsets(cj, sj, qx, qy);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    REAL Dkx = xj + qx[k] - xi;
                    REAL Dky = yj + qy[k] - yi;
                    REAL gc = nx * Dkx + ny * Dky - (REAL)0.5;
                    REAL lk = el[k];
                    REAL wk = lk - rho * gc;
                    if (wk < (REAL)0) wk = (REAL)0;
                    if (i_is_lo) {
                        if (-gc > mv_loc) mv_loc = -gc;
                        f_loc += inv_2rho * (wk * wk - lk * lk);
                        if (el_wr) el_wr[k] = wk;
                    }
                    if (wk > (REAL)0) {
                        // grad g wrt owner (xi, yi, ai) = (-nx, -ny, nx*Dky - ny*Dkx)
                        gx += wk * nx;
                        gy += wk * ny;
                        ga -= wk * (nx * Dky - ny * Dkx);
                    }
                }
            } else {
                // j is owner, i is non-owner (corners rx[k], ry[k] belong to i)
                REAL nx, ny;
                face_normal(cj, sj, face_id, nx, ny);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    REAL Dkx = xi + rx[k] - xj;
                    REAL Dky = yi + ry[k] - yj;
                    REAL gc = nx * Dkx + ny * Dky - (REAL)0.5;
                    REAL lk = el[k];
                    REAL wk = lk - rho * gc;
                    if (wk < (REAL)0) wk = (REAL)0;
                    if (i_is_lo) {
                        if (-gc > mv_loc) mv_loc = -gc;
                        f_loc += inv_2rho * (wk * wk - lk * lk);
                        if (el_wr) el_wr[k] = wk;
                    }
                    if (wk > (REAL)0) {
                        // grad g wrt non-owner (xi, yi, ai) = (+nx, +ny, rx*ny - ry*nx)
                        gx -= wk * nx;
                        gy -= wk * ny;
                        ga -= wk * (rx[k] * ny - ry[k] * nx);
                    }
                }
            }
        }

        grad[i]         = gx;
        grad[n + i]     = gy;
        grad[2 * n + i] = ga;
    }

    REAL f_tot  = block_sum(f_loc, s_red, tid, nwarps) + L_weight * L;
    REAL gox    = block_sum(gox_loc, s_red, tid, nwarps);
    REAL goy    = block_sum(goy_loc, s_red, tid, nwarps);
    REAL gL     = block_sum(gL_loc, s_red, tid, nwarps) + L_weight;
    REAL mv_tot = block_max(mv_loc, s_red, tid, nwarps);

    if (tid == 0) {
        grad[3 * n]     = gox;
        grad[3 * n + 1] = goy;
        grad[3 * n + 2] = gL;
    }
    __syncthreads();
    f_out = f_tot;
    max_viol_out = mv_tot;
}

// Fast exact warm-start edge builder (fully strided for all n <= 1024, zero register bloat!)
template <typename REAL>
__device__ void rebuild_edges_warm(
    int n,
    const REAL* __restrict__ z,
    REAL* __restrict__ s_x,
    REAL* __restrict__ s_y,
    REAL* __restrict__ s_c,
    REAL* __restrict__ s_s,
    int E_max,
    int* __restrict__ edge_ij,
    unsigned char* __restrict__ edge_meta,
    REAL* __restrict__ edge_lam,
    int* __restrict__ prev_ij,
    unsigned char* __restrict__ prev_meta,
    REAL* __restrict__ prev_lam,
    int* __restrict__ adj_edge,
    unsigned char* __restrict__ adj_cnt,
    int* __restrict__ s_ecnt,
    int* __restrict__ s_deg,
    int prev_ecnt,
    REAL cutoff_d2)
{
    int tid = threadIdx.x;
    // Snapshot previous edges into prev_* buffers (zero per-thread register arrays!)
    for (int e = tid; e < prev_ecnt; e += blockDim.x) {
        prev_ij[e]   = edge_ij[e];
        prev_meta[e] = edge_meta[e];
        prev_lam[e * 4 + 0] = edge_lam[e * 4 + 0];
        prev_lam[e * 4 + 1] = edge_lam[e * 4 + 1];
        prev_lam[e * 4 + 2] = edge_lam[e * 4 + 2];
        prev_lam[e * 4 + 3] = edge_lam[e * 4 + 3];
    }
    for (int i = tid; i < n; i += blockDim.x) {
        s_x[i] = z[i];
        s_y[i] = z[n + i];
        REAL ai = z[2 * n + i];
        s_c[i] = cos(ai);
        s_s[i] = sin(ai);
        s_deg[i] = 0;
    }
    if (tid == 0) *s_ecnt = 0;
    __syncthreads();

    for (int i = tid; i < n; i += blockDim.x) {
        REAL xi = s_x[i], yi = s_y[i], ci = s_c[i], si = s_s[i];
        int old_deg = (prev_ecnt > 0) ? (int)adj_cnt[i] : 0;
        const int* old_adj = adj_edge + i * MAX_DEG;
        for (int j = i + 1; j < n; ++j) {
            REAL dx = xi - s_x[j];
            REAL dy = yi - s_y[j];
            if (dx * dx + dy * dy < cutoff_d2) {
                REAL gap;
                int meta = compute_sat_meta(xi, yi, ci, si, s_x[j], s_y[j], s_c[j], s_s[j], gap);
                if (gap < (REAL)0.24) {
                    int e = atomicAdd(s_ecnt, 1);
                    if (e < E_max) {
                        int key_ij = (i << 16) | j;
                        edge_ij[e]   = key_ij;
                        edge_meta[e] = (unsigned char)meta;
                        REAL l0 = (REAL)0, l1 = (REAL)0, l2 = (REAL)0, l3 = (REAL)0;
                        for (int m = 0; m < old_deg; ++m) {
                            int eo = old_adj[m];
                            if (eo < prev_ecnt && prev_ij[eo] == key_ij && prev_meta[eo] == (unsigned char)meta) {
                                l0 = prev_lam[eo * 4 + 0];
                                l1 = prev_lam[eo * 4 + 1];
                                l2 = prev_lam[eo * 4 + 2];
                                l3 = prev_lam[eo * 4 + 3];
                                break;
                            }
                        }
                        edge_lam[e * 4 + 0] = l0;
                        edge_lam[e * 4 + 1] = l1;
                        edge_lam[e * 4 + 2] = l2;
                        edge_lam[e * 4 + 3] = l3;
                    }
                }
            }
        }
    }
    __syncthreads();

    int ecnt = *s_ecnt;
    if (ecnt > E_max) {
        ecnt = E_max;
        if (tid == 0) *s_ecnt = E_max;
    }
    __syncthreads();

    for (int e = tid; e < ecnt; e += blockDim.x) {
        int ij = edge_ij[e];
        int ei = ij >> 16;
        int ej = ij & 0xffff;
        int p1 = atomicAdd(&s_deg[ei], 1);
        if (p1 < MAX_DEG) adj_edge[ei * MAX_DEG + p1] = e;
        int p2 = atomicAdd(&s_deg[ej], 1);
        if (p2 < MAX_DEG) adj_edge[ej * MAX_DEG + p2] = e;
    }
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) {
        int d = s_deg[i];
        adj_cnt[i] = (unsigned char)((d > MAX_DEG) ? MAX_DEG : d);
    }
    __syncthreads();
}

template <typename REAL>
__device__ __forceinline__ REAL diag_scale_fn(int idx, int n) {
    if (idx < 2 * n) return (REAL)1.0;
    if (idx < 3 * n) return (REAL)2.0;
    return (REAL)1.0 / (REAL)(n > 16 ? n : 16);
}

template <typename REAL>
__device__ void run_alm_lbfgs_block(
    int n, int D, int E_max,
    REAL* __restrict__ z,           // [D]
    REAL* __restrict__ z_try,       // [D]
    REAL* __restrict__ g,           // [D]
    REAL* __restrict__ g_try,       // [D]
    REAL* __restrict__ dir,         // [D]
    REAL* __restrict__ q_vec,       // [D]
    REAL* __restrict__ s_hist,      // [LBFGS_M * D]
    REAL* __restrict__ y_hist,      // [LBFGS_M * D]
    int* __restrict__ edge_ij,      // [E_max]
    unsigned char* __restrict__ edge_meta, // [E_max]
    REAL* __restrict__ edge_lam,    // [E_max * 4]
    int* __restrict__ prev_ij,      // [E_max]
    unsigned char* __restrict__ prev_meta, // [E_max]
    REAL* __restrict__ prev_lam,    // [E_max * 4]
    REAL* __restrict__ wall_lam,    // [n * 16]
    int* __restrict__ adj_edge,     // [n * MAX_DEG]
    unsigned char* __restrict__ adj_cnt, // [n]
    REAL rho0, REAL rho_mult, REAL rho_max,
    int outer_iters, int inner_iters,
    REAL L_weight,
    REAL* __restrict__ out_L,
    REAL* __restrict__ out_viol,
    int warm_start_lam)
{
    int tid = threadIdx.x;
    int nwarps = (blockDim.x + 31) >> 5;

    __shared__ REAL s_x[MAX_N];
    __shared__ REAL s_y[MAX_N];
    __shared__ REAL s_c[MAX_N];
    __shared__ REAL s_s[MAX_N];
    __shared__ REAL s_red[32];
    __shared__ int  s_deg[MAX_N];
    __shared__ int  s_ecnt;
    __shared__ REAL s_rho_hist[LBFGS_M];
    __shared__ REAL s_alpha_hist[LBFGS_M];

    if (!warm_start_lam) {
        for (int i = tid; i < n; i += blockDim.x) {
            REAL* wl = wall_lam + i * 16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) wl[k] = (REAL)0;
            adj_cnt[i] = 0;
        }
        if (tid == 0) s_ecnt = 0;
    } else {
        if (tid == 0) s_ecnt = 0;
        for (int i = tid; i < n; i += blockDim.x) adj_cnt[i] = 0;
    }
    __syncthreads();

    REAL rho = rho0;
    REAL f_cur = (REAL)0, mv_cur = (REAL)0;
    REAL prev_mv = (REAL)1e9;
    int prev_ecnt = 0;

    for (int outer = 0; outer < outer_iters; ++outer) {
        rebuild_edges_warm<REAL>(
            n, z, s_x, s_y, s_c, s_s,
            E_max, edge_ij, edge_meta, edge_lam,
            prev_ij, prev_meta, prev_lam,
            adj_edge, adj_cnt, &s_ecnt, s_deg,
            prev_ecnt, (REAL)2.25);
        prev_ecnt = s_ecnt;

        eval_alm_obj_grad<REAL>(
            n, z, g, s_x, s_y, s_c, s_s, s_red,
            adj_edge, adj_cnt, edge_ij, edge_meta, edge_lam, wall_lam,
            rho, L_weight, f_cur, mv_cur, 0, (REAL*)nullptr, (REAL*)nullptr);

        int hist_cnt = 0;
        int hist_pos = 0;
        REAL gamma_k = (REAL)1.0 / (rho > (REAL)1.0 ? rho : (REAL)1.0);

        for (int it = 0; it < inner_iters; ++it) {
            // Check gradient norm
            REAL g2_loc = (REAL)0;
            for (int k = tid; k < D; k += blockDim.x) {
                REAL gk = g[k];
                g2_loc += gk * gk;
                q_vec[k] = gk;
            }
            REAL g2 = block_sum(g2_loc, s_red, tid, nwarps);
            if (g2 < (REAL)1e-24) break;

            // L-BFGS Two-Loop Recursion
            for (int h = 0; h < hist_cnt; ++h) {
                int idx = (hist_pos - 1 - h + LBFGS_M) % LBFGS_M;
                const REAL* sh = s_hist + idx * D;
                const REAL* yh = y_hist + idx * D;
                REAL dot_loc = (REAL)0;
                for (int k = tid; k < D; k += blockDim.x) dot_loc += sh[k] * q_vec[k];
                REAL sq = block_sum(dot_loc, s_red, tid, nwarps);
                REAL alpha = s_rho_hist[idx] * sq;
                if (tid == 0) s_alpha_hist[idx] = alpha;
                __syncthreads();
                for (int k = tid; k < D; k += blockDim.x) q_vec[k] -= alpha * yh[k];
                __syncthreads();
            }

            for (int k = tid; k < D; k += blockDim.x) {
                dir[k] = gamma_k * diag_scale_fn<REAL>(k, n) * q_vec[k];
            }
            __syncthreads();

            for (int h = hist_cnt - 1; h >= 0; --h) {
                int idx = (hist_pos - 1 - h + LBFGS_M) % LBFGS_M;
                const REAL* sh = s_hist + idx * D;
                const REAL* yh = y_hist + idx * D;
                REAL dot_loc = (REAL)0;
                for (int k = tid; k < D; k += blockDim.x) dot_loc += yh[k] * dir[k];
                REAL yd = block_sum(dot_loc, s_red, tid, nwarps);
                REAL beta = s_rho_hist[idx] * yd;
                REAL diff = s_alpha_hist[idx] - beta;
                for (int k = tid; k < D; k += blockDim.x) dir[k] += sh[k] * diff;
                __syncthreads();
            }

            // Flip sign to descent direction and compute directional derivative g^T d
            REAL gd_loc = (REAL)0;
            REAL dmax_loc = (REAL)0;
            for (int k = tid; k < D; k += blockDim.x) {
                REAL dk = -dir[k];
                dir[k] = dk;
                gd_loc += g[k] * dk;
                REAL ad = fabs(dk);
                if (ad > dmax_loc) dmax_loc = ad;
            }
            REAL gd = block_sum(gd_loc, s_red, tid, nwarps);
            REAL dmax = block_max(dmax_loc, s_red, tid, nwarps);

            if (gd >= (REAL)0 || !isfinite(gd) || dmax <= (REAL)0) {
                // Reset L-BFGS history -> preconditioned steepest descent
                hist_cnt = 0;
                gd_loc = (REAL)0;
                dmax_loc = (REAL)0;
                REAL sc = (REAL)1.0 / (rho > (REAL)1.0 ? rho : (REAL)1.0);
                for (int k = tid; k < D; k += blockDim.x) {
                    REAL dk = -sc * diag_scale_fn<REAL>(k, n) * g[k];
                    dir[k] = dk;
                    gd_loc += g[k] * dk;
                    REAL ad = fabs(dk);
                    if (ad > dmax_loc) dmax_loc = ad;
                }
                gd = block_sum(gd_loc, s_red, tid, nwarps);
                dmax = block_max(dmax_loc, s_red, tid, nwarps);
                if (gd >= (REAL)0 || dmax <= (REAL)0) break;
            }

            // Cap initial step so no square jumps > 0.12 in a single line-search trial
            REAL step = (REAL)1.0;
            if (dmax > (REAL)0.12) step = (REAL)0.12 / dmax;

            int accepted = 0;
            REAL f_try = f_cur, mv_try = mv_cur;
            for (int ls = 0; ls < 12; ++ls) {
                for (int k = tid; k < D; k += blockDim.x) {
                    z_try[k] = z[k] + step * dir[k];
                }
                __syncthreads();

                eval_alm_obj_grad<REAL>(
                    n, z_try, g_try, s_x, s_y, s_c, s_s, s_red,
                    adj_edge, adj_cnt, edge_ij, edge_meta, edge_lam, wall_lam,
                    rho, L_weight, f_try, mv_try, 0, (REAL*)nullptr, (REAL*)nullptr);

                if (isfinite(f_try) && f_try <= f_cur + (REAL)1e-4 * step * gd) {
                    accepted = 1;
                    break;
                }
                step *= (REAL)0.45;
            }

            if (!accepted) {
                if (hist_cnt > 0) {
                    hist_cnt = 0;
                    continue;
                }
                break;
            }

            // Compute curvature pair (s, y) and accept z <- z_try
            REAL sy_loc = (REAL)0, yy_loc = (REAL)0;
            REAL* sh = s_hist + hist_pos * D;
            REAL* yh = y_hist + hist_pos * D;
            for (int k = tid; k < D; k += blockDim.x) {
                REAL sk = z_try[k] - z[k];
                REAL yk = g_try[k] - g[k];
                sh[k] = sk;
                yh[k] = yk;
                z[k]  = z_try[k];
                g[k]  = g_try[k];
                sy_loc += sk * yk;
                yy_loc += yk * yk;
            }
            REAL sy = block_sum(sy_loc, s_red, tid, nwarps);
            REAL yy = block_sum(yy_loc, s_red, tid, nwarps);
            f_cur = f_try;
            mv_cur = mv_try;

            if (sy > (REAL)1e-24 * sqrt(yy) && yy > (REAL)1e-30 && isfinite(sy) && isfinite(yy)) {
                if (tid == 0) s_rho_hist[hist_pos] = (REAL)1.0 / sy;
                hist_pos = (hist_pos + 1) % LBFGS_M;
                if (hist_cnt < LBFGS_M) hist_cnt++;
                gamma_k = sy / yy;
                if (gamma_k < (REAL)1e-12) gamma_k = (REAL)1e-12;
                if (gamma_k > (REAL)1e2)   gamma_k = (REAL)1e2;
            }
            __syncthreads();
        }

        // Exact PHR Multiplier Update at end of outer iteration
        eval_alm_obj_grad<REAL>(
            n, z, g, s_x, s_y, s_c, s_s, s_red,
            adj_edge, adj_cnt, edge_ij, edge_meta, edge_lam, wall_lam,
            rho, L_weight, f_cur, mv_cur, 1, edge_lam, wall_lam);

        // Adaptive penalty update (Birgin-Martinez-Raydan rule)
        if (mv_cur > (REAL)0.35 * prev_mv && mv_cur > (REAL)1e-11) {
            rho = rho * rho_mult;
            if (rho > rho_max) rho = rho_max;
        } else if (mv_cur > (REAL)1e-10) {
            // Mild escalation to drive residual overlap down cleanly
            rho = rho * sqrt(rho_mult);
            if (rho > rho_max) rho = rho_max;
        }
        prev_mv = mv_cur;
    }

    if (tid == 0) {
        *out_L = z[3 * n + 2];
        *out_viol = mv_cur;
    }
}

extern "C" __global__ void alm_lbfgs_f32(
    int B, int n, int D, int E_max,
    float* z_all, float* z_try_all, float* g_all, float* g_try_all,
    float* dir_all, float* q_all, float* s_hist_all, float* y_hist_all,
    int* edge_ij_all, unsigned char* edge_meta_all, float* edge_lam_all,
    int* prev_ij_all, unsigned char* prev_meta_all, float* prev_lam_all,
    float* wall_lam_all, int* adj_edge_all, unsigned char* adj_cnt_all,
    float rho0, float rho_mult, float rho_max,
    int outer_iters, int inner_iters, float L_weight,
    float* out_L, float* out_viol, int warm_start_lam)
{
    int b = blockIdx.x;
    if (b >= B) return;
    run_alm_lbfgs_block<float>(
        n, D, E_max,
        z_all + (size_t)b * D,
        z_try_all + (size_t)b * D,
        g_all + (size_t)b * D,
        g_try_all + (size_t)b * D,
        dir_all + (size_t)b * D,
        q_all + (size_t)b * D,
        s_hist_all + (size_t)b * LBFGS_M * D,
        y_hist_all + (size_t)b * LBFGS_M * D,
        edge_ij_all + (size_t)b * E_max,
        edge_meta_all + (size_t)b * E_max,
        edge_lam_all + (size_t)b * E_max * 4,
        prev_ij_all + (size_t)b * E_max,
        prev_meta_all + (size_t)b * E_max,
        prev_lam_all + (size_t)b * E_max * 4,
        wall_lam_all + (size_t)b * n * 16,
        adj_edge_all + (size_t)b * n * MAX_DEG,
        adj_cnt_all + (size_t)b * n,
        rho0, rho_mult, rho_max, outer_iters, inner_iters, L_weight,
        out_L + b, out_viol + b, warm_start_lam);
}

extern "C" __global__ void alm_lbfgs_f64(
    int B, int n, int D, int E_max,
    double* z_all, double* z_try_all, double* g_all, double* g_try_all,
    double* dir_all, double* q_all, double* s_hist_all, double* y_hist_all,
    int* edge_ij_all, unsigned char* edge_meta_all, double* edge_lam_all,
    int* prev_ij_all, unsigned char* prev_meta_all, double* prev_lam_all,
    double* wall_lam_all, int* adj_edge_all, unsigned char* adj_cnt_all,
    double rho0, double rho_mult, double rho_max,
    int outer_iters, int inner_iters, double L_weight,
    double* out_L, double* out_viol, int warm_start_lam)
{
    int b = blockIdx.x;
    if (b >= B) return;
    run_alm_lbfgs_block<double>(
        n, D, E_max,
        z_all + (size_t)b * D,
        z_try_all + (size_t)b * D,
        g_all + (size_t)b * D,
        g_try_all + (size_t)b * D,
        dir_all + (size_t)b * D,
        q_all + (size_t)b * D,
        s_hist_all + (size_t)b * LBFGS_M * D,
        y_hist_all + (size_t)b * LBFGS_M * D,
        edge_ij_all + (size_t)b * E_max,
        edge_meta_all + (size_t)b * E_max,
        edge_lam_all + (size_t)b * E_max * 4,
        prev_ij_all + (size_t)b * E_max,
        prev_meta_all + (size_t)b * E_max,
        prev_lam_all + (size_t)b * E_max * 4,
        wall_lam_all + (size_t)b * n * 16,
        adj_edge_all + (size_t)b * n * MAX_DEG,
        adj_cnt_all + (size_t)b * n,
        rho0, rho_mult, rho_max, outer_iters, inner_iters, L_weight,
        out_L + b, out_viol + b, warm_start_lam);
}
