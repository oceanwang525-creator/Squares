// GPU-Native Rectangular Brick Factory, Masked-Seam Warp-SA, and Exact FP64 varF Compression Kernels
// Compiled via NVRTC (sm_86/sm_89, strict IEEE arithmetic, NO --use_fast_math)

#define SA_MAX_SLOT 12

__device__ __forceinline__ unsigned int fg_xorshift32(unsigned int& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float fg_rand_u01(unsigned int& s) {
    return (float)(fg_xorshift32(s) >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float fg_pair_pen(
    float dx, float dy, float ci, float si, float cj, float sj)
{
    float u = fabsf(dx * ci + dy * si);
    float v = fabsf(dy * ci - dx * si);
    float w = fabsf(dx * cj + dy * sj);
    float z = fabsf(dy * cj - dx * sj);
    float m = fmaxf(fmaxf(u, v), fmaxf(w, z));
    float ac = fabsf(ci * cj + si * sj);
    float as = fabsf(si * cj - ci * sj);
    float ov = 0.5f * (1.0f + ac + as) - m;
    return (ov > 0.0f) ? (ov * ov) : 0.0f;
}

__device__ __forceinline__ float fg_rect_wall_pen(
    float x, float y, float co, float si, float halfWx, float halfHy)
{
    float rad = 0.5f * (fabsf(co) + fabsf(si));
    float wx = fmaxf(0.0f, fabsf(x) + rad - halfWx);
    float wy = fmaxf(0.0f, fabsf(y) + rad - halfHy);
    return wx * wx + wy * wy;
}

__device__ __forceinline__ float fg_nematic_pen(float ang, float th_dom, int nem_mode, float nem_w) {
    if (nem_w <= 0.0f || nem_mode == 0) return 0.0f;
    // Fold angle into (-pi/4, pi/4]
    float a = ang - 1.57079633f * floorf((ang + 0.78539816f) * 0.63661977f);
    if (nem_mode == 1) {
        // Single-sign rational + orth: prefer 0 or +th_dom
        float d0 = fabsf(a);
        float d1 = fabsf(a - th_dom);
        float d = fminf(d0, d1);
        return nem_w * d * d;
    } else if (nem_mode == 2) {
        // Dual-sign rational + orth: prefer 0, +th_dom, or -th_dom
        float d0 = fabsf(a);
        float d1 = fabsf(a - th_dom);
        float d2 = fabsf(a + th_dom);
        float d = fminf(d0, fminf(d1, d2));
        return nem_w * d * d;
    } else if (nem_mode == 3) {
        // Pure tilted monocrystal / chevron: prefer +th_dom or -th_dom
        float d = fminf(fabsf(a - th_dom), fabsf(a + th_dom));
        return nem_w * d * d;
    } else {
        // Pure single angle +th_dom
        float d = fabsf(a - th_dom);
        return nem_w * d * d;
    }
}

__device__ __forceinline__ int fg_pick_rot_lane(unsigned int mask, int rot) {
    unsigned int r = ((mask >> rot) | (mask << (32 - rot)));
    int bit = __ffs(r) - 1;
    return (bit + rot) & 31;
}

__device__ __forceinline__ int fg_cell_of_rect(
    float x, float y, float orgX, float invX, float orgY, float invY)
{
    int cx = (int)((x - orgX) * invX);
    int cy = (int)((y - orgY) * invY);
    cx = max(0, min(15, cx));
    cy = max(0, min(15, cy));
    return (cy << 4) | cx;
}

__device__ __forceinline__ int fg_prep_3x3(
    const unsigned char* __restrict__ cell_cnt,
    short* __restrict__ s_nbc,
    unsigned char* __restrict__ s_pref,
    int cid, int lane)
{
    __syncwarp();
    int cx0 = cid & 15;
    int cy0 = cid >> 4;
    int cnt = 0;
    int ncid = -1;
    if (lane < 9) {
        int dy = (lane >= 6) ? 1 : ((lane >= 3) ? 0 : -1);
        int dx = lane - 3 * (dy + 1) - 1;
        int nx = cx0 + dx;
        int ny = cy0 + dy;
        if ((unsigned int)nx < 16u && (unsigned int)ny < 16u) {
            ncid = (ny << 4) | nx;
            cnt = (int)cell_cnt[ncid];
        }
    }
    int incl = cnt;
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
        int v = __shfl_up_sync(0xffffffff, incl, off);
        if (lane >= off && lane < 10) incl += v;
    }
    if (lane < 9) {
        s_nbc[lane] = (short)ncid;
        s_pref[lane] = (unsigned char)incl;
    }
    __syncwarp();
    return __shfl_sync(0xffffffff, incl, 8);
}

__device__ __forceinline__ int fg_lookup_j(
    const short (* __restrict__ cell_sq)[SA_MAX_SLOT],
    const short* __restrict__ s_nbc,
    const unsigned char* __restrict__ s_pref,
    int s)
{
    int p0 = (int)s_pref[0], p1 = (int)s_pref[1], p2 = (int)s_pref[2];
    int p3 = (int)s_pref[3], p4 = (int)s_pref[4], p5 = (int)s_pref[5];
    int p6 = (int)s_pref[6], p7 = (int)s_pref[7];
    int k = (s >= p0) + (s >= p1) + (s >= p2) + (s >= p3)
          + (s >= p4) + (s >= p5) + (s >= p6) + (s >= p7);
    int prev = (k > 0) ? (int)s_pref[k - 1] : 0;
    return (int)cell_sq[(int)s_nbc[k]][s - prev];
}

__device__ __forceinline__ float fg_scan_3x3(
    const float4* __restrict__ pose,
    const short (* __restrict__ cell_sq)[SA_MAX_SLOT],
    const unsigned char* __restrict__ cell_cnt,
    short* __restrict__ s_nbc,
    unsigned char* __restrict__ s_pref,
    int cid, float x, float y, float co, float si,
    int ex1, int ex2, int lane)
{
    int tot = fg_prep_3x3(cell_cnt, s_nbc, s_pref, cid, lane);
    float acc = 0.0f;
    for (int s = lane; s < tot; s += 32) {
        int j = fg_lookup_j(cell_sq, s_nbc, s_pref, s);
        if (j != ex1 && j != ex2) {
            float4 q = pose[j];
            float dx = x - q.x, dy = y - q.y;
            if (dx * dx + dy * dy < 2.0001f) {
                acc += fg_pair_pen(dx, dy, co, si, q.z, q.w);
            }
        }
    }
    return acc;
}

__device__ __forceinline__ float fg_scan_3x3_diff_samecell(
    const float4* __restrict__ pose,
    const short (* __restrict__ cell_sq)[SA_MAX_SLOT],
    const unsigned char* __restrict__ cell_cnt,
    short* __restrict__ s_nbc,
    unsigned char* __restrict__ s_pref,
    int cid,
    float ox, float oy, float oc, float os,
    float nx, float ny, float nc, float ns,
    int ex1, int lane)
{
    int tot = fg_prep_3x3(cell_cnt, s_nbc, s_pref, cid, lane);
    float acc = 0.0f;
    for (int s = lane; s < tot; s += 32) {
        int j = fg_lookup_j(cell_sq, s_nbc, s_pref, s);
        if (j != ex1) {
            float4 q = pose[j];
            float dx0 = ox - q.x, dy0 = oy - q.y;
            if (dx0 * dx0 + dy0 * dy0 < 2.0001f) {
                acc -= fg_pair_pen(dx0, dy0, oc, os, q.z, q.w);
            }
            float dx1 = nx - q.x, dy1 = ny - q.y;
            if (dx1 * dx1 + dy1 * dy1 < 2.0001f) {
                acc += fg_pair_pen(dx1, dy1, nc, ns, q.z, q.w);
            }
        }
    }
    return acc;
}

__device__ __forceinline__ void fg_move_cell(
    int sq, int c_old, int c_new,
    short (*cell_sq)[SA_MAX_SLOT], unsigned char* cell_cnt,
    unsigned char* sq_cell, unsigned char* sq_slot)
{
    if (c_old == c_new) return;
    int sl = (int)sq_slot[sq];
    int last_idx = (int)cell_cnt[c_old] - 1;
    if (sl != last_idx) {
        short moved = cell_sq[c_old][last_idx];
        cell_sq[c_old][sl] = moved;
        sq_slot[(int)moved] = (unsigned char)sl;
    }
    cell_cnt[c_old] = (unsigned char)last_idx;
    int new_sl = (int)cell_cnt[c_new];
    cell_sq[c_new][new_sl] = (short)sq;
    cell_cnt[c_new] = (unsigned char)(new_sl + 1);
    sq_cell[sq] = (unsigned char)c_new;
    sq_slot[sq] = (unsigned char)new_sl;
}

// ============================================================================
// KERNEL 1: Single-Wave Rectangular-Box Masked-Seam Nematic Warp-SA
//   - Supports arbitrary rectangular box (W0, H0) -> (W1, H1)
//   - Supports per-block per-square move_mask[b*n + i] (1 = movable/seam, 0 = frozen core!)
//     with per-block mask_only[b] (1 = STRICT masked melt, 0 = biased seam focus + full box)
//   - Supports nematic orientational field (nem_mode[b], nem_w[b]) that anneals to 0 in last 35%
//     for from-scratch rational-crystal family discovery!
// ============================================================================
extern "C" __global__ void __launch_bounds__(32) relax_sa_rect_warp(
    float4* __restrict__ positions,
    const float* __restrict__ wx_start_arr,
    const float* __restrict__ hy_start_arr,
    const float* __restrict__ wx_end_arr,
    const float* __restrict__ hy_end_arr,
    const float* __restrict__ t_start_arr,
    const float* __restrict__ t_end_arr,
    const float* __restrict__ dom_ang_arr,
    const float* __restrict__ nem_w_arr,
    const int* __restrict__ nem_mode_arr,
    const unsigned char* __restrict__ move_mask_all, // B * n (1 = seam/active, 0 = core)
    const float* __restrict__ seam_prob_arr,         // >= 0.999 -> strict masked melt (frozen cores!)
    const unsigned int* __restrict__ seeds,
    float* __restrict__ angs_buf,                    // B * n
    float* __restrict__ out_energy,                  // B
    const int n,
    const int n_steps)
{
    const int lane = threadIdx.x;
    const int b = blockIdx.x;
    const int base = b * n;

    extern __shared__ unsigned char smem[];
    float4* pose = (float4*)smem;                                         // 16*n
    short (*cell_sq)[SA_MAX_SLOT] = (short (*)[SA_MAX_SLOT])(pose + n);   // 5120
    short* s_nbc = (short*)(cell_sq + 256);                               // 20
    short* active_list = s_nbc + 10;                                      // 2*n
    unsigned char* cell_cnt = (unsigned char*)(active_list + n);          // 256
    unsigned char* sq_cell = cell_cnt + 256;                              // n
    unsigned char* sq_slot = sq_cell + n;                                 // n
    unsigned char* sq_act  = sq_slot + n;                                 // n
    unsigned char* s_pref  = sq_act + n;                                  // 12
    float* angs = angs_buf + base;

    const float hWx0 = wx_start_arr[b] * 0.5f;
    const float hHy0 = hy_start_arr[b] * 0.5f;
    const float hWx1 = wx_end_arr[b] * 0.5f;
    const float hHy1 = hy_end_arr[b] * 0.5f;
    const float T0 = t_start_arr[b];
    const float T1 = t_end_arr[b];
    const float th_dom = dom_ang_arr[b];
    const float nem_w0 = nem_w_arr[b];
    const int nem_mode = nem_mode_arr[b];
    const float sprob = seam_prob_arr[b];
    const int strict_mask = (sprob >= 0.999f) ? 1 : 0;

    const float log_ratio = logf(fmaxf(1e-12f, T1 / fmaxf(1e-12f, T0)));
    const float inv_steps = 1.0f / (float)n_steps;

    const float halfGx = fmaxf(hWx0, hWx1) + 0.35f;
    const float halfGy = fmaxf(hHy0, hHy1) + 0.35f;
    const float cwX = fmaxf(1.425f, (2.0f * halfGx) * (1.0f / 16.0f));
    const float cwY = fmaxf(1.425f, (2.0f * halfGy) * (1.0f / 16.0f));
    const float invX = 1.0f / cwX;
    const float invY = 1.0f / cwY;
    const float orgX = -8.0f * cwX;
    const float orgY = -8.0f * cwY;

    for (int i = lane; i < 256; i += 32) {
        cell_cnt[i] = 0;
    }
    for (int i = lane; i < n; i += 32) {
        float4 p = positions[base + i];
        float s, co;
        sincosf(p.z, &s, &co);
        pose[i] = make_float4(p.x, p.y, co, s);
        angs[i] = p.z;
        sq_act[i] = (move_mask_all != nullptr) ? move_mask_all[base + i] : (unsigned char)1;
    }
    __syncwarp();

    int grid_ok = 1;
    int n_act = 0;
    if (lane == 0) {
        for (int i = 0; i < n; ++i) {
            if (sq_act[i]) active_list[n_act++] = (short)i;
            int cid = fg_cell_of_rect(pose[i].x, pose[i].y, orgX, invX, orgY, invY);
            int cnt = (int)cell_cnt[cid];
            if (cnt >= SA_MAX_SLOT) {
                grid_ok = 0;
                break;
            }
            cell_sq[cid][cnt] = (short)i;
            cell_cnt[cid] = (unsigned char)(cnt + 1);
            sq_cell[i] = (unsigned char)cid;
            sq_slot[i] = (unsigned char)cnt;
        }
        if (!grid_ok) {
            // Still finish building active_list if grid overflowed
            n_act = 0;
            for (int i = 0; i < n; ++i) if (sq_act[i]) active_list[n_act++] = (short)i;
        }
    }
    grid_ok = __shfl_sync(0xffffffff, grid_ok, 0);
    n_act = __shfl_sync(0xffffffff, n_act, 0);

    unsigned int rng = seeds[b] ^ (b * 747796405u + 2891336453u);
    if (rng == 0u) rng = 123456789u;

    float T = T0;
    float t_scale = 1.0f;
    float hWx = hWx0, hHy = hHy0;
    float nem_w = nem_w0;

    for (int st = 0; st < n_steps; ++st) {
        if ((st & 63) == 0) {
            float frac = (float)st * inv_steps;
            T = T0 * expf(log_ratio * frac);
            t_scale = powf(fmaxf(1e-9f, T / fmaxf(1e-9f, T0)), 0.30f);
            // Nematic bias fades smoothly to 0 by frac=0.65 so final quench is 100% physical!
            nem_w = (frac < 0.65f) ? (nem_w0 * (1.0f - frac * (1.0f / 0.65f))) : 0.0f;
            if (frac < 0.20f) {
                hWx = hWx0; hHy = hHy0;
            } else if (frac < 0.80f) {
                float p_r = (frac - 0.20f) * (1.0f / 0.60f);
                float s_p = 0.5f - 0.5f * cosf(3.14159265f * p_r);
                hWx = hWx0 + (hWx1 - hWx0) * s_p;
                hHy = hHy0 + (hHy1 - hHy0) * s_p;
            } else {
                hWx = hWx1; hHy = hHy1;
            }
        }

        int idx = 0, move_kind = 0, rot = 0, sub_mode = 0;
        float ox = 0.0f, oy = 0.0f, oc = 1.0f, os = 0.0f, oa = 0.0f;
        float u_acc = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f, r6 = 0.0f;

        if (lane == 0) {
            if (n_act > 0 && (strict_mask || fg_rand_u01(rng) < sprob)) {
                idx = (int)active_list[(int)(fg_xorshift32(rng) % (unsigned int)n_act)];
            } else {
                idx = (int)(fg_xorshift32(rng) % (unsigned int)n);
            }
            float4 cur = pose[idx];
            ox = cur.x; oy = cur.y; oc = cur.z; os = cur.w;
            oa = angs[idx];
            float move_r = fg_rand_u01(rng);
            rot = (int)(fg_xorshift32(rng) & 31u);
            r1 = fg_rand_u01(rng) * 2.0f - 1.0f;
            r2 = fg_rand_u01(rng) * 2.0f - 1.0f;
            r3 = fg_rand_u01(rng) * 2.0f - 1.0f;
            u_acc = fg_rand_u01(rng);
            if (move_r < 0.54f) move_kind = 0;
            else if (move_r < 0.72f) move_kind = 1;
            else if (move_r < 0.80f) move_kind = 2;
            else if (move_r < 0.85f) move_kind = 3;
            else {
                move_kind = 4;
                r4 = fg_rand_u01(rng) * 2.0f - 1.0f;
                r5 = fg_rand_u01(rng) * 2.0f - 1.0f;
                r6 = fg_rand_u01(rng) * 2.0f - 1.0f;
                sub_mode = (int)(fg_xorshift32(rng) % 10u);
            }
        }

        if (strict_mask) move_kind = 0;
        idx = __shfl_sync(0xffffffff, idx, 0);
        move_kind = __shfl_sync(0xffffffff, move_kind, 0);
        rot = __shfl_sync(0xffffffff, rot, 0);
        ox = __shfl_sync(0xffffffff, ox, 0);
        oy = __shfl_sync(0xffffffff, oy, 0);
        oc = __shfl_sync(0xffffffff, oc, 0);
        os = __shfl_sync(0xffffffff, os, 0);
        oa = __shfl_sync(0xffffffff, oa, 0);

        int nbr_j = -1;
        if (move_kind == 1 || move_kind == 4) {
            int my_diff = -1, my_any = -1;
            float my_best_d2 = 2.35f;
            if (grid_ok) {
                int tot = fg_prep_3x3(cell_cnt, s_nbc, s_pref, (int)sq_cell[idx], lane);
                for (int s = lane; s < tot; s += 32) {
                    int j = fg_lookup_j(cell_sq, s_nbc, s_pref, s);
                    if (j == idx) continue;
                    if (move_kind == 4 && strict_mask && !sq_act[j]) continue;
                    float4 q = pose[j];
                    float dx = ox - q.x, dy = oy - q.y;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < my_best_d2) {
                        if (fabsf(angs[j] - oa) > 0.06f) my_diff = j;
                        my_any = j;
                        if (move_kind == 4) my_best_d2 = d2;
                    }
                }
            } else {
                for (int j = lane; j < n; j += 32) {
                    if (j == idx) continue;
                    if (move_kind == 4 && strict_mask && !sq_act[j]) continue;
                    float4 q = pose[j];
                    float dx = ox - q.x, dy = oy - q.y;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < my_best_d2) {
                        if (fabsf(angs[j] - oa) > 0.06f) my_diff = j;
                        my_any = j;
                        if (move_kind == 4) my_best_d2 = d2;
                    }
                }
            }
            unsigned int m_diff = __ballot_sync(0xffffffff, my_diff >= 0);
            if (m_diff != 0u) {
                nbr_j = __shfl_sync(0xffffffff, my_diff, fg_pick_rot_lane(m_diff, rot));
            } else {
                unsigned int m_any = __ballot_sync(0xffffffff, my_any >= 0);
                if (m_any != 0u) nbr_j = __shfl_sync(0xffffffff, my_any, fg_pick_rot_lane(m_any, rot));
            }
        }

        if (move_kind == 4 && nbr_j >= 0) {
            float nx1 = 0.0f, ny1 = 0.0f, na1 = 0.0f, nc1 = 1.0f, ns1 = 0.0f;
            float ox2 = 0.0f, oy2 = 0.0f, oc2 = 1.0f, os2 = 0.0f, oa2 = 0.0f;
            float nx2 = 0.0f, ny2 = 0.0f, na2 = 0.0f, nc2 = 1.0f, ns2 = 0.0f;
            int c1_old = 0, c1_new = 0, c2_old = 0, c2_new = 0, ok_cap = 1;

            if (lane == 0) {
                float4 c2 = pose[nbr_j];
                ox2 = c2.x; oy2 = c2.y; oc2 = c2.z; os2 = c2.w; oa2 = angs[nbr_j];
                float s_xy = 0.0020f + 0.24f * t_scale;
                float s_a  = 0.0040f + 0.14f * t_scale;
                if (sub_mode < 4) {
                    na1 = oa2 + r3 * s_a; na2 = oa + r6 * s_a;
                    nx1 = ox + r1 * s_xy; ny1 = oy + r2 * s_xy;
                    nx2 = ox2 + r4 * s_xy; ny2 = oy2 + r5 * s_xy;
                } else if (sub_mode < 7) {
                    int m = (int)(fg_xorshift32(rng) & 3u);
                    float tgt = (m == 0) ? 0.0f : ((m == 1) ? th_dom : ((m == 2) ? -th_dom : oa2));
                    if (nem_mode == 1 && m == 2) tgt = th_dom;
                    na1 = tgt + r3 * s_a; na2 = tgt + r6 * s_a;
                    nx1 = ox + r1 * s_xy; ny1 = oy + r2 * s_xy;
                    nx2 = ox2 + r4 * s_xy; ny2 = oy2 + r5 * s_xy;
                } else {
                    float gx = r1 * (0.002f + 0.28f * t_scale);
                    float gy = r2 * (0.002f + 0.28f * t_scale);
                    float da = r3 * (0.003f + 0.18f * t_scale);
                    nx1 = ox + gx + r4 * 0.03f * t_scale; ny1 = oy + gy + r5 * 0.03f * t_scale;
                    nx2 = ox2 + gx - r4 * 0.03f * t_scale; ny2 = oy2 + gy - r5 * 0.03f * t_scale;
                    na1 = oa + da; na2 = oa2 + da + r6 * 0.04f * t_scale;
                }
                float limX = hWx - 0.44f, limY = hHy - 0.44f;
                nx1 = fminf(limX, fmaxf(-limX, nx1)); ny1 = fminf(limY, fmaxf(-limY, ny1));
                nx2 = fminf(limX, fmaxf(-limX, nx2)); ny2 = fminf(limY, fmaxf(-limY, ny2));
                sincosf(na1, &ns1, &nc1);
                sincosf(na2, &ns2, &nc2);
                if (grid_ok) {
                    c1_old = (int)sq_cell[idx];   c1_new = fg_cell_of_rect(nx1, ny1, orgX, invX, orgY, invY);
                    c2_old = (int)sq_cell[nbr_j]; c2_new = fg_cell_of_rect(nx2, ny2, orgX, invX, orgY, invY);
                    if ((c1_new != c1_old && cell_cnt[c1_new] >= SA_MAX_SLOT - 1) ||
                        (c2_new != c2_old && cell_cnt[c2_new] >= SA_MAX_SLOT - 1)) {
                        ok_cap = 0;
                    }
                }
            }
            ok_cap = __shfl_sync(0xffffffff, ok_cap, 0);
            if (!ok_cap) continue;

            ox2 = __shfl_sync(0xffffffff, ox2, 0); oy2 = __shfl_sync(0xffffffff, oy2, 0);
            oc2 = __shfl_sync(0xffffffff, oc2, 0); os2 = __shfl_sync(0xffffffff, os2, 0);
            nx1 = __shfl_sync(0xffffffff, nx1, 0); ny1 = __shfl_sync(0xffffffff, ny1, 0);
            nc1 = __shfl_sync(0xffffffff, nc1, 0); ns1 = __shfl_sync(0xffffffff, ns1, 0);
            nx2 = __shfl_sync(0xffffffff, nx2, 0); ny2 = __shfl_sync(0xffffffff, ny2, 0);
            nc2 = __shfl_sync(0xffffffff, nc2, 0); ns2 = __shfl_sync(0xffffffff, ns2, 0);
            c1_old = __shfl_sync(0xffffffff, c1_old, 0); c1_new = __shfl_sync(0xffffffff, c1_new, 0);
            c2_old = __shfl_sync(0xffffffff, c2_old, 0); c2_new = __shfl_sync(0xffffffff, c2_new, 0);

            float de_loc = 0.0f;
            if (grid_ok) {
                if (c1_old == c1_new) {
                    int tot = fg_prep_3x3(cell_cnt, s_nbc, s_pref, c1_old, lane);
                    for (int s = lane; s < tot; s += 32) {
                        int j = fg_lookup_j(cell_sq, s_nbc, s_pref, s);
                        if (j != idx && j != nbr_j) {
                            float4 q = pose[j];
                            float dx0 = ox - q.x, dy0 = oy - q.y;
                            if (dx0 * dx0 + dy0 * dy0 < 2.0001f) de_loc -= fg_pair_pen(dx0, dy0, oc, os, q.z, q.w);
                            float dx1 = nx1 - q.x, dy1 = ny1 - q.y;
                            if (dx1 * dx1 + dy1 * dy1 < 2.0001f) de_loc += fg_pair_pen(dx1, dy1, nc1, ns1, q.z, q.w);
                        }
                    }
                } else {
                    de_loc -= fg_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c1_old, ox, oy, oc, os, idx, nbr_j, lane);
                    de_loc += fg_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c1_new, nx1, ny1, nc1, ns1, idx, nbr_j, lane);
                }
                if (c2_old == c2_new) {
                    int tot = fg_prep_3x3(cell_cnt, s_nbc, s_pref, c2_old, lane);
                    for (int s = lane; s < tot; s += 32) {
                        int j = fg_lookup_j(cell_sq, s_nbc, s_pref, s);
                        if (j != idx && j != nbr_j) {
                            float4 q = pose[j];
                            float dx0 = ox2 - q.x, dy0 = oy2 - q.y;
                            if (dx0 * dx0 + dy0 * dy0 < 2.0001f) de_loc -= fg_pair_pen(dx0, dy0, oc2, os2, q.z, q.w);
                            float dx1 = nx2 - q.x, dy1 = ny2 - q.y;
                            if (dx1 * dx1 + dy1 * dy1 < 2.0001f) de_loc += fg_pair_pen(dx1, dy1, nc2, ns2, q.z, q.w);
                        }
                    }
                } else {
                    de_loc -= fg_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c2_old, ox2, oy2, oc2, os2, idx, nbr_j, lane);
                    de_loc += fg_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c2_new, nx2, ny2, nc2, ns2, idx, nbr_j, lane);
                }
            } else {
                for (int j = lane; j < n; j += 32) {
                    if (j == idx || j == nbr_j) continue;
                    float4 q = pose[j];
                    float dx = ox - q.x, dy = oy - q.y;
                    if (dx * dx + dy * dy < 2.0001f) de_loc -= fg_pair_pen(dx, dy, oc, os, q.z, q.w);
                    dx = nx1 - q.x; dy = ny1 - q.y;
                    if (dx * dx + dy * dy < 2.0001f) de_loc += fg_pair_pen(dx, dy, nc1, ns1, q.z, q.w);
                    dx = ox2 - q.x; dy = oy2 - q.y;
                    if (dx * dx + dy * dy < 2.0001f) de_loc -= fg_pair_pen(dx, dy, oc2, os2, q.z, q.w);
                    dx = nx2 - q.x; dy = ny2 - q.y;
                    if (dx * dx + dy * dy < 2.0001f) de_loc += fg_pair_pen(dx, dy, nc2, ns2, q.z, q.w);
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                de_loc += __shfl_down_sync(0xffffffff, de_loc, off);
            }

            if (lane == 0) {
                float d_pair = 0.0f;
                float dx0 = ox - ox2, dy0 = oy - oy2;
                if (dx0 * dx0 + dy0 * dy0 < 2.0001f) d_pair -= fg_pair_pen(dx0, dy0, oc, os, oc2, os2);
                float dx1 = nx1 - nx2, dy1 = ny1 - ny2;
                if (dx1 * dx1 + dy1 * dy1 < 2.0001f) d_pair += fg_pair_pen(dx1, dy1, nc1, ns1, nc2, ns2);
                float dw = (fg_rect_wall_pen(nx1, ny1, nc1, ns1, hWx, hHy) - fg_rect_wall_pen(ox, oy, oc, os, hWx, hHy))
                         + (fg_rect_wall_pen(nx2, ny2, nc2, ns2, hWx, hHy) - fg_rect_wall_pen(ox2, oy2, oc2, os2, hWx, hHy));
                float dn = (fg_nematic_pen(na1, th_dom, nem_mode, nem_w) - fg_nematic_pen(oa, th_dom, nem_mode, nem_w))
                         + (fg_nematic_pen(na2, th_dom, nem_mode, nem_w) - fg_nematic_pen(oa2, th_dom, nem_mode, nem_w));
                float dE = de_loc + d_pair + dw + dn;
                if (dE <= 0.0f || (T > 1e-12f && dE < 18.0f * T && u_acc < expf(-dE / T))) {
                    pose[idx] = make_float4(nx1, ny1, nc1, ns1);
                    angs[idx] = na1;
                    pose[nbr_j] = make_float4(nx2, ny2, nc2, ns2);
                    angs[nbr_j] = na2;
                    if (grid_ok) {
                        fg_move_cell(idx, c1_old, c1_new, cell_sq, cell_cnt, sq_cell, sq_slot);
                        fg_move_cell(nbr_j, c2_old, c2_new, cell_sq, cell_cnt, sq_cell, sq_slot);
                    }
                }
            }
            __syncwarp();
        } else {
            float nx = 0.0f, ny = 0.0f, na = 0.0f, nc = 1.0f, ns = 0.0f;
            int c_old = 0, c_new = 0, ok_cap = 1;
            if (lane == 0) {
                float t_sqrt = sqrtf(fmaxf(T, 1e-12f));
                float s_xy = fminf(0.42f, fmaxf(2.0e-5f, 3.2f * t_sqrt));
                float s_a  = fminf(0.55f, fmaxf(4.0e-5f, 4.8f * t_sqrt));
                if (move_kind == 0 || move_kind == 4) {
                    nx = ox + r1 * s_xy; ny = oy + r2 * s_xy; na = oa + r3 * s_a;
                } else if (move_kind == 1 && nbr_j >= 0) {
                    na = angs[nbr_j] + r3 * (0.02f + 0.10f * t_scale);
                    nx = ox + r1 * (0.06f + 0.28f * t_scale);
                    ny = oy + r2 * (0.06f + 0.28f * t_scale);
                } else if (move_kind == 2 || move_kind == 1) {
                    int mode = (int)(fg_xorshift32(rng) % 5u);
                    if (nem_mode == 1) {
                        na = (mode < 2) ? 0.0f : th_dom;
                    } else if (nem_mode == 3) {
                        na = (mode < 3) ? th_dom : -th_dom;
                    } else if (nem_mode == 4) {
                        na = th_dom;
                    } else {
                        if (mode == 0) na = 0.0f;
                        else if (mode == 1) na = th_dom;
                        else if (mode == 2) na = -th_dom;
                        else if (mode == 3) na = -oa;
                        else na = 0.78539816f;
                    }
                    na += r3 * (0.03f + 0.12f * t_scale);
                    nx = ox + r1 * (0.07f + 0.30f * t_scale);
                    ny = oy + r2 * (0.07f + 0.30f * t_scale);
                } else {
                    float hop = 0.35f + 1.05f * t_scale;
                    nx = ox + r1 * hop; ny = oy + r2 * hop;
                    na = (r3 < 0.0f) ? oa : ((r3 < 0.35f) ? 0.0f : ((r3 < 0.68f) ? th_dom : -th_dom));
                }
                // Trust box uses *initial* pose per physical square, not last accepted proposal.
                // Global input remains immutable until the warp has finished all SA steps.
                if (strict_mask) {
                    const float4 seed = positions[base+idx];
                    const float eps = 0.0020f * (1 + (b & 3));
                    nx = fminf(seed.x+eps,fmaxf(seed.x-eps,nx));
                    ny = fminf(seed.y+eps,fmaxf(seed.y-eps,ny));
                    na = fminf(seed.z+2.f*eps,fmaxf(seed.z-2.f*eps,na));
                }
                float limX = hWx - 0.44f, limY = hHy - 0.44f;
                nx = fminf(limX, fmaxf(-limX, nx));
                ny = fminf(limY, fmaxf(-limY, ny));
                sincosf(na, &ns, &nc);
                if (grid_ok) {
                    c_old = (int)sq_cell[idx];
                    c_new = fg_cell_of_rect(nx, ny, orgX, invX, orgY, invY);
                    if (c_new != c_old && cell_cnt[c_new] >= SA_MAX_SLOT) ok_cap = 0;
                }
            }
            ok_cap = __shfl_sync(0xffffffff, ok_cap, 0);
            if (!ok_cap) continue;

            nx = __shfl_sync(0xffffffff, nx, 0); ny = __shfl_sync(0xffffffff, ny, 0);
            nc = __shfl_sync(0xffffffff, nc, 0); ns = __shfl_sync(0xffffffff, ns, 0);
            c_old = __shfl_sync(0xffffffff, c_old, 0); c_new = __shfl_sync(0xffffffff, c_new, 0);

            float de_loc = 0.0f;
            if (grid_ok) {
                if (c_old == c_new) {
                    de_loc = fg_scan_3x3_diff_samecell(pose, cell_sq, cell_cnt, s_nbc, s_pref, c_old, ox, oy, oc, os, nx, ny, nc, ns, idx, lane);
                } else {
                    de_loc -= fg_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c_old, ox, oy, oc, os, idx, -1, lane);
                    de_loc += fg_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c_new, nx, ny, nc, ns, idx, -1, lane);
                }
            } else {
                for (int j = lane; j < n; j += 32) {
                    if (j == idx) continue;
                    float4 q = pose[j];
                    float dx0 = ox - q.x, dy0 = oy - q.y;
                    if (dx0 * dx0 + dy0 * dy0 < 2.0001f) de_loc -= fg_pair_pen(dx0, dy0, oc, os, q.z, q.w);
                    float dx1 = nx - q.x, dy1 = ny - q.y;
                    if (dx1 * dx1 + dy1 * dy1 < 2.0001f) de_loc += fg_pair_pen(dx1, dy1, nc, ns, q.z, q.w);
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                de_loc += __shfl_down_sync(0xffffffff, de_loc, off);
            }

            if (lane == 0) {
                float dw = fg_rect_wall_pen(nx, ny, nc, ns, hWx, hHy) - fg_rect_wall_pen(ox, oy, oc, os, hWx, hHy);
                float dn = fg_nematic_pen(na, th_dom, nem_mode, nem_w) - fg_nematic_pen(oa, th_dom, nem_mode, nem_w);
                float dE = de_loc + dw + dn;
                if (dE <= 0.0f || (T > 1e-12f && dE < 18.0f * T && u_acc < expf(-dE / T))) {
                    pose[idx] = make_float4(nx, ny, nc, ns);
                    angs[idx] = na;
                    if (grid_ok) fg_move_cell(idx, c_old, c_new, cell_sq, cell_cnt, sq_cell, sq_slot);
                }
            }
            __syncwarp();
        }
    }

    // Exact physical final energy (nem_w = 0)
    float tot_e = 0.0f;
    for (int i = lane; i < n; i += 32) {
        float4 pi = pose[i];
        tot_e += fg_rect_wall_pen(pi.x, pi.y, pi.z, pi.w, hWx1, hHy1);
        for (int j = i + 1; j < n; ++j) {
            float4 pj = pose[j];
            float dx = pi.x - pj.x, dy = pi.y - pj.y;
            if (dx * dx + dy * dy < 2.0001f) {
                tot_e += fg_pair_pen(dx, dy, pi.z, pi.w, pj.z, pj.w);
            }
        }
        positions[base + i] = make_float4(pi.x, pi.y, angs[i], 0.0f);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tot_e += __shfl_down_sync(0xffffffff, tot_e, off);
    }
    if (lane == 0) out_energy[b] = tot_e;
}


// ============================================================================
// KERNEL 2: Verlet-Skin FP32 Rectangular-Box Anisotropic Crush + Release
//   Supports arbitrary (lx0, ly0) -> (lx1, ly1) AND optional freeze_steps for
//   masked-seam healing before full-box release!
// ============================================================================
extern "C" __global__ void __launch_bounds__(1024) relax_fire_f32_rect_crush(
    float4* __restrict__ positions,
    const float* __restrict__ lx_start,
    const float* __restrict__ ly_start,
    const float* __restrict__ lx_end,
    const float* __restrict__ ly_end,
    const unsigned char* __restrict__ move_mask_all, // nullptr or B*n (1=free, 0=frozen during freeze_steps)
    float* __restrict__ energy,
    const int n,
    const int crush_steps,
    const int ramp_steps,
    const int release_steps,
    const int freeze_steps,
    const float eps_start,
    const float eps_end)
{
    __shared__ float4 pose[1024];
    __shared__ float s_p[32], s_v2[32], s_f2[32];
    __shared__ float s_dt, s_alpha, s_scale, s_accum_disp;
    __shared__ int s_pos, s_rebuild;

    const int i = threadIdx.x;
    const int b = blockIdx.x;
    const int index = b * n + i;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    const float hLx0 = lx_start[b] * 0.5f;
    const float hLy0 = ly_start[b] * 0.5f;
    const float hLx1 = lx_end[b] * 0.5f;
    const float hLy1 = ly_end[b] * 0.5f;
    const int total_steps = crush_steps + release_steps;

    float px = 0.f, py = 0.f, pa = 0.f;
    float vx = 0.f, vy = 0.f, va = 0.f;
    unsigned char my_free = 1;
    if (i < n) {
        float4 p0 = positions[index];
        px = p0.x; py = p0.y; pa = p0.z;
        if (move_mask_all != nullptr) my_free = move_mask_all[index];
    }
    if (i == 0) {
        s_dt = 0.16f; s_alpha = 0.12f; s_pos = 0; s_scale = 0.f;
        s_accum_disp = 1.0f; s_rebuild = 1;
    }

    short nbr[28];
    int ncnt = 0;
    const float inv_crush = 1.0f / (float)(crush_steps > 0 ? crush_steps : 1);
    const float inv_rel   = 1.0f / (float)(release_steps > 0 ? release_steps : 1);
    const float inv_ramp  = 1.0f / (float)(ramp_steps > 0 ? ramp_steps : 1);

    for (int it = 0; it < total_steps; ++it) {
        if (it == crush_steps || (freeze_steps > 0 && it == freeze_steps)) {
            vx = 0.f; vy = 0.f; va = 0.f;
            if (i == 0) { s_dt = 0.16f; s_alpha = 0.12f; s_pos = 0; s_scale = 0.f; s_rebuild = 1; s_accum_disp = 0.f; }
        }

        float halfLx, halfLy, eps;
        if (it < crush_steps) {
            halfLx = hLx0; halfLy = hLy0;
            float tr = 1.0f - (float)it * inv_crush;
            eps = eps_start * tr * tr + eps_end;
        } else {
            int rit = it - crush_steps;
            if (ramp_steps > 0 && rit < ramp_steps) {
                float u = (float)rit * inv_ramp;
                float s = 0.5f * (1.0f - cosf(3.14159265f * u));
                halfLx = hLx0 + (hLx1 - hLx0) * s;
                halfLy = hLy0 + (hLy1 - hLy0) * s;
            } else {
                halfLx = hLx1; halfLy = hLy1;
            }
            float tr = 1.0f - (float)rit * inv_rel;
            eps = eps_start * tr * tr + eps_end;
        }

        float co = 1.f, si = 0.f;
        if (i < n) {
            sincosf(pa, &si, &co);
            pose[i] = make_float4(px, py, co, si);
        }
        __syncthreads();

        if (s_rebuild) {
            if (i < n) {
                ncnt = 0;
                for (int j = 0; j < n; ++j) {
                    if (j == i) continue;
                    float4 q = pose[j];
                    float dx = px - q.x, dy = py - q.y;
                    if (dx * dx + dy * dy < 2.85f && ncnt < 28) nbr[ncnt++] = (short)j;
                }
            }
            __syncthreads();
            if (i == 0) { s_rebuild = 0; s_accum_disp = 0.f; }
        }

        float fx = 0.f, fy = 0.f, fa = 0.f, err = 0.f;
        bool movable = (i < n) && (it >= freeze_steps || my_free != 0);
        if (i < n) {
            // v13 Kink-Free 4-Corner Rigid-Body Wall Forces (ZERO eps cusp at theta=0!)
            float r0x = 0.5f * (co - si), r0y = 0.5f * (si + co);
            float r1x = 0.5f * (-co - si), r1y = 0.5f * (-si + co);
            float rx4[4] = {r0x, r1x, -r0x, -r1x};
            float ry4[4] = {r0y, r1y, -r0y, -r1y};
            #pragma unroll
            for (int c_i = 0; c_i < 4; ++c_i) {
                float cx = px + rx4[c_i], cy = py + ry4[c_i];
                float wxp = fmaxf(0.f, cx - halfLx), wxm = fmaxf(0.f, -cx - halfLx);
                float wyp = fmaxf(0.f, cy - halfLy), wym = fmaxf(0.f, -cy - halfLy);
                float fkx = wxm - wxp, fky = wym - wyp;
                fx += fkx; fy += fky;
                fa += rx4[c_i] * fky - ry4[c_i] * fkx;
                err += wxp * wxp + wxm * wxm + wyp * wyp + wym * wym;
            }
            for (int k = 0; k < ncnt; ++k) {
                int j = (int)nbr[k];
                float4 q = pose[j];
                float dx = px - q.x, dy = py - q.y;
                if (dx * dx + dy * dy > 2.00001f) continue;
                float u = dx * co + dy * si;
                float v = dy * co - dx * si;
                float w = dx * q.z + dy * q.w;
                float z = dy * q.z - dx * q.w;
                float ac = co * q.z + si * q.w;
                float as = si * q.z - co * q.w;
                float m_i = fmaxf(fabsf(u), fabsf(v));
                float m_j = fmaxf(fabsf(w), fabsf(z));
                float overlap = 0.5f * (1.f + fabsf(ac) + fabsf(as)) - fmaxf(m_i, m_j);
                if (overlap <= 0.f) continue;
                bool owner = (m_i > m_j) || (m_i == m_j && i < j);
                float a_o = owner ? co : q.z;
                float s_o = owner ? si : q.w;
                float xp = owner ? u : w;
                float yp = owner ? v : z;
                float nx, ny;
                if (fabsf(xp) >= fabsf(yp)) {
                    float sgn = copysignf(1.f, xp);
                    nx = sgn * a_o; ny = sgn * s_o;
                } else {
                    float sgn = copysignf(1.f, yp);
                    nx = -sgn * s_o; ny = sgn * a_o;
                }
                // v13 Kink-Free 4-Corner Pair Forces (exact Newton 3rd law, smooth k_theta <= 0.5 across parallel faces!)
                if (owner) {
                    float q0x = 0.5f * (q.z - q.w), q0y = 0.5f * (q.w + q.z);
                    float q1x = 0.5f * (-q.z - q.w), q1y = 0.5f * (-q.w + q.z);
                    float qx4[4] = {q0x, q1x, -q0x, -q1x};
                    float qy4[4] = {q0y, q1y, -q0y, -q1y};
                    #pragma unroll
                    for (int c_j = 0; c_j < 4; ++c_j) {
                        float dkx = q.x + qx4[c_j] - px, dky = q.y + qy4[c_j] - py;
                        float pk = 0.5f + nx * dkx + ny * dky;
                        if (pk > 0.f) {
                            fx += pk * nx; fy += pk * ny;
                            fa += pk * (ny * dkx - nx * dky);
                            err += 0.5f * pk * pk;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int c_i = 0; c_i < 4; ++c_i) {
                        float dkx = px + rx4[c_i] - q.x, dky = py + ry4[c_i] - q.y;
                        float pk = 0.5f - (nx * dkx + ny * dky);
                        if (pk > 0.f) {
                            fx += pk * nx; fy += pk * ny;
                            fa += pk * (rx4[c_i] * ny - ry4[c_i] * nx);
                            err += 0.5f * pk * pk;
                        }
                    }
                }
            }
            if (!movable) { fx = 0.f; fy = 0.f; fa = 0.f; }
        }

        // Physical rotational inertia I = 0.25 (inv_I = 4.0)
        float p_val  = movable ? (vx * fx + vy * fy + va * fa) : 0.f;
        float v2_val = movable ? (vx * vx + vy * vy + 0.25f * va * va) : 0.f;
        float f2_val = movable ? (fx * fx + fy * fy + 4.0f * fa * fa) : 0.f;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p_val  += __shfl_down_sync(0xffffffff, p_val, off);
            v2_val += __shfl_down_sync(0xffffffff, v2_val, off);
            f2_val += __shfl_down_sync(0xffffffff, f2_val, off);
        }
        if (lane == 0) { s_p[warp] = p_val; s_v2[warp] = v2_val; s_f2[warp] = f2_val; }
        __syncthreads();

        if (i == 0) {
            float P = 0.f, V2 = 0.f, F2 = 0.f;
            for (int w = 0; w < nwarps; ++w) { P += s_p[w]; V2 += s_v2[w]; F2 += s_f2[w]; }
            if (P <= 0.f) {
                s_pos = 0; s_dt = fmaxf(0.025f, s_dt * 0.55f); s_alpha = 0.15f; s_scale = -1.f;
            } else {
                if (++s_pos > 6) { s_dt = fminf(0.38f, s_dt * 1.075f); s_alpha *= 0.987f; }
                s_scale = s_alpha * sqrtf(V2 / (F2 + 1e-30f));
            }
        }
        __syncthreads();

        float step_d = 0.f;
        if (movable) {
            float dt = s_dt, sc = s_scale;
            if (sc < 0.f) { vx = dt * fx; vy = dt * fy; va = dt * (4.0f * fa); }
            else {
                float keep = 1.f - s_alpha, gain = sc + dt;
                vx = keep * vx + gain * fx; vy = keep * vy + gain * fy; va = keep * va + gain * (4.0f * fa);
            }
            float dx_s = fminf(0.004f, fmaxf(-0.004f, dt * vx));
            float dy_s = fminf(0.004f, fmaxf(-0.004f, dt * vy));
            float da_s = fminf(0.008f, fmaxf(-0.008f, dt * va));
            px += dx_s; py += dy_s; pa += da_s;
            step_d = fmaxf(fabsf(dx_s), fabsf(dy_s));
        }
        if (i < n && it == total_steps - 1) energy[index] = err;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xffffffff, step_d, off);
            if (o > step_d) step_d = o;
        }
        if (lane == 0) s_p[warp] = step_d;
        __syncthreads();
        if (i == 0) {
            float md = 0.f;
            for (int w = 0; w < nwarps; ++w) if (s_p[w] > md) md = s_p[w];
            s_accum_disp += md;
            if (s_accum_disp > 0.085f) s_rebuild = 1;
        }
        __syncthreads();
    }
    if (i < n) positions[index] = make_float4(px, py, pa, 0.f);
}


// ============================================================================
// KERNEL 3: Exact IEEE FP64 Joint (x, y, theta, f) Rectangular varF Compression
//   Optimizes scalar f directly with W = w_base[b] + f, H = h_base[b] + f!
//   When w_base[b] == h_base[b] == 0.0, f == L (exact square varL!).
//   When w_base[b] == w, h_base[b] == h, directly minimizes max(W-w, H-h)!
// ============================================================================
extern "C" __global__ void __launch_bounds__(1024) relax_fire_f64_rect_varF(
    double4* __restrict__ positions,
    const double* __restrict__ w_base_arr,
    const double* __restrict__ h_base_arr,
    double* __restrict__ f_arr,
    double* __restrict__ energy,
    const int n,
    const int steps,
    const double gamma_start,
    const double gamma_end,
    const int lock_x)
{
    __shared__ double4 pose[1024];
    __shared__ double s_p[32], s_v2[32], s_f2[32], s_wsum[32];
    __shared__ double s_dt, s_alpha, s_scale, s_f, s_vf, s_accum_disp;
    __shared__ int s_pos, s_rebuild;

    const int i = threadIdx.x;
    const int b = blockIdx.x;
    const int index = b * n + i;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    const double hW_base = w_base_arr[b] * 0.5;
    const double hH_base = h_base_arr[b] * 0.5;
    const double mass_f = fmax(25.0, 2.5 * sqrt((double)n));
    const double inv_mass_f = 1.0 / mass_f;
    const double log_g = log(fmax(1e-12, gamma_end / fmax(1e-12, gamma_start)));
    const double inv_steps = 1.0 / (double)(steps > 0 ? steps : 1);

    double px = 0.0, py = 0.0, pa = 0.0;
    double vx = 0.0, vy = 0.0, va = 0.0;
    double co = 1.0, si = 0.0;
    if (i < n) {
        double4 p0 = positions[index];
        px = p0.x; py = p0.y; pa = p0.z;
        sincos(pa, &si, &co);
    }
    if (i == 0) {
        s_dt = 0.16; s_alpha = 0.12; s_pos = 0; s_scale = 0.0;
        s_f = f_arr[b]; s_vf = 0.0;
        s_accum_disp = 1.0; s_rebuild = 1;
    }
    __syncthreads();

    short nbr[28];
    int ncnt = 0;

    for (int it = 0; it < steps; ++it) {
        if (i < n) {
            if ((it & 31) == 0) sincos(pa, &si, &co);
            pose[i] = make_double4(px, py, co, si);
        }
        __syncthreads();

        if (s_rebuild) {
            if (i < n) {
                float px32 = (float)px, py32 = (float)py;
                ncnt = 0;
                for (int j = 0; j < n; ++j) {
                    if (j == i) continue;
                    double4 q = pose[j];
                    float dx = px32 - (float)q.x, dy = py32 - (float)q.y;
                    if (dx * dx + dy * dy < 2.85f && ncnt < 28) nbr[ncnt++] = (short)j;
                }
            }
            __syncthreads();
            if (i == 0) { s_rebuild = 0; s_accum_disp = 0.0; }
        }

        double frac = (double)it * inv_steps;
        double gamma = gamma_start * exp(log_g * frac);
        double halfWx = (lock_x != 0) ? hW_base : (hW_base + 0.5 * s_f);
        double halfHy = hH_base + 0.5 * s_f;

        double fx = 0.0, fy = 0.0, fa = 0.0, err = 0.0, wsum_i = 0.0;
        if (i < n) {
            // v13 Kink-Free 4-Corner Rigid-Body Wall Forces (ZERO eps cusp!)
            double r0x = 0.5 * (co - si), r0y = 0.5 * (si + co);
            double r1x = 0.5 * (-co - si), r1y = 0.5 * (-si + co);
            double rx4[4] = {r0x, r1x, -r0x, -r1x};
            double ry4[4] = {r0y, r1y, -r0y, -r1y};
            #pragma unroll
            for (int c_i = 0; c_i < 4; ++c_i) {
                double cx = px + rx4[c_i], cy = py + ry4[c_i];
                double wxp = fmax(0.0, cx - halfWx), wxm = fmax(0.0, -cx - halfWx);
                double wyp = fmax(0.0, cy - halfHy), wym = fmax(0.0, -cy - halfHy);
                double fkx = wxm - wxp, fky = wym - wyp;
                fx += fkx; fy += fky;
                fa += rx4[c_i] * fky - ry4[c_i] * fkx;
                err += wxp * wxp + wxm * wxm + wyp * wyp + wym * wym;
                wsum_i += ((lock_x != 0) ? 0.0 : (wxp + wxm)) + (wyp + wym);
            }

            float px32 = (float)px, py32 = (float)py, co32 = (float)co, si32 = (float)si;
            for (int k = 0; k < ncnt; ++k) {
                int j = (int)nbr[k];
                double4 q = pose[j];
                float dx32 = px32 - (float)q.x, dy32 = py32 - (float)q.y;
                if (dx32 * dx32 + dy32 * dy32 > 2.002f) continue;
                float qz32 = (float)q.z, qw32 = (float)q.w;
                float u32 = fabsf(dx32 * co32 + dy32 * si32);
                float v32 = fabsf(dy32 * co32 - dx32 * si32);
                float w32 = fabsf(dx32 * qz32 + dy32 * qw32);
                float z32 = fabsf(dy32 * qz32 - dx32 * qw32);
                float ac32 = fabsf(co32 * qz32 + si32 * qw32);
                float as32 = fabsf(si32 * qz32 - co32 * qw32);
                if (0.5f * (1.0f + ac32 + as32) - fmaxf(fmaxf(u32, v32), fmaxf(w32, z32)) < -2e-4f) continue;

                double dx = px - q.x, dy = py - q.y;
                double u = dx * co + dy * si;
                double v = dy * co - dx * si;
                double w = dx * q.z + dy * q.w;
                double z = dy * q.z - dx * q.w;
                double ac = co * q.z + si * q.w;
                double as = si * q.z - co * q.w;
                double m_i = fmax(fabs(u), fabs(v));
                double m_j = fmax(fabs(w), fabs(z));
                double overlap = 0.5 * (1.0 + fabs(ac) + fabs(as)) - fmax(m_i, m_j);
                if (overlap <= 0.0) continue;

                bool owner = (m_i > m_j) || (m_i == m_j && i < j);
                double a_o = owner ? co : q.z;
                double s_o = owner ? si : q.w;
                double xp = owner ? u : w;
                double yp = owner ? v : z;
                double nx, ny;
                if (fabs(xp) >= fabs(yp)) {
                    double sgn = copysign(1.0, xp);
                    nx = sgn * a_o; ny = sgn * s_o;
                } else {
                    double sgn = copysign(1.0, yp);
                    nx = -sgn * s_o; ny = sgn * a_o;
                }
                // v13 Kink-Free 4-Corner Pair Forces (exact Newton 3rd law, ZERO eps cusp!)
                if (owner) {
                    double q0x = 0.5 * (q.z - q.w), q0y = 0.5 * (q.w + q.z);
                    double q1x = 0.5 * (-q.z - q.w), q1y = 0.5 * (-q.w + q.z);
                    double qx4[4] = {q0x, q1x, -q0x, -q1x};
                    double qy4[4] = {q0y, q1y, -q0y, -q1y};
                    #pragma unroll
                    for (int c_j = 0; c_j < 4; ++c_j) {
                        double dkx = q.x + qx4[c_j] - px, dky = q.y + qy4[c_j] - py;
                        double pk = 0.5 + nx * dkx + ny * dky;
                        if (pk > 0.0) {
                            fx += pk * nx; fy += pk * ny;
                            fa += pk * (ny * dkx - nx * dky);
                            err += 0.5 * pk * pk;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int c_i = 0; c_i < 4; ++c_i) {
                        double dkx = px + rx4[c_i] - q.x, dky = py + ry4[c_i] - q.y;
                        double pk = 0.5 - (nx * dkx + ny * dky);
                        if (pk > 0.0) {
                            fx += pk * nx; fy += pk * ny;
                            fa += pk * (rx4[c_i] * ny - ry4[c_i] * nx);
                            err += 0.5 * pk * pk;
                        }
                    }
                }
            }
        }

        // Physical rotational inertia I = 0.25 (inv_I = 4.0)
        double p_val  = (i < n) ? (vx * fx + vy * fy + va * fa) : 0.0;
        double v2_val = (i < n) ? (vx * vx + vy * vy + 0.25 * va * va) : 0.0;
        double f2_val = (i < n) ? (fx * fx + fy * fy + 4.0 * fa * fa) : 0.0;
        double ws_val = (i < n) ? wsum_i : 0.0;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p_val  += __shfl_down_sync(0xffffffff, p_val, off);
            v2_val += __shfl_down_sync(0xffffffff, v2_val, off);
            f2_val += __shfl_down_sync(0xffffffff, f2_val, off);
            ws_val += __shfl_down_sync(0xffffffff, ws_val, off);
        }
        if (lane == 0) { s_p[warp] = p_val; s_v2[warp] = v2_val; s_f2[warp] = f2_val; s_wsum[warp] = ws_val; }
        __syncthreads();

        if (i == 0) {
            double P = 0.0, V2 = 0.0, F2 = 0.0, Wsum = 0.0;
            for (int w = 0; w < nwarps; ++w) { P += s_p[w]; V2 += s_v2[w]; F2 += s_f2[w]; Wsum += s_wsum[w]; }
            double F_f = 0.5 * Wsum - gamma;
            double f_acc = F_f * inv_mass_f;
            P  += s_vf * F_f;
            V2 += mass_f * s_vf * s_vf;
            F2 += inv_mass_f * F_f * F_f;
            if (P <= 0.0) {
                s_pos = 0; s_dt = fmax(0.025, s_dt * 0.55); s_alpha = 0.15; s_scale = -1.0;
                s_vf = s_dt * f_acc;
            } else {
                if (++s_pos > 6) { s_dt = fmin(0.38, s_dt * 1.075); s_alpha *= 0.987; }
                s_scale = s_alpha * sqrt(V2 / (F2 + 1e-40));
                s_vf = (1.0 - s_alpha) * s_vf + (s_scale + s_dt) * f_acc;
            }
            double df = fmin(0.0025, fmax(-0.0025, s_dt * s_vf));
            s_f += df;
        }
        __syncthreads();

        double step_d = 0.0;
        if (i < n) {
            double dt = s_dt, sc = s_scale;
            if (sc < 0.0) { vx = dt * fx; vy = dt * fy; va = dt * (4.0 * fa); }
            else {
                double keep = 1.0 - s_alpha, gain = sc + dt;
                vx = keep * vx + gain * fx; vy = keep * vy + gain * fy; va = keep * va + gain * (4.0 * fa);
            }
            double dx_s = fmin(0.0025, fmax(-0.0025, dt * vx));
            double dy_s = fmin(0.0025, fmax(-0.0025, dt * vy));
            double da_s = fmin(0.0050, fmax(-0.0050, dt * va));
            px += dx_s; py += dy_s; pa += da_s;
            double da2 = da_s * da_s;
            double c_d = 1.0 - 0.5 * da2 + (1.0 / 24.0) * da2 * da2;
            double s_d = da_s * (1.0 - (1.0 / 6.0) * da2);
            double nco = co * c_d - si * s_d;
            double nsi = si * c_d + co * s_d;
            co = nco; si = nsi;
            step_d = fmax(fabs(dx_s), fabs(dy_s));
            if (it == steps - 1) energy[index] = err;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            double o = __shfl_down_sync(0xffffffff, step_d, off);
            if (o > step_d) step_d = o;
        }
        if (lane == 0) s_p[warp] = step_d;
        __syncthreads();
        if (i == 0) {
            double md = 0.0;
            for (int w = 0; w < nwarps; ++w) if (s_p[w] > md) md = s_p[w];
            s_accum_disp += md;
            if (s_accum_disp > 0.085) s_rebuild = 1;
        }
        __syncthreads();
    }

    if (i < n) positions[index] = make_double4(px, py, pa, 0.0);
    if (i == 0) f_arr[b] = s_f;
}
